"""NEPA (Next-Embedding Predictive Autoregression) training task.

NEPA is a self-supervised learning method for Vision Transformers that trains
the model to predict input embeddings from output embeddings, either at shifted
positions (predict next token) or same positions.

Prediction targets are the patch embeddings before position embedding. Absolute
position embeddings are a deterministic function of the token index, including them
in the target would let the model predict part of every target without looking at
content. RoPE encoders (as in the paper) have no additive position term either way.

This implementation trains bare timme ViT/EVA-style encoders without requiring
architecture modifications.

Optionally includes pixel-space prediction for hybrid embedding + pixel loss.
"""

import logging
from typing import Any, Dict, List, Optional, Sequence, Tuple, Type, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from timm.layers import Mlp, GluMlp, SwiGLU, LayerScale, DropPath
from timm.models._manipulate import checkpoint
from timm.utils import unwrap_model
from .task import TrainingTask
from .eval_task import FeatureEvalModel, SSLEvalTask, resolve_feature_layers

_logger = logging.getLogger(__name__)


# Map string names to MLP layer classes
MLP_LAYER_MAP = {
    'mlp': Mlp,
    'glu': GluMlp,
    'swiglu': SwiGLU,
}


def _resolve_encoder(model: nn.Module) -> nn.Module:
    """Return the encoder inside a timme classifier, DDP, or EMA wrapper."""
    model = unwrap_model(model)
    return unwrap_model(getattr(model, 'encoder', model))


def _check_encoder(encoder: nn.Module, causal: bool, prefix_bidirectional: bool) -> None:
    traits = getattr(encoder, 'traits', None)
    if (
            traits is None or traits.intermediate_type != 'block'
            or not hasattr(encoder, 'patch_embed') or not hasattr(encoder, '_pos_embed')
    ):
        raise TypeError(f'NEPA requires ViT/EVA-style patch and position embeddings, got {type(encoder).__name__}.')
    if causal and not traits.supports_attn_mask:
        if prefix_bidirectional:
            raise ValueError('NEPA with bidirectional prefix tokens requires attn_mask support.')
        if not traits.supports_is_causal:
            raise ValueError('Causal NEPA requires is_causal or attn_mask support.')


def _check_no_patch_drop(encoder: nn.Module) -> None:
    patch_drop = getattr(encoder, 'patch_drop', None)
    if getattr(patch_drop, 'prob', 0.) > 0:
        raise ValueError(
            'NEPA predicts patch tokens in raster order, patch dropout (patch_drop_rate > 0) breaks the '
            'next-token targets and is not supported.'
        )


def prediction_loss(
        target: torch.Tensor,
        h_out: torch.Tensor,
        shift: bool = True,
        num_prefix_tokens: int = 0,
) -> torch.Tensor:
    """NEPA prediction loss - negative cosine similarity between embeddings.

    Computes the similarity between target patch embeddings and output
    embeddings (prediction), optionally with a position shift for next-token
    prediction.

    Args:
        target: Target patch embeddings [B, N_patches, D] (will be detached)
        h_out: Output embeddings [B, num_prefix_tokens + N_patches, D] (prediction)
        shift: If True, compare h_out[:, :-1] with target[:, 1:] (predict next).
               If False, compare at same positions.
        num_prefix_tokens: Number of prefix tokens (CLS, register, etc.) at the start of h_out,
                          excluded from the loss. These tokens have no spatial relationship
                          to adjacent patch tokens.

    Returns:
        Scalar loss (negative cosine similarity, lower is better)
    """
    # Stop-gradient on the target
    target = target.detach()
    h_out = h_out[:, num_prefix_tokens:, :]

    if shift:
        if target.shape[1] < 2:
            raise ValueError('Shifted NEPA prediction requires at least two patches.')
        # Predict next position: output[t] predicts target[t+1]
        prediction = h_out[:, :-1, :]
        target = target[:, 1:, :]
    else:
        # Same position prediction
        prediction = h_out

    # L2 normalize in float32, low precision normalization / reduction adds noise to a loss near -1
    prediction = F.normalize(prediction.float(), dim=-1)
    target = F.normalize(target.float(), dim=-1)

    # Negative cosine similarity (mean over all positions and batches)
    loss = -(prediction * target).sum(dim=-1).mean()

    return loss


def patchify(images: torch.Tensor, patch_size: int) -> torch.Tensor:
    """Patchify a batch of images [B, C, H, W] to [B, N_patches, P * P * C] (raster order, P-P-C flat layout)."""
    B, C, H, W = images.shape
    nh, nw = H // patch_size, W // patch_size
    patches = images.reshape(B, C, nh, patch_size, nw, patch_size).permute(0, 2, 4, 3, 5, 1)
    return patches.reshape(B, nh * nw, patch_size * patch_size * C)


def pixel_prediction_loss(
        pixel_pred: torch.Tensor,
        images: torch.Tensor,
        patch_size: int,
        num_prefix_tokens: int = 1,
        norm_target: bool = True,
        loss_type: str = 'mse',
) -> torch.Tensor:
    """Compute pixel prediction loss for next-patch prediction.

    Args:
        pixel_pred: Predicted pixels [B, N_patches-1, patch_pixels]
        images: Original images [B, C, H, W] (may be normalized)
        patch_size: Patch size for patchifying
        num_prefix_tokens: Number of prefix tokens (CLS, etc.) to skip
        norm_target: Normalize target patches per-patch (helps with brightness variation)
        loss_type: 'mse' or 'l1'

    Returns:
        Scalar loss
    """
    # Patchify images to get target patches [B, N_patches, patch_pixels], loss in float32
    target = patchify(images.float(), patch_size)
    pixel_pred = pixel_pred.float()

    # Shift to get next-patch targets
    # pixel_pred[t] predicts patch[t+1], so target is patches[1:]
    target = target[:, 1:, :]  # [B, N_patches-1, patch_pixels]

    if norm_target:
        # Per-patch normalization (zero mean, unit variance)
        target = (target - target.mean(dim=-1, keepdim=True)) / (target.std(dim=-1, keepdim=True) + 1e-6)

    if loss_type == 'mse':
        loss = F.mse_loss(pixel_pred, target)
    elif loss_type == 'l1':
        loss = F.l1_loss(pixel_pred, target)
    else:
        raise ValueError(f"Unknown loss_type: {loss_type}")

    return loss


class ResidualMlpBlock(nn.Module):
    """Residual MLP block with LayerScale and DropPath.

    Similar to a transformer block but MLP-only: pre-norm, MLP, residual
    connection, with optional LayerScale and stochastic depth.

    Args:
        in_features: Input dimension
        hidden_features: Hidden dimension (MLP expansion)
        out_features: Output dimension (default: same as in_features)
        mlp_layer: MLP class (Mlp, SwiGLU, GluMlp)
        norm_layer: Normalization layer class
        act_layer: Activation layer (for non-gated MLPs)
        drop: Dropout rate in MLP
        drop_path: Stochastic depth rate
        init_values: LayerScale initial value (None to disable)
        bias: Whether to use bias in MLP
    """

    def __init__(
            self,
            in_features: int,
            hidden_features: int,
            out_features: Optional[int] = None,
            mlp_layer: Type[nn.Module] = Mlp,
            norm_layer: Type[nn.Module] = nn.LayerNorm,
            act_layer: Type[nn.Module] = nn.GELU,
            drop: float = 0.0,
            drop_path: float = 0.0,
            init_values: Optional[float] = None,
            bias: bool = True,
    ):
        super().__init__()
        out_features = out_features or in_features

        self.norm = norm_layer(in_features)

        # Build MLP - handle different signatures for gated vs standard
        mlp_kwargs = dict(
            in_features=in_features,
            hidden_features=hidden_features,
            out_features=out_features,
            bias=bias,
            drop=drop,
        )
        # Only add act_layer for non-gated MLPs (gated have built-in activation)
        if mlp_layer not in (SwiGLU, GluMlp):
            mlp_kwargs['act_layer'] = act_layer
        self.mlp = mlp_layer(**mlp_kwargs)

        self.ls = LayerScale(out_features, init_values=init_values) if init_values else nn.Identity()
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

        # Projection if dimensions change
        self.proj = nn.Linear(in_features, out_features) if in_features != out_features else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = self.proj(x)
        x = shortcut + self.drop_path(self.ls(self.mlp(self.norm(x))))
        return x


class PixelDecoder(nn.Module):
    """Decoder that predicts patch pixels from embeddings.

    Takes output embeddings and predicts raw pixel values for the next patch.
    Uses a stack of residual MLP blocks followed by a linear projection
    to patch pixel space.

    Args:
        embed_dim: Input embedding dimension
        hidden_dim: Hidden dimension in MLP blocks
        patch_size: Patch size (pixels)
        in_chans: Number of image channels
        depth: Number of residual MLP blocks
        mlp_layer: MLP variant ('mlp', 'swiglu', 'glu') or class
        mlp_ratio: Hidden dim multiplier for MLP (alternative to hidden_dim)
        norm_layer: Normalization layer class
        act_layer: Activation layer (for non-gated MLPs)
        drop: Dropout rate
        drop_path_rate: Stochastic depth rate (linearly increases)
        init_values: LayerScale initial value (None to disable)
        bias: Whether to use bias in MLPs
        norm_pred: Normalize predictions per-patch
    """

    def __init__(
            self,
            embed_dim: int,
            hidden_dim: Optional[int] = None,
            patch_size: int = 16,
            in_chans: int = 3,
            depth: int = 2,
            mlp_layer: Union[str, Type[nn.Module]] = 'mlp',
            mlp_ratio: float = 4.0,
            norm_layer: Type[nn.Module] = nn.LayerNorm,
            act_layer: Type[nn.Module] = nn.GELU,
            drop: float = 0.0,
            drop_path_rate: float = 0.0,
            init_values: Optional[float] = None,
            bias: bool = True,
            norm_pred: bool = True,
    ):
        super().__init__()
        self.patch_size = patch_size
        self.in_chans = in_chans
        self.output_dim = patch_size * patch_size * in_chans
        self.norm_pred = norm_pred

        # Resolve hidden dimension
        hidden_dim = hidden_dim or int(embed_dim * mlp_ratio)

        # Resolve MLP layer type
        if isinstance(mlp_layer, str):
            mlp_layer = MLP_LAYER_MAP[mlp_layer]

        # Build residual MLP stack with linearly increasing drop path
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]

        blocks = []
        for i in range(depth):
            blocks.append(
                ResidualMlpBlock(
                    in_features=embed_dim if i == 0 else hidden_dim,
                    hidden_features=hidden_dim,
                    out_features=hidden_dim,
                    mlp_layer=mlp_layer,
                    norm_layer=norm_layer,
                    act_layer=act_layer,
                    drop=drop,
                    drop_path=dpr[i],
                    init_values=init_values,
                    bias=bias,
                )
            )
        self.blocks = nn.Sequential(*blocks) if blocks else nn.Identity()

        # Handle case where depth=0 (direct projection)
        final_dim = hidden_dim if depth > 0 else embed_dim

        # Final norm and projection to pixel space
        self.norm = norm_layer(final_dim)
        self.head = nn.Linear(final_dim, self.output_dim)

        self._init_weights()

    def _init_weights(self):
        # Small init for output projection (like MAE decoder)
        nn.init.xavier_uniform_(self.head.weight)
        if self.head.bias is not None:
            nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Embeddings [B, N, embed_dim]

        Returns:
            Predicted pixels [B, N, patch_size * patch_size * in_chans]
        """
        x = self.blocks(x)
        x = self.head(self.norm(x))

        if self.norm_pred:
            # Normalize predictions per-patch
            x = (x - x.mean(dim=-1, keepdim=True)) / (x.std(dim=-1, keepdim=True) + 1e-6)

        return x


def create_causal_mask(
        seq_len: int,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
        num_prefix_tokens: int = 0,
        prefix_bidirectional: bool = False,
) -> torch.Tensor:
    """Create a causal attention mask for next-token prediction.

    Args:
        seq_len: Sequence length (num_prefix_tokens + num_patches)
        device: Device to create mask on
        dtype: Data type for mask (should match model dtype)
        num_prefix_tokens: Number of prefix tokens (CLS, register, etc.)
        prefix_bidirectional: If True, prefix tokens can attend to each other bidirectionally.
            If False, prefix tokens are also causally masked.

    Returns:
        Causal mask [seq_len, seq_len] where:
        - If prefix_bidirectional=True: prefix tokens attend to all prefix tokens,
          patch tokens are causal (can attend to all prefix + previous patches)
        - If prefix_bidirectional=False: fully causal (position i attends to positions <= i)
        Mask values are 0 (can attend) or -inf (cannot attend).
    """
    # Start with upper triangular mask (True = cannot attend)
    mask = torch.triu(torch.ones(seq_len, seq_len, device=device, dtype=torch.bool), diagonal=1)

    # If prefix_bidirectional, allow prefix tokens to attend to each other
    if prefix_bidirectional and num_prefix_tokens > 1:
        # Unmask the prefix-to-prefix region (top-left block)
        mask[:num_prefix_tokens, :num_prefix_tokens] = False

    # Convert to float mask: 0 for can attend, -inf for cannot attend
    return mask.float().masked_fill(mask, float('-inf')).to(dtype)


def build_attn_mask(
        encoder: nn.Module,
        x: torch.Tensor,
        causal: bool,
        prefix_bidirectional: bool = False,
) -> Tuple[Optional[torch.Tensor], bool]:
    """Resolve NEPA attention masking for an image batch as ``(attn_mask, is_causal)``.

    Prefer native causal attention when available. Bidirectional prefix tokens need an explicit mask.
    """
    if not causal:
        return None, False
    if not prefix_bidirectional and encoder.traits.supports_is_causal:
        return None, True
    H, W = encoder.patch_embed.dynamic_feat_size((x.shape[2], x.shape[3]))
    num_prefix = encoder.traits.num_prefix_tokens
    attn_mask = create_causal_mask(
        num_prefix + H * W,
        x.device,
        x.dtype,
        num_prefix_tokens=num_prefix,
        prefix_bidirectional=prefix_bidirectional,
    )
    return attn_mask, False


def _attn_kwargs(attn_mask: Optional[torch.Tensor], is_causal: bool) -> Dict[str, Any]:
    """Pass only the selected mask argument to blocks and forward_intermediates."""
    if attn_mask is not None:
        return dict(attn_mask=attn_mask)
    return dict(is_causal=True) if is_causal else {}


def forward_embeddings(
        encoder: nn.Module,
        x: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        is_causal: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run a timme ViT/EVA encoder, returning NEPA targets and outputs.

    Args:
        encoder: timme ViT/EVA-style encoder.
        x: Input images [B, C, H, W].
        attn_mask: Optional additive attention mask.
        is_causal: Use causal attention.

    Returns:
        Tuple of:
            - target embeddings: patch embeddings before position embedding / prefix tokens [B, N_patches, D]
            - output embeddings: after transformer blocks + final norm [B, num_prefix + N_patches, D]
    """
    x = encoder.patch_embed(x)
    # Content-only targets, see module docstring. Dynamic size patch embeds output NHWC.
    target_embeddings = x.flatten(1, 2) if x.dim() == 4 else x

    pos_result = encoder._pos_embed(x)
    rot_pos_embed = None
    if isinstance(pos_result, tuple):
        x, rot_pos_embed = pos_result
    else:
        x = pos_result
    x = encoder.norm_pre(x)

    do_checkpointing = getattr(encoder, 'grad_checkpointing', False) and not torch.jit.is_scripting()
    rope_mixed = getattr(encoder, 'rope_mixed', False)
    blk_kwargs = _attn_kwargs(attn_mask, is_causal)
    for i, blk in enumerate(encoder.blocks):
        if rot_pos_embed is not None:
            blk_kwargs['rope'] = rot_pos_embed[i] if rope_mixed else rot_pos_embed
        if do_checkpointing:
            x = checkpoint(blk, x, **blk_kwargs)
        else:
            x = blk(x, **blk_kwargs)

    return target_embeddings, encoder.norm(x)


class NEPAFeatureModel(FeatureEvalModel):
    """Feature extraction for NEPA kNN eval using the training attention pattern.

    A causally trained encoder sees out-of-distribution attention when run bidirectionally, by default eval uses
    the same causal mask as training.

    Args:
        model: The timme ViT/EVA encoder (or classifier / wrapper with an encoder).
        causal: Use causal attention.
        prefix_bidirectional: Prefix tokens attend bidirectionally (match training).
        layers: Optional zero-based block indices, returned in forward order.
        norm: Normalization applied to the selected intermediates.
    """

    def __init__(
            self,
            model: nn.Module,
            causal: bool = True,
            prefix_bidirectional: bool = False,
            layers: Optional[Sequence[int]] = None,
            norm: str = 'final',
    ):
        encoder = _resolve_encoder(model)
        _check_encoder(encoder, causal, prefix_bidirectional)
        super().__init__(encoder, layers=layers, norm=norm)
        self.causal = causal
        self.prefix_bidirectional = prefix_bidirectional

    @property
    def encoder(self) -> nn.Module:
        return self.model

    def forward(self, input: torch.Tensor) -> Union[torch.Tensor, List[torch.Tensor]]:
        encoder = self.encoder
        attn_mask, is_causal = build_attn_mask(encoder, input, self.causal, self.prefix_bidirectional)
        if self.feature_layers:
            return self._intermediates(encoder, input, **_attn_kwargs(attn_mask, is_causal))
        return forward_embeddings(encoder, input, attn_mask=attn_mask, is_causal=is_causal)[1]


class NEPATrainableModule(nn.Module):
    """Trainable module wrapper for NEPA training with timme ViT/EVA encoders.

    Wraps a timme Vision Transformer to provide access to both target embeddings
    (patch embeddings before position embedding) and output embeddings (after
    transformer blocks) needed for NEPA's prediction loss.

    Optionally includes a pixel decoder for hybrid embedding + pixel prediction.

    Compatible with timme encoders exposing patch_embed / _pos_embed / blocks / norm:
        - vision_transformer.py
        - eva.py (incl. RoPE variants)

    Args:
        model: A timme ViT/EVA-style encoder
        pixel_decoder: Optional PixelDecoder for pixel prediction
        causal: If True, use causal masking to prevent attending to future tokens.
                Required for next-token prediction (shift=True in NEPATask).
        prefix_bidirectional: If True, prefix tokens (CLS, registers) can attend
                to each other bidirectionally while patches remain causal. If False (default),
                fully causal masking is applied to all tokens.

    Attributes:
        model: The wrapped ViT model
        pixel_decoder: Optional pixel prediction decoder
        causal: Whether causal masking is enabled
        prefix_bidirectional: Whether prefix tokens have bidirectional attention
    """

    def __init__(
            self,
            model: nn.Module,
            pixel_decoder: Optional[PixelDecoder] = None,
            causal: bool = False,
            prefix_bidirectional: bool = False,
    ):
        super().__init__()
        encoder = _resolve_encoder(model)
        _check_encoder(encoder, causal, prefix_bidirectional)
        _check_no_patch_drop(encoder)
        if pixel_decoder is not None and not causal:
            raise ValueError('NEPA pixel prediction requires causal attention (shift=True).')
        self.model = model
        self.pixel_decoder = pixel_decoder
        self.causal = causal
        self.prefix_bidirectional = prefix_bidirectional

    @property
    def encoder(self) -> nn.Module:
        return _resolve_encoder(self.model)

    def forward(
            self,
            x: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Forward pass returning embeddings and optional pixel predictions.

        Args:
            x: Input images [B, C, H, W]

        Returns:
            Dictionary containing:
                - 'output_embeddings': After transformer blocks + norm [B, N, D]
                - 'target_embeddings': Patch embeddings before position embedding [B, N_patches, D]
                - 'pixel_pred': Predicted pixels [B, N_patches-1, patch_pixels] (if decoder enabled)
        """
        encoder = self.encoder
        attn_mask, is_causal = build_attn_mask(encoder, x, self.causal, self.prefix_bidirectional)
        target_embeddings, output_embeddings = forward_embeddings(
            encoder,
            x,
            attn_mask=attn_mask,
            is_causal=is_causal,
        )

        output = {
            'output_embeddings': output_embeddings,
            # Stop gradients before returning the patch view so FSDP2 only hooks predictions.
            'target_embeddings': target_embeddings.detach(),
        }

        if self.pixel_decoder is not None:
            # Predict pixels for next-patch prediction
            # Exclude prefix tokens (CLS, etc.) and last token (no next target)
            num_prefix = encoder.traits.num_prefix_tokens
            patch_embeds = output_embeddings[:, num_prefix:-1, :]  # [B, N_patches-1, D]
            output['pixel_pred'] = self.pixel_decoder(patch_embeds)

        return output


class NEPATask(TrainingTask):
    """NEPA (Next-Embedding Predictive Autoregression) training task.

    Self-supervised task that trains a ViT to predict input embeddings from
    output embeddings. The prediction target is the input embedding at either
    the next position (shift=True) or same position (shift=False).

    Optionally includes pixel-space prediction for hybrid loss.

    This task wraps bare timme ViT/EVA encoders without requiring architecture changes.

    Args:
        model: A timme ViT/EVA-style ImageEncoder.
        shift: If True, predict next position (h_out[t] -> h_in[t+1]).
               If False, predict same position (default: True)
        pixel_decoder_cfg: Config dict for next-patch pixel prediction. Requires shift=True.
        pixel_loss_weight: Weight for pixel prediction loss (default: 1.0)
        pixel_loss_type: Pixel loss type ('mse' or 'l1')
        norm_pixel_target: Normalize pixel targets per-patch
        prefix_bidirectional: If True, prefix tokens (CLS, registers) can attend
            to each other bidirectionally while patches remain causal. If False (default), fully
            causal masking is applied to all tokens including prefix.
        eval_pool: kNN eval feature pooling, 'avg' (patch tokens) or 'last' (last token, which sees the whole
            image under causal attention).
        eval_causal: Run kNN eval with the training causal mask (only applies when shift=True).
        device: Device for task components
        dtype: Data type for task components
        verbose: Whether to log task configuration
        eval_layer: Optional zero-based block index for kNN, negative indices count from the end.
        eval_norm: Intermediate normalization ('none', 'layer', 'final' or 'next').

    Example:
        >>> # Basic NEPA (embedding prediction only)
        >>> model = timme.create_encoder('vit_base_patch16_224', pretrained=False)
        >>> task = NEPATask(model, shift=True)
        >>>
        >>> # With pixel prediction
        >>> task = NEPATask(
        ...     model,
        ...     shift=True,
        ...     pixel_decoder_cfg=dict(
        ...         hidden_dim=1024,
        ...         depth=2,
        ...         mlp_layer='swiglu',
        ...         drop_path_rate=0.1,
        ...     ),
        ...     pixel_loss_weight=0.5,
        ... )
        >>>
        >>> # Forward pass
        >>> x = torch.randn(32, 3, 224, 224)
        >>> output = task(x)
        >>> loss = output['loss']  # Combined loss
        >>> embed_loss = output['embed_loss']
        >>> pixel_loss = output.get('pixel_loss')  # None if decoder disabled
    """

    def __init__(
            self,
            model: nn.Module,
            shift: bool = True,
            pixel_decoder_cfg: Optional[Dict] = None,
            pixel_loss_weight: float = 1.0,
            pixel_loss_type: str = 'mse',
            norm_pixel_target: bool = True,
            prefix_bidirectional: bool = False,
            eval_pool: str = 'avg',
            eval_causal: bool = True,
            device: Optional[torch.device] = None,
            dtype: Optional[torch.dtype] = None,
            verbose: bool = True,
            eval_layer: Optional[int] = None,
            eval_norm: str = 'final',
    ):
        super().__init__(device=device, dtype=dtype, verbose=verbose)

        encoder = _resolve_encoder(model)
        _check_encoder(encoder, shift, prefix_bidirectional)
        if eval_pool not in ('avg', 'last'):
            raise ValueError(f"eval_pool must be 'avg' or 'last', got {eval_pool!r}")

        self.shift = shift
        self.eval_pool = eval_pool
        self.eval_causal = shift and eval_causal
        self.eval_layers = resolve_feature_layers(encoder, [eval_layer] if eval_layer is not None else None, eval_norm)
        self.eval_norm = eval_norm
        self.pixel_loss_weight = pixel_loss_weight
        self.pixel_loss_type = pixel_loss_type
        self.norm_pixel_target = norm_pixel_target
        self.prefix_bidirectional = prefix_bidirectional

        # Store num_prefix_tokens for excluding CLS/register tokens from prediction loss
        self._num_prefix_tokens = encoder.traits.num_prefix_tokens

        # Build pixel decoder if config provided
        pixel_decoder = None
        if pixel_decoder_cfg is not None:
            pixel_decoder = PixelDecoder(
                embed_dim=encoder.embed_dim,
                patch_size=encoder.patch_embed.patch_size[0],
                in_chans=getattr(encoder, 'in_chans', 3),
                **pixel_decoder_cfg,
            )
            pixel_decoder.to(next(encoder.parameters()))
            self._patch_size = encoder.patch_embed.patch_size[0]

        # Use causal masking when shift=True (next-token prediction)
        # to prevent attending to future tokens
        self.trainable_module = NEPATrainableModule(
            model=model,
            pixel_decoder=pixel_decoder,
            causal=shift,
            prefix_bidirectional=prefix_bidirectional,
        )

        if self.verbose:
            pixel_info = f", pixel_decoder={pixel_decoder_cfg is not None}"
            if pixel_decoder_cfg:
                pixel_info += f", pixel_weight={pixel_loss_weight}"
            _logger.info(
                f"NEPATask: shift={shift}, causal={shift}, prefix_bidirectional={prefix_bidirectional}, "
                f"num_prefix_tokens={self._num_prefix_tokens}{pixel_info}, eval_pool={eval_pool}, "
                f"eval_causal={self.eval_causal}, eval_layer={eval_layer}, eval_norm={eval_norm}, "
                f"model={encoder.__class__.__name__}"
            )

    @property
    def pixel_decoder(self) -> Optional[PixelDecoder]:
        """Access the pixel decoder (if present)."""
        return unwrap_model(self.trainable_module).pixel_decoder

    def _feature_model(self, module: nn.Module) -> NEPAFeatureModel:
        return NEPAFeatureModel(
            unwrap_model(module).model,
            causal=self.eval_causal,
            layers=self.eval_layers or None,
            norm=self.eval_norm,
            prefix_bidirectional=self.prefix_bidirectional,
        )

    def get_eval_task(self, use_ema: bool = True) -> SSLEvalTask:
        """Get evaluation task for feature extraction.

        Args:
            use_ema: If True and EMA exists, use EMA weights for evaluation

        Returns:
            SSLEvalTask extracting features with the training attention pattern (causal unless eval_causal=False)
        """
        ema = use_ema and self.has_ema()
        module = getattr(self, 'eval_feature_model_ema' if ema else 'eval_feature_model', None)
        if module is None:
            module = self._feature_model(self.get_trainable_module(ema=ema))
        return SSLEvalTask(module, pool=self.eval_pool)

    def compile(
            self,
            backend: str = 'inductor',
            mode: Optional[str] = None,
            **compile_kwargs,
    ) -> nn.Module:
        """Compile the DDP/train wrapper and keep a compiled eval encoder path."""
        trainable = self.get_trainable_module()
        self._maybe_disable_ddp_dynamo_optimizer(trainable)
        self.eval_feature_model = torch.compile(
            self._feature_model(trainable),
            backend=backend,
            mode=mode,
            **compile_kwargs,
        )
        self.trainable_module = torch.compile(
            trainable,
            backend=backend,
            mode=mode,
            **compile_kwargs,
        )
        return self.trainable_module

    def compile_ema(
            self,
            backend: str = 'inductor',
            mode: Optional[str] = None,
            **compile_kwargs,
    ) -> Optional[nn.Module]:
        """Compile the EMA eval model and its NEPA feature extraction path."""
        if super().compile_ema(backend=backend, mode=mode, **compile_kwargs) is None:
            return None
        self.eval_feature_model_ema = torch.compile(
            self._feature_model(self.get_trainable_module(ema=True)),
            backend=backend,
            mode=mode,
            **compile_kwargs,
        )
        return self.eval_model_ema

    def forward(
            self,
            input: torch.Tensor,
            target: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Forward pass with NEPA prediction loss.

        Args:
            input: Input images [B, C, H, W]
            target: Ignored (self-supervised task)

        Returns:
            Dictionary containing:
                - 'loss': Combined loss (for optimization)
                - 'embed_loss': Embedding prediction loss
                - 'pixel_loss': Pixel prediction loss (if decoder enabled)
                - 'output': Output embeddings [B, N, D]
                - 'target_embeddings': Target patch embeddings [B, N_patches, D]
        """
        result = self.trainable_module(input)

        output_embeddings = result['output_embeddings']
        target_embeddings = result['target_embeddings']

        # Embedding prediction loss (excluding prefix tokens which have no spatial relationship)
        embed_loss = prediction_loss(
            target_embeddings,
            output_embeddings,
            shift=self.shift,
            num_prefix_tokens=self._num_prefix_tokens,
        )

        # Pixel prediction loss (if decoder enabled)
        if 'pixel_pred' in result:
            pixel_loss = pixel_prediction_loss(
                result['pixel_pred'],
                input,
                patch_size=self._patch_size,
                num_prefix_tokens=self._num_prefix_tokens,
                norm_target=self.norm_pixel_target,
                loss_type=self.pixel_loss_type,
            )
            total_loss = embed_loss + self.pixel_loss_weight * pixel_loss
        else:
            pixel_loss = None
            total_loss = embed_loss

        output = {
            'loss': total_loss,
            'embed_loss': embed_loss,
            'output': output_embeddings,
            'target_embeddings': target_embeddings,
        }
        if pixel_loss is not None:
            output['pixel_loss'] = pixel_loss

        return output
