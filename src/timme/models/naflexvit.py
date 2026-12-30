"""NaFlexVit for timme — encoder/head split.

Mirrors timm.models.naflexvit. timme owns the NaFlexVit encoder class
(all init / forward / forward_intermediates / NaFlex grid handling).
Building blocks (NaFlexEmbeds, EvaBlock, RotaryEmbedding*, attention pool,
NaFlex helpers) are still imported from timm for now.

Original paper / refs:
- NaViT — https://arxiv.org/abs/2307.06304
- NaFlex (SigLip-2) — https://arxiv.org/abs/2502.14786
- FlexiViT — https://arxiv.org/abs/2212.08013
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Callable, ClassVar, Dict, FrozenSet, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from timm import layers
from timm.layers import (
    AttentionPoolLatent,
    LayerNorm,
    Mlp,
    calculate_drop_path_rates,
    disable_compiler,
    get_act_layer,
    get_norm_layer,
    register_notrace_function,
    register_notrace_module,
)
from timm.models._features import FeatureInfo, feature_take_indices
from timm.models._manipulate import checkpoint, named_apply
from timm.models.naflexvit import (
    NaFlexEmbeds as _NaFlexEmbeds,
    NaFlexRopeIterator,
    batch_patchify,
    calculate_naflex_grid_sizes,
    create_attention_mask,
    get_block_fn as _timm1_get_block_fn,
    get_init_weights_vit,
)
from timm.models.naflexvit import checkpoint_filter_fn as _timm1_naflexvit_filter_fn

from ..arch import (
    ArchTraits,
    ConfigMixin,
    ImageClassifier,
    WeightLayout,
    fx_traceable_kwargs,
)
from ..heads import TokenAttentionHead, TokenLinearHead
from ..layers import PatchDropoutWithIndices, apply_patch_mask, keep_indices_valid
from ..layers.patch_dropout import _check_patch_selection, _select_rope_tokens
from ._attention import HAS_ATTENTION_FLEX, AttentionEncoder, resolve_backend
from ._masking import filter_mask_token

# FX leaves called by name from this module, torch.fx.wrap on the definition only covers its own module
torch.fx.wrap('_select_rope_tokens')
torch.fx.wrap('_check_patch_selection')


# ======================================================================
# Architecture config
# ======================================================================


@dataclass
class NaFlexVitCfg(ConfigMixin):
    """Architecture config for NaFlexVit.

    Mirrors timm.models.naflexvit.NaFlexVitCfg, plus deploy-time fields
    (img_size, in_chans) that are constructor args in the timm version.

    img_size is optional — NaFlexVit can run with dynamic shapes when
    ``patch_coord`` / ``patch_valid`` are passed. The img_size value here
    is the default for non-NaFlex paths and informs the embed module's
    grid_size resolution.
    """

    img_size: Optional[Union[int, Tuple[int, int]]] = None
    in_chans: int = 3

    _deploy_fields: ClassVar[FrozenSet[str]] = frozenset({'img_size', 'in_chans'})

    # Architecture
    patch_size: Union[int, Tuple[int, int]] = 16
    embed_dim: int = 768
    depth: int = 12
    num_heads: int = 12
    mlp_ratio: float = 4.0
    scale_mlp_norm: bool = False

    # Attention
    num_kv_heads: Optional[Union[int, Tuple[int, ...]]] = None  # scalar or per-block KV heads (EVA blocks)
    qkv_bias: bool = True
    qk_norm: bool = False
    proj_bias: bool = True
    attn_drop_rate: float = 0.0
    scale_attn_inner_norm: bool = False
    use_key_only_attn_mask: bool = False  # [B, 1, 1, N] key-only mask for self-attention instead of [B, 1, N, N]

    # Regularization (encoder-local; head dropout lives on the head)
    init_values: Optional[float] = None
    pos_drop_rate: float = 0.0
    patch_drop_rate: float = 0.0
    proj_drop_rate: float = 0.0
    drop_path_rate: float = 0.0

    # Prefix tokens
    class_token: bool = False
    reg_tokens: int = 0
    mask_token: bool = False  # learnable mask token for masked image modelling (patch_mask), as embeds.mask_token

    # Position embedding
    pos_embed: str = 'learned'  # '' | 'none' | 'learned' | 'factorized'
    pos_embed_grid_size: Optional[Tuple[int, int]] = (16, 16)
    pos_embed_interp_mode: str = 'bicubic'
    pos_embed_ar_preserving: bool = False
    pos_embed_antialias: bool = True  # antialias when downsampling learned position embeddings
    pos_embed_align_corners: bool = False  # align_corners when resampling learned position embeddings
    pos_embed_use_grid_sample: bool = False

    # ROPE
    rope_type: str = ''  # '' | 'none' | 'axial' | 'mixed' | 'dinov3' | 'mrope'
    rope_temperature: float = 10000.0
    rope_ref_feat_shape: Optional[Tuple[int, int]] = None
    rope_grid_offset: float = 0.0
    rope_grid_indexing: str = 'ij'
    rope_rotate_half: bool = False  # DINOv3 and 'mrope' use True
    rope_shift_coords: Optional[float] = None  # train-time coordinate shift in [-s, s], in rope grid units
    rope_jitter_coords: Optional[float] = None  # train-time per-axis scale in [1/J, J]
    rope_rescale_coords: Optional[float] = None  # train-time shared scale in [1/R, R]
    rope_mrope_section: Optional[Tuple[int, int, int]] = None  # (T, H, W) channel split for rope_type='mrope'

    # Image processing
    dynamic_img_pad: bool = False
    patchify_channels_last: bool = True  # patch flat layout, True = (ph, pw, C), False = (C, ph, pw)

    # Architecture knobs
    pre_norm: bool = False
    final_norm: bool = True
    fc_norm: Optional[bool] = None  # None -> auto (True iff global_pool == 'avg')

    # Pool / head selection (kept on the encoder cfg for self-description;
    # the head factory reads this to pick the right ImageHead)
    global_pool: str = 'map'
    pool_include_prefix: bool = False
    attn_pool_num_heads: Optional[int] = None
    attn_pool_mlp_ratio: Optional[float] = None

    # Init
    weight_init: str = ''
    fix_init: bool = True

    # Embedding
    embed_proj_type: str = 'linear'
    input_norm_layer: Optional[str] = None
    embed_norm_layer: Optional[str] = None

    # Layer types
    norm_layer: Optional[str] = None
    act_layer: Optional[str] = None
    block_fn: Optional[Callable] = None
    mlp_layer: Optional[Callable] = None
    attn_layer: Optional[Union[str, Callable]] = None
    attn_backend: Optional[str] = None

    # EVA-style block support
    attn_type: str = 'standard'
    attn_gated: bool = False  # sigmoid output gate in attention (EVA blocks)
    swiglu_mlp: bool = False
    swiglu_align_to: int = 0  # round SwiGLU hidden width up to this multiple, 0 disables
    qkv_fused: bool = True
    attn_only_layer_scale: bool = False  # apply LayerScale to the attention branch only

    # Variable patch size
    enable_patch_interpolator: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.patch_size, list):
            self.patch_size = tuple(self.patch_size)
        if isinstance(self.img_size, list):
            self.img_size = tuple(self.img_size)
        if isinstance(self.pos_embed_grid_size, list):
            self.pos_embed_grid_size = tuple(self.pos_embed_grid_size)
        if isinstance(self.rope_ref_feat_shape, list):
            self.rope_ref_feat_shape = tuple(self.rope_ref_feat_shape)
        if isinstance(self.rope_mrope_section, list):
            self.rope_mrope_section = tuple(self.rope_mrope_section)
        if isinstance(self.num_kv_heads, list):
            self.num_kv_heads = tuple(self.num_kv_heads)


@register_notrace_function
@torch.fx.wrap
def _resolve_dense_attn_mask(
        attn_mask: Optional[torch.Tensor],
        patch_valid: Optional[torch.Tensor],
        num_prefix_tokens: int,
        key_only: bool,
        dtype: torch.dtype,
) -> Optional[torch.Tensor]:
    """Resolve an optional mask at runtime, including when FX traces it as a placeholder."""
    if attn_mask is not None:
        return attn_mask
    return create_attention_mask(
        patch_valid, num_prefix_tokens=num_prefix_tokens, symmetric=not key_only,
        q_len=1 if key_only else None, dtype=dtype,
    )


@register_notrace_function
@torch.fx.wrap
def _select_naflex_patch_info(
        keep_indices: Optional[torch.Tensor],
        patch_valid: Optional[torch.Tensor],
        patch_coord: Optional[torch.Tensor],
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Keep validity and grid coordinates aligned with the selected patches."""
    if keep_indices is not None:
        if patch_valid is not None:
            patch_valid = keep_indices_valid(keep_indices, patch_valid)
        if patch_coord is not None:
            index = keep_indices.clamp_min(0).unsqueeze(-1).expand(-1, -1, patch_coord.shape[-1])
            patch_coord = patch_coord.gather(1, index)
    return patch_valid, patch_coord


@register_notrace_module
class _MaskedNaFlexEmbeds(_NaFlexEmbeds):
    """Add mask tokens between patch projection and position embedding on stock timm."""

    def __init__(self, embed_dim: int, mask_token: bool = False, **kwargs) -> None:
        super().__init__(embed_dim=embed_dim, **kwargs)
        self.mask_token = nn.Parameter(self.proj.weight.new_zeros(1, 1, embed_dim)) if mask_token else None

    def forward(
            self,
            x: torch.Tensor,
            patch_coord: Optional[torch.Tensor] = None,
            patch_valid: Optional[torch.Tensor] = None,
            patch_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[Tuple[int, int]]]:
        if patch_mask is None:
            return super().forward(x, patch_coord, patch_valid)

        grid_size = None
        if self.is_linear:
            if patch_coord is None:
                x, grid_size = batch_patchify(
                    x, self.patch_size, pad=self.dynamic_img_pad, channels_last=self.channels_last,
                )
            if self.enable_patch_interpolator and x.ndim == 5:
                assert self.norm_input is None, 'input norm not supported with patch resizing'
                patch_hw = tuple(x.shape[2:4] if self.channels_last else x.shape[3:5])
                x = self.patch_interpolator(x, self.proj.weight, self.proj.bias, patch_size=patch_hw, is_linear=True)
            else:
                x = x.flatten(2)
                if self.norm_input is not None:
                    x = self.norm_input(x)
                x = self.proj(x)
        else:
            if self.dynamic_img_pad:
                ph, pw = self.patch_size
                x = F.pad(x, (0, -x.shape[-1] % pw, 0, -x.shape[-2] % ph))
            x = self.proj(x)
            grid_size = x.shape[-2:]
            x = x.flatten(2).transpose(1, 2)

        x = apply_patch_mask(self.norm(x), patch_mask, self.mask_token, patch_valid)
        if self.pos_embed_type == 'learned':
            if grid_size is not None:
                self._apply_learned_pos_embed(x, grid_size=grid_size)
            elif self.pos_embed_use_grid_sample:
                self._apply_learned_naflex_pos_embed_grid_sample(x, patch_coord=patch_coord)
            else:
                self._apply_learned_naflex_pos_embed(x, patch_coord=patch_coord)
        elif self.pos_embed_type == 'factorized':
            if grid_size is not None:
                self._apply_factorized_pos_embed(x, grid_size=grid_size)
            elif self.pos_embed_use_grid_sample:
                self._apply_factorized_naflex_pos_embed_grid_sample(x, patch_coord=patch_coord)
            else:
                self._apply_factorized_naflex_pos_embed(x, patch_coord=patch_coord)

        prefix = [t.expand(x.shape[0], -1, -1) for t in (self.cls_token, self.reg_token) if t is not None]
        if prefix:
            x = torch.cat(prefix + [x], dim=1)
        return self.pos_drop(x), grid_size


# ======================================================================
# Encoder
# ======================================================================


class NaFlexVit(AttentionEncoder):
    """NaFlexVit encoder — encoder/head split.

    Owns the embedding stack (NaFlexEmbeds), optional ROPE module,
    transformer blocks, optional pre/post norms. The pool path
    (attn_pool / fc_norm / head_drop / head) lives in the head.
    """

    def __init__(
            self,
            cfg: Optional[NaFlexVitCfg] = None,
            out_indices: Optional[Tuple[int, ...]] = None,
            device=None,
            dtype=None,
            **kwargs,
    ) -> None:
        super().__init__(out_indices=out_indices)

        if cfg is None:
            from dataclasses import fields as _fields

            cfg = NaFlexVitCfg(**{k: v for k, v in kwargs.items() if k in {f.name for f in _fields(NaFlexVitCfg)}})
        else:
            cfg = cfg.overlay(**kwargs)

        dd = {'device': device, 'dtype': dtype}

        assert cfg.global_pool in ('', 'avg', 'avgmax', 'max', 'token', 'map')
        assert cfg.class_token or cfg.global_pool != 'token'
        assert cfg.pos_embed in ('', 'none', 'learned', 'factorized')
        if cfg.num_kv_heads is not None and not isinstance(cfg.num_kv_heads, int):
            assert len(cfg.num_kv_heads) == cfg.depth, 'num_kv_heads sequence must have one entry per block'

        norm_layer = get_norm_layer(cfg.norm_layer) or LayerNorm
        embed_norm_layer = get_norm_layer(cfg.embed_norm_layer)
        act_layer = get_act_layer(cfg.act_layer) or nn.GELU
        mlp_layer = cfg.mlp_layer or Mlp

        self.cfg = cfg
        self.in_chans = cfg.in_chans
        self.embed_dim = cfg.embed_dim
        self.num_prefix_tokens = (1 if cfg.class_token else 0) + cfg.reg_tokens
        self.num_reg_tokens = cfg.reg_tokens
        self.has_class_token = cfg.class_token
        self.pool_include_prefix = cfg.pool_include_prefix
        self.use_key_only_attn_mask = cfg.use_key_only_attn_mask
        self.grad_checkpointing = False

        self.attn_backend = self._resolve_backend(cfg.attn_backend)
        if not HAS_ATTENTION_FLEX and cfg.attn_layer == 'flex':
            raise ValueError("attn_layer='flex' requires timm with AttentionFlex support.")

        # NaFlexEmbeds — patch + abs pos + class/reg tokens, dynamic-shape aware
        self.embeds = _MaskedNaFlexEmbeds(
            patch_size=cfg.patch_size,
            in_chans=cfg.in_chans,
            embed_dim=cfg.embed_dim,
            proj_type=cfg.embed_proj_type,
            proj_bias=not cfg.pre_norm,
            class_token=cfg.class_token,
            reg_tokens=cfg.reg_tokens,
            mask_token=cfg.mask_token,
            default_img_size=cfg.img_size,
            dynamic_img_pad=cfg.dynamic_img_pad,
            pos_embed=cfg.pos_embed,
            pos_embed_grid_size=cfg.pos_embed_grid_size,
            pos_embed_interp_mode=cfg.pos_embed_interp_mode,
            pos_embed_ar_preserving=cfg.pos_embed_ar_preserving,
            pos_embed_antialias=cfg.pos_embed_antialias,
            pos_embed_align_corners=cfg.pos_embed_align_corners,
            pos_embed_use_grid_sample=cfg.pos_embed_use_grid_sample,
            proj_norm_layer=embed_norm_layer,
            pos_drop_rate=cfg.pos_drop_rate,
            enable_patch_interpolator=cfg.enable_patch_interpolator,
            channels_last=cfg.patchify_channels_last,
            **dd,
        )
        self.supports_patch_interpolation = self.embeds.supports_patch_interpolation
        self._traits = dict(first_conv='embeds.proj', fixed_input_size=False)
        if self.embeds.is_linear:
            self._traits['first_conv_linear_patch'] = dict(
                patch_size=tuple(self.embeds.patch_size), channels_last=self.embeds.channels_last,
            )
        self.norm_pre = norm_layer(cfg.embed_dim, **dd) if cfg.pre_norm else nn.Identity()

        # ROPE — optional: mixed (per-layer learned freqs), axial, dinov3 or mrope (GenLIP-style interleaved)
        self.rope: Optional[nn.Module] = None
        self.rope_is_mixed = False
        if cfg.rope_type and cfg.rope_type != 'none':
            from timm.layers.pos_embed_sincos import (
                RotaryEmbeddingCat,
                RotaryEmbeddingDinoV3,
                RotaryEmbeddingMixed,
                RotaryEmbeddingMRope,
            )

            rope_aug_kwargs = dict(
                shift_coords=cfg.rope_shift_coords,
                jitter_coords=cfg.rope_jitter_coords,
                rescale_coords=cfg.rope_rescale_coords,
            )
            if cfg.rope_type == 'mixed':
                if cfg.rope_rotate_half:
                    raise ValueError("Mixed RoPE requires rope_rotate_half=False")
                self.rope = RotaryEmbeddingMixed(
                    cfg.embed_dim,
                    depth=cfg.depth,
                    num_heads=cfg.num_heads,
                    temperature=cfg.rope_temperature,
                    feat_shape=None,
                    grid_indexing=cfg.rope_grid_indexing,
                    **rope_aug_kwargs,
                    **dd,
                )
                self.rope_is_mixed = True
            elif cfg.rope_type == 'axial':
                self.rope = RotaryEmbeddingCat(
                    cfg.embed_dim // cfg.num_heads,
                    temperature=cfg.rope_temperature,
                    in_pixels=False,
                    feat_shape=None,
                    ref_feat_shape=cfg.rope_ref_feat_shape,
                    rotate_half=cfg.rope_rotate_half,
                    grid_offset=cfg.rope_grid_offset,
                    grid_indexing=cfg.rope_grid_indexing,
                    **rope_aug_kwargs,
                    **dd,
                )
            elif cfg.rope_type == 'dinov3':
                self.rope = RotaryEmbeddingDinoV3(
                    cfg.embed_dim // cfg.num_heads,
                    temperature=cfg.rope_temperature,
                    feat_shape=None,
                    grid_offset=cfg.rope_grid_offset,
                    grid_indexing=cfg.rope_grid_indexing,
                    rotate_half=cfg.rope_rotate_half,
                    **rope_aug_kwargs,
                    **dd,
                )
            elif cfg.rope_type == 'mrope':
                assert cfg.rope_mrope_section is not None, "rope_type='mrope' requires cfg.rope_mrope_section"
                self.rope = RotaryEmbeddingMRope(
                    cfg.embed_dim // cfg.num_heads,
                    mrope_section=cfg.rope_mrope_section,
                    temperature=cfg.rope_temperature,
                    grid_indexing=cfg.rope_grid_indexing,
                    **rope_aug_kwargs,
                    **dd,
                )
            else:
                raise ValueError(f"Unknown rope_type: {cfg.rope_type}")

        # Patch dropout, always created (prob=0 when disabled), also applies caller keep_indices
        self.patch_drop = PatchDropoutWithIndices(cfg.patch_drop_rate, num_prefix_tokens=self.num_prefix_tokens)

        # Transformer blocks
        dpr = calculate_drop_path_rates(cfg.drop_path_rate, cfg.depth)
        backend_kwargs = dict(attn_backend=self.attn_backend) if HAS_ATTENTION_FLEX else {}
        block_cfg = cfg
        if not HAS_ATTENTION_FLEX and cfg.attn_layer in ('legacy', 'standard'):
            block_cfg = cfg.overlay(attn_layer=None)
        self.blocks = nn.Sequential(*[
            _timm1_get_block_fn(block_cfg, i, **backend_kwargs)(
                dim=cfg.embed_dim,
                num_heads=cfg.num_heads,
                mlp_ratio=cfg.mlp_ratio,
                qkv_bias=cfg.qkv_bias,
                qk_norm=cfg.qk_norm,
                proj_bias=cfg.proj_bias,
                init_values=cfg.init_values,
                proj_drop=cfg.proj_drop_rate,
                attn_drop=cfg.attn_drop_rate,
                drop_path=dpr[i],
                norm_layer=norm_layer,
                act_layer=act_layer,
                mlp_layer=mlp_layer,
                depth=i,
                **dd,
            )
            for i in range(cfg.depth)
        ])
        patch_reduction = self.embeds.feat_ratio(as_scalar=True)
        if cfg.attn_backend is not None:
            self.set_attn_backend(cfg.attn_backend)
        self.feature_info = FeatureInfo(
            [dict(module=f'blocks.{i}', num_chs=cfg.embed_dim, reduction=patch_reduction) for i in range(cfg.depth)],
            out_indices=out_indices or (cfg.depth - 1,),
        )

        # Final encoder norm.
        # timm1 places the post-block norm in either `self.norm` (when fc_norm
        # is False / unused) OR in `self.fc_norm` (head-side, when avg pool
        # uses post-pool norm). Mirror that convention so checkpoints match.
        fc_norm = cfg.fc_norm
        if fc_norm is None:
            fc_norm = cfg.global_pool == 'avg'
        self._head_uses_fc_norm = fc_norm  # consumed by the head builder
        self.norm = norm_layer(cfg.embed_dim, **dd) if (cfg.final_norm and not fc_norm) else nn.Identity()

        self.traits = ArchTraits(
            output_fmt='NLC',
            output_dim=cfg.embed_dim,
            num_prefix_tokens=self.num_prefix_tokens,
            has_cls_token=cfg.class_token,
            pool_include_prefix=cfg.pool_include_prefix,
            default_pool_type=cfg.global_pool or 'avg',
            supports_variable_input=True,
        )

        self.weight_init_mode = cfg.weight_init
        self.fix_init = cfg.fix_init
        self.init_weights(cfg.weight_init, needs_reset=False)

    # ------------------------------------------------------------------
    # Init
    # ------------------------------------------------------------------

    def fix_init_weight(self) -> None:
        """Apply per-layer-id rescaling to attention proj + MLP fc2."""

        def rescale(param: torch.Tensor, _layer_id: int) -> None:
            with torch.no_grad():
                param.div_(math.sqrt(2.0 * _layer_id))

        for layer_id, layer in enumerate(self.blocks):
            if hasattr(layer, 'attn'):
                rescale(layer.attn.proj.weight, layer_id + 1)
            if hasattr(layer, 'mlp'):
                rescale(layer.mlp.fc2.weight, layer_id + 1)
            if hasattr(layer, 'attn_out_proj'):
                rescale(layer.attn_out_proj.weight, layer_id + 1)
            if hasattr(layer, 'mlp_out_proj'):
                rescale(layer.mlp_out_proj.weight, layer_id + 1)

    def init_weights(self, mode: str = '', needs_reset: bool = True) -> None:
        """Run the per-mode weight init from timm1's ViT init helpers."""
        mode = mode or self.weight_init_mode
        assert mode in ('jax', 'jax_nlhb', 'moco', '')
        # No num_classes here (head-side); head_bias only matters for nlhb on the head.
        head_bias = 0.0
        named_apply(get_init_weights_vit(mode, head_bias, needs_reset=needs_reset), self)
        if self.fix_init:
            self.fix_init_weight()

    @torch.jit.ignore
    def no_weight_decay(self):
        skip = {'embeds.pos_embed', 'embeds.cls_token', 'embeds.reg_token', 'embeds.mask_token'}
        if self.rope is not None and hasattr(self.rope, 'no_weight_decay'):
            skip.update(f'rope.{p}' for p in self.rope.no_weight_decay())
        return skip

    @torch.jit.ignore
    def get_patch_size(self) -> Tuple[int, int]:
        return self.embeds.patch_size

    @torch.jit.ignore
    def group_matcher(self, coarse: bool = False) -> Dict[str, Any]:
        return dict(
            stem=r'^embeds',
            blocks=[(r'^blocks\.(\d+)', None), (r'^norm', (99999,))],
        )

    @torch.jit.ignore
    def set_grad_checkpointing(self, enable: bool = True) -> None:
        self.grad_checkpointing = enable
        if hasattr(self.embeds, 'patch_embed') and hasattr(self.embeds.patch_embed, 'set_grad_checkpointing'):
            self.embeds.patch_embed.set_grad_checkpointing(enable)

    # ------------------------------------------------------------------
    # NaFlex helpers
    # ------------------------------------------------------------------

    @disable_compiler
    def _generate_rope_naflex(
            self,
            x: torch.Tensor,
            patch_coord: torch.Tensor,
    ) -> Union[torch.Tensor, Any]:
        """ROPE embeddings for NaFlex batches with variable grid sizes."""
        naflex_grid_sizes = calculate_naflex_grid_sizes(patch_coord)

        size_to_indices: Dict[Tuple[int, int], List[int]] = {}
        unique_sizes: List[Tuple[int, int]] = []
        for bi, grid_size in enumerate(naflex_grid_sizes):
            if grid_size not in size_to_indices:
                size_to_indices[grid_size] = []
                unique_sizes.append(grid_size)
            size_to_indices[grid_size].append(bi)

        B, N, C = x.shape
        seq_len = N - self.num_prefix_tokens

        if self.rope_is_mixed:
            return NaFlexRopeIterator(
                self.rope,
                size_to_indices,
                unique_sizes,
                B,
                seq_len,
                x.device,
                x.dtype,
            )

        rope_embeds = torch.zeros(B, seq_len, self.rope.dim * 2, dtype=x.dtype, device=x.device)
        if hasattr(self.rope, 'get_batch_embeds'):
            unique_embeds = self.rope.get_batch_embeds(unique_sizes, dtype=x.dtype)
            for grid_size, embed, batch_indices in zip(unique_sizes, unique_embeds, size_to_indices.values()):
                h, w = grid_size
                actual_len = h * w
                for bi in batch_indices:
                    rope_embeds[bi, :actual_len] = embed[:actual_len]
        else:
            for grid_size, batch_indices in size_to_indices.items():
                rope_embed = self.rope.get_embed(shape=grid_size, dtype=x.dtype)
                h, w = grid_size
                actual_len = h * w
                rope_embeds[batch_indices, :actual_len] = rope_embed[:actual_len]
        return rope_embeds.unsqueeze(1)

    def _forward_embeds(
            self,
            x: torch.Tensor,
            patch_coord: Optional[torch.Tensor],
            patch_valid: Optional[torch.Tensor],
            attn_mask: Optional[torch.Tensor],
            patch_mask: Optional[torch.Tensor] = None,
            keep_indices: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """Patch + mask token + abs pos + ROPE + patch selection (keep_indices, dropout) + attention mask."""
        x, grid_size = self.embeds(
            x,
            patch_coord=patch_coord,
            patch_valid=patch_valid,
            patch_mask=patch_mask,
        )

        rope_embeds = None
        if self.rope is not None:
            if patch_coord is not None:
                rope_embeds = self._generate_rope_naflex(x, patch_coord)
            elif grid_size is not None:
                rope_embeds = self.rope.get_embed(shape=grid_size)
            else:
                assert False, 'Expected one of patch_coord or grid_size to be valid'

        # Select before building attention masks or packing tokens.
        x, keep_indices = self.patch_drop(x, keep_indices=keep_indices, patch_valid=patch_valid)
        patch_valid, patch_coord = _select_naflex_patch_info(keep_indices, patch_valid, patch_coord)
        if rope_embeds is not None and not self.rope_is_mixed:
            rope_embeds = _select_rope_tokens(x, rope_embeds, keep_indices, patch_coord=patch_coord)

        x = self.norm_pre(x)
        x, attn_mask, rope_embeds, varlen_meta = self._setup_attn_backend(x, attn_mask, patch_valid, rope_embeds)
        return {
            'patches': x,
            'patch_valid': patch_valid,
            'patch_coord': patch_coord,
            'rope_embeds': rope_embeds,
            'attn_mask': attn_mask,
            'keep_indices': keep_indices,
            'varlen_meta': varlen_meta,
        }

    def _resolve_backend(self, backend: Optional[str]) -> str:
        backend = resolve_backend(backend, naflex=True)
        if backend == 'varlen' and self.cfg.drop_path_rate:
            raise ValueError("attn_backend='varlen' does not support drop_path_rate > 0.")
        if backend in ('varlen', 'flex') and self.cfg.attn_drop_rate:
            raise ValueError(f"attn_backend={backend!r} does not support attn_drop_rate > 0.")
        return backend

    def _setup_attn_backend(
            self,
            x: torch.Tensor,
            attn_mask: Optional[torch.Tensor],
            patch_valid: Optional[torch.Tensor],
            rope_embeds: Any,
    ) -> Tuple[torch.Tensor, Any, Any, Optional[layers.VarlenMeta]]:
        """Prepare the attention mask and pack valid tokens and axial RoPE for varlen attention."""
        # Symbolic inputs have no concrete device or optional masks. Use the
        # dense path so the FX leaf resolves padding and explicit masks at runtime.
        backend = 'sdpa' if isinstance(x, torch.fx.Proxy) else self.attn_backend
        if backend in ('flex', 'varlen') and (attn_mask is not None or patch_valid is None):
            return x, attn_mask, rope_embeds, None

        if backend == 'flex' and x.device.type != 'cpu':
            block_mask = layers.build_flex_padding_mask(
                patch_valid,
                num_prefix_tokens=self.num_prefix_tokens,
                symmetric=not self.use_key_only_attn_mask,
            )
            return x, block_mask, rope_embeds, None
        if (
                backend == 'varlen' and x.device.type == 'cuda'
                and (x.dtype in (torch.float16, torch.bfloat16) or torch.is_autocast_enabled('cuda'))
        ):
            valid = patch_valid
            if self.num_prefix_tokens:
                valid = torch.cat([valid.new_ones(valid.shape[0], self.num_prefix_tokens), valid], dim=1)
            varlen_meta = layers.build_varlen_meta(valid)
            x = layers.pack_tokens(x, varlen_meta)
            if rope_embeds is not None and not self.rope_is_mixed:
                rope_embeds = self._pack_rope(rope_embeds, varlen_meta)
            return x, varlen_meta, rope_embeds, varlen_meta

        attn_mask = _resolve_dense_attn_mask(
            attn_mask, patch_valid, self.num_prefix_tokens, self.use_key_only_attn_mask, x.dtype,
        )
        return x, attn_mask, rope_embeds, None

    def _pack_rope(self, rope: torch.Tensor, varlen_meta: layers.VarlenMeta) -> torch.Tensor:
        """ Pack [B, H, N - num_prefix, D] ROPE embeds to [1, H, T, D] w/ identity rotation for prefix tokens. """
        npt = self.num_prefix_tokens
        if npt:
            sin_shape = rope.shape[:-2] + (npt, rope.shape[-1] // 2)
            identity = torch.cat([rope.new_zeros(sin_shape), rope.new_ones(sin_shape)], dim=-1)  # sin = 0, cos = 1
            rope = torch.cat([identity, rope], dim=-2)
        rope = rope.transpose(1, 2)  # B, N, H, D
        return layers.pack_tokens(rope, varlen_meta).transpose(1, 2)

    def _forward_blocks(
            self,
            embeds: Dict[str, Any],
            take_indices: Optional[List[int]] = None,
            norm: Union[bool, str] = False,
            stop_at: Optional[int] = None,
            intermediates_only: bool = False,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """Run both feature paths in the backend layout, restoring padding after normalization."""
        x = embeds['patches']
        rope = embeds['rope_embeds']
        mixed_rope = iter(rope) if self.rope_is_mixed and rope is not None else None
        meta = embeds['varlen_meta']
        intermediates = []
        for i, block in enumerate(self.blocks):
            if mixed_rope is not None:
                rope = _select_rope_tokens(
                    x, next(mixed_rope), embeds['keep_indices'], patch_coord=embeds['patch_coord'],
                )
                if meta is not None:
                    rope = self._pack_rope(rope, meta)
            kwargs = dict(attn_mask=embeds['attn_mask'])
            if rope is not None:
                kwargs['rope'] = rope
            if self.grad_checkpointing and not torch.jit.is_scripting():
                x = checkpoint(block, x, **kwargs)
            else:
                x = block(x, **kwargs)
            if take_indices is not None and i in take_indices:
                y = self._norm_intermediate(x, i, norm)
                intermediates.append(layers.unpack_tokens(y, meta) if meta is not None else y)
            if stop_at is not None and i == stop_at:
                break
        if not intermediates_only:
            x = self.norm(x)
            if meta is not None:
                x = layers.unpack_tokens(x, meta)
        return x, intermediates

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def _forward_features(
            self,
            x: torch.Tensor,
            patch_coord: Optional[torch.Tensor] = None,
            patch_valid: Optional[torch.Tensor] = None,
            attn_mask: Optional[torch.Tensor] = None,
            patch_mask: Optional[torch.Tensor] = None,
            keep_indices: Optional[torch.Tensor] = None,
    ) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        """Final-only fast path.

        Args:
            x: Input images or pre-patchified NaFlex patches.
            patch_coord: Optional patch coordinates [B, N, 2] for NaFlex mode.
            patch_valid: Optional patch validity mask [B, N] for NaFlex mode.
            attn_mask: Optional attention mask, built from patch_valid if None.
            patch_mask: Optional bool mask [B, N] (or [B, H, W] in standard mode), True replaces the patch embedding
                with the mask token. With random patch dropout use
                forward_intermediates(..., output_fmt='NLC', output_dict=True).
            keep_indices: Optional patch indices [B, K] to keep, excluding prefix tokens. Overrides patch dropout.
                In NaFlex mode keep sets with patch_valid may use -1 or padding for empty slots.

        Returns:
            Feature tensor, or a dict of 'patches' and the kept 'patch_valid' in NaFlex mode.
        """
        naflex_mode = patch_coord is not None

        if self.patch_drop.training and self.patch_drop.prob > 0:
            keep_indices = _check_patch_selection(keep_indices, patch_mask, drop_active=True)
        embeds = self._forward_embeds(
            x,
            patch_coord=patch_coord,
            patch_valid=patch_valid,
            attn_mask=attn_mask,
            patch_mask=patch_mask,
            keep_indices=keep_indices,
        )
        x, _ = self._forward_blocks(embeds)
        if naflex_mode:
            return {
                'patches': x,
                'patch_valid': embeds.get('patch_valid', None),
            }
        return x

    def forward_intermediates(
            self,
            x: Union[torch.Tensor, Dict[str, torch.Tensor]],
            indices: Optional[Union[int, List[int]]] = None,
            return_prefix_tokens: bool = False,
            norm: Union[bool, str] = False,
            stop_early: bool = False,
            output_fmt: str = 'NCHW',
            intermediates_only: bool = False,
            output_dict: bool = False,
            patch_coord: Optional[torch.Tensor] = None,
            patch_valid: Optional[torch.Tensor] = None,
            attn_mask: Optional[torch.Tensor] = None,
            patch_mask: Optional[torch.Tensor] = None,
            keep_indices: Optional[torch.Tensor] = None,
    ) -> Union[List[torch.Tensor], Tuple[torch.Tensor, List[torch.Tensor]], Dict[str, Any]]:
        """Intermediate-feature extraction with optional NaFlex inputs.

        ``norm`` selects raw tokens (False/'none'), final norm (True/'final'), non-affine LayerNorm
        ('layer') or the next block's input norm ('next', final norm for the last block).

        NaFlex inputs (a dict, or pre-patchified patches with ``patch_coord``) support NLC output only, since
        per-sample grids vary and a single spatial reshape is undefined. With ``output_dict=True`` the result
        also carries ``patch_valid`` and ``patch_coord`` aligned with the spatial intermediates so consumers can
        mask padding or scatter tokens, plus ``keep_indices`` when tokens were selected.

        ``patch_mask`` ([B, N] or [B, H, W] bool, True replaces the patch embedding w/ the mask token) raises with
        active patch dropout unless ``output_dict`` is set. ``keep_indices`` ([B, K], excluding prefix tokens)
        overrides patch dropout, NaFlex keep sets may be ragged (empty slots -1 or pointing at padding). Both may
        also be given as dict input keys.
        """
        assert output_fmt in ('NCHW', 'NLC'), 'Output format must be one of NCHW or NLC.'
        reshape = output_fmt == 'NCHW'
        drop_active = self.patch_drop.training and self.patch_drop.prob > 0
        take_indices, max_index = feature_take_indices(len(self.blocks), indices)
        if isinstance(x, dict):
            patch_coord = x['patch_coord']
            patch_valid = x.get('patch_valid', patch_valid)
            attn_mask = x.get('attn_mask', attn_mask)
            patch_mask = x.get('patch_mask', patch_mask)
            keep_indices = x.get('keep_indices', keep_indices)
            x = x['patches']

        H = W = None
        if patch_coord is not None:
            if reshape:
                raise ValueError(
                    'output_fmt="NCHW" is not supported for NaFlex inputs, use "NLC". '
                    'Per-sample grids vary; reconstruct spatial maps downstream via patch_coord.'
                )
            if not output_dict and keep_indices is None and drop_active:
                # Patch dropout gathers the token sequence, so the input patch_valid no longer aligns with the
                # returned tokens. The gathered mask is only surfaced in dict output mode.
                raise ValueError(
                    'NaFlex forward_intermediates with active patch dropout requires '
                    'output_dict=True to return the gathered patch_valid.'
                )
        else:
            height, width = x.shape[-2:]
            H, W = self.embeds.dynamic_feat_size((height, width))

        keep_indices = _check_patch_selection(keep_indices, patch_mask, drop_active, output_dict, reshape)
        embeds = self._forward_embeds(
            x,
            patch_coord=patch_coord,
            patch_valid=patch_valid,
            attn_mask=attn_mask,
            patch_mask=patch_mask,
            keep_indices=keep_indices,
        )
        keep_indices = embeds['keep_indices']
        patch_valid = embeds['patch_valid']
        patch_coord = embeds['patch_coord']
        x, intermediates = self._forward_blocks(
            embeds, take_indices, norm=norm, stop_at=max_index if stop_early else None,
            intermediates_only=intermediates_only,
        )

        if self.num_prefix_tokens:
            prefix_tokens = [y[:, 0:self.num_prefix_tokens] for y in intermediates]
            intermediates = [y[:, self.num_prefix_tokens:] for y in intermediates]
        else:
            prefix_tokens = None

        if reshape:
            intermediates = [y.reshape(y.shape[0], H, W, -1).permute(0, 3, 1, 2).contiguous() for y in intermediates]

        if output_dict:
            result_dict: Dict[str, Any] = {'image_intermediates': intermediates}
            if prefix_tokens is not None and return_prefix_tokens:
                result_dict['image_intermediates_prefix'] = prefix_tokens
            if patch_valid is not None:
                # NaFlex mode: patch-only validity aligned with the spatial intermediates (padding excluded)
                result_dict['patch_valid'] = patch_valid
            if patch_coord is not None:
                result_dict['patch_coord'] = patch_coord
            if keep_indices is not None:
                result_dict['keep_indices'] = keep_indices
            if not intermediates_only:
                result_dict['image_features'] = x
            return result_dict

        if not torch.jit.is_scripting() and return_prefix_tokens and prefix_tokens is not None:
            intermediates = list(zip(intermediates, prefix_tokens))

        if intermediates_only:
            return intermediates
        return x, intermediates

    def prune_intermediate_layers(
            self,
            indices: Union[int, List[int]] = 1,
            prune_norm: bool = False,
    ) -> List[int]:
        take_indices, max_index = feature_take_indices(len(self.blocks), indices)
        self.blocks = self.blocks[:max_index + 1]
        if prune_norm:
            self.norm = nn.Identity()
        return take_indices

    def forward(
            self,
            x: Union[torch.Tensor, Dict[str, torch.Tensor]],
            patch_coord: Optional[torch.Tensor] = None,
            patch_valid: Optional[torch.Tensor] = None,
            attn_mask: Optional[torch.Tensor] = None,
            patch_mask: Optional[torch.Tensor] = None,
            keep_indices: Optional[torch.Tensor] = None,
            **kwargs,
    ) -> Union[torch.Tensor, List[torch.Tensor], Dict[str, Any]]:
        """Encoder forward — returns final features (or intermediates if out_indices set).

        Other kwargs (forward_intermediates options with out_indices) are used eagerly, not FX traced.

        Supports NaFlex inputs: ``x`` may be a dict with ``patches`` /
        ``patch_coord`` / ``patch_valid`` keys (from a NaFlex collator), or a
        plain image tensor with the NaFlex args supplied as kwargs.
        """
        # Unwrap NaFlex dict input
        if isinstance(x, dict):
            patch_valid = x.get('patch_valid', patch_valid)
            patch_coord = x.get('patch_coord', patch_coord)
            attn_mask = x.get('attn_mask', attn_mask)
            patch_mask = x.get('patch_mask', patch_mask)
            keep_indices = x.get('keep_indices', keep_indices)
            x = x['patches']

        kwargs = fx_traceable_kwargs(kwargs)
        if self._out_indices is not None:
            return self.forward_intermediates(
                x,
                indices=list(self._out_indices),
                intermediates_only=True,
                patch_coord=patch_coord,
                patch_valid=patch_valid,
                attn_mask=attn_mask,
                patch_mask=patch_mask,
                keep_indices=keep_indices,
                **kwargs,
            )
        return self._forward_features(
            x,
            patch_coord=patch_coord,
            patch_valid=patch_valid,
            attn_mask=attn_mask,
            patch_mask=patch_mask,
            keep_indices=keep_indices,
            **kwargs,
        )


# ======================================================================
# Weight layout for upstream timm1 NaFlexVit checkpoints
# ======================================================================

# After timm1's checkpoint_filter_fn runs, upstream keys land at:
#   embeds.*       (patch_embed, pos_embed, cls_token, reg_token)
#   norm_pre.*     (when pre_norm=True; SigLIP variants don't set it)
#   blocks.*
#   norm.*         (when not fc_norm)
#   rope.*         (when rope_type set)
#   attn_pool.*    (when global_pool == 'map')
#   fc_norm.*      (when fc_norm True)
#   head.*         (Linear, num_classes>0; SigLIP feature-only sets num_classes=0)
NAFLEXVIT_WEIGHT_LAYOUT = WeightLayout(
    encoder=(
        'embeds',
        'norm_pre',
        'rope',
        'patch_drop',
        'blocks',
        'norm',
    ),
    head=(
        'attn_pool',
        'fc_norm',
        ('head', 'head.fc'),  # timm1 Linear at 'head' -> TokenLinearHead/TokenAttentionHead .fc
    ),
)


# ======================================================================
# Variant configs
# ======================================================================

def _radio_cfg(**kwargs) -> NaFlexVitCfg:
    """RADIO ViT base cfg (class token pool, no final norm, 128x128 AR-preserving bilinear pos embed)."""
    return NaFlexVitCfg(
        patch_size=16,
        class_token=True,
        global_pool='token',
        final_norm=False,
        pos_embed_grid_size=(128, 128),
        pos_embed_interp_mode='bilinear',
        pos_embed_ar_preserving=True,
        pos_embed_antialias=False,
        **kwargs,
    )


NAFLEXVIT_CFGS: Dict[str, NaFlexVitCfg] = {
    'naflexvit_base_patch16_gap': NaFlexVitCfg(
        patch_size=16,
        embed_dim=768,
        depth=12,
        num_heads=12,
        init_values=1e-5,
        global_pool='avg',
        reg_tokens=4,
        fc_norm=True,
    ),
    'naflexvit_base_patch16_par_gap': NaFlexVitCfg(
        patch_size=16,
        embed_dim=768,
        depth=12,
        num_heads=12,
        init_values=1e-5,
        pos_embed_ar_preserving=True,
        global_pool='avg',
        reg_tokens=4,
        fc_norm=True,
    ),
    'naflexvit_base_patch16_parfac_gap': NaFlexVitCfg(
        patch_size=16,
        embed_dim=768,
        depth=12,
        num_heads=12,
        init_values=1e-5,
        pos_embed_ar_preserving=True,
        pos_embed='factorized',
        global_pool='avg',
        reg_tokens=4,
        fc_norm=True,
    ),
    'naflexvit_base_patch16_map': NaFlexVitCfg(
        patch_size=16,
        embed_dim=768,
        depth=12,
        num_heads=12,
        init_values=1e-5,
        global_pool='map',
        reg_tokens=1,
    ),
    'naflexvit_so150m2_patch16_reg1_gap': NaFlexVitCfg(
        patch_size=16,
        embed_dim=832,
        depth=21,
        num_heads=13,
        mlp_ratio=34 / 13,
        init_values=1e-5,
        qkv_bias=False,
        reg_tokens=1,
        global_pool='avg',
        fc_norm=True,
    ),
    'naflexvit_so150m2_patch16_reg1_map': NaFlexVitCfg(
        patch_size=16,
        embed_dim=832,
        depth=21,
        num_heads=13,
        mlp_ratio=34 / 13,
        init_values=1e-5,
        qkv_bias=False,
        reg_tokens=1,
        global_pool='map',
    ),
    'naflexvit_base_patch16_siglip': NaFlexVitCfg(
        patch_size=16,
        embed_dim=768,
        depth=12,
        num_heads=12,
        act_layer='gelu_tanh',
        global_pool='map',
        pos_embed_interp_mode='bilinear',
    ),
    'naflexvit_so400m_patch16_siglip': NaFlexVitCfg(
        patch_size=16,
        embed_dim=1152,
        depth=27,
        num_heads=16,
        mlp_ratio=3.7362,
        act_layer='gelu_tanh',
        global_pool='map',
        pos_embed_interp_mode='bilinear',
    ),
    # NVIDIA C-RADIOv3 / v4 backbones. Pos embed is stored on a 128x128 grid (2048px max), bilinearly resized to
    # a square of the largest grid dim then cropped top-left. Per-teacher summary CLS tokens beyond the first are
    # treated as registers. pos_embed_align_corners matches each checkpoint's HF Hub code (all C-RADIOv3 were
    # released w/ align_corners=True, the v3-L/g repo code switched to False, C-RADIOv4 uses False).
    'naflexvit_base_patch16_radio_v3': _radio_cfg(
        embed_dim=768,
        depth=12,
        num_heads=12,
        init_values=1e-5,
        reg_tokens=7,
        pos_embed_align_corners=True,
    ),
    'naflexvit_large_patch16_radio_v3': _radio_cfg(
        embed_dim=1024,
        depth=24,
        num_heads=16,
        init_values=1e-5,
        reg_tokens=7,
    ),
    'naflexvit_huge_patch16_radio_v3': _radio_cfg(
        embed_dim=1280,
        depth=32,
        num_heads=16,
        reg_tokens=7,
        pos_embed_align_corners=True,
    ),
    'naflexvit_giant_patch16_radio_v3': _radio_cfg(
        embed_dim=1536,
        depth=40,
        num_heads=24,
        reg_tokens=7,
    ),
    'naflexvit_so400m_patch16_radio_v4': _radio_cfg(
        embed_dim=1152,
        depth=27,
        num_heads=16,
        mlp_ratio=4304 / 1152,
        reg_tokens=9,
    ),
    'naflexvit_huge_patch16_radio_v4': _radio_cfg(
        embed_dim=1280,
        depth=32,
        num_heads=16,
        reg_tokens=9,
    ),
}


# ======================================================================
# Head factory
# ======================================================================


def create_naflexvit_head(
        encoder: NaFlexVit,
        num_classes: int = 1000,
        global_pool: Optional[str] = None,
        drop_rate: float = 0.0,
        device=None,
        dtype=None,
):
    """Pick TokenLinearHead (avg/token pool) or TokenAttentionHead (map pool)
    matching the encoder's cfg.global_pool."""
    cfg = encoder.cfg
    pool_type = cfg.global_pool if global_pool is None else global_pool
    embed_dim = encoder.output_dim
    norm_layer = get_norm_layer(cfg.norm_layer) or LayerNorm
    act_layer = get_act_layer(cfg.act_layer) or nn.GELU

    if pool_type == 'map':
        attn_pool = AttentionPoolLatent(
            embed_dim,
            num_heads=cfg.attn_pool_num_heads or cfg.num_heads,
            mlp_ratio=cfg.attn_pool_mlp_ratio or cfg.mlp_ratio,
            norm_layer=norm_layer,
            act_layer=act_layer,
            device=device,
            dtype=dtype,
        )
        return TokenAttentionHead(
            in_features=embed_dim,
            num_classes=num_classes,
            attn_pool=attn_pool,
            num_prefix_tokens=encoder.traits.num_prefix_tokens,
            pool_include_prefix=encoder.pool_include_prefix,
            norm_layer=None,  # 'map' variants don't apply fc_norm
            drop_rate=drop_rate,
            device=device,
            dtype=dtype,
        )

    # Avg / token pool — use TokenLinearHead with optional fc_norm (only present w/ final_norm, as in timm)
    use_fc_norm = cfg.final_norm and encoder._head_uses_fc_norm
    return TokenLinearHead(
        in_features=embed_dim,
        num_classes=num_classes,
        pool_type=pool_type,
        num_prefix_tokens=encoder.traits.num_prefix_tokens,
        pool_include_prefix=encoder.pool_include_prefix,
        norm_layer=norm_layer if use_fc_norm else None,
        drop_rate=drop_rate,
        device=device,
        dtype=dtype,
    )


# ======================================================================
# Builders + registry
# ======================================================================


def build_naflexvit_encoder(
        cfg: NaFlexVitCfg,
        out_indices: Optional[Tuple[int, ...]] = None,
        **kwargs,
) -> NaFlexVit:
    return NaFlexVit(cfg=cfg, out_indices=out_indices, **kwargs)


def build_naflexvit_classifier(
        cfg: NaFlexVitCfg,
        num_classes: int = 1000,
        global_pool: Optional[str] = None,
        drop_rate: float = 0.0,
        **kwargs,
) -> ImageClassifier:
    if global_pool is not None:
        cfg = cfg.overlay(global_pool=global_pool)
    encoder = NaFlexVit(cfg=cfg, **kwargs)
    head = create_naflexvit_head(
        encoder,
        num_classes=num_classes,
        global_pool=global_pool,
        drop_rate=drop_rate,
    )
    model = ImageClassifier(encoder, head)
    model._traits = dict(encoder._traits, first_conv='encoder.embeds.proj')
    return model


def _naflexvit_filter_fn(state_dict, model):
    """Expose the split embedding and attention pool to timm's checkpoint converter."""
    target = getattr(model, 'encoder', model)
    pool = getattr(getattr(model, 'head', None), 'attn_pool', None)
    if pool is None and not HAS_ATTENTION_FLEX:
        # timm 1.0.32 predates the disabled-pool check.
        state_dict = {k: v for k, v in state_dict.items() if not k.startswith('attn_pool.')}
    view = SimpleNamespace(embeds=target.embeds, attn_pool=pool)
    return filter_mask_token(_timm1_naflexvit_filter_fn, state_dict, view)


from ._factory import register_family  # noqa: E402

register_family(
    family_name='naflexvit',
    variants=NAFLEXVIT_CFGS,
    build_classifier=build_naflexvit_classifier,
    build_encoder=build_naflexvit_encoder,
    weight_layout=NAFLEXVIT_WEIGHT_LAYOUT,
    checkpoint_filter_fn=_naflexvit_filter_fn,
)
