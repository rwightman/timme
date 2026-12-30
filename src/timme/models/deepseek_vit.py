"""DeepSeek Vision Transformer for timme — encoder/head split.

Mirrors timm.models.deepseek_vit. timme owns the DeepseekVit encoder class
(init / forward / forward_intermediates). Building blocks (DeepseekVitBlock,
DeepseekVitAligner, PatchEmbed, RotaryEmbeddingCat) are imported from timm.

The vision tower of DeepSeek-V4 / V4.1 is a plain pre-norm ViT with RMSNorm,
fused QKV with bias, a bias-free SwiGLU MLP and axial 2D RoPE as the only
position encoding (no learned pos embed, so any patch grid works). The encoder
ends with an RMSNorm over the patch tokens.

timme is encoder-first, so the encoder defaults to normalized patch tokens
(``output_pool=''``). The native VLM projector ('aligner', a 3x3 pixel-unshuffle +
MLP to the LLM width) is opt-in via ``output_pool='align'`` and needs
``out_features`` set to the source LLM's hidden size (5120 for V4.1-Flash, 4096
for V4-Flash-Vision-Exp). Projector weights live in timm's ``<arch>_enc.<tag>``
repos, e.g. ``create_encoder('deepseek_vit_412m', output_pool='align',
out_features=5120, pretrained=True, pretrained_cfg='deepseek_vit_412m_enc.deepseek_v4_1_flash')``.

Refs:
- DeepSeek-V4.1-Flash — https://arxiv.org/abs/2609.19969
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Any, ClassVar, Dict, FrozenSet, List, Optional, Set, Tuple, Union

import torch
import torch.nn as nn

from timm.layers import (
    PatchEmbed,
    RmsNormFp32,
    RotaryEmbeddingCat,
    calculate_drop_path_rates,
    trunc_normal_,
)
from timm.models._features import FeatureInfo, feature_take_indices
from timm.models._manipulate import checkpoint
from timm.models.deepseek_vit import DeepseekVitAligner, DeepseekVitBlock
from timm.models.deepseek_vit import checkpoint_filter_fn_encoder as _timm1_deepseek_filter_fn

from ..arch import (
    ArchTraits,
    ConfigMixin,
    ImageClassifier,
    WeightLayout,
)
from ..heads import TokenLinearHead
from ._attention import AttentionEncoder, block_attn_kwargs


# ======================================================================
# Architecture config
# ======================================================================


@dataclass
class DeepseekVitCfg(ConfigMixin):
    """Architecture config for the DeepseekVit encoder family.

    Mirrors timm.models.deepseek_vit.DeepseekVitEncoder.__init__. ``img_size`` is
    a deploy-time default only — RoPE is the only position encoding, so any input
    divisible by the patch size works (or any size with ``dynamic_img_pad``).
    """

    img_size: Union[int, Tuple[int, int]] = 546
    in_chans: int = 3
    dynamic_img_pad: bool = False

    _deploy_fields: ClassVar[FrozenSet[str]] = frozenset({'img_size', 'in_chans', 'dynamic_img_pad'})

    # Architecture
    patch_size: int = 14
    embed_dim: int = 1024
    depth: int = 32
    num_heads: int = 16
    mlp_ratio: float = 2816 / 1024
    rope_temperature: float = 10000.0
    norm_eps: float = 1e-6

    # Native VLM projector ('aligner'), only built when output_pool='align'
    downsample_ratio: int = 3
    out_features: int = 0

    # Native representation pool (NOT a classifier head pool): '' (normalized
    # patch tokens), 'avg' (mean over tokens), or 'align' (VLM projector tokens).
    output_pool: str = ''

    # Regularization (encoder-local)
    proj_drop_rate: float = 0.0
    attn_drop_rate: float = 0.0
    drop_path_rate: float = 0.0
    attn_backend: Optional[str] = None

    def __post_init__(self):
        if isinstance(self.img_size, list):
            self.img_size = tuple(self.img_size)


def _init_weights_deepseek(module: nn.Module) -> None:
    if isinstance(module, nn.Linear):
        trunc_normal_(module.weight, std=0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


# ======================================================================
# Encoder
# ======================================================================


class DeepseekVit(AttentionEncoder):
    """DeepSeek-V4 / V4.1 vision encoder.

    Owns: patch_embed (Conv2d, NHWC out), rope (axial 2D RoPE), blocks (pre-norm
    RMSNorm, RoPE attention, bias-free SwiGLU), norm (final RMSNorm), and an
    optional aligner (native VLM projector).

    The output of ``forward()`` depends on ``output_pool``:

    - ``''`` (default): ``(B, H*W, embed_dim)`` — final-norm patch tokens.
    - ``'avg'``: ``(B, embed_dim)`` — mean over patch tokens.
    - ``'align'``: ``(B, ceil(H/3)*ceil(W/3), out_features)`` — projector tokens.
    """

    def __init__(
            self,
            cfg: Optional[DeepseekVitCfg] = None,
            out_indices: Optional[Tuple[int, ...]] = None,
            device=None,
            dtype=None,
            **kwargs,
    ) -> None:
        super().__init__(out_indices=out_indices)

        if cfg is None:
            from dataclasses import fields as _fields

            cfg = DeepseekVitCfg(
                **{k: v for k, v in kwargs.items() if k in {f.name for f in _fields(DeepseekVitCfg)}}
            )
        else:
            cfg = cfg.overlay(**kwargs)

        dd = {'device': device, 'dtype': dtype}
        assert cfg.output_pool in ('', 'avg', 'align'), \
            f"output_pool must be one of '', 'avg', 'align'; got {cfg.output_pool!r}"
        assert cfg.embed_dim % cfg.num_heads == 0
        head_dim = cfg.embed_dim // cfg.num_heads
        assert head_dim % 4 == 0, 'Axial 2D RoPE requires a head dimension divisible by four.'
        if cfg.output_pool == 'align' and cfg.out_features <= 0:
            raise ValueError(
                "output_pool='align' projects to the source LLM width, set out_features "
                "(5120 for deepseek_v4_1_flash, 4096 for deepseek_v4_flash_vision_exp)."
            )

        self.cfg = cfg
        self.in_chans = cfg.in_chans
        self.embed_dim = cfg.embed_dim
        self.output_pool = cfg.output_pool
        self.num_prefix_tokens = 0
        self.grad_checkpointing = False

        norm_layer = partial(RmsNormFp32, eps=cfg.norm_eps)

        self.patch_embed = PatchEmbed(
            img_size=cfg.img_size,
            patch_size=cfg.patch_size,
            in_chans=cfg.in_chans,
            embed_dim=cfg.embed_dim,
            bias=True,
            strict_img_size=False,
            dynamic_img_pad=cfg.dynamic_img_pad,
            output_fmt='NHWC',
            **dd,
        )
        # Axial 2D RoPE on integer patch coords, 'half' rotation layout (DeepSeek vision RoPE).
        self.rope = RotaryEmbeddingCat(
            dim=head_dim,
            temperature=cfg.rope_temperature,
            in_pixels=False,
            feat_shape=None,
            rotate_half=True,
            **dd,
        )

        attn_kwargs = block_attn_kwargs(DeepseekVitBlock, cfg.attn_backend)
        dpr = calculate_drop_path_rates(cfg.drop_path_rate, cfg.depth)
        self.blocks = nn.ModuleList([
            DeepseekVitBlock(
                dim=cfg.embed_dim,
                num_heads=cfg.num_heads,
                mlp_ratio=cfg.mlp_ratio,
                proj_drop=cfg.proj_drop_rate,
                attn_drop=cfg.attn_drop_rate,
                drop_path=dpr[i],
                norm_layer=norm_layer,
                **attn_kwargs,
                **dd,
            )
            for i in range(cfg.depth)
        ])
        if cfg.attn_backend is not None:
            self.set_attn_backend(cfg.attn_backend)
        self.norm = norm_layer(cfg.embed_dim, **dd)

        if cfg.output_pool == 'align':
            self.aligner = DeepseekVitAligner(
                cfg.embed_dim,
                downsample_ratio=cfg.downsample_ratio,
                out_features=cfg.out_features,
                **dd,
            )
            output_dim = self.aligner.out_features
        else:
            self.aligner = None
            output_dim = cfg.embed_dim

        _red = self.patch_embed.feat_ratio()
        self.feature_info = FeatureInfo(
            [dict(module=f'blocks.{i}', num_chs=cfg.embed_dim, reduction=_red) for i in range(cfg.depth)],
            out_indices=out_indices or (cfg.depth - 1,),
        )

        self.traits = ArchTraits(
            output_fmt='NLC',
            output_dim=output_dim,
            num_prefix_tokens=0,
            has_cls_token=False,
            default_pool_type='avg',
            supports_variable_input=True,
        )

        self.init_weights()

    # ------------------------------------------------------------------
    # Init
    # ------------------------------------------------------------------

    @torch.jit.ignore
    def init_weights(self) -> None:
        self.apply(_init_weights_deepseek)

    @torch.jit.ignore
    def no_weight_decay(self) -> Set[str]:
        return set()

    @torch.jit.ignore
    def group_matcher(self, coarse: bool = False) -> Dict[str, Any]:
        return dict(
            stem=r'^patch_embed|^rope',
            blocks=[(r'^blocks\.(\d+)', None), (r'^norm|^aligner', (99999,))],
        )

    @torch.jit.ignore
    def set_grad_checkpointing(self, enable: bool = True) -> None:
        self.grad_checkpointing = enable

    # ------------------------------------------------------------------
    # Forward helpers
    # ------------------------------------------------------------------

    def _embed(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, int, int]:
        """Patchify to tokens and build the RoPE table for this grid (no learned pos embed)."""
        x = self.patch_embed(x)
        B, H, W, C = x.shape
        return x.reshape(B, H * W, C), self.rope.get_embed(shape=(H, W)), H, W

    def _run_block(self, blk: nn.Module, x: torch.Tensor, rope: torch.Tensor) -> torch.Tensor:
        if self.grad_checkpointing and not torch.jit.is_scripting():
            return checkpoint(blk, x, rope=rope)
        return blk(x, rope=rope)

    def _apply_pool(self, x: torch.Tensor, H: int, W: int) -> torch.Tensor:
        if self.aligner is not None:
            return self.aligner(x.reshape(x.shape[0], H, W, -1))
        if self.output_pool == 'avg':
            return x.mean(dim=1)
        return x

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def _forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x, rope, H, W = self._embed(x)
        for blk in self.blocks:
            x = self._run_block(blk, x, rope)
        x = self.norm(x)
        return self._apply_pool(x, H, W)

    def forward_intermediates(
            self,
            x: torch.Tensor,
            indices: Optional[Union[int, List[int]]] = None,
            return_prefix_tokens: bool = False,
            norm: Union[bool, str] = False,
            stop_early: bool = False,
            output_fmt: str = 'NCHW',
            intermediates_only: bool = False,
            output_dict: bool = False,
    ) -> Union[List[torch.Tensor], Tuple[torch.Tensor, List[torch.Tensor]], Dict[str, Any]]:
        """Block-level intermediate features (patch tokens).

        ``norm`` selects raw tokens (False/'none'), final norm (True/'final'), non-affine LayerNorm
        ('layer') or the next block's input norm ('next', final norm for the last block).
        ``return_prefix_tokens`` is a no-op (no prefix tokens). The final features
        are the pooled ``forward()`` output.
        """
        assert output_fmt in ('NCHW', 'NLC'), 'Output format must be one of NCHW or NLC.'
        reshape = output_fmt == 'NCHW'
        intermediates = []
        take_indices, max_index = feature_take_indices(len(self.blocks), indices)

        x, rope, H, W = self._embed(x)
        B = x.shape[0]

        if torch.jit.is_scripting() or not stop_early:  # can't slice blocks in torchscript
            blocks = self.blocks
        else:
            blocks = self.blocks[:max_index + 1]
        for i, blk in enumerate(blocks):
            x = self._run_block(blk, x, rope)
            if i in take_indices:
                intermediates.append(self._norm_intermediate(x, i, norm))

        if reshape:
            intermediates = [y.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous() for y in intermediates]

        if intermediates_only:
            return {'image_intermediates': intermediates} if output_dict else intermediates

        x = self._apply_pool(self.norm(x), H, W)
        return {'image_features': x, 'image_intermediates': intermediates} if output_dict else (x, intermediates)

    def prune_intermediate_layers(
            self,
            indices: Union[int, List[int]] = 1,
            prune_norm: bool = False,
            prune_head: bool = True,
    ) -> List[int]:
        """Prune blocks, the final norm and/or the native projector."""
        take_indices, max_index = feature_take_indices(len(self.blocks), indices)
        self.blocks = self.blocks[:max_index + 1]
        if prune_norm:
            self.norm = nn.Identity()
        if prune_head and self.aligner is not None:
            self.aligner = None
            self.output_pool = ''
            self.traits.output_dim = self.embed_dim
        return take_indices


# ======================================================================
# Weight layout
# ======================================================================

# timm's checkpoint_filter_fn_encoder lands encoder keys in bare form
# (patch_embed.*, blocks.*, norm.*, aligner.*). timm classifier checkpoints
# carry a single 'head' Linear (the classifier norm is affine-free).
DEEPSEEK_WEIGHT_LAYOUT = WeightLayout(
    encoder=(
        'patch_embed',
        'rope',
        'blocks',
        'norm',
        'aligner',
    ),
    head=(
        ('head', 'head.fc'),
    ),
)


# ======================================================================
# Variant configs
# ======================================================================

# Arch names match timm's classifier entries, whose hub repos hold the encoder
# trunk under 'encoder.*' (no projector). Pretrained tags resolve directly.
DEEPSEEK_CFGS: Dict[str, DeepseekVitCfg] = {
    # DeepSeek-V4.1-Flash / V4-Flash-Vision-Exp tower, 32 x 1024.
    'deepseek_vit_412m': DeepseekVitCfg(),
}


# ======================================================================
# Builders + registry
# ======================================================================


def build_deepseek_vit_encoder(
        cfg: DeepseekVitCfg,
        out_indices: Optional[Tuple[int, ...]] = None,
        **kwargs,
) -> DeepseekVit:
    return DeepseekVit(cfg=cfg, out_indices=out_indices, **kwargs)


def build_deepseek_vit_classifier(
        cfg: DeepseekVitCfg,
        num_classes: int = 1000,
        global_pool: Optional[str] = None,
        drop_rate: float = 0.0,
        **kwargs,
) -> ImageClassifier:
    """Build the mean-pool -> affine-free RMSNorm -> linear classifier (timm DeepseekVitClassifier).

    ``global_pool`` is the *head* pool. The encoder emits normalized patch tokens,
    or projector tokens when ``output_pool='align'`` (timm's ``encoder_pool='align'``);
    the encoder's own ``'avg'`` pool is disabled since the head owns pooling.
    """
    cfg = cfg.overlay(**kwargs)
    if cfg.output_pool == 'avg':
        cfg = cfg.overlay(output_pool='')
    kwargs.pop('output_pool', None)
    encoder = DeepseekVit(cfg=cfg, **kwargs)
    pool_type = global_pool or 'avg'
    head = TokenLinearHead(
        in_features=encoder.output_dim,
        num_classes=num_classes,
        pool_type=pool_type,
        num_prefix_tokens=0,
        # the encoder already ends in an affine RMSNorm, so the head norm is affine-free
        norm_layer=partial(RmsNormFp32, eps=cfg.norm_eps, affine=False),
        drop_rate=drop_rate,
    )
    return ImageClassifier(encoder, head)


def _deepseek_filter_fn(state_dict, model):
    encoder = getattr(model, 'encoder', model)
    # timm classifier checkpoints nest the trunk under 'encoder.'; keep their
    # 'head.*' Linear (timm's encoder filter would drop it as a non-vision key).
    from_classifier = any(k.startswith('encoder.') for k in state_dict)
    head_sd = {k: v for k, v in state_dict.items() if k.startswith('head.')} if from_classifier else {}
    out = _timm1_deepseek_filter_fn({k: v for k, v in state_dict.items() if k not in head_sd}, encoder)
    if encoder.aligner is not None and not any(k.startswith('aligner.') for k in out):
        raise RuntimeError(
            "output_pool='align' needs projector weights, which this checkpoint does not carry. "
            "Load from timm's encoder repo, e.g. pretrained_cfg='deepseek_vit_412m_enc.deepseek_v4_1_flash'."
        )
    out.update(head_sd)
    return out


from ._factory import register_family  # noqa: E402

register_family(
    family_name='deepseek_vit',
    variants=DEEPSEEK_CFGS,
    build_classifier=build_deepseek_vit_classifier,
    build_encoder=build_deepseek_vit_encoder,
    weight_layout=DEEPSEEK_WEIGHT_LAYOUT,
    checkpoint_filter_fn=_deepseek_filter_fn,
)
