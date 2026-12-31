"""Qwen3 Vision Transformer for timme — encoder/head split.

Mirrors timm.models.qwen3_vit. timme owns the Qwen3Vit encoder class (init /
forward / forward_intermediates). Building blocks (EvaBlock, PatchEmbed,
RotaryEmbeddingCat, Qwen3VitPatchMerger) are imported from timm.

The vision tower of Qwen3-VL / Qwen3.5 / Qwen3.8 (and the driving-domain
Qwen-Drive-1.0) is a plain pre-norm ViT with two position encodings applied
together: a learned absolute grid (bilinearly resampled with align_corners=True
to the input grid) and axial 2D RoPE. There is no final norm on the patch tokens.

timme is encoder-first, so the encoder defaults to raw patch tokens
(``output_pool=''``). The native VLM projector ('merger', a 2x2 pixel-unshuffle +
MLP to the LLM width) is opt-in via ``output_pool='merge'``. Its final projection
width is the source LLM's hidden size (``out_features``), which varies per
pretrained tag; with ``out_features=0`` the merger stops after the first
projection + activation. Projector weights live in timm's ``<arch>_enc.<tag>``
repos, e.g. ``create_encoder('qwen3_vit_306m.qwen3_vl_4b', output_pool='merge',
out_features=2560, pretrained=True, pretrained_cfg='qwen3_vit_306m_enc.qwen3_vl_4b')``.

Refs:
- Qwen3-VL Technical Report — https://arxiv.org/abs/2511.21631
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Any, ClassVar, Dict, FrozenSet, List, Optional, Set, Tuple, Union

import torch
import torch.nn as nn

from timm.layers import (
    LayerNorm,
    PatchEmbed,
    RotaryEmbeddingCat,
    calculate_drop_path_rates,
    get_act_layer,
    trunc_normal_,
)
from timm.models._features import FeatureInfo, feature_take_indices
from timm.models._manipulate import checkpoint
from timm.models.eva import EvaBlock
from timm.models.qwen3_vit import Qwen3VitPatchMerger, resample_pos_embed_grid
from timm.models.qwen3_vit import checkpoint_filter_fn_encoder as _timm1_qwen3_filter_fn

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
class Qwen3VitCfg(ConfigMixin):
    """Architecture config for the Qwen3Vit encoder family.

    Mirrors timm.models.qwen3_vit.Qwen3VitEncoder.__init__. ``img_size`` is a
    deploy-time default only — the learned pos embed is resampled per input, so
    any input whose patch grid is divisible by ``merge_size`` works.
    """

    img_size: Union[int, Tuple[int, int]] = 768
    in_chans: int = 3

    _deploy_fields: ClassVar[FrozenSet[str]] = frozenset({'img_size', 'in_chans'})

    # Architecture
    patch_size: int = 16
    embed_dim: int = 1152
    depth: int = 27
    num_heads: int = 16
    mlp_ratio: float = 4304 / 1152
    pos_embed_grid_size: int = 48
    attn_gated: bool = False
    rope_temperature: float = 10000.0
    norm_eps: float = 1e-6

    # Native VLM projector ('merger'), only built when output_pool='merge'
    merge_size: int = 2
    out_features: int = 0

    # Native representation pool (NOT a classifier head pool): '' (raw patch
    # tokens), 'avg' (mean over tokens), or 'merge' (VLM projector tokens).
    output_pool: str = ''

    # Regularization (encoder-local)
    proj_drop_rate: float = 0.0
    attn_drop_rate: float = 0.0
    drop_path_rate: float = 0.0

    # Layer types
    act_layer: Optional[str] = None  # None -> GELU(tanh), the reference default
    attn_backend: Optional[str] = None

    def __post_init__(self):
        if isinstance(self.img_size, list):
            self.img_size = tuple(self.img_size)


def _init_weights_qwen3(module: nn.Module) -> None:
    if isinstance(module, nn.Linear):
        trunc_normal_(module.weight, std=0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


# ======================================================================
# Encoder
# ======================================================================


class Qwen3Vit(AttentionEncoder):
    """Qwen3-VL / Qwen3.5 / Qwen3.8 vision encoder.

    Owns: patch_embed (Conv2d, NHWC out), pos_embed (learned square grid,
    resampled per input), rope (axial 2D RoPE), blocks (pre-norm EvaBlock w/
    fused QKV + GELU-tanh MLP), and an optional merger (native VLM projector).

    The output of ``forward()`` depends on ``output_pool``:

    - ``''`` (default): ``(B, H*W, embed_dim)`` — raw patch tokens (no final norm).
    - ``'avg'``: ``(B, embed_dim)`` — mean over patch tokens.
    - ``'merge'``: ``(B, H*W / merge_size**2, out_features)`` — projector tokens.
    """

    def __init__(
            self,
            cfg: Optional[Qwen3VitCfg] = None,
            out_indices: Optional[Tuple[int, ...]] = None,
            device=None,
            dtype=None,
            **kwargs,
    ) -> None:
        super().__init__(out_indices=out_indices)

        if cfg is None:
            from dataclasses import fields as _fields

            cfg = Qwen3VitCfg(**{k: v for k, v in kwargs.items() if k in {f.name for f in _fields(Qwen3VitCfg)}})
        else:
            cfg = cfg.overlay(**kwargs)

        dd = {'device': device, 'dtype': dtype}
        assert cfg.output_pool in ('', 'avg', 'merge'), \
            f"output_pool must be one of '', 'avg', 'merge'; got {cfg.output_pool!r}"
        assert cfg.embed_dim % cfg.num_heads == 0

        self.cfg = cfg
        self.in_chans = cfg.in_chans
        self.embed_dim = cfg.embed_dim
        self.output_pool = cfg.output_pool
        self.pos_embed_grid_size = cfg.pos_embed_grid_size
        self.num_prefix_tokens = 0
        self.grad_checkpointing = False

        norm_layer = partial(LayerNorm, eps=cfg.norm_eps)
        act_layer = get_act_layer(cfg.act_layer) if cfg.act_layer else partial(nn.GELU, approximate='tanh')
        head_dim = cfg.embed_dim // cfg.num_heads

        self.patch_embed = PatchEmbed(
            img_size=cfg.img_size,
            patch_size=cfg.patch_size,
            in_chans=cfg.in_chans,
            embed_dim=cfg.embed_dim,
            bias=True,
            strict_img_size=False,
            output_fmt='NHWC',
            **dd,
        )
        self.pos_embed = nn.Parameter(torch.empty(1, cfg.pos_embed_grid_size ** 2, cfg.embed_dim, **dd))
        # Axial 2D RoPE on integer patch coords, 'half' rotation layout (Qwen vision RoPE).
        self.rope = RotaryEmbeddingCat(
            dim=head_dim,
            temperature=cfg.rope_temperature,
            in_pixels=False,
            feat_shape=None,
            rotate_half=True,
            **dd,
        )

        attn_kwargs = block_attn_kwargs(EvaBlock, cfg.attn_backend)
        dpr = calculate_drop_path_rates(cfg.drop_path_rate, cfg.depth)
        self.blocks = nn.ModuleList([
            EvaBlock(
                dim=cfg.embed_dim,
                num_heads=cfg.num_heads,
                qkv_bias=True,
                qkv_fused=True,
                mlp_ratio=cfg.mlp_ratio,
                num_prefix_tokens=0,
                attn_type='rope',
                gated_attn=cfg.attn_gated,
                rotate_half=True,
                proj_drop=cfg.proj_drop_rate,
                attn_drop=cfg.attn_drop_rate,
                drop_path=dpr[i],
                act_layer=act_layer,
                norm_layer=norm_layer,
                **attn_kwargs,
                **dd,
            )
            for i in range(cfg.depth)
        ])
        if cfg.attn_backend is not None:
            self.set_attn_backend(cfg.attn_backend)

        if cfg.output_pool == 'merge':
            self.merger = Qwen3VitPatchMerger(
                cfg.embed_dim,
                merge_size=cfg.merge_size,
                out_features=cfg.out_features,
                norm_layer=norm_layer,
                **dd,
            )
            output_dim = self.merger.out_features
        else:
            self.merger = None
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
            intermediate_type='block',
        )

        self.init_weights()

    # ------------------------------------------------------------------
    # Init
    # ------------------------------------------------------------------

    @torch.jit.ignore
    def init_weights(self) -> None:
        trunc_normal_(self.pos_embed, std=0.02)
        self.apply(_init_weights_qwen3)

    @torch.jit.ignore
    def no_weight_decay(self) -> Set[str]:
        return {'pos_embed'}

    @torch.jit.ignore
    def group_matcher(self, coarse: bool = False) -> Dict[str, Any]:
        return dict(
            stem=r'^patch_embed|^pos_embed|^rope',
            blocks=[(r'^blocks\.(\d+)', None), (r'^merger', (99999,))],
        )

    @torch.jit.ignore
    def set_grad_checkpointing(self, enable: bool = True) -> None:
        self.grad_checkpointing = enable

    # ------------------------------------------------------------------
    # Forward helpers
    # ------------------------------------------------------------------

    def _embed(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, int, int]:
        """Patchify, add the (resampled) learned pos embed, build the RoPE table for this grid."""
        x = self.patch_embed(x)
        B, H, W, C = x.shape
        pos_embed = resample_pos_embed_grid(self.pos_embed, self.pos_embed_grid_size, (H, W))
        x = x.reshape(B, H * W, C) + pos_embed.to(x.dtype)
        rope = self.rope.get_embed(shape=(H, W))
        return x, rope, H, W

    def _run_block(self, blk: nn.Module, x: torch.Tensor, rope: torch.Tensor) -> torch.Tensor:
        if self.grad_checkpointing and not torch.jit.is_scripting():
            return checkpoint(blk, x, rope=rope)
        return blk(x, rope=rope)

    def _apply_pool(self, x: torch.Tensor, H: int, W: int) -> torch.Tensor:
        if self.merger is not None:
            return self.merger(x.reshape(x.shape[0], H, W, -1))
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

        ``norm='next'`` uses the next block's input norm, ``'layer'`` uses non-affine LayerNorm.
        There are no prefix tokens or final norm. 'final' and 'next' on the last block return raw tokens.
        The final features are the pooled ``forward()`` output.
        """
        assert output_fmt in ('NCHW', 'NLC'), 'Output format must be one of NCHW or NLC.'
        reshape = output_fmt == 'NCHW'
        intermediates = []
        take_indices, max_index = feature_take_indices(self.num_intermediates, indices)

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

        x = self._apply_pool(x, H, W)
        return {'image_features': x, 'image_intermediates': intermediates} if output_dict else (x, intermediates)

    def prune_intermediate_layers(
            self,
            indices: Union[int, List[int]] = 1,
            prune_norm: bool = False,
            prune_head: bool = True,
    ) -> List[int]:
        """Prune blocks and optionally the native projector.

        ``prune_norm`` is unused (no final norm).
        """
        take_indices = super().prune_intermediate_layers(indices, prune_norm)
        if prune_head and self.merger is not None:
            self.merger = None
            self.output_pool = ''
            self.traits.output_dim = self.embed_dim
        return take_indices


# ======================================================================
# Weight layout
# ======================================================================

# timm's checkpoint_filter_fn_encoder lands encoder keys in bare form
# (patch_embed.*, pos_embed, blocks.*, merger.*). timm classifier checkpoints
# carry a single 'head' Linear (the classifier norm is affine-free).
QWEN3_WEIGHT_LAYOUT = WeightLayout(
    encoder=(
        'patch_embed',
        'pos_embed',
        'rope',
        'blocks',
        'merger',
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
QWEN3_CFGS: Dict[str, Qwen3VitCfg] = {
    # Qwen3.5-0.8B tower.
    'qwen3_vit_88m': Qwen3VitCfg(embed_dim=768, depth=12, num_heads=12, mlp_ratio=4.0),
    # Qwen3.5-2B / 4B, Qwen3-VL-4B, Qwen-Drive-1.0-4B towers.
    'qwen3_vit_306m': Qwen3VitCfg(embed_dim=1024, depth=24, num_heads=16, mlp_ratio=4.0),
    # Qwen3.5-9B / 27B, Qwen3.8, Qwen3-VL-8B / 32B / 30B-A3B / 235B-A22B towers.
    'qwen3_vit_416m': Qwen3VitCfg(embed_dim=1152, depth=27, num_heads=16, mlp_ratio=4304 / 1152),
}


# ======================================================================
# Builders + registry
# ======================================================================


def build_qwen3_vit_encoder(
        cfg: Qwen3VitCfg,
        out_indices: Optional[Tuple[int, ...]] = None,
        **kwargs,
) -> Qwen3Vit:
    return Qwen3Vit(cfg=cfg, out_indices=out_indices, **kwargs)


def build_qwen3_vit_classifier(
        cfg: Qwen3VitCfg,
        num_classes: int = 1000,
        global_pool: Optional[str] = None,
        drop_rate: float = 0.0,
        **kwargs,
) -> ImageClassifier:
    """Build the mean-pool -> affine-free LayerNorm -> linear classifier (timm Qwen3VitClassifier).

    ``global_pool`` is the *head* pool. The encoder emits raw patch tokens, or
    projector tokens when ``output_pool='merge'`` (timm's ``encoder_pool='merge'``);
    the encoder's own ``'avg'`` pool is disabled since the head owns pooling.
    """
    cfg = cfg.overlay(**kwargs)
    if cfg.output_pool == 'avg':
        cfg = cfg.overlay(output_pool='')
    kwargs.pop('output_pool', None)
    encoder = Qwen3Vit(cfg=cfg, **kwargs)
    pool_type = global_pool or 'avg'
    head = TokenLinearHead(
        in_features=encoder.output_dim,
        num_classes=num_classes,
        pool_type=pool_type,
        num_prefix_tokens=0,
        norm_layer=partial(LayerNorm, eps=cfg.norm_eps, affine=False),
        drop_rate=drop_rate,
    )
    return ImageClassifier(encoder, head)


def _qwen3_filter_fn(state_dict, model):
    encoder = getattr(model, 'encoder', model)
    # timm classifier checkpoints nest the trunk under 'encoder.'; keep their
    # 'head.*' Linear (timm's encoder filter would drop it as a non-vision key).
    from_classifier = any(k.startswith('encoder.') for k in state_dict)
    head_sd = {k: v for k, v in state_dict.items() if k.startswith('head.')} if from_classifier else {}
    out = _timm1_qwen3_filter_fn({k: v for k, v in state_dict.items() if k not in head_sd}, encoder)
    if encoder.merger is not None and not any(k.startswith('merger.') for k in out):
        raise RuntimeError(
            "output_pool='merge' needs projector weights, which this checkpoint does not carry. "
            "Load from timm's encoder repo, e.g. pretrained_cfg='qwen3_vit_306m_enc.qwen3_vl_4b'."
        )
    out.update(head_sd)
    return out


from ._factory import register_family  # noqa: E402

register_family(
    family_name='qwen3_vit',
    variants=QWEN3_CFGS,
    build_classifier=build_qwen3_vit_classifier,
    build_encoder=build_qwen3_vit_encoder,
    weight_layout=QWEN3_WEIGHT_LAYOUT,
    checkpoint_filter_fn=_qwen3_filter_fn,
)
