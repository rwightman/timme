"""iFormer for timme — encoder/classifier split.

Mirrors timm.models.iformer. timme owns the IFormer encoder (stem + stages); the
building blocks (Stem, StageBlock w/ ConvBlock / RepCPE / SHMABlock / FFN) are
imported from timm. timm's RepVitClassifier (avg pool -> BN1d -> Linear, with an
optional distillation twin) maps onto LeViT's LevitNormLinearHead, composed in a
DistilledImageClassifier for the ``*_distilled`` variants.

Refs:
- iFormer: Integrating ConvNet and Transformer for Mobile Application — https://arxiv.org/abs/2501.15369
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar, Dict, FrozenSet, List, Optional, Tuple, Union

import torch
import torch.nn as nn

from timm.layers import calculate_drop_path_rates, get_act_layer, trunc_normal_
from timm.models._features import FeatureInfo, feature_take_indices
from timm.models.iformer import Stem, StageBlock
from timm.models.iformer import checkpoint_filter_fn as _timm1_iformer_filter_fn

from ..arch import (
    ArchTraits,
    ConfigMixin,
    DistilledImageClassifier,
    ImageClassifier,
    ImageEncoder,
    WeightLayout,
)
from .levit import LevitNormLinearHead


# ======================================================================
# Architecture config
# ======================================================================


@dataclass
class IFormerCfg(ConfigMixin):
    """Architecture config for the iFormer encoder.

    Mirrors timm.models.iformer.IFormer.__init__. No img_size — the attention
    stages are windowed / convolutional, so input size is not baked in.
    """

    in_chans: int = 3

    _deploy_fields: ClassVar[FrozenSet[str]] = frozenset({'in_chans'})

    dims: Tuple[int, ...] = (32, 64, 128, 256)
    depths: Tuple[int, ...] = (2, 2, 16, 6)
    attn_groups: Tuple[int, ...] = (0, 0, 3, 2)
    attn_head_dim_reduction: Tuple[int, ...] = (0, 0, 2, 4)
    conv_ratio: int = 3
    ffn_ratio: int = 2
    attn_ratio: int = 1
    layer_scale_init_value: float = 0.0
    act_layer: str = 'gelu'
    drop_path_rate: float = 0.0
    # Head param: build a DistilledImageClassifier (head + head_dist)
    distillation: bool = False

    def __post_init__(self):
        for name in ('dims', 'depths', 'attn_groups', 'attn_head_dim_reduction'):
            v = getattr(self, name)
            if isinstance(v, list):
                setattr(self, name, tuple(v))


def _init_weights_iformer(module: nn.Module) -> None:
    if isinstance(module, (nn.Conv2d, nn.Linear)):
        trunc_normal_(module.weight, std=0.02)
        if module.bias is not None:
            nn.init.constant_(module.bias, 0)


# ======================================================================
# Encoder
# ======================================================================


class IFormer(ImageEncoder):
    """iFormer encoder.

    stem (3 ConvNorm) + 4 stages of conv blocks, with RepCPE + single-head
    modulation attention (SHMA) + FFN groups in the last two stages.
    No pooling, no classifier.
    Output: (B, C, H, W) where C = last stage dim.
    """

    def __init__(
            self,
            cfg: IFormerCfg,
            out_indices: Optional[Tuple[int, ...]] = None,
            device=None,
            dtype=None,
    ):
        super().__init__(out_indices=out_indices)
        assert len(cfg.dims) == len(cfg.depths) == len(cfg.attn_groups) == len(cfg.attn_head_dim_reduction)
        dd = {'device': device, 'dtype': dtype}
        self.cfg = cfg
        self.in_chans = cfg.in_chans
        act_layer = get_act_layer(cfg.act_layer)

        self.stem = Stem(cfg.in_chans, cfg.dims[0], act_layer, **dd)
        prev_dim = cfg.dims[0]

        dpr = calculate_drop_path_rates(cfg.drop_path_rate, cfg.depths, stagewise=True)
        stages = []
        feature_info = []
        for i in range(len(cfg.depths)):
            stages.append(StageBlock(
                in_dim=prev_dim,
                dim=cfg.dims[i],
                depth=cfg.depths[i],
                num_attn=cfg.attn_groups[i],
                hdrr=cfg.attn_head_dim_reduction[i],
                conv_ratio=cfg.conv_ratio,
                ffn_ratio=cfg.ffn_ratio,
                attn_ratio=cfg.attn_ratio,
                drop_path_rates=dpr[i],
                layer_scale_init_value=cfg.layer_scale_init_value,
                act_layer=act_layer,
                **dd,
            ))
            prev_dim = cfg.dims[i]
            feature_info += [dict(num_chs=cfg.dims[i], reduction=2 ** (i + 2), module=f'stages.{i}')]
        self.stages = nn.Sequential(*stages)

        self.feature_info = FeatureInfo(feature_info, out_indices=out_indices or (len(stages) - 1,))
        self.traits = ArchTraits(
            output_fmt='NCHW',
            output_dim=prev_dim,
            default_pool_type='avg',
        )

        self.apply(_init_weights_iformer)

    @torch.jit.ignore
    def group_matcher(self, coarse: bool = False) -> Dict[str, Any]:
        return dict(
            stem=r'^stem',
            blocks=r'^stages\.(\d+)' if coarse else [
                (r'^stages\.(\d+)\.downsample', (0,)),
                (r'^stages\.(\d+)\.blocks\.(\d+)', None),
            ],
        )

    @torch.jit.ignore
    def set_grad_checkpointing(self, enable: bool = True) -> None:
        for stage in self.stages:
            stage.grad_checkpointing = enable

    @torch.no_grad()
    def fuse(self) -> IFormer:
        """Fold re-parameterizable ConvNorm / RepCPE modules for inference (in place)."""

        def _fuse_children(net: nn.Module) -> None:
            for child_name, child in net.named_children():
                if hasattr(child, 'fuse'):
                    fused = child.fuse()
                    if fused is not child:
                        setattr(net, child_name, fused)
                    _fuse_children(fused)
                else:
                    _fuse_children(child)

        _fuse_children(self)
        return self

    # ------------------------------------------------------------------
    # Forward — encoder's forward() IS the features
    # ------------------------------------------------------------------

    def _forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        return self.stages(x)

    @property
    def num_intermediates(self) -> int:
        return len(self.stages)

    def forward_intermediates(
            self,
            x: torch.Tensor,
            indices: Optional[Union[int, List[int]]] = None,
            norm: bool = False,
            stop_early: bool = False,
            output_fmt: str = 'NCHW',
            intermediates_only: bool = False,
    ) -> Union[List[torch.Tensor], Tuple[torch.Tensor, List[torch.Tensor]]]:
        """Index n is the output of stage n (no stem tap). ``norm`` is unused (no final norm)."""
        assert output_fmt in ('NCHW',), 'Output shape must be NCHW.'
        intermediates = []
        take_indices, max_index = feature_take_indices(self.num_intermediates, indices)

        x = self.stem(x)
        if torch.jit.is_scripting() or not stop_early:  # can't slice blocks in torchscript
            stages = self.stages
        else:
            stages = self.stages[:max_index + 1]

        for feat_idx, stage in enumerate(stages):
            x = stage(x)
            if feat_idx in take_indices:
                intermediates.append(x)

        if intermediates_only:
            return intermediates
        return x, intermediates

    def prune_intermediate_layers(
            self,
            indices: Union[int, List[int]] = 1,
            prune_norm: bool = False,
    ) -> List[int]:
        take_indices, max_index = feature_take_indices(self.num_intermediates, indices)
        self.stages = self.stages[:max_index + 1]
        # features now end at the last kept tap
        self.traits.output_dim = self.feature_info.info[max_index]['num_chs']
        return take_indices


# ======================================================================
# Weight layout for timm checkpoints
# ======================================================================

# timm nests both NormLinear heads under RepVitClassifier ('head.head.{bn,l}',
# 'head.head_dist.{bn,l}'); timme's LevitNormLinearHead siblings are
# 'head.{bn,linear}' / 'head_dist.{bn,linear}'.
IFORMER_WEIGHT_LAYOUT = WeightLayout(
    encoder=('stem', 'stages'),
    head=(('head', 'head'), ('head_dist', 'head_dist')),
    renames=(
        ('head.head_dist.bn', 'head_dist.bn'),
        ('head.head_dist.l', 'head_dist.linear'),
        ('head.head.bn', 'head.bn'),
        ('head.head.l', 'head.linear'),
    ),
)


# ======================================================================
# Variant configs
# ======================================================================

_IFORMER_M = dict(
    dims=(48, 96, 192, 384),
    depths=(2, 2, 22, 6),
    attn_groups=(0, 0, 4, 2),
    attn_head_dim_reduction=(0, 0, 2, 4),
    conv_ratio=4,
    ffn_ratio=3,
)
_IFORMER_L = dict(
    dims=(48, 96, 256, 384),
    depths=(2, 2, 33, 6),
    attn_groups=(0, 0, 8, 2),
    attn_head_dim_reduction=(0, 0, 2, 4),
    conv_ratio=4,
    ffn_ratio=3,
)
_IFORMER_L2 = dict(
    dims=(64, 128, 256, 512),
    depths=(3, 3, 46, 9),
    attn_groups=(0, 0, 11, 3),
    attn_head_dim_reduction=(0, 0, 2, 4),
    conv_ratio=4,
    ffn_ratio=3,
)

IFORMER_CFGS: Dict[str, IFormerCfg] = {
    'iformer_t': IFormerCfg(
        dims=(32, 64, 128, 256),
        depths=(2, 2, 16, 6),
        attn_groups=(0, 0, 3, 2),
        attn_head_dim_reduction=(0, 0, 2, 4),
        conv_ratio=3,
        ffn_ratio=2,
    ),
    'iformer_s': IFormerCfg(
        dims=(32, 64, 176, 320),
        depths=(2, 2, 19, 6),
        attn_groups=(0, 0, 3, 2),
        attn_head_dim_reduction=(0, 0, 2, 4),
        conv_ratio=4,
        ffn_ratio=3,
    ),
    'iformer_m': IFormerCfg(**_IFORMER_M),
    'iformer_l': IFormerCfg(**_IFORMER_L),
    'iformer_l2': IFormerCfg(**_IFORMER_L2),
    'iformer_h': IFormerCfg(
        dims=(96, 192, 384, 768),
        depths=(5, 5, 60, 18),
        attn_groups=(0, 0, 15, 6),
        attn_head_dim_reduction=(0, 0, 1, 1),
        conv_ratio=4,
        ffn_ratio=4,
        layer_scale_init_value=1e-6,
    ),
    'iformer_m_distilled': IFormerCfg(**_IFORMER_M, distillation=True),
    'iformer_l_distilled': IFormerCfg(**_IFORMER_L, distillation=True),
    'iformer_l2_distilled': IFormerCfg(**_IFORMER_L2, distillation=True),
}


# ======================================================================
# Builders + registry
# ======================================================================


def build_iformer_encoder(
        cfg: IFormerCfg,
        out_indices: Optional[Tuple[int, ...]] = None,
        device=None,
        dtype=None,
        **kwargs,
) -> IFormer:
    cfg = cfg.overlay(**kwargs)
    return IFormer(cfg, out_indices=out_indices, device=device, dtype=dtype)


def build_iformer_classifier(
        cfg: IFormerCfg,
        num_classes: int = 1000,
        global_pool: Optional[str] = None,
        drop_rate: float = 0.0,
        distilled_training: bool = False,
        **kwargs,
) -> Union[ImageClassifier, DistilledImageClassifier]:
    """Avg pool -> BN1d -> Linear head(s); ``global_pool`` other than 'avg' is not supported."""
    assert global_pool in (None, 'avg'), 'iFormer heads only support avg pooling.'
    cfg = cfg.overlay(**kwargs)
    encoder = build_iformer_encoder(cfg, **kwargs)
    head = LevitNormLinearHead(encoder.output_dim, num_classes, drop_rate=drop_rate)
    if cfg.distillation:
        head_dist = LevitNormLinearHead(encoder.output_dim, num_classes, drop_rate=drop_rate)
        return DistilledImageClassifier(encoder, head, head_dist, distilled_training=distilled_training)
    return ImageClassifier(encoder, head)


from ._factory import register_family  # noqa: E402

register_family(
    family_name='iformer',
    variants=IFORMER_CFGS,
    build_classifier=build_iformer_classifier,
    build_encoder=build_iformer_encoder,
    weight_layout=IFORMER_WEIGHT_LAYOUT,
    checkpoint_filter_fn=_timm1_iformer_filter_fn,
)
