"""CSPNeXt (RTMDet backbone) for timme — encoder/classifier split.

Mirrors timm.models.cspnext. timme owns the CspNext encoder (stem + stages);
the stage building blocks (CspNextLayer, SPPBottleneck) and ConvNormAct are
imported from timm. The timm ClassifierHead (pool -> drop -> fc) becomes a
SpatialLinearHead.

Refs:
- RTMDet: An Empirical Study of Designing Real-Time Object Detectors — https://arxiv.org/abs/2212.07784
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar, Dict, FrozenSet, List, Optional, Tuple, Union

import torch
import torch.nn as nn

from timm.layers import ConvNormAct, calculate_drop_path_rates, get_act_layer, get_norm_layer
from timm.models._features import FeatureInfo, feature_take_indices
from timm.models._manipulate import MATCH_PREV_GROUP, checkpoint, checkpoint_seq
from timm.models.cspnext import CspNextLayer, SPPBottleneck
from timm.models.cspnext import checkpoint_filter_fn as _timm1_cspnext_filter_fn

from ..arch import ArchTraits, ConfigMixin, ImageClassifier, ImageEncoder, WeightLayout
from ..heads import SpatialLinearHead


# ======================================================================
# Architecture config
# ======================================================================


@dataclass
class CspNextCfg(ConfigMixin):
    """Architecture config for the CSPNeXt encoder.

    Mirrors timm.models.cspnext.CspNext.__init__. No img_size — fully convolutional.
    """

    in_chans: int = 3

    _deploy_fields: ClassVar[FrozenSet[str]] = frozenset({'in_chans'})

    depths: Tuple[int, ...] = (3, 6, 6, 3)
    channels: Tuple[int, ...] = (128, 256, 512, 1024)
    deepen_factor: float = 1.0
    widen_factor: float = 1.0
    expand_ratio: float = 0.5
    channel_attention: bool = True
    output_stride: int = 32
    act_layer: str = 'silu'
    norm_layer: str = 'batchnorm2d'
    drop_path_rate: float = 0.0

    def __post_init__(self):
        if isinstance(self.depths, list):
            self.depths = tuple(self.depths)
        if isinstance(self.channels, list):
            self.channels = tuple(self.channels)


# ======================================================================
# Encoder
# ======================================================================


class CspNext(ImageEncoder):
    """CSPNeXt encoder.

    A 3-conv stem followed by stages of a strided 3x3 conv and a CSP layer of
    large-kernel depthwise separable blocks. The last stage has an SPP bottleneck
    in front of its CSP layer and no residual connections.
    Output: (B, C, H, W) where C = last stage channels.
    """

    def __init__(
            self,
            cfg: CspNextCfg,
            out_indices: Optional[Tuple[int, ...]] = None,
            device=None,
            dtype=None,
    ):
        super().__init__(out_indices=out_indices)
        if cfg.output_stride not in (8, 16, 32):
            raise ValueError(f'output_stride must be one of (8, 16, 32), got {cfg.output_stride}')
        if len(cfg.depths) != len(cfg.channels):
            raise ValueError('depths and channels must have the same length')
        dd = {'device': device, 'dtype': dtype}
        self.cfg = cfg
        self.in_chans = cfg.in_chans
        self.grad_checkpointing = False
        act_layer = get_act_layer(cfg.act_layer)
        norm_layer = get_norm_layer(cfg.norm_layer)

        stage_depths = [max(round(d * cfg.deepen_factor), 1) for d in cfg.depths]
        stage_channels = [int(c * cfg.widen_factor) for c in cfg.channels]
        # the last stage has no residual connections, ramp the drop path rate over the preceding stages only
        dpr = calculate_drop_path_rates(cfg.drop_path_rate, stage_depths[:-1], stagewise=True) + [None]
        stem_chs = max(stage_channels[0] // 2, 1)
        half_chs = max(stem_chs // 2, 1)
        conv_kwargs = dict(norm_layer=norm_layer, act_layer=act_layer, **dd)
        self.stem = nn.Sequential(
            ConvNormAct(cfg.in_chans, half_chs, 3, stride=2, padding=1, **conv_kwargs),
            ConvNormAct(half_chs, half_chs, 3, padding=1, **conv_kwargs),
            ConvNormAct(half_chs, stem_chs, 3, padding=1, **conv_kwargs),
        )

        self.stages = nn.Sequential()
        feature_info = [dict(num_chs=stem_chs, reduction=2, module='stem')]
        net_stride = 2
        dilation = 1
        prev_chs = stem_chs
        num_stages = len(stage_channels)
        for i, (chs, num_blocks) in enumerate(zip(stage_channels, stage_depths)):
            stride = 2
            first_dilation = dilation
            if net_stride * 2 > cfg.output_stride:
                stride = 1
                dilation *= 2
            net_stride *= stride
            is_last = i == num_stages - 1
            layers = [
                ConvNormAct(
                    prev_chs,
                    chs,
                    3,
                    stride=stride,
                    padding=first_dilation,
                    dilation=first_dilation,
                    **conv_kwargs,
                ),
            ]
            if is_last:
                layers.append(SPPBottleneck(chs, chs, **conv_kwargs))
            layers.append(CspNextLayer(
                chs,
                chs,
                expand_ratio=cfg.expand_ratio,
                num_blocks=num_blocks,
                add_identity=not is_last,
                channel_attention=cfg.channel_attention,
                dilation=dilation,
                drop_path_rates=dpr[i],
                **conv_kwargs,
            ))
            self.stages.append(nn.Sequential(*layers))
            feature_info.append(dict(num_chs=chs, reduction=net_stride, module=f'stages.{i}'))
            prev_chs = chs

        self.feature_info = FeatureInfo(feature_info, out_indices=out_indices or (num_stages,))
        self.traits = ArchTraits(
            output_fmt='NCHW',
            output_dim=prev_chs,
            default_pool_type='avg',
        )

    @torch.jit.ignore
    def group_matcher(self, coarse: bool = False) -> Dict[str, Any]:
        return dict(
            stem=r'^stem',
            blocks=r'^stages\.(\d+)' if coarse else [
                (r'^stages\.(\d+)\.\d+\.blocks\.(\d+)', None),
                (r'^stages\.(\d+)\.\d+\.(?:attention|final_conv)', MATCH_PREV_GROUP),  # run after the blocks
                (r'^stages\.(\d+)', (0,)),
            ],
        )

    @torch.jit.ignore
    def set_grad_checkpointing(self, enable: bool = True) -> None:
        self.grad_checkpointing = enable

    # ------------------------------------------------------------------
    # Forward — encoder's forward() IS the features
    # ------------------------------------------------------------------

    def _forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        if self.grad_checkpointing and not torch.jit.is_scripting():
            x = checkpoint_seq(self.stages, x)
        else:
            x = self.stages(x)
        return x

    @property
    def num_intermediates(self) -> int:
        return len(self.stages) + 1

    def forward_intermediates(
            self,
            x: torch.Tensor,
            indices: Optional[Union[int, List[int]]] = None,
            norm: bool = False,
            stop_early: bool = False,
            output_fmt: str = 'NCHW',
            intermediates_only: bool = False,
    ) -> Union[List[torch.Tensor], Tuple[torch.Tensor, List[torch.Tensor]]]:
        """Index 0 is the stem output, index n is the output of stage n. ``norm`` is unused (no final norm)."""
        assert output_fmt in ('NCHW',), 'Output shape must be NCHW.'
        intermediates = []
        take_indices, max_index = feature_take_indices(self.num_intermediates, indices)

        x = self.stem(x)
        if 0 in take_indices:
            intermediates.append(x)

        if torch.jit.is_scripting() or not stop_early:  # can't slice stages in torchscript
            stages = self.stages
        else:
            stages = self.stages[:max_index]
        for i, stage in enumerate(stages):
            if self.grad_checkpointing and not torch.jit.is_scripting():
                x = checkpoint(stage, x)
            else:
                x = stage(x)
            if i + 1 in take_indices:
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
        self.stages = self.stages[:max_index]
        # features now end at the last kept tap
        self.traits.output_dim = self.feature_info.info[max_index]['num_chs']
        return take_indices


# ======================================================================
# Weight layout for timm checkpoints
# ======================================================================

# timm's ClassifierHead keys ('head.fc.*') already match SpatialLinearHead.
CSPNEXT_WEIGHT_LAYOUT = WeightLayout(
    encoder=('stem', 'stages'),
    head=(('head', 'head'),),
)


# ======================================================================
# Variant configs
# ======================================================================

CSPNEXT_CFGS: Dict[str, CspNextCfg] = {
    'cspnext_tiny': CspNextCfg(deepen_factor=0.167, widen_factor=0.375),
    'cspnext_s': CspNextCfg(deepen_factor=0.33, widen_factor=0.5),
    'cspnext_m': CspNextCfg(deepen_factor=0.67, widen_factor=0.75),
    'cspnext_l': CspNextCfg(deepen_factor=1.0, widen_factor=1.0),
    'cspnext_x': CspNextCfg(deepen_factor=1.33, widen_factor=1.25),
}


# ======================================================================
# Builders + registry
# ======================================================================


def build_cspnext_encoder(
        cfg: CspNextCfg,
        out_indices: Optional[Tuple[int, ...]] = None,
        device=None,
        dtype=None,
        **kwargs,
) -> CspNext:
    cfg = cfg.overlay(**kwargs)
    return CspNext(cfg, out_indices=out_indices, device=device, dtype=dtype)


def build_cspnext_classifier(
        cfg: CspNextCfg,
        num_classes: int = 1000,
        global_pool: Optional[str] = None,
        drop_rate: float = 0.0,
        **kwargs,
) -> ImageClassifier:
    encoder = build_cspnext_encoder(cfg, **kwargs)
    head = SpatialLinearHead(
        in_features=encoder.output_dim,
        num_classes=num_classes,
        pool_type=global_pool or 'avg',
        drop_rate=drop_rate,
    )
    return ImageClassifier(encoder, head)


from ._factory import register_family  # noqa: E402

register_family(
    family_name='cspnext',
    variants=CSPNEXT_CFGS,
    build_classifier=build_cspnext_classifier,
    build_encoder=build_cspnext_encoder,
    weight_layout=CSPNEXT_WEIGHT_LAYOUT,
    checkpoint_filter_fn=_timm1_cspnext_filter_fn,
)
