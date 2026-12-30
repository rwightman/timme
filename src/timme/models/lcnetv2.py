"""PP-LCNetV2 for timme — encoder/classifier split.

Mirrors timm.models.lcnetv2. timme owns the LCNetV2 encoder (stem + stages); the
re-parameterizable RepDepthwiseSeparable block and the stage table are imported
from timm. The timm head (pool -> bias-free 1x1 conv -> act -> flatten -> fc)
becomes a SpatialEfficientHead with an identity norm, which gives the same
bias-free conv_head.

Refs:
- PP-LCNetV2 — https://github.com/PaddlePaddle/PaddleClas/blob/release/2.6/docs/en/models/PP-LCNetV2_en.md
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar, Dict, FrozenSet, List, Optional, Tuple, Union

import torch
import torch.nn as nn

from timm.layers import ConvNormAct, get_act_layer, get_norm_layer, make_divisible
from timm.models._features import FeatureInfo, feature_take_indices
from timm.models._manipulate import checkpoint_seq
from timm.models.lcnetv2 import _STAGE_CFG, RepDepthwiseSeparable

from ..arch import ArchTraits, ConfigMixin, ImageClassifier, ImageEncoder, WeightLayout
from ..heads import SpatialEfficientHead, SpatialLinearHead


# ======================================================================
# Architecture config
# ======================================================================


@dataclass
class LCNetV2Cfg(ConfigMixin):
    """Architecture config for the PP-LCNetV2 encoder.

    Mirrors timm.models.lcnetv2.LCNetV2.__init__. No img_size — fully convolutional.
    """

    in_chans: int = 3

    _deploy_fields: ClassVar[FrozenSet[str]] = frozenset({'in_chans'})

    scale: float = 1.0
    depths: Tuple[int, ...] = (2, 2, 6, 2)
    act_layer: str = 'relu'
    norm_layer: str = 'batchnorm2d'
    # Instantiate the re-parameterizable blocks in their fused (inference) form.
    inference_mode: bool = False
    # Head params: width of the bias-free pre-logits conv (0 disables it)
    head_hidden_size: int = 1280

    def __post_init__(self):
        if isinstance(self.depths, list):
            self.depths = tuple(self.depths)


# ======================================================================
# Encoder
# ======================================================================


class LCNetV2(ImageEncoder):
    """PP-LCNetV2 encoder.

    stem (conv + rep depthwise separable) + 4 stages of RepDepthwiseSeparable blocks.
    No pooling, no conv_head, no classifier.
    Output: (B, C, H, W) where C = last stage channels.
    """

    def __init__(
            self,
            cfg: LCNetV2Cfg,
            out_indices: Optional[Tuple[int, ...]] = None,
            device=None,
            dtype=None,
    ) -> None:
        super().__init__(out_indices=out_indices)
        dd = {'device': device, 'dtype': dtype}
        self.cfg = cfg
        self.in_chans = cfg.in_chans
        self.grad_checkpointing = False
        act_layer = get_act_layer(cfg.act_layer)
        norm_layer = get_norm_layer(cfg.norm_layer)

        block_kwargs = dict(act_layer=act_layer, norm_layer=norm_layer, inference_mode=cfg.inference_mode, **dd)
        stem_chs = make_divisible(32 * cfg.scale)
        prev_chs = make_divisible(64 * cfg.scale)
        self.stem = nn.Sequential(
            ConvNormAct(
                cfg.in_chans,
                stem_chs,
                kernel_size=3,
                stride=2,
                act_layer=act_layer,
                norm_layer=norm_layer,
                **dd,
            ),
            RepDepthwiseSeparable(stem_chs, prev_chs, stride=1, dw_kernel_size=3, **block_kwargs),
        )

        stages = []
        feature_info = []
        reduction = 2
        for stage_idx, (chs, dw_kernel_size, split_pw, use_rep, use_se, use_shortcut) in enumerate(_STAGE_CFG):
            out_chs = make_divisible(chs * 2 * cfg.scale)
            blocks = []
            for block_idx in range(cfg.depths[stage_idx]):
                blocks += [RepDepthwiseSeparable(
                    in_chs=prev_chs,
                    out_chs=out_chs,
                    stride=2 if block_idx == 0 else 1,
                    dw_kernel_size=dw_kernel_size,
                    split_pw=split_pw,
                    use_rep=use_rep,
                    use_se=use_se,
                    use_shortcut=use_shortcut,
                    **block_kwargs,
                )]
                prev_chs = out_chs
            stages += [nn.Sequential(*blocks)]
            reduction *= 2
            feature_info += [dict(num_chs=out_chs, reduction=reduction, module=f'stages.{stage_idx}')]
        self.stages = nn.Sequential(*stages)

        self.feature_info = FeatureInfo(feature_info, out_indices=out_indices or (len(stages) - 1,))
        self.traits = ArchTraits(
            output_fmt='NCHW',
            output_dim=prev_chs,
            default_pool_type='avg',
        )

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    @torch.jit.ignore
    def group_matcher(self, coarse: bool = False) -> Dict[str, Any]:
        return dict(
            stem=r'^stem',
            blocks=r'^stages\.(\d+)' if coarse else r'^stages\.(\d+)\.(\d+)',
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
            x = checkpoint_seq(self.stages, x, flatten=True)
        else:
            x = self.stages(x)
        return x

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
            if self.grad_checkpointing and not torch.jit.is_scripting():
                x = checkpoint_seq(stage, x)
            else:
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

LCNETV2_WEIGHT_LAYOUT = WeightLayout(
    encoder=('stem', 'stages'),
    head=(
        'conv_head',
        ('classifier', 'head.fc'),  # rename Linear at 'classifier' into head.fc
    ),
)


# ======================================================================
# Variant configs
# ======================================================================

LCNETV2_CFGS: Dict[str, LCNetV2Cfg] = {
    'lcnetv2_small': LCNetV2Cfg(scale=0.75, depths=(2, 2, 4, 2)),
    'lcnetv2_base': LCNetV2Cfg(scale=1.0, depths=(2, 2, 6, 2)),
    'lcnetv2_large': LCNetV2Cfg(scale=1.25, depths=(2, 2, 8, 2)),
}


# ======================================================================
# Builders + registry
# ======================================================================


def build_lcnetv2_encoder(
        cfg: LCNetV2Cfg,
        out_indices: Optional[Tuple[int, ...]] = None,
        device=None,
        dtype=None,
        **kwargs,
) -> LCNetV2:
    cfg = cfg.overlay(**kwargs)
    return LCNetV2(cfg, out_indices=out_indices, device=device, dtype=dtype)


def build_lcnetv2_classifier(
        cfg: LCNetV2Cfg,
        num_classes: int = 1000,
        global_pool: Optional[str] = None,
        drop_rate: float = 0.0,
        **kwargs,
) -> ImageClassifier:
    cfg = cfg.overlay(**kwargs)
    encoder = build_lcnetv2_encoder(cfg, **kwargs)
    pool_type = global_pool or 'avg'
    if cfg.head_hidden_size:
        # head_norm=True gives timm's bias-free conv_head; the identity norm keeps it norm-free.
        head = SpatialEfficientHead(
            in_features=encoder.output_dim,
            num_classes=num_classes,
            num_features=cfg.head_hidden_size,
            pool_type=pool_type,
            drop_rate=drop_rate,
            head_norm=True,
            act_layer=cfg.act_layer,
            norm_layer=nn.Identity,
        )
    else:
        head = SpatialLinearHead(
            in_features=encoder.output_dim,
            num_classes=num_classes,
            pool_type=pool_type,
            drop_rate=drop_rate,
        )
    return ImageClassifier(encoder, head)


from ._factory import register_family  # noqa: E402

register_family(
    family_name='lcnetv2',
    variants=LCNETV2_CFGS,
    build_classifier=build_lcnetv2_classifier,
    build_encoder=build_lcnetv2_encoder,
    weight_layout=LCNETV2_WEIGHT_LAYOUT,
)
