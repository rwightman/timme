"""Classification task and loss resolution for timme training apps.

Maps the loss / task configuration to ``timm.loss.create_classification_loss`` arguments, including the deprecated
``bce_loss`` / ``jsd_loss`` / ``bce_pos_weight`` flags, and resolves the defaults that depend on the task
(single-label vs multi-label).
"""

import logging
from typing import Any, Dict, Optional

import torch

from timm.loss import create_classification_loss, load_class_stats, resolve_class_weights

from .config import TrainConfig

_logger = logging.getLogger(__name__)

TASK_TYPES = ('classification', 'multilabel')


def is_multi_label(cfg: TrainConfig) -> bool:
    """True if training independent per-class (multi-label) targets."""
    return cfg.misc.task == 'multilabel'


def resolve_smoothing(cfg: TrainConfig) -> float:
    """Label smoothing, defaults to 0.1 for classification and 0 for multi-label."""
    if cfg.mixup.smoothing is not None:
        return cfg.mixup.smoothing
    return 0. if is_multi_label(cfg) else 0.1


def resolve_eval_metric(cfg: TrainConfig) -> str:
    """Checkpoint ranking metric, defaults to top1 for classification and map for multi-label."""
    if cfg.misc.eval_metric:
        return cfg.misc.eval_metric
    return 'map' if is_multi_label(cfg) else 'top1'


def resolve_loss_type(cfg: TrainConfig) -> Optional[str]:
    """Loss type with the deprecated ``bce_loss`` / ``jsd_loss`` flags mapped onto ``loss``.

    Raises:
        ValueError: If a deprecated flag conflicts with ``loss``.
    """
    loss_type = cfg.loss.loss
    for flag, flag_type in (('bce_loss', 'bce'), ('jsd_loss', 'jsd')):
        if getattr(cfg.loss, flag):
            if loss_type not in (None, flag_type):
                raise ValueError(f'loss.{flag} conflicts with loss.loss={loss_type}.')
            loss_type = flag_type
    return loss_type


def create_loss_kwargs(cfg: TrainConfig) -> Dict[str, Any]:
    """Arguments for ``create_classification_loss()`` from the training config.

    Mixup / CutMix output dense targets with smoothing already applied, so the loss is created for soft targets
    when they are active.
    """
    loss_type = resolve_loss_type(cfg)
    loss_cfg = cfg.loss
    pos_weight = loss_cfg.loss_pos_weight
    if loss_cfg.bce_pos_weight is not None:
        if pos_weight is not None:
            raise ValueError('loss.bce_pos_weight conflicts with loss.loss_pos_weight.')
        pos_weight = str(loss_cfg.bce_pos_weight)

    class_stats = load_class_stats(loss_cfg.class_stats)
    weight_kwargs = dict(
        class_stats=class_stats,
        power=loss_cfg.loss_weight_power,
        beta=loss_cfg.loss_weight_beta,
        max_weight=loss_cfg.loss_weight_max,
    )
    mixup_active = cfg.mixup.mixup > 0 or cfg.mixup.cutmix > 0 or cfg.mixup.cutmix_minmax is not None
    loss_kwargs = dict(
        loss_type=loss_type,
        smoothing=resolve_smoothing(cfg),
        soft_targets=mixup_active,
        class_weight=resolve_class_weights(loss_cfg.loss_class_weight, 'class_weight', **weight_kwargs),
        pos_weight=resolve_class_weights(pos_weight, 'pos_weight', **weight_kwargs),
        bce_target_thresh=loss_cfg.bce_target_thresh,
        bce_sum=loss_cfg.bce_sum,
    )
    if loss_type == 'asl':
        loss_kwargs.update(
            asl_gamma_pos=loss_cfg.asl_gamma_pos,
            asl_gamma_neg=loss_cfg.asl_gamma_neg,
            asl_clip=loss_cfg.asl_clip,
            asl_reduction=loss_cfg.asl_reduction,
        )
    elif loss_type == 'poly':
        loss_kwargs.update(
            poly_epsilon=loss_cfg.poly_epsilon,
            poly_gamma=loss_cfg.poly_gamma,
            poly_alpha=loss_cfg.poly_alpha,
        )
    elif loss_type == 'jsd':
        loss_kwargs.update(jsd_splits=cfg.augment.aug_splits)
    elif loss_type == 'twoway':
        loss_kwargs.update(twoway_tp=loss_cfg.twoway_tp, twoway_tn=loss_cfg.twoway_tn)
    elif loss_type == 'db':
        if class_stats is None:
            raise ValueError('loss.loss=db requires loss.class_stats (per-class counts JSON).')
        loss_kwargs.update(
            class_counts=class_stats[0],
            num_samples=class_stats[1],
            db_neg_scale=loss_cfg.db_neg_scale,
            db_init_bias=loss_cfg.db_init_bias,
            db_focal_gamma=loss_cfg.db_focal_gamma,
        )
    return loss_kwargs


def check_task_config(cfg: TrainConfig) -> None:
    """Validate task, target and loss options before any data or model setup.

    Raises:
        ValueError: On an unknown task, multi-label without classes / with distillation, a bad threshold, a
            multi-hot target format for single-label, or an invalid loss configuration.
    """
    if cfg.misc.task not in TASK_TYPES:
        raise ValueError(f'misc.task must be one of {TASK_TYPES}, got {cfg.misc.task}.')
    if is_multi_label(cfg):
        if cfg.model.num_classes is None or cfg.model.num_classes <= 0:
            raise ValueError('misc.task=multilabel requires a positive model.num_classes.')
        if cfg.distillation.kd_model_name is not None:
            raise ValueError('Multi-label training does not support distillation.')
        if not 0. < cfg.misc.multilabel_threshold < 1.:
            raise ValueError('misc.multilabel_threshold must be between 0 and 1.')
    elif cfg.data.target_format == 'multihot':
        raise ValueError('data.target_format=multihot requires misc.task=multilabel.')
    for flag in ('bce_loss', 'jsd_loss', 'bce_pos_weight'):
        if getattr(cfg.loss, flag) not in (False, None):
            _logger.warning(f'loss.{flag} is deprecated, see loss.loss / loss.loss_pos_weight.')
    # create once to validate the loss configuration and any weight files
    create_classification_loss(multi_label=is_multi_label(cfg), **create_loss_kwargs(cfg))


def create_train_loss(
        cfg: TrainConfig,
        num_classes: int,
        device: Optional[torch.device] = None,
) -> torch.nn.Module:
    """Create the training criterion for the configured task and loss.

    Args:
        cfg: Training configuration.
        num_classes: Number of model output classes, per-class loss weights must match it.
        device: Device to move the criterion (and its weight buffers) to.

    Raises:
        ValueError: If per-class loss weights don't match the number of classes.
    """
    loss_kwargs = create_loss_kwargs(cfg)
    for name in ('class_weight', 'pos_weight', 'class_counts'):
        weight = loss_kwargs.get(name)
        if isinstance(weight, torch.Tensor) and weight.numel() not in (1, num_classes):
            raise ValueError(f'Loss {name} has {weight.numel()} entries but the model has {num_classes} classes.')
    criterion = create_classification_loss(multi_label=is_multi_label(cfg), **loss_kwargs)
    return criterion.to(device=device) if device is not None else criterion
