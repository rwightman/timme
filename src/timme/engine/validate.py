"""Validation utilities for timme engine.

Provides the validation loop for evaluating model performance.
"""

import logging
import time
from collections import OrderedDict
from typing import Any, Dict, Optional, TYPE_CHECKING

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from timm.task.evaluator import ClassificationEvaluator, evaluation_sample_limit
from timm.utils import AverageMeter, reduce_tensor

from .config import TrainConfig
from .device import DeviceEnv, input_batch_size, input_channels_last, input_to_device, is_primary

if TYPE_CHECKING:
    from timme.task import EvalTask

_logger = logging.getLogger(__name__)


def validate(
        model: nn.Module,
        loader: DataLoader,
        loss_fn: nn.Module,
        device_env: DeviceEnv,
        cfg: TrainConfig,
        task: Optional[nn.Module] = None,
        log_suffix: str = '',
) -> OrderedDict:
    """Run validation on the evaluation dataset.

    This function handles:
    - Standard classification evaluation
    - Self-supervised evaluation (loss only)
    - Test-time augmentation (TTA)
    - Distributed metric aggregation

    Args:
        model: Model to evaluate.
        loader: Evaluation data loader.
        loss_fn: Loss function.
        device_env: Device environment.
        cfg: Training configuration.
        task: Training task (used for SSL evaluation).
        log_suffix: Suffix for log messages (e.g., ' (EMA)').

    Returns:
        OrderedDict with metrics:
        - For classification: {'loss': float, 'top1': float, 'top5': float}
        - For SSL: {'loss': float}

    Example::

        metrics = validate(
            model=model,
            loader=eval_loader,
            loss_fn=nn.CrossEntropyLoss(),
            device_env=device_env,
            cfg=cfg,
        )
        print(f"Top-1 accuracy: {metrics['top1']:.2f}%")
    """
    batch_time_m = AverageMeter()
    losses_m = AverageMeter()

    # Check if this is a self-supervised task
    is_ssl = cfg.ssl.ssl_method is not None
    if not is_ssl:
        max_samples = evaluation_sample_limit(loader)
        if max_samples is not None and cfg.misc.tta > 1:
            max_samples //= cfg.misc.tta
        evaluator = ClassificationEvaluator(device=device_env.device, max_samples=max_samples, criterion=loss_fn)

    model.eval()

    device = device_env.device
    model_dtype = device_env.model_dtype
    amp_autocast = device_env.amp_autocast

    end = time.time()
    last_idx = len(loader) - 1

    with torch.inference_mode():
        for batch_idx, (input, target) in enumerate(loader):
            last_batch = batch_idx == last_idx

            if not cfg.loader.prefetcher:
                input = input_to_device(input, device, model_dtype)
                target = target.to(device=device)

            if cfg.device.channels_last:
                input = input_channels_last(input)

            with amp_autocast():
                if is_ssl and task is not None:
                    # Self-supervised: use task for forward and loss
                    result = task(input, target)
                    loss = result['loss']
                else:
                    # Classification: use model directly
                    output = model(input)
                    if isinstance(output, (tuple, list)):
                        output = output[0]

                    # Test-time augmentation reduction
                    reduce_factor = cfg.misc.tta
                    if reduce_factor > 1:
                        output = output.unfold(0, reduce_factor, reduce_factor).mean(dim=2)
                        target = target[0 : target.size(0) : reduce_factor]

                    if is_ssl:
                        loss = loss_fn(output, target)
                    else:
                        evaluator.update(output, target)

            if is_ssl:
                if device_env.distributed:
                    loss = reduce_tensor(loss, device_env.world_size)
                losses_m.update(loss.item(), input_batch_size(input))

            _device_synchronize(device)
            batch_time_m.update(time.time() - end)
            end = time.time()

            if is_primary(device_env) and (last_batch or batch_idx % cfg.misc.log_interval == 0):
                log_name = 'Test' + log_suffix
                metrics = {'loss': losses_m.avg} if is_ssl else evaluator.summary()
                summary = '  '.join(f'{name}: {value:.4f}' for name, value in metrics.items())
                _logger.info(
                    f'{log_name}: [{batch_idx:>4d}/{last_idx}]  '
                    f'Time: {batch_time_m.val:.3f} ({batch_time_m.avg:.3f})  {summary}'
                )

    if is_ssl:
        return OrderedDict(loss=losses_m.avg)
    return evaluator.compute(distributed=device_env.distributed)


def _device_synchronize(device: torch.device) -> None:
    """Synchronize device for accurate timing."""
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    elif device.type == 'npu':
        torch.npu.synchronize(device)


def _cast_input(input: Any, dtype: Optional[torch.dtype]) -> Any:
    """Cast prefetched input to the eval model dtype (e.g. float32 EMA of a half precision model).

    NaFlex dict batches only cast the float patches, coords / valid mask are left as is.
    """
    if dtype is None:
        return input
    if isinstance(input, dict):
        if input['patches'].dtype != dtype:
            input = {**input, 'patches': input['patches'].to(dtype=dtype)}
    elif input.dtype != dtype:
        input = input.to(dtype=dtype)
    return input


def validate_with_task(
        eval_task: 'EvalTask',
        loader: DataLoader,
        device_env: DeviceEnv,
        cfg: TrainConfig,
        log_suffix: str = '',
        model_dtype: Optional[torch.dtype] = None,
) -> Dict[str, float]:
    """Validation using EvalTask with full engine features.

    Uses the EvalTask pattern (reset → forward → compute_metrics) with
    full engine support for distributed training, timing, and logging.

    Args:
        eval_task: EvalTask instance from task.get_eval_task()
        loader: Evaluation data loader
        device_env: Device environment
        cfg: Training configuration
        log_suffix: Suffix for log messages (e.g., ' (EMA)')
        model_dtype: Dtype of the evaluated model when it differs from the training model dtype
            (e.g. a float32 EMA), input is cast to it. None uses ``device_env.model_dtype``.

    Returns:
        Final metrics dict from eval_task.compute_metrics()

    Example::

        eval_task = task.get_eval_task(use_ema=True)
        metrics = validate_with_task(eval_task, val_loader, device_env, cfg)
        print(f"Accuracy: {metrics['acc1']:.2f}%")
    """
    batch_time_m = AverageMeter()

    device = device_env.device
    input_dtype = model_dtype  # explicit eval model dtype, cast prefetched input to it
    model_dtype = model_dtype or device_env.model_dtype
    amp_autocast = device_env.amp_autocast

    eval_task.reset()
    eval_task.max_samples = evaluation_sample_limit(loader)

    end = time.time()
    last_idx = len(loader) - 1

    with torch.inference_mode():
        for batch_idx, (input, target) in enumerate(loader):
            last_batch = batch_idx == last_idx

            if not cfg.loader.prefetcher:
                input = input_to_device(input, device, model_dtype)
                target = target.to(device=device)
            else:
                input = _cast_input(input, input_dtype)

            if cfg.device.channels_last:
                input = input_channels_last(input)

            with amp_autocast():
                result = eval_task(input, target)

            # Synchronize for accurate timing
            _device_synchronize(device)

            batch_time_m.update(time.time() - end)
            end = time.time()

            # Log progress with running metrics
            if is_primary(device_env) and (last_batch or batch_idx % cfg.misc.log_interval == 0):
                log_name = 'Test' + log_suffix

                # Build log message from available running metrics
                log_parts = [f'{log_name}: [{batch_idx:>4d}/{last_idx}]']
                log_parts.append(f'Time: {batch_time_m.val:.3f} ({batch_time_m.avg:.3f})')

                # Include running metrics if available
                if 'acc1' in result:
                    log_parts.append(f"Acc@1: {result['acc1'].item():>7.3f}")
                if 'acc5' in result:
                    log_parts.append(f"Acc@5: {result['acc5'].item():>7.3f}")
                if 'num_samples' in result:
                    log_parts.append(f"Samples: {result['num_samples'].item()}")

                _logger.info('  '.join(log_parts))

    metrics = eval_task.compute_metrics()

    if device_env.distributed and is_primary(device_env):
        summary = '  '.join(f'{name}: {value:.4f}' for name, value in metrics.items())
        _logger.info(f'Test{log_suffix} (all ranks): {summary}')

    # Add backward-compatible aliases for metric names
    # (ClassificationEvalTask uses acc1/acc5, old validate() used top1/top5)
    if 'acc1' in metrics and 'top1' not in metrics:
        metrics['top1'] = metrics['acc1']
    if 'acc5' in metrics and 'top5' not in metrics:
        metrics['top5'] = metrics['acc5']

    return metrics


def _gather_features(
        features: torch.Tensor,
        device_env: DeviceEnv,
) -> torch.Tensor:
    """Gather features from all distributed ranks.

    Args:
        features: Local features tensor [N_local, D]
        device_env: Device environment with distributed info

    Returns:
        Gathered features [N_total, D] on all ranks
    """
    if not device_env.distributed:
        return features

    # Move to device for all_gather
    features = features.to(device_env.device)

    # Get world size
    world_size = device_env.world_size

    # Gather sizes from all ranks (features may have different counts per rank)
    local_size = torch.tensor([features.size(0)], device=device_env.device)
    all_sizes = [torch.zeros(1, device=device_env.device, dtype=torch.long) for _ in range(world_size)]
    torch.distributed.all_gather(all_sizes, local_size)
    all_sizes = [s.item() for s in all_sizes]
    max_size = max(all_sizes)

    # Pad features to max size for all_gather
    if features.size(0) < max_size:
        padding = torch.zeros(
            max_size - features.size(0),
            features.size(1),
            device=features.device,
            dtype=features.dtype,
        )
        features_padded = torch.cat([features, padding], dim=0)
    else:
        features_padded = features

    # All gather
    gathered = [torch.zeros_like(features_padded) for _ in range(world_size)]
    torch.distributed.all_gather(gathered, features_padded)

    # Remove padding and concatenate
    gathered_trimmed = [g[:s] for g, s in zip(gathered, all_sizes)]
    return torch.cat(gathered_trimmed, dim=0).cpu()


def validate_knn(
        eval_task: 'EvalTask',
        train_loader: DataLoader,
        val_loader: DataLoader,
        device_env: DeviceEnv,
        cfg: TrainConfig,
        log_suffix: str = '',
        model_dtype: Optional[torch.dtype] = None,
) -> Dict[str, float]:
    """KNN evaluation using train set as gallery, val set as queries.

    Two-pass evaluation:
    1. Extract features from training set to build the gallery
    2. Evaluate on validation set using KNN against the gallery

    Works with any EvalTask that has get_features() and set_gallery() methods
    (typically SSLEvalTask).

    Args:
        eval_task: EvalTask with KNN support (from task.get_eval_task())
        train_loader: DataLoader for gallery features (typically training set)
        val_loader: DataLoader for query features (validation set)
        device_env: Device environment
        cfg: Training configuration
        log_suffix: Suffix for log messages
        model_dtype: Dtype of the evaluated model when it differs from the training model dtype
            (e.g. a float32 EMA), input is cast to it. None uses ``device_env.model_dtype``.

    Returns:
        Dict with 'knn_acc' and other metrics from compute_metrics()

    Example::

        eval_task = task.get_eval_task(use_ema=True)
        metrics = validate_knn(
            eval_task, train_loader, val_loader, device_env, cfg
        )
        print(f"KNN accuracy: {metrics['knn_acc']:.2f}%")
    """
    device = device_env.device
    input_dtype = model_dtype  # explicit eval model dtype, cast prefetched input to it
    model_dtype = model_dtype or device_env.model_dtype
    amp_autocast = device_env.amp_autocast

    # === Pass 1: Extract gallery features from training set ===
    if is_primary(device_env):
        _logger.info(f'Extracting gallery features{log_suffix}...')

    eval_task.reset()
    eval_task.max_samples = evaluation_sample_limit(train_loader)

    with torch.inference_mode():
        for input, target in train_loader:
            if not cfg.loader.prefetcher:
                input = input_to_device(input, device, model_dtype)
                target = target.to(device=device)
            else:
                input = _cast_input(input, input_dtype)

            if cfg.device.channels_last:
                input = input_channels_last(input)

            with amp_autocast():
                eval_task(input, target)

    gallery_features, gallery_targets = eval_task.get_features()

    # Gather features from all distributed ranks
    if device_env.distributed:
        gallery_features = _gather_features(gallery_features, device_env)
        gallery_targets = _gather_features(gallery_targets.unsqueeze(1), device_env).squeeze(1).long()

    if is_primary(device_env):
        _logger.info(f'Gallery: {gallery_features.size(0)} samples{log_suffix}')

    # === Pass 2: Evaluate on validation set with gallery ===
    if is_primary(device_env):
        _logger.info(f'Evaluating KNN{log_suffix}...')

    eval_task.reset()
    eval_task.max_samples = evaluation_sample_limit(val_loader)
    eval_task.set_gallery(gallery_features, gallery_targets)

    with torch.inference_mode():
        for input, target in val_loader:
            if not cfg.loader.prefetcher:
                input = input_to_device(input, device, model_dtype)
                target = target.to(device=device)
            else:
                input = _cast_input(input, input_dtype)

            if cfg.device.channels_last:
                input = input_channels_last(input)

            with amp_autocast():
                eval_task(input, target)

    metrics = eval_task.compute_metrics()

    if is_primary(device_env):
        _logger.info(f"KNN accuracy{log_suffix}: {metrics.get('knn_acc', 0):.2f}%")

    return metrics
