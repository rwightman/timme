"""Shared compilation and distributed setup for the native trainers."""

import logging
from typing import Optional, Tuple

import torch

from timme.task import TrainingTask, load_task_ema_checkpoint

from .checkpoint import resume_training
from .config import TrainConfig
from .device import DeviceEnv
from .model import resolve_ema_dtype
from .optim import create_train_optimizer

_logger = logging.getLogger(__name__)


def prepare_training(
        task: TrainingTask,
        cfg: TrainConfig,
        device_env: DeviceEnv,
        batch_size: int,
        resume_path: str = '',
) -> Tuple[torch.optim.Optimizer, Optional[int]]:
    """Set up EMA, compilation, distributed training and optimizer state in dependency order."""
    strategy = cfg.model.torchcompile_strategy
    if strategy not in ('task', 'model', 'blocks'):
        raise ValueError(f'Unknown torchcompile_strategy: {strategy}')
    if cfg.ema.model_ema and not task.has_ema():
        task.setup_ema(
            decay=cfg.ema.model_ema_decay,
            warmup=cfg.ema.model_ema_warmup,
            device='cpu' if cfg.ema.model_ema_force_cpu else None,
            dtype=resolve_ema_dtype(cfg.ema, device_env.model_dtype),
            stochastic_rounding_seed=cfg.misc.seed,
        )

    compile_kwargs = dict(backend=cfg.model.torchcompile, mode=cfg.model.torchcompile_mode)
    if cfg.model.torchcompile_dynamic is not None:
        compile_kwargs['dynamic'] = cfg.model.torchcompile_dynamic

    if cfg.device.fsdp:
        if not device_env.distributed:
            raise ValueError('device.fsdp requires a distributed launch with torchrun.')
        if task.has_ema() and cfg.ema.model_ema_force_cpu:
            raise ValueError('FSDP2 requires EMA on the training device.')
        if cfg.model.torchcompile:
            _logger.info('FSDP2 uses per-block compilation.')
        task.prepare_fsdp(
            compile_kwargs=compile_kwargs if cfg.model.torchcompile else None,
            param_dtype=torch.bfloat16 if cfg.device.fsdp_dtype else None,
        )

    optimizer = create_train_optimizer(
        task.get_trainable_module(), cfg.optimizer, device_env,
        batch_size=batch_size, grad_accum_steps=cfg.model.grad_accum_steps,
    )
    resume_epoch = None
    if resume_path:
        resume_epoch = resume_training(task, optimizer, resume_path, device_env, no_resume_opt=cfg.model.no_resume_opt)
        if task.has_ema():
            load_task_ema_checkpoint(task, resume_path)

    if cfg.device.fsdp:
        return optimizer, resume_epoch

    if cfg.model.torchcompile:
        if strategy == 'blocks':
            task.compile_blocks(**compile_kwargs)
        elif strategy == 'model':
            task.get_trainable_module().compile(**compile_kwargs)
            if task.has_ema():
                task.get_trainable_module(ema=True).module.compile(**compile_kwargs)

    if device_env.distributed:
        # DDP syncs buffers by default. The explicit broadcast_buffers argument is deprecated in torch 2.16.
        ddp_kwargs = dict(broadcast_buffers=False) if cfg.device.no_ddp_bb else {}
        task.prepare_distributed(
            device_ids=None if device_env.device.type == 'cpu' else [device_env.device],
            gradient_as_bucket_view=True,
            **ddp_kwargs,
        )

    # Keep the existing task-specific compile paths after DDP wrapping.
    if cfg.model.torchcompile and strategy == 'task':
        task.compile(**compile_kwargs)
        if task.has_ema():
            task.compile_ema(**compile_kwargs)
    return optimizer, resume_epoch
