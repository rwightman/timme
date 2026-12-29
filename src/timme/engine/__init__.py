"""timme.engine - Training infrastructure for PyTorch Image Models.

This module provides modular, reusable components for training image models,
including configuration dataclasses, device setup, data loading, optimizer
creation, and training/validation loops.

Example usage::

    from simple_parsing import ArgumentParser
    from timme.engine import (
        TrainConfig,
        setup_device,
        create_train_model,
        create_train_loader,
        create_train_optimizer,
        train_one_epoch,
        validate,
    )

    # Parse config
    parser = ArgumentParser()
    parser.add_arguments(TrainConfig, dest='cfg')
    args = parser.parse_args()
    cfg = args.cfg

    # Setup
    device_env = setup_device(cfg.device)
    model, data_config = create_train_model(cfg.model, cfg.device, device_env)
    loader_train, mixup_fn, _ = create_train_loader(cfg, data_config, device_env, num_classes)
    optimizer = create_train_optimizer(model, cfg.optimizer, device_env, cfg.loader.batch_size)

    # Train
    for epoch in range(num_epochs):
        train_metrics = train_one_epoch(epoch, task, loader_train, optimizer, device_env, cfg)
"""

# Configuration dataclasses
from .config import (
    AugmentConfig,
    DataConfig,
    DataSourceConfig,
    DeviceConfig,
    DistillationConfig,
    EMAConfig,
    LoaderConfig,
    LossConfig,
    MiscConfig,
    MixupConfig,
    ModelConfig,
    NaFlexConfig,
    OptimizerConfig,
    ProbeDataConfig,
    SchedulerConfig,
    SSLConfig,
    TrainConfig,
    TrainDataConfig,
)

# Device and distributed setup
from .device import (
    DeviceEnv,
    device_synchronize,
    input_batch_size,
    input_channels_last,
    input_to_device,
    is_primary,
    setup_device,
    synchronize,
)

# Model creation and EMA
from .model import (
    create_train_model,
    get_model_num_classes,
    get_naflex_patch_size,
    resolve_ema_dtype,
    setup_model_ema,
)

# Data loading
from .data import (
    check_naflex_config,
    create_eval_dataset,
    create_eval_loader,
    create_multiview_eval_loader,
    create_multiview_train_loader,
    create_train_dataset,
    create_train_loader,
    get_num_classes_from_dataset,
    set_loader_epoch,
)

# Task and loss resolution
from .loss import (
    check_task_config,
    create_loss_kwargs,
    create_train_loss,
    is_multi_label,
    resolve_eval_metric,
    resolve_smoothing,
)

# Optimizer and scheduler
from .optim import (
    create_train_optimizer,
    create_train_scheduler,
    get_optimizer_lr,
    scheduled_epochs,
)

# Training loop
from .train import train_one_epoch

# Validation loop
from .validate import validate, validate_with_task, validate_knn

# Checkpoint management
from .checkpoint import (
    check_run_config,
    get_output_dir,
    load_pretrained,
    resolve_end_epoch,
    resolve_resume_path,
    resume_training,
    save_config,
    setup_checkpoint_saver,
)

from .parallel import prepare_training

__all__ = [
    # Configs
    'AugmentConfig',
    'DataConfig',
    'DataSourceConfig',
    'DeviceConfig',
    'DistillationConfig',
    'EMAConfig',
    'LoaderConfig',
    'LossConfig',
    'MiscConfig',
    'MixupConfig',
    'ModelConfig',
    'NaFlexConfig',
    'OptimizerConfig',
    'ProbeDataConfig',
    'SchedulerConfig',
    'SSLConfig',
    'TrainConfig',
    'TrainDataConfig',
    # Device
    'DeviceEnv',
    'setup_device',
    'is_primary',
    'input_batch_size',
    'input_channels_last',
    'input_to_device',
    'synchronize',
    'device_synchronize',
    # Model
    'create_train_model',
    'setup_model_ema',
    'resolve_ema_dtype',
    'get_model_num_classes',
    'get_naflex_patch_size',
    # Data
    'check_naflex_config',
    'create_train_dataset',
    'create_eval_dataset',
    'create_train_loader',
    'create_multiview_train_loader',
    'create_eval_loader',
    'create_multiview_eval_loader',
    'get_num_classes_from_dataset',
    'set_loader_epoch',
    # Task / loss
    'check_task_config',
    'create_loss_kwargs',
    'create_train_loss',
    'is_multi_label',
    'resolve_eval_metric',
    'resolve_smoothing',
    # Optimizer
    'create_train_optimizer',
    'create_train_scheduler',
    'get_optimizer_lr',
    'scheduled_epochs',
    # Training
    'prepare_training',
    'train_one_epoch',
    # Validation
    'validate',
    'validate_with_task',
    'validate_knn',
    # Checkpoint
    'setup_checkpoint_saver',
    'check_run_config',
    'resolve_resume_path',
    'resolve_end_epoch',
    'resume_training',
    'load_pretrained',
    'save_config',
    'get_output_dir',
]
