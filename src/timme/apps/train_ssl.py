#!/usr/bin/env python3
"""Self-supervised learning training script using timme.engine infrastructure.

A modern, modular training script for self-supervised learning methods including:
- NEPA (Next-Embedding Predictive Autoregression)
- LeJEPA (Lean Joint-Embedding Predictive Architecture)
- MAE and SimMIM masked pixel reconstruction
- iBOT masked patch and cross-view image distillation

CLI usage::

    # As a module
    python -m timme.apps.train_ssl --model.model vit_tiny_patch16_224 \\
        --ssl.ssl_method nepa \\
        --data.path /path/to/imagenet \\
        --scheduler.epochs 100

    # As installed script
    timme-train-ssl --model.model vit_tiny_patch16_224 --ssl.ssl_method nepa \\
        --data.path /path/to/imagenet

    # NEPA with pixel decoder
    python -m timme.apps.train_ssl --model.model vit_tiny_patch16_224 \\
        --ssl.ssl_method nepa \\
        --ssl.nepa_pixel_decoder true \\
        --ssl.nepa_pixel_mlp_layer swiglu \\
        --data.path /path/to/imagenet

    # LeJEPA training
    python -m timme.apps.train_ssl --model.model vit_small_patch16_224 \\
        --ssl.ssl_method lejepa \\
        --ssl.lejepa_lamb 0.02 \\
        --data.path /path/to/imagenet \\
        --scheduler.epochs 100

    # With config file
    python -m timme.apps.train_ssl -c configs/ssl/nepa_vit_large_patch14.yaml --data.path /path/to/data

Programmatic usage (for testing)::

    from timme.apps.train_ssl import train_ssl
    from timme.engine import TrainConfig, ModelConfig, TrainDataConfig, SSLConfig, SchedulerConfig

    cfg = TrainConfig(
        model=ModelConfig(model='vit_tiny_patch16_224'),
        data=TrainDataConfig(path='/path/to/data'),
        ssl=SSLConfig(ssl_method='nepa'),
        scheduler=SchedulerConfig(epochs=5),
    )
    best_loss = train_ssl(cfg)
"""

import logging
import os
from argparse import ArgumentParser as ConfigArgumentParser
from datetime import datetime
from typing import Optional

import torch
import torch.nn as nn
import yaml

from timm import utils
from timm.models import safe_model_name
from timme.data import PatchMaskGenerator
from timme.task import IBOTTask, LeJEPATask, MAETask, NEPATask, SimMIMTask, load_task_ema_checkpoint

from timme.engine import (
    TrainConfig,
    DeviceEnv,
    DataSourceConfig,
    setup_device,
    is_primary,
    check_naflex_config,
    check_run_config,
    create_train_model,
    create_train_loader,
    create_multiview_train_loader,
    create_eval_loader,
    create_train_optimizer,
    create_train_scheduler,
    train_one_epoch,
    validate_knn,
    setup_checkpoint_saver,
    resolve_end_epoch,
    resolve_resume_path,
    resume_training,
    save_config,
    get_output_dir,
    resolve_ema_dtype,
    set_loader_epoch,
    get_naflex_patch_size,
)

_logger = logging.getLogger('train_ssl')


def parse_args() -> TrainConfig:
    """Parse command line arguments into TrainConfig dataclass."""
    try:
        from simple_parsing import ArgumentGenerationMode, ArgumentParser, NestedMode
    except ImportError:
        raise ImportError(
            "simple-parsing is required for train_ssl. Install with: pip install simple-parsing"
        )

    config_parser = ConfigArgumentParser(add_help=False)
    config_parser.add_argument('-c', '--config', type=str, default='')
    config_args, _ = config_parser.parse_known_args()

    cfg_default = None
    if config_args.config:
        from simple_parsing.helpers.serialization import from_dict

        with open(config_args.config, 'r') as f:
            yaml_cfg = yaml.safe_load(f) or {}
        cfg_default = from_dict(TrainConfig, yaml_cfg, drop_extra_fields=True)

    parser = ArgumentParser(
        description='Self-Supervised Learning Training with timme.engine',
        add_help=True,
        argument_generation_mode=ArgumentGenerationMode.NESTED,
        nested_mode=NestedMode.WITHOUT_ROOT,
    )
    parser.add_argument(
        '-c',
        '--config',
        type=str,
        default='',
        help='YAML config file with default values',
    )
    parser.add_arguments(TrainConfig, dest='cfg', default=cfg_default)

    args = parser.parse_args()

    if args.config:
        _logger.info(f'Loaded config from: {args.config}')

    return args.cfg


def create_ssl_task(
        model: nn.Module,
        cfg: TrainConfig,
        device_env: DeviceEnv,
) -> nn.Module:
    """Create SSL training task from a timme encoder.

    Args:
        model: Bare timme ImageEncoder for SSL training.
        cfg: Training configuration.
        device_env: Device environment.

    Returns:
        SSL training task instance.

    Raises:
        ValueError: If ssl_method is not specified or unknown.
    """
    ssl_method = cfg.ssl.ssl_method
    task_kwargs = dict(device=device_env.device, dtype=device_env.model_dtype, verbose=is_primary(device_env))

    if ssl_method is None:
        raise ValueError(
            "SSL method must be specified with --ssl.ssl_method. Available methods: nepa, lejepa, mae, simmim, ibot"
        )

    if ssl_method == 'nepa':
        # Build pixel decoder config if enabled
        pixel_decoder_cfg = None
        if cfg.ssl.nepa_pixel_decoder:
            pixel_decoder_cfg = dict(
                hidden_dim=cfg.ssl.nepa_pixel_hidden_dim,
                depth=cfg.ssl.nepa_pixel_depth,
                mlp_layer=cfg.ssl.nepa_pixel_mlp_layer,
                drop_path_rate=cfg.ssl.nepa_pixel_drop_path,
                init_values=cfg.ssl.nepa_pixel_init_values,
            )

        task = NEPATask(
            model=model,
            shift=not cfg.ssl.nepa_no_shift,
            pixel_decoder_cfg=pixel_decoder_cfg,
            pixel_loss_weight=cfg.ssl.nepa_pixel_loss_weight,
            pixel_loss_type=cfg.ssl.nepa_pixel_loss_type,
            norm_pixel_target=not cfg.ssl.nepa_no_norm_pixel_target,
            prefix_bidirectional=cfg.ssl.nepa_prefix_bidirectional,
            eval_pool=cfg.ssl.nepa_eval_pool,
            eval_causal=not cfg.ssl.nepa_eval_bidirectional,
            **task_kwargs,
        )

        if is_primary(device_env):
            _logger.info(
                f'Created NEPATask: shift={not cfg.ssl.nepa_no_shift}, '
                f'prefix_bidirectional={cfg.ssl.nepa_prefix_bidirectional}, '
                f'pixel_decoder={cfg.ssl.nepa_pixel_decoder}'
            )

    elif ssl_method == 'lejepa':
        task = LeJEPATask(
            model=model,
            proj_dim=cfg.ssl.lejepa_proj_dim,
            proj_hidden=cfg.ssl.lejepa_proj_hidden,
            proj_layers=cfg.ssl.lejepa_proj_layers,
            lamb=cfg.ssl.lejepa_lamb,
            num_slices=cfg.ssl.lejepa_num_slices,
            num_knots=cfg.ssl.lejepa_num_knots,
            pool=cfg.ssl.lejepa_pool,
            sync_bn=device_env.distributed and cfg.device.sync_bn,
            seed=cfg.misc.seed,
            **task_kwargs,
        )

        if is_primary(device_env):
            _logger.info(
                f'Created LeJEPATask: proj_dim={cfg.ssl.lejepa_proj_dim}, lambda={cfg.ssl.lejepa_lamb}'
            )

    elif ssl_method == 'mae':
        task = MAETask(
            model,
            mask_ratio=cfg.ssl.mae_mask_ratio,
            decoder_dim=cfg.ssl.mae_decoder_dim,
            decoder_depth=cfg.ssl.mae_decoder_depth,
            decoder_heads=cfg.ssl.mae_decoder_heads,
            norm_pix_loss=cfg.ssl.mae_norm_pix_loss,
            **task_kwargs,
        )
    elif ssl_method == 'simmim':
        task = SimMIMTask(
            model,
            mask_ratio=cfg.ssl.simmim_mask_ratio,
            mask_patch_size=cfg.ssl.simmim_mask_patch_size,
            **task_kwargs,
        )
    elif ssl_method == 'ibot':
        if cfg.ema.model_ema_force_cpu:
            raise ValueError('The iBOT teacher must run on the training device.')
        task = IBOTTask(
            model,
            out_dim=cfg.ssl.ibot_out_dim,
            hidden_dim=cfg.ssl.ibot_hidden_dim,
            teacher_temp=cfg.ssl.ibot_teacher_temp,
            warmup_teacher_temp=cfg.ssl.ibot_warmup_teacher_temp,
            warmup_teacher_temp_epochs=cfg.ssl.ibot_warmup_teacher_temp_epochs,
            student_temp=cfg.ssl.ibot_student_temp,
            teacher_momentum=cfg.ssl.ibot_teacher_momentum,
            teacher_momentum_end=cfg.ssl.ibot_teacher_momentum_end,
            center_momentum=cfg.ssl.ibot_center_momentum,
            patch_weight=cfg.ssl.ibot_patch_weight,
            ema_dtype=resolve_ema_dtype(cfg.ema, device_env.model_dtype),
            seed=cfg.misc.seed,
            **task_kwargs,
        )
    else:
        raise ValueError(
            f"Unknown SSL method: {ssl_method}. Available methods: nepa, lejepa, mae, simmim, ibot"
        )

    return task


def _encoder_patch_size(model: nn.Module) -> Optional[int]:
    encoder = getattr(model, 'encoder', model)
    embeds = getattr(encoder, 'patch_embed', getattr(encoder, 'embeds', None))
    patch_size = getattr(embeds, 'patch_size', None)
    return patch_size[0] if isinstance(patch_size, (tuple, list)) else patch_size


def setup_wandb(cfg: TrainConfig, exp_name: str, device_env: DeviceEnv) -> None:
    """Initialize Weights & Biases logging if configured."""
    if not cfg.misc.log_wandb or not is_primary(device_env):
        return

    try:
        import wandb
        import dataclasses

        config_dict = dataclasses.asdict(cfg)

        wandb.init(
            project=cfg.misc.wandb_project or 'timm-ssl',
            name=exp_name,
            config=config_dict,
            tags=cfg.misc.wandb_tags + [cfg.ssl.ssl_method or 'ssl'],
            resume='must' if cfg.misc.wandb_resume_id else None,
            id=cfg.misc.wandb_resume_id if cfg.misc.wandb_resume_id else None,
        )
    except ImportError:
        _logger.warning('wandb not installed, skipping')


def train_ssl(cfg: TrainConfig) -> Optional[float]:
    """Run self-supervised learning training with the given configuration.

    This is the main training entrypoint that can be called directly with a
    TrainConfig for testing or programmatic use, bypassing CLI argument parsing.

    Args:
        cfg: Complete training configuration. Must have cfg.ssl.ssl_method set.

    Returns:
        Best loss value achieved during training, or None if no validation.

    Raises:
        ValueError: If cfg.ssl.ssl_method is not specified.

    Example::

        from timme.engine import TrainConfig, ModelConfig, TrainDataConfig, SSLConfig

        cfg = TrainConfig(
            model=ModelConfig(model='vit_small_patch16_224'),
            data=TrainDataConfig(path='/path/to/data'),
            ssl=SSLConfig(ssl_method='nepa'),
        )
        best_loss = train_ssl(cfg)
    """
    # Validate SSL method is specified
    if cfg.ssl.ssl_method is None:
        raise ValueError(
            "SSL method must be specified in cfg.ssl.ssl_method. Available methods: nepa, lejepa, mae, simmim, ibot"
        )

    # Setup device and distributed training
    check_naflex_config(cfg)
    check_run_config(cfg)
    device_env = setup_device(cfg.device, seed=cfg.misc.seed)

    if device_env.distributed:
        _logger.info(
            f'Training in distributed mode. '
            f'Process {device_env.rank}/{device_env.world_size}, '
            f'device {device_env.device}'
        )
    else:
        _logger.info(f'Training on single device: {device_env.device}')

    _logger.info(f'SSL method: {cfg.ssl.ssl_method}')

    ssl_method = cfg.ssl.ssl_method
    if ssl_method in ('mae', 'simmim', 'ibot') and cfg.naflex.naflex_loader:
        raise ValueError(f'{ssl_method} requires fixed-grid images. Disable naflex_loader.')
    if ssl_method in ('simmim', 'ibot'):
        cfg.model.model_kwargs.setdefault('mask_token', True)

    # Create a bare timme encoder for SSL. This is the key timme path:
    # tasks train representations directly, without a classifier wrapper/head.
    model, data_config = create_train_model(
        cfg.model,
        cfg.device,
        device_env,
        target='encoder',
    )

    # For SSL, we don't need num_classes from model but we need it for loader
    # (targets are still loaded but ignored by SSL tasks)
    num_classes = cfg.model.num_classes or 1000  # Default for ImageNet

    # Get patch size for NaFlex
    model_patch_size = get_naflex_patch_size(model) if cfg.naflex.naflex_loader else None

    # Create data loaders
    # Note: SSL doesn't use mixup/cutmix, set to disabled
    ssl_cfg = cfg
    # We could modify cfg here to disable mixup for SSL, but the task ignores targets anyway

    mixup_fn = None
    naflex_mode = False

    if ssl_method in ('lejepa', 'ibot'):
        mask_generator = None
        if ssl_method == 'ibot':
            if cfg.ssl.num_views < 2:
                raise ValueError('iBOT requires at least two global views.')
            lo, hi = cfg.ssl.ibot_mask_ratio
            if not (0 <= lo <= hi <= 1 and hi > 0 and 0 < cfg.ssl.ibot_mask_probability <= 1):
                raise ValueError('iBOT needs a valid mask ratio range and positive mask probability up to one.')
            mask_generator = PatchMaskGenerator(
                mask_ratio=cfg.ssl.ibot_mask_ratio,
                mask_probability=cfg.ssl.ibot_mask_probability,
            )
        if cfg.naflex.naflex_loader:
            raise ValueError('naflex_loader is not supported with lejepa, the multi-view loader is fixed resolution.')
        if cfg.ssl.num_local_views:
            encoder = getattr(model, 'encoder', model)
            if hasattr(encoder, 'patch_embed') and getattr(encoder, 'dynamic_img_size', True) is False:
                raise ValueError(
                    'Local crops are a different resolution than global views, the encoder must be created with '
                    'dynamic_img_size=True (model.model_kwargs: {dynamic_img_size: true} in a -c config).'
                )
        # Multi-view methods need a multi-crop loader of global (+ local) views
        # Disable prefetcher for multi-view (not compatible)
        _logger.info(
            f'Creating multi-view loader for {ssl_method} with {cfg.ssl.num_views} global, '
            f'{cfg.ssl.num_local_views} local views'
        )
        cfg.loader.prefetcher = False
        loader_train = create_multiview_train_loader(
            ssl_cfg,
            data_config,
            device_env,
            num_views=cfg.ssl.num_views,
            num_local_views=cfg.ssl.num_local_views,
            patch_size=_encoder_patch_size(model),
            mask_generator=mask_generator,
        )
    else:
        if ssl_method == 'nepa' and cfg.naflex.naflex_loader:
            raise ValueError('naflex_loader is not supported with nepa, it requires fixed grid image batches.')
        # Single-view methods (NEPA, etc.) use standard loader
        _logger.info(f'Creating standard loader for {ssl_method}')
        loader_train, mixup_fn, naflex_mode = create_train_loader(
            ssl_cfg,
            data_config,
            device_env,
            num_classes=num_classes,
            model_patch_size=model_patch_size,
        )

    # Create evaluation loaders for feature-based metrics (knn, retrieval, etc.)
    # Both use eval transforms (no augmentation) - single view only
    # ref = reference set (typically train), probe = query set (typically val)
    loader_eval_ref = None
    loader_eval_probe = None
    if cfg.ssl.ssl_eval_metric != 'loss':
        ref_split = cfg.ssl.eval_data.ref.split or 'train'
        probe_split = cfg.ssl.eval_data.probe.split or 'validation'
        _logger.info(
            f'Creating {cfg.ssl.ssl_eval_metric} evaluation loaders (ref: {ref_split}, probe: {probe_split})'
        )
        eval_fallback = DataSourceConfig(
            type=cfg.ssl.eval_data.type or None,
            path=cfg.ssl.eval_data.path,
        )
        loader_eval_ref = create_eval_loader(
            ssl_cfg,
            data_config,
            device_env,
            model_patch_size=model_patch_size,
            source=cfg.ssl.eval_data.ref,
            fallback_source=eval_fallback,
        )
        loader_eval_probe = create_eval_loader(
            ssl_cfg,
            data_config,
            device_env,
            model_patch_size=model_patch_size,
            source=cfg.ssl.eval_data.probe,
            fallback_source=eval_fallback,
        )

    # Create SSL training task
    task = create_ssl_task(model, cfg, device_env)

    # Setup task-internal EMA (must be before DDP)
    ema_dtype = resolve_ema_dtype(cfg.ema, device_env.model_dtype)
    if cfg.ema.model_ema and not task.has_ema():
        ema_device = 'cpu' if cfg.ema.model_ema_force_cpu else None
        task.setup_ema(
            decay=cfg.ema.model_ema_decay,
            warmup=cfg.ema.model_ema_warmup,
            device=ema_device,
            dtype=ema_dtype,
            stochastic_rounding_seed=cfg.misc.seed,
        )

    # Create optimizer after task construction so projectors/decoders are included.
    optimizer = create_train_optimizer(
        task.get_trainable_module(),
        cfg.optimizer,
        device_env,
        batch_size=cfg.loader.batch_size,
        grad_accum_steps=cfg.model.grad_accum_steps,
    )

    # Resume task checkpoint before compile / DDP wrapping.
    resume_path = resolve_resume_path(cfg)
    resume_epoch = None
    if resume_path:
        resume_epoch = resume_training(
            task,
            optimizer,
            resume_path,
            device_env,
            no_resume_opt=cfg.model.no_resume_opt,
        )
        if task.has_ema():
            load_task_ema_checkpoint(task, resume_path)

    # Prepare for distributed training
    if device_env.distributed:
        task.prepare_distributed(device_ids=[device_env.device], broadcast_buffers=not cfg.device.no_ddp_bb)

    # Compile after DDP wrapping so Dynamo can see distributed wrapper boundaries.
    if cfg.model.torchcompile:
        if cfg.model.grad_checkpointing and device_env.distributed:
            try:
                from torch import _dynamo

                _dynamo.config.optimize_ddp = False
                if is_primary(device_env):
                    _logger.info('Disabled DDP Dynamo optimizer for gradient checkpointing.')
            except (ImportError, AttributeError):
                pass
        task.compile(
            backend=cfg.model.torchcompile,
            mode=cfg.model.torchcompile_mode,
        )
        if task.has_ema():
            task.compile_ema(
                backend=cfg.model.torchcompile,
                mode=cfg.model.torchcompile_mode,
            )

    # Setup output directory and checkpoint saver
    output_dir = None
    saver = None
    # Checkpoints are ranked by one metric for the whole run so the saver history stays comparable. With KNN eval,
    # rank by KNN accuracy (higher is better), epochs without a KNN eval are kept as unranked checkpoints. Otherwise
    # rank by training loss (lower is better for most SSL objectives).
    rank_by_knn = cfg.ssl.ssl_eval_metric == 'knn' and loader_eval_ref is not None and loader_eval_probe is not None
    eval_metric = 'knn_acc' if rank_by_knn else 'loss'
    # Epochs without a KNN eval still write the KNN columns (empty) so summary.csv rows stay aligned with its header
    empty_eval_metrics = dict.fromkeys(('eval_samples', 'knn_acc'), '') if rank_by_knn else None
    decreasing_metric = not rank_by_knn

    if is_primary(device_env):
        exp_name = cfg.misc.experiment or '-'.join([
            datetime.now().strftime('%Y%m%d-%H%M%S'),
            cfg.ssl.ssl_method or 'ssl',
            safe_model_name(cfg.model.model),
            str(data_config['input_size'][-1]),
        ])
        output_dir = get_output_dir(cfg.misc.output, exp_name)

        saver = setup_checkpoint_saver(
            task,
            optimizer,
            cfg,
            output_dir,
            device_env,
            decreasing_metric=decreasing_metric,
            resume_path=resume_path,
        )

        # Save config
        save_config(cfg, output_dir)

        # Setup wandb
        setup_wandb(cfg, exp_name, device_env)

    # Create scheduler
    updates_per_epoch = (len(loader_train) + cfg.model.grad_accum_steps - 1) // cfg.model.grad_accum_steps
    lr_scheduler, num_epochs = create_train_scheduler(
        optimizer,
        cfg.scheduler,
        updates_per_epoch,
        device_env,
    )

    # Determine start epoch
    start_epoch = cfg.scheduler.start_epoch
    if start_epoch is None:
        start_epoch = resume_epoch if resume_epoch is not None else 0

    if lr_scheduler is not None and start_epoch > 0:
        lr_scheduler.step_update(start_epoch * updates_per_epoch)
    end_epoch = resolve_end_epoch(cfg.scheduler.stop_epoch, start_epoch, num_epochs)
    if end_epoch != num_epochs and is_primary(device_env):
        _logger.info(f'Stopping after {end_epoch} of {num_epochs} scheduled epochs.')

    if output_dir is not None:
        # A resumed run re-logs from start_epoch, a fresh run into an existing dir starts a new summary
        utils.trim_summary(os.path.join(output_dir, 'summary.csv'), start_epoch)

    # Training loop, best tracking carries over from the saver when resuming in place
    best_metric = saver.best_metric if saver is not None else None
    best_epoch = saver.best_epoch if saver is not None else None

    try:
        for epoch in range(start_epoch, end_epoch):
            set_loader_epoch(loader_train, epoch)
            if isinstance(task, IBOTTask):
                task.set_epoch(epoch, num_epochs, updates_per_epoch)

            # Train one epoch
            # Note: SSL tasks ignore targets
            train_metrics = train_one_epoch(
                epoch=epoch,
                task=task,
                loader=loader_train,
                optimizer=optimizer,
                device_env=device_env,
                cfg=cfg,
                lr_scheduler=lr_scheduler,
                mixup_fn=None,  # SSL doesn't use mixup
                saver=saver,
                output_dir=output_dir,
                num_updates_total=num_epochs * updates_per_epoch,
                naflex_mode=naflex_mode,
            )

            # Distribute batch norm stats
            if device_env.distributed and cfg.device.dist_bn in ('broadcast', 'reduce'):
                utils.distribute_bn(
                    task.get_trainable_module(),
                    device_env.world_size,
                    cfg.device.dist_bn == 'reduce',
                )

            # Validation / Checkpointing
            epoch_p_1 = epoch + 1
            save_milestone = epoch_p_1 in cfg.misc.save_epochs
            if epoch_p_1 % cfg.misc.val_interval != 0 and epoch_p_1 != end_epoch and not save_milestone:
                continue

            # For SSL, use training loss as the epoch metric (eval loss isn't useful)
            # Only run feature-based eval (knn, retrieval, etc.) if configured
            eval_metrics = None
            latest_metric = None if rank_by_knn else train_metrics['loss']

            # Check if this is a feature-based eval epoch
            run_feature_eval = (
                cfg.ssl.ssl_eval_metric != 'loss'
                and loader_eval_ref is not None
                and loader_eval_probe is not None
                and epoch_p_1 % cfg.ssl.ssl_eval_interval == 0
            )

            if run_feature_eval:
                # Distribute EMA batch norm stats before evaluation
                if task.has_ema() and not cfg.ema.model_ema_force_cpu:
                    if device_env.distributed and cfg.device.dist_bn in ('broadcast', 'reduce'):
                        utils.distribute_bn(
                            task.get_trainable_module(ema=True),
                            device_env.world_size,
                            cfg.device.dist_bn == 'reduce',
                        )

                eval_task = task.get_eval_task(use_ema=True)

                # Apply KNN config params if the eval_task supports them
                if hasattr(eval_task, 'knn_k'):
                    eval_task.knn_k = cfg.ssl.knn_k
                    eval_task.knn_temperature = cfg.ssl.knn_temperature

                if cfg.ssl.ssl_eval_metric == 'knn':
                    # KNN evaluation
                    eval_metrics = validate_knn(
                        eval_task,
                        loader_eval_ref,
                        loader_eval_probe,
                        device_env,
                        cfg,
                        model_dtype=ema_dtype if task.has_ema() else None,
                    )
                    latest_metric = eval_metrics.get('knn_acc', 0.0)

                    if is_primary(device_env):
                        _logger.info(f'KNN accuracy: {latest_metric:.2f}%')
                else:
                    # Future: retrieval, prototype, etc.
                    _logger.warning(f'Eval metric {cfg.ssl.ssl_eval_metric} not yet implemented')

            # Update summary
            if output_dir is not None:
                lrs = [pg['lr'] for pg in optimizer.param_groups]
                utils.update_summary(
                    epoch,
                    train_metrics,
                    eval_metrics if eval_metrics is not None else empty_eval_metrics,
                    filename=os.path.join(output_dir, 'summary.csv'),
                    lr=sum(lrs) / len(lrs),
                    log_wandb=cfg.misc.log_wandb,
                )

            # Save checkpoint
            if saver is not None:
                best_metric, best_epoch = saver.save_checkpoint(epoch, metric=latest_metric)
                if save_milestone:
                    saver.save_milestone(epoch_p_1)

    except KeyboardInterrupt:
        _logger.info('Training interrupted by user')

    # Cleanup
    if device_env.distributed:
        torch.distributed.destroy_process_group()

    if best_metric is not None:
        _logger.info(f'*** Best {eval_metric}: {best_metric} (epoch {best_epoch})')

    # Reminder about evaluation
    if is_primary(device_env):
        _logger.info(
            '\nSSL training complete. To evaluate representations, use:\n'
            '  - k-NN evaluation: python -m timme.apps.eval_knn --checkpoint <path>\n'
            '  - Linear probe: (coming soon)\n'
        )

    return best_metric


def main():
    """CLI entrypoint for SSL training.

    Parses command line arguments and calls train_ssl().
    """
    utils.setup_default_logging()
    cfg = parse_args()

    # Handle the error case gracefully for CLI
    if cfg.ssl.ssl_method is None:
        _logger.error(
            "SSL method must be specified. Use --ssl.ssl_method with nepa, lejepa, mae, simmim or ibot"
        )
        return

    train_ssl(cfg)


if __name__ == '__main__':
    main()
