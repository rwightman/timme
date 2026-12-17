"""Data loading utilities for timme engine.

Provides functions for creating datasets and data loaders with
augmentation pipelines for training and evaluation.
"""

import logging
from typing import Any, Callable, Dict, Optional, Tuple

import torch
from torch.utils.data import DataLoader

from timme.data import (
    AugMixDataset,
    FastCollateMixup,
    Mixup,
    MultiCropCollator,
    MultiCropTransform,
    MultiLabelTarget,
    MultiViewCollator,
    MultiViewTransform,
    create_dataset,
    create_loader,
    create_transform,
)

from .config import (
    DataSourceConfig,
    TrainConfig,
    TrainDataConfig,
)
from .device import DeviceEnv, is_primary
from .loss import is_multi_label, resolve_smoothing


def resolve_data_source(
        source: DataSourceConfig,
        parent_defaults: TrainDataConfig,
        fallback_defaults: Optional[TrainDataConfig] = None,
) -> Tuple[str, Optional[str], Optional[str], Optional[int]]:
    """Resolve dataset source with fallbacks.

    Resolves type, path, split, and num_samples from a DataSourceConfig,
    falling back to parent defaults and optionally a secondary fallback.

    Args:
        source: The DataSourceConfig to resolve.
        parent_defaults: Parent config providing default type/path (e.g., TrainDataConfig).
        fallback_defaults: Optional secondary fallback (e.g., TrainDataConfig for ProbeDataConfig).

    Returns:
        Tuple of (type, path, split, num_samples).
    """
    # Resolve type: source > parent > fallback > 'folder'
    type_ = source.type
    if not type_:
        type_ = parent_defaults.type if hasattr(parent_defaults, 'type') else ''
    if not type_ and fallback_defaults:
        type_ = fallback_defaults.type
    if not type_:
        type_ = 'folder'

    # Resolve path: source > parent > fallback
    path = source.path
    if path is None:
        path = parent_defaults.path if hasattr(parent_defaults, 'path') else None
    if path is None and fallback_defaults:
        path = fallback_defaults.path

    # Split is required, no fallback
    split = source.split

    # num_samples is optional, no fallback
    num_samples = source.num_samples

    return type_, path, split, num_samples


_logger = logging.getLogger(__name__)

# Try to import NaFlex components
try:
    from timm.data import NaFlexMixup, create_naflex_loader

    HAS_NAFLEX = True
except ImportError:
    HAS_NAFLEX = False


def _target_kwargs(cfg: TrainConfig) -> Dict[str, Any]:
    """Dataset target options, multi-label targets are converted to dense multi-hot float vectors."""
    target_transform = None
    if is_multi_label(cfg):
        target_transform = MultiLabelTarget(cfg.model.num_classes, dense=cfg.data.target_format == 'multihot')
    return dict(target_format=cfg.data.target_format, target_transform=target_transform)


def create_train_dataset(
        cfg: TrainConfig,
        data_config: Dict[str, Any],
) -> Any:
    """Create training dataset.

    Args:
        cfg: Training configuration.
        data_config: Data configuration from model (input_size, etc.).

    Returns:
        Training dataset instance.
    """
    # Resolve data source (type, path, split, num_samples)
    type_, path, split, num_samples = resolve_data_source(cfg.data.train, cfg.data)

    # Resolve input image mode
    if cfg.data.input_img_mode is None:
        input_img_mode = 'RGB' if data_config['input_size'][0] == 3 else 'L'
    else:
        input_img_mode = cfg.data.input_img_mode

    dataset = create_dataset(
        type_,
        root=path,
        split=split,
        is_training=True,
        class_map=cfg.data.class_map,
        download=cfg.data.download,
        batch_size=cfg.loader.batch_size,
        seed=cfg.misc.seed,
        repeats=cfg.scheduler.epoch_repeats,
        input_img_mode=input_img_mode,
        input_key=cfg.data.input_key,
        target_key=cfg.data.target_key,
        num_samples=num_samples,
        trust_remote_code=cfg.data.trust_remote_code,
        **_target_kwargs(cfg),
    )

    return dataset


def create_eval_dataset(
        cfg: TrainConfig,
        data_config: Dict[str, Any],
        source: Optional[DataSourceConfig] = None,
        fallback_source: Optional[DataSourceConfig] = None,
) -> Optional[Any]:
    """Create evaluation dataset.

    Args:
        cfg: Training configuration.
        data_config: Data configuration from model (input_size, etc.).
        source: DataSourceConfig specifying the dataset source. If None, uses cfg.data.val.
        fallback_source: Optional fallback DataSourceConfig for inheriting type/path.

    Returns:
        Evaluation dataset instance, or None if no split specified.
    """
    # Default to val source if not provided
    if source is None:
        source = cfg.data.val

    # Build a pseudo-parent for resolution if we have a fallback
    if fallback_source is not None:
        # Create a temporary parent that merges fallback with cfg.data
        class _FallbackParent:
            def __init__(self, fallback: DataSourceConfig, data_cfg: TrainDataConfig):
                self.type = fallback.type or data_cfg.type
                self.path = fallback.path if fallback.path is not None else data_cfg.path

        parent = _FallbackParent(fallback_source, cfg.data)
    else:
        parent = cfg.data

    # Resolve data source
    type_, path, split, num_samples = resolve_data_source(source, parent)

    # Check if we have a valid split
    if not split:
        return None

    # Resolve input image mode
    if cfg.data.input_img_mode is None:
        input_img_mode = 'RGB' if data_config['input_size'][0] == 3 else 'L'
    else:
        input_img_mode = cfg.data.input_img_mode

    dataset = create_dataset(
        type_,
        root=path,
        split=split,
        is_training=False,
        class_map=cfg.data.class_map,
        download=cfg.data.download,
        batch_size=cfg.loader.batch_size,
        input_img_mode=input_img_mode,
        input_key=cfg.data.input_key,
        target_key=cfg.data.target_key,
        num_samples=num_samples,
        trust_remote_code=cfg.data.trust_remote_code,
        **_target_kwargs(cfg),
    )

    return dataset


def check_naflex_config(cfg: TrainConfig) -> None:
    """Reject loader / device options that are incompatible with the NaFlex loader.

    NaFlex batches are dicts of patch tensors, so they require the prefetcher (device transfer) and have no
    channels-last layout.

    Raises:
        ValueError: If an incompatible option is combined with ``naflex.naflex_loader``.
    """
    if not cfg.naflex.naflex_loader:
        return
    if not cfg.loader.prefetcher:
        raise ValueError('naflex_loader requires the prefetcher, prefetcher=False is not supported.')
    if cfg.device.channels_last:
        raise ValueError('channels_last does not apply to naflex_loader patch sequences.')


def set_loader_epoch(loader: Any, epoch: int) -> None:
    """Set the epoch on a train loader's dataset and sampler, for shuffling and per-epoch schedules.

    A batch sampler with a schedule (scheduled / progressive resolution) takes precedence over the sampler.
    """
    if hasattr(loader.dataset, 'set_epoch'):
        loader.dataset.set_epoch(epoch)
    if hasattr(loader.batch_sampler, 'set_epoch'):
        loader.batch_sampler.set_epoch(epoch)
    elif hasattr(loader.sampler, 'set_epoch'):
        loader.sampler.set_epoch(epoch)


def create_train_loader(
        cfg: TrainConfig,
        data_config: Dict[str, Any],
        device_env: DeviceEnv,
        num_classes: int,
        model_patch_size: Optional[Tuple[int, int]] = None,
) -> Tuple[DataLoader, Optional[Callable], bool]:
    """Create training data loader with augmentation pipeline.

    This function handles:
    - Standard or NaFlex loader creation
    - Augmentation configuration
    - Mixup/CutMix setup
    - Distributed data loading

    Args:
        cfg: Training configuration.
        data_config: Data configuration from model (input_size, mean, std, etc.).
        device_env: Device environment.
        num_classes: Number of output classes (for mixup).
        model_patch_size: Model's patch size for NaFlex loader.

    Returns:
        Tuple of (loader, mixup_fn, naflex_mode) where:
        - loader: DataLoader instance
        - mixup_fn: Mixup/CutMix function (only for non-prefetcher mode)
        - naflex_mode: Whether NaFlex loader is being used

    Example::

        loader_train, mixup_fn, naflex_mode = create_train_loader(
            cfg, data_config, device_env, num_classes=1000
        )
    """
    # Create dataset
    dataset_train = create_train_dataset(cfg, data_config)

    # Resolve train interpolation
    train_interpolation = cfg.augment.train_interpolation
    if cfg.augment.no_aug or not train_interpolation:
        train_interpolation = data_config['interpolation']

    # Common loader kwargs
    common_loader_kwargs = dict(
        mean=data_config['mean'],
        std=data_config['std'],
        pin_memory=cfg.loader.pin_mem,
        img_dtype=device_env.model_dtype or torch.float32,
        device=device_env.device,
        distributed=device_env.distributed,
        use_prefetcher=cfg.loader.prefetcher,
    )

    # Augmentation splits
    num_aug_splits = cfg.augment.aug_splits if cfg.augment.aug_splits > 1 else 0

    # Training loader kwargs
    train_loader_kwargs = dict(
        batch_size=cfg.loader.batch_size,
        is_training=True,
        no_aug=cfg.augment.no_aug,
        re_prob=cfg.augment.reprob,
        re_mode=cfg.augment.remode,
        re_count=cfg.augment.recount,
        re_split=cfg.augment.resplit,
        train_crop_mode=cfg.augment.train_crop_mode,
        scale=cfg.augment.scale,
        ratio=cfg.augment.ratio,
        hflip=cfg.augment.hflip,
        vflip=cfg.augment.vflip,
        color_jitter=cfg.augment.color_jitter,
        color_jitter_prob=cfg.augment.color_jitter_prob,
        grayscale_prob=cfg.augment.grayscale_prob,
        gaussian_blur_prob=cfg.augment.gaussian_blur_prob,
        auto_augment=cfg.augment.auto_augment,
        num_aug_repeats=cfg.augment.aug_repeats,
        num_aug_splits=num_aug_splits,
        interpolation=train_interpolation,
        num_workers=cfg.loader.workers,
        worker_seeding=cfg.loader.worker_seeding,
    )

    # Mixup/CutMix setup
    mixup_fn = None
    mixup_active = cfg.mixup.mixup > 0 or cfg.mixup.cutmix > 0 or cfg.mixup.cutmix_minmax is not None

    mixup_args = {}
    if mixup_active:
        mixup_args = dict(
            mixup_alpha=cfg.mixup.mixup,
            cutmix_alpha=cfg.mixup.cutmix,
            cutmix_minmax=cfg.mixup.cutmix_minmax,
            prob=cfg.mixup.mixup_prob,
            switch_prob=cfg.mixup.mixup_switch_prob,
            mode=cfg.mixup.mixup_mode,
            label_smoothing=resolve_smoothing(cfg),
            num_classes=num_classes,
            multi_label=is_multi_label(cfg),
        )

    naflex_mode = False
    scheduled_size = cfg.loader.train_img_sizes is not None

    if cfg.naflex.naflex_loader:
        assert not scheduled_size, 'loader.train_img_sizes is not supported with the NaFlex loader'
        assert HAS_NAFLEX, 'NaFlex loader not available'
        if is_primary(device_env):
            _logger.info('Using NaFlex loader')

        assert num_aug_splits <= 1, 'Augmentation splits not supported in NaFlex mode'

        naflex_mixup_fn = None
        if mixup_active:
            naflex_mixup_args = mixup_args.copy()
            naflex_mixup_args.pop('mode')  # not supported
            naflex_mixup_args.pop('cutmix_minmax')  # not supported
            naflex_mixup_fn = NaFlexMixup(**naflex_mixup_args)

        # Resolve patch size
        if model_patch_size is None:
            model_patch_size = (16, 16)
            if is_primary(device_env):
                _logger.warning(
                    f'Could not determine model patch size, using default: {model_patch_size}'
                )

        # Configure patch sizes
        patch_loader_kwargs = {}
        if cfg.naflex.naflex_patch_sizes:
            patch_loader_kwargs['patch_size_choices'] = cfg.naflex.naflex_patch_sizes
            if cfg.naflex.naflex_patch_size_probs:
                patch_loader_kwargs['patch_size_choice_probs'] = cfg.naflex.naflex_patch_size_probs
            if is_primary(device_env):
                _logger.info(f'Using variable patch sizes: {cfg.naflex.naflex_patch_sizes}')
        else:
            patch_loader_kwargs['patch_size'] = model_patch_size
            if is_primary(device_env):
                _logger.info(f'Using model patch size: {model_patch_size}')

        naflex_mode = True
        loader = create_naflex_loader(
            dataset=dataset_train,
            train_seq_lens=cfg.naflex.naflex_train_seq_lens,
            mixup_fn=naflex_mixup_fn,
            rank=device_env.rank,
            world_size=device_env.world_size,
            **patch_loader_kwargs,
            **common_loader_kwargs,
            **train_loader_kwargs,
        )
    else:
        # Standard loader with mixup
        collate_fn = None
        if mixup_active:
            if cfg.loader.prefetcher:
                assert not num_aug_splits, 'Collate conflict: cannot use prefetcher mixup with aug splits'
                collate_fn = FastCollateMixup(**mixup_args)
            else:
                mixup_fn = Mixup(**mixup_args)

        # Wrap dataset in AugMix helper if using splits
        if num_aug_splits > 1:
            dataset_train = AugMixDataset(dataset_train, num_splits=num_aug_splits)

        progressive = cfg.loader.train_size_schedule == 'progressive'
        loader = create_loader(
            dataset_train,
            input_size=data_config['input_size'],
            input_size_choices=cfg.loader.train_img_sizes,
            batch_size_choices=cfg.loader.train_batch_sizes,
            batch_choice_weights=cfg.loader.train_size_probs,
            batch_choice_seed=cfg.misc.seed,
            batch_choice_schedule=cfg.loader.train_size_schedule,
            batch_schedule_epochs=cfg.scheduler.epochs if progressive else None,
            batch_schedule_spread=cfg.loader.train_size_schedule_spread,
            batch_schedule_random_mix=cfg.loader.train_size_random_mix,
            num_batches=cfg.loader.train_batches_per_epoch,
            collate_fn=collate_fn,
            use_multi_epochs_loader=cfg.loader.use_multi_epochs_loader,
            **common_loader_kwargs,
            **train_loader_kwargs,
        )
        if scheduled_size and is_primary(device_env):
            sampler = loader.batch_sampler
            _logger.info(
                f'Using scheduled training resolutions {cfg.loader.train_img_sizes} with batch sizes '
                f'{sampler.batch_sizes}, {len(sampler)} batches/epoch at policy-average batch size '
                f'{sampler.average_batch_size:.2f}.'
            )

    return loader, mixup_fn, naflex_mode


def create_eval_loader(
        cfg: TrainConfig,
        data_config: Dict[str, Any],
        device_env: DeviceEnv,
        model_patch_size: Optional[Tuple[int, int]] = None,
        source: Optional[DataSourceConfig] = None,
        fallback_source: Optional[DataSourceConfig] = None,
) -> Optional[DataLoader]:
    """Create evaluation data loader.

    Args:
        cfg: Training configuration.
        data_config: Data configuration from model.
        device_env: Device environment.
        model_patch_size: Model's patch size for NaFlex loader.
        source: DataSourceConfig specifying the dataset source. If None, uses cfg.data.val.
        fallback_source: Optional fallback DataSourceConfig for inheriting type/path.

    Returns:
        DataLoader instance, or None if no split specified.
    """
    # Create dataset
    dataset_eval = create_eval_dataset(cfg, data_config, source=source, fallback_source=fallback_source)
    if dataset_eval is None:
        return None

    # Resolve the type for worker adjustment
    if source is None:
        source = cfg.data.val
    type_, _, _, _ = resolve_data_source(source, cfg.data)

    # Common loader kwargs
    common_loader_kwargs = dict(
        mean=data_config['mean'],
        std=data_config['std'],
        pin_memory=cfg.loader.pin_mem,
        img_dtype=device_env.model_dtype or torch.float32,
        device=device_env.device,
        distributed=device_env.distributed,
        use_prefetcher=cfg.loader.prefetcher,
    )

    # Adjust workers for distributed TFDS/WDS
    eval_workers = cfg.loader.workers
    if device_env.distributed and type_ in ('tfds', 'wds'):
        eval_workers = min(2, cfg.loader.workers)

    eval_loader_kwargs = dict(
        batch_size=cfg.loader.validation_batch_size or cfg.loader.batch_size,
        is_training=False,
        interpolation=data_config['interpolation'],
        num_workers=eval_workers,
        crop_pct=data_config['crop_pct'],
        crop_mode=data_config.get('crop_mode'),
    )

    if cfg.naflex.naflex_loader:
        assert HAS_NAFLEX, 'NaFlex loader not available'

        if model_patch_size is None:
            model_patch_size = (16, 16)

        loader = create_naflex_loader(
            dataset=dataset_eval,
            patch_size=model_patch_size,
            max_seq_len=cfg.naflex.naflex_max_seq_len,
            **common_loader_kwargs,
            **eval_loader_kwargs,
        )
    else:
        loader = create_loader(
            dataset_eval,
            input_size=data_config['input_size'],
            **common_loader_kwargs,
            **eval_loader_kwargs,
        )

    return loader


def resolve_local_crop_size(
        global_size: int,
        local_crop_size: Optional[int] = None,
        patch_size: Optional[int] = None,
) -> int:
    """Resolve the local crop size for multi-crop SSL.

    Defaults to the DINO ratio of 96 / 224 of the global crop size, rounded to a multiple of the patch
    size (96 for patch 16, 98 for patch 14 at 224).
    """
    if local_crop_size:
        return local_crop_size
    size = global_size * 96 / 224
    if patch_size:
        return max(1, round(size / patch_size)) * patch_size
    return round(size)


def create_multiview_train_loader(
        cfg: TrainConfig,
        data_config: Dict[str, Any],
        device_env: DeviceEnv,
        num_views: int = 2,
        num_local_views: int = 0,
        patch_size: Optional[int] = None,
        mask_generator: Optional[Callable] = None,
) -> DataLoader:
    """Create training data loader for multi-view / multi-crop SSL methods.

    Produces ``num_views`` global views at the model input size and ``num_local_views`` local crops at a
    lower resolution (DINO-style multi-crop). Each view applies an independently sampled augmentation.
    Crop scales and the local crop size come from ``cfg.ssl``.

    Used for methods like LeJEPA, DINO, SimCLR that require multiple views.

    Args:
        cfg: Training configuration.
        data_config: Data configuration from model (input_size, mean, std, etc.).
        device_env: Device environment.
        num_views: Number of global views per image.
        num_local_views: Number of local crops per image.
        patch_size: Encoder patch size, used for mask grids and rounding the default local crop size.
        mask_generator: Optional generator for boolean global_mask entries on global crops.

    Returns:
        DataLoader that yields ``(images, targets)`` where images is a dict with ``'global'``
        ``[B, Vg, C, H, W]`` and, if local views are enabled, ``'local'`` ``[B, Vl, C, h, w]``.

    Example::

        loader = create_multiview_train_loader(cfg, data_config, device_env, num_views=2, num_local_views=6)
        for images, targets in loader:
            # images['global']: [B, 2, C, H, W], images['local']: [B, 6, C, h, w]
            pass
    """
    # Create dataset (without transform - we'll set it below)
    dataset_train = create_train_dataset(cfg, data_config)

    # Resolve train interpolation
    train_interpolation = cfg.augment.train_interpolation
    if cfg.augment.no_aug or not train_interpolation:
        train_interpolation = data_config['interpolation']

    # Create transform kwargs (shared by global and local views)
    input_size = data_config['input_size']
    transform_kwargs = dict(
        is_training=True,
        no_aug=cfg.augment.no_aug,
        train_crop_mode=cfg.augment.train_crop_mode,
        ratio=cfg.augment.ratio,
        hflip=cfg.augment.hflip,
        vflip=cfg.augment.vflip,
        color_jitter=cfg.augment.color_jitter,
        color_jitter_prob=cfg.augment.color_jitter_prob,
        grayscale_prob=cfg.augment.grayscale_prob,
        gaussian_blur_prob=cfg.augment.gaussian_blur_prob,
        auto_augment=cfg.augment.auto_augment,
        interpolation=train_interpolation,
        mean=data_config['mean'],
        std=data_config['std'],
        re_prob=cfg.augment.reprob,
        re_mode=cfg.augment.remode,
        re_count=cfg.augment.recount,
        use_prefetcher=False,  # Multi-view doesn't use prefetcher
    )

    # Global and local scale ranges meet at the local upper bound (DINO / DINOv2 convention) unless set
    global_scale = cfg.ssl.global_crop_scale
    if global_scale is None:
        global_scale = (cfg.ssl.local_crop_scale[1], 1.0) if num_local_views else cfg.augment.scale
    global_transforms = [
        create_transform(input_size=input_size, scale=global_scale, **transform_kwargs)
        for _ in range(num_views)
    ]
    local_transforms = []
    local_size = None
    if num_local_views:
        local_size = resolve_local_crop_size(input_size[-1], cfg.ssl.local_crop_size, patch_size)
        local_transforms = [
            create_transform(input_size=local_size, scale=cfg.ssl.local_crop_scale, **transform_kwargs)
            for _ in range(num_local_views)
        ]
    dataset_train.transform = MultiCropTransform(global_transforms, local_transforms)

    # Sampler setup
    sampler = None
    if device_env.distributed:
        sampler = torch.utils.data.distributed.DistributedSampler(dataset_train)

    # Create loader with multi-crop collator
    loader = DataLoader(
        dataset_train,
        batch_size=cfg.loader.batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=cfg.loader.workers,
        collate_fn=MultiCropCollator(mask_generator=mask_generator, patch_size=patch_size),
        pin_memory=cfg.loader.pin_mem,
        drop_last=True,
        persistent_workers=cfg.loader.workers > 0,
    )

    if is_primary(device_env):
        local_info = (
            f', {num_local_views} local views at {local_size} scale={tuple(cfg.ssl.local_crop_scale)}'
            if num_local_views else ''
        )
        _logger.info(
            f'Created multi-view train loader: {num_views} global views at {input_size} '
            f'scale={tuple(global_scale)}{local_info}, batch_size={cfg.loader.batch_size}'
        )

    return loader


def create_multiview_eval_loader(
        cfg: TrainConfig,
        data_config: Dict[str, Any],
        device_env: DeviceEnv,
        num_views: int = 2,
        source: Optional[DataSourceConfig] = None,
        fallback_source: Optional[DataSourceConfig] = None,
) -> Optional[DataLoader]:
    """Create eval data loader for multi-view SSL methods.

    Creates a loader that returns batches of shape [B, V, C, H, W] for
    validation/eval. Uses deterministic transforms (center crop, no augmentation)
    applied V times to create identical views for loss computation.

    Args:
        cfg: Training configuration.
        data_config: Data configuration from model (input_size, mean, std, etc.).
        device_env: Device environment.
        num_views: Number of views per image (should match training).
        source: DataSourceConfig specifying the dataset source. If None, uses cfg.data.val.
        fallback_source: Optional fallback DataSourceConfig for inheriting type/path.

    Returns:
        DataLoader that yields (images, targets) where images is [B, V, C, H, W],
        or None if no val_split specified.
    """
    dataset_eval = create_eval_dataset(cfg, data_config, source=source, fallback_source=fallback_source)
    if dataset_eval is None:
        return None

    input_size = data_config['input_size']

    # Create eval transform (no augmentation, center crop)
    transform_kwargs = dict(
        input_size=input_size,
        is_training=False,
        interpolation=data_config['interpolation'],
        mean=data_config['mean'],
        std=data_config['std'],
        crop_pct=data_config['crop_pct'],
        crop_mode=data_config.get('crop_mode'),
        use_prefetcher=False,
    )

    # Create same transform V times (deterministic, so all views are identical)
    # This is intentional for eval - we want consistent views
    transforms = [create_transform(**transform_kwargs) for _ in range(num_views)]
    dataset_eval.transform = MultiViewTransform(transforms)

    # Sampler setup
    sampler = None
    if device_env.distributed:
        sampler = torch.utils.data.distributed.DistributedSampler(dataset_eval, shuffle=False)

    batch_size = cfg.loader.validation_batch_size or cfg.loader.batch_size

    loader = DataLoader(
        dataset_eval,
        batch_size=batch_size,
        shuffle=False,
        sampler=sampler,
        num_workers=cfg.loader.workers,
        collate_fn=MultiViewCollator(),
        pin_memory=cfg.loader.pin_mem,
        drop_last=False,
        persistent_workers=cfg.loader.workers > 0,
    )

    if is_primary(device_env):
        _logger.info(
            f'Created multi-view eval loader: {num_views} views, batch_size={batch_size}, input_size={input_size}'
        )

    return loader


def get_num_classes_from_dataset(dataset: Any) -> int:
    """Get number of classes from dataset.

    Args:
        dataset: Dataset instance.

    Returns:
        Number of classes.
    """
    if hasattr(dataset, 'classes'):
        return len(dataset.classes)
    elif hasattr(dataset, 'num_classes'):
        return dataset.num_classes
    else:
        raise ValueError('Cannot determine number of classes from dataset')
