"""Configuration dataclasses for timm training infrastructure.

These are pure dataclasses with no external dependencies (except standard library).
The config library (simple-parsing) is only used at the script boundary.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class DeviceConfig:
    """Device and distributed training configuration."""

    device: str = 'cuda'
    amp: bool = False
    amp_dtype: str = 'float16'
    amp_init_scale: Optional[float] = None  # initial loss scale for FP16 AMP
    model_dtype: Optional[str] = None
    channels_last: bool = False
    no_ddp_bb: bool = False
    fsdp: bool = False  # FSDP2 instead of DDP
    fsdp_dtype: Optional[str] = None  # 'bfloat16' for native mixed precision with float32 reductions
    synchronize_step: bool = False
    local_rank: int = 0
    device_modules: Optional[List[str]] = None
    fuser: str = ''
    fast_norm: bool = False
    sync_bn: bool = False
    dist_bn: str = 'reduce'
    split_bn: bool = False


@dataclass
class ModelConfig:
    """Model creation and architecture configuration."""

    model: str = 'resnet50'
    pretrained: bool = False
    pretrained_path: Optional[str] = None
    initial_checkpoint: str = ''
    resume: str = ''
    no_resume_opt: bool = False
    num_classes: Optional[int] = None
    in_chans: Optional[int] = None
    global_pool: Optional[str] = None
    img_size: Optional[int] = None
    input_size: Optional[Tuple[int, int, int]] = None
    crop_pct: Optional[float] = None
    mean: Optional[Tuple[float, ...]] = None
    std: Optional[Tuple[float, ...]] = None
    interpolation: str = ''
    grad_accum_steps: int = 1
    grad_checkpointing: bool = False
    head_init_scale: Optional[float] = None
    head_init_bias: Optional[float] = None
    bn_momentum: Optional[float] = None
    bn_eps: Optional[float] = None
    drop_rate: float = 0.0
    drop_path_rate: Optional[float] = None
    drop_block_rate: Optional[float] = None
    model_kwargs: Dict[str, Any] = field(default_factory=dict)
    # Compilation
    torchscript: bool = False
    torchcompile: Optional[str] = None
    torchcompile_mode: Optional[str] = None
    torchcompile_dynamic: Optional[bool] = None
    torchcompile_strategy: str = 'task'  # 'task' after DDP, 'model' or 'blocks' before DDP, FSDP2 always uses blocks


@dataclass
class DataSourceConfig:
    """Specifies a single dataset source.

    Used for individual splits (train, val) and eval sets (ref, probe).
    Fields set to None inherit from parent config defaults.
    """

    type: Optional[str] = None  # None = inherit; folder, hfds, wds, tfds
    path: Optional[str] = None  # None = inherit; meaning varies by type
    split: Optional[str] = None  # Split name, shard spec, or slice
    num_samples: Optional[int] = None  # Limit samples (useful for wds/tfds subsets)


@dataclass
class TrainDataConfig:
    """Training data configuration with train + val splits.

    Shared defaults (type, path) are used when train/val don't specify their own.
    """

    # Shared defaults
    type: str = 'folder'  # Dataset format: folder, hfds, wds, tfds
    path: Optional[str] = None  # Data path (meaning varies by type)

    # Per-split configs (inherit type/path from above if not set)
    train: DataSourceConfig = field(default_factory=lambda: DataSourceConfig(split='train'))
    val: DataSourceConfig = field(default_factory=lambda: DataSourceConfig(split='validation'))

    # Common settings (apply to all sources)
    download: bool = False
    class_map: str = ''
    input_img_mode: Optional[str] = None
    input_key: Optional[str] = None
    target_key: Optional[str] = None
    target_format: Optional[str] = None  # multi-label target format: 'indices' (default) or dense 'multihot'
    trust_remote_code: bool = False


@dataclass
class ProbeDataConfig:
    """Feature-based evaluation data: reference + probe sets.

    Used for KNN, retrieval, prototype-based evaluation.
    Inherits from TrainDataConfig if type/path not specified.
    """

    # Shared defaults (empty = inherit from TrainDataConfig)
    type: str = ''
    path: Optional[str] = None

    # Per-set configs
    ref: DataSourceConfig = field(default_factory=lambda: DataSourceConfig(split='train'))
    probe: DataSourceConfig = field(default_factory=lambda: DataSourceConfig(split='validation'))


# Backward compatibility alias
DataConfig = TrainDataConfig


@dataclass
class LoaderConfig:
    """Data loader configuration."""

    batch_size: int = 128
    validation_batch_size: Optional[int] = None
    workers: int = 4
    pin_mem: bool = False
    prefetcher: bool = True
    use_multi_epochs_loader: bool = False
    worker_seeding: str = 'all'
    # Scheduled (per-batch) training resolution, non-NaFlex loaders only
    train_img_sizes: Optional[Tuple[int, ...]] = None  # square image size choices per batch
    train_batch_sizes: Optional[Tuple[int, ...]] = None  # batch size per size choice (default: batch_size)
    train_size_probs: Optional[Tuple[float, ...]] = None  # base sampling weights per size choice (default: uniform)
    train_size_schedule: str = 'constant'  # 'constant' or 'progressive' (first size -> last over the epochs)
    train_size_schedule_spread: float = 0.65  # progressive spread in size-choice index units
    train_size_random_mix: float = 0.1  # fraction of uniform random choices mixed into a progressive schedule
    train_batches_per_epoch: Optional[int] = None  # fixed loader batches per epoch (default: inferred)
    variable_batch_loss_scale: str = 'none'  # 'none', 'sqrt', 'linear' loss scale vs the average batch size


@dataclass
class AugmentConfig:
    """Data augmentation configuration."""

    no_aug: bool = False
    train_crop_mode: Optional[str] = None
    scale: Tuple[float, float] = (0.08, 1.0)
    ratio: Tuple[float, float] = (0.75, 1.3333333333333333)
    hflip: float = 0.5
    vflip: float = 0.0
    color_jitter: float = 0.4
    color_jitter_prob: Optional[float] = None
    grayscale_prob: Optional[float] = None
    gaussian_blur_prob: Optional[float] = None
    auto_augment: Optional[str] = None
    aug_repeats: float = 0
    aug_splits: int = 0
    train_interpolation: str = 'random'
    # Random erasing
    reprob: float = 0.0
    remode: str = 'pixel'
    recount: int = 1
    resplit: bool = False


@dataclass
class MixupConfig:
    """Mixup/CutMix configuration."""

    mixup: float = 0.0
    cutmix: float = 0.0
    cutmix_minmax: Optional[Tuple[float, float]] = None
    mixup_prob: float = 1.0
    mixup_switch_prob: float = 0.5
    mixup_mode: str = 'batch'
    mixup_off_epoch: int = 0
    smoothing: Optional[float] = None  # None = 0.1 for classification, 0 for multilabel


@dataclass
class OptimizerConfig:
    """Optimizer configuration."""

    opt: str = 'adamw'
    lr: Optional[float] = 3e-4
    lr_base: float = 0.1
    lr_base_size: int = 256
    lr_base_scale: str = ''
    weight_decay: float = 0.01
    momentum: float = 0.9
    opt_eps: Optional[float] = None
    opt_betas: Optional[Tuple[float, ...]] = None
    clip_grad: Optional[float] = None
    clip_mode: str = 'norm'
    layer_decay: Optional[float] = None
    layer_decay_min_scale: float = 0.0
    layer_decay_no_opt_scale: Optional[float] = None
    opt_foreach: Optional[bool] = None  # None = optimizer default
    # extra optimizer args, e.g. {'clipping_threshold': 1.0} for adamw / nadamw update clipping
    opt_kwargs: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SchedulerConfig:
    """Learning rate scheduler configuration."""

    sched: str = 'cosine'
    epochs: int = 300
    start_epoch: Optional[int] = None
    stop_epoch: Optional[int] = None  # stop after N completed epochs, schedule horizon still set by epochs
    decay_epochs: Optional[float] = None  # None = 90 (step), 0.2 fraction of schedule (wsd / rsqrt)
    decay_milestones: Tuple[int, ...] = (90, 180, 270)
    decay_rate: float = 0.1
    warmup_epochs: int = 5
    warmup_lr: float = 0.0
    cooldown_epochs: int = 0
    patience_epochs: int = 10
    min_lr: float = 0.0
    lr_noise: Optional[Tuple[float, ...]] = None
    lr_noise_pct: float = 0.67
    lr_noise_std: float = 1.0
    lr_cycle_mul: float = 1.0
    lr_cycle_decay: float = 0.5
    lr_cycle_limit: int = 1
    lr_k_decay: float = 1.0
    lr_decay_fn: Optional[str] = None  # wsd / rsqrt decay phase fn, None = '1-sqrt' (wsd), 'linear' (rsqrt)
    lr_stable_timescale: Optional[float] = None  # rsqrt timescale in epochs, None = warmup_epochs
    epoch_repeats: float = 0.0


@dataclass
class EMAConfig:
    """Model EMA (Exponential Moving Average) configuration."""

    model_ema: bool = False
    model_ema_decay: float = 0.9998
    model_ema_force_cpu: bool = False
    model_ema_force_fp32: bool = False  # float32 EMA for bfloat16 models (float16 models always use a float32 EMA)
    model_ema_warmup: bool = False


@dataclass
class LossConfig:
    """Loss function configuration, see ``timm.loss.create_classification_loss``."""

    # 'ce', 'bce', 'asl', 'poly', 'jsd' (needs aug_splits), 'twoway' / 'zlpr' / 'db' (multilabel only, db needs
    # class_stats). None = 'ce' for classification, 'bce' for multilabel
    loss: Optional[str] = None
    class_stats: Optional[str] = None  # per-class label counts JSON, for derived weights and the db loss
    loss_pos_weight: Optional[str] = None  # bce / asl positive term weights: 'neg_pos', a value, list or file
    loss_class_weight: Optional[str] = None  # per-class weights: 'inv_freq', 'effective_num', a value, list or file
    loss_weight_power: float = 1.0  # exponent for neg_pos / inv_freq weights
    loss_weight_beta: float = 0.999  # effective_num beta
    loss_weight_max: Optional[float] = None  # cap for weights derived from class_stats
    bce_sum: bool = False
    bce_target_thresh: Optional[float] = None
    asl_gamma_pos: float = 1.0
    asl_gamma_neg: float = 4.0
    asl_clip: float = 0.05
    asl_reduction: str = 'batchmean'
    poly_epsilon: float = 2.0
    poly_gamma: float = 0.0
    poly_alpha: Optional[float] = None
    twoway_tp: float = 4.0
    twoway_tn: float = 1.0
    db_neg_scale: float = 2.0
    db_init_bias: float = 0.05
    db_focal_gamma: float = 2.0
    # Deprecated, use loss='jsd' / loss='bce' / loss_pos_weight
    jsd_loss: bool = False
    bce_loss: bool = False
    bce_pos_weight: Optional[float] = None


@dataclass
class DistillationConfig:
    """Knowledge distillation configuration."""

    kd_model_name: Optional[str] = None
    kd_distill_type: str = 'logit'
    kd_loss_type: str = 'kl'
    distill_loss_weight: Optional[float] = None
    task_loss_weight: Optional[float] = None
    kd_temperature: float = 4.0
    kd_student_feature_dim: Optional[int] = None
    kd_teacher_feature_dim: Optional[int] = None
    kd_token_distill_type: str = 'soft'


@dataclass
class SSLConfig:
    """Self-supervised learning configuration."""

    ssl_method: Optional[str] = None  # 'nepa', 'lejepa', 'mae', 'simmim', 'ibot'
    # Multi-view / multi-crop views (LeJEPA, DINO, etc.)
    num_views: int = 2  # Number of global (full resolution) views
    num_local_views: int = 0  # Number of local (low resolution) crops, 0 disables multi-crop
    # Global crop RandomResizedCrop scale, None uses augment.scale or, with local views, (local_crop_scale[1], 1.0)
    global_crop_scale: Optional[Tuple[float, float]] = None
    local_crop_scale: Tuple[float, float] = (0.05, 0.32)
    local_crop_size: Optional[int] = None  # None scales 96 / 224 of the global size, rounded to the patch size
    # NEPA specific
    nepa_no_shift: bool = False
    nepa_pixel_decoder: bool = False
    nepa_pixel_hidden_dim: Optional[int] = None
    nepa_pixel_depth: int = 2
    nepa_pixel_mlp_layer: str = 'mlp'
    nepa_pixel_drop_path: float = 0.0
    nepa_pixel_init_values: Optional[float] = None
    nepa_pixel_loss_weight: float = 1.0
    nepa_pixel_loss_type: str = 'mse'
    nepa_no_norm_pixel_target: bool = False
    nepa_prefix_bidirectional: bool = (
        False  # If True, prefix tokens (CLS, reg) attend bidirectionally (slower custom mask)
    )
    nepa_eval_pool: str = 'avg'  # Feature pooling for kNN eval, 'avg' or 'last'
    nepa_eval_layer: Optional[int] = None  # Zero-based block index, None uses the final features
    nepa_eval_norm: str = 'final'  # Intermediate norm: 'none', 'layer', 'final', 'next'
    nepa_eval_bidirectional: bool = False  # Run kNN eval with full attention instead of the training causal mask
    # LeJEPA specific
    lejepa_proj_dim: int = 128
    lejepa_proj_hidden: int = 2048
    lejepa_proj_layers: int = 2
    lejepa_lamb: float = 0.02
    lejepa_num_slices: int = 256
    lejepa_num_knots: int = 17
    lejepa_pool: str = ''  # Embedding pooling for train and eval, '' uses the encoder default_pool_type
    # Masked pixel reconstruction
    mae_mask_ratio: float = 0.75
    mae_decoder_dim: int = 256
    mae_decoder_depth: int = 4
    mae_decoder_heads: int = 8
    mae_norm_pix_loss: bool = True
    simmim_mask_ratio: float = 0.6
    simmim_mask_patch_size: Optional[int] = None  # Mask cell side in pixels, None uses the encoder patch size
    # iBOT image and patch distillation
    ibot_mask_ratio: Tuple[float, float] = (0.1, 0.5)
    ibot_mask_probability: float = 0.5
    ibot_out_dim: int = 2048
    ibot_hidden_dim: int = 2048
    ibot_teacher_temp: float = 0.04
    ibot_warmup_teacher_temp: float = 0.04
    ibot_warmup_teacher_temp_epochs: int = 0
    ibot_student_temp: float = 0.1
    ibot_teacher_momentum: float = 0.996
    ibot_teacher_momentum_end: Optional[float] = None  # Cosine schedule when set
    ibot_center_momentum: float = 0.9
    ibot_patch_weight: float = 1.0
    # SSL evaluation (feature-based: knn, retrieval, prototype, etc.)
    ssl_eval_metric: str = 'loss'  # 'loss', 'knn'
    ssl_eval_interval: int = 5  # Run feature-based eval every N epochs
    # Evaluation data (ref/probe sets for knn, retrieval, etc.)
    eval_data: ProbeDataConfig = field(default_factory=ProbeDataConfig)
    # KNN-specific params
    knn_k: int = 20  # Number of neighbors
    knn_temperature: float = 0.07  # Temperature for weighted KNN


@dataclass
class NaFlexConfig:
    """NaFlex variable-resolution loader configuration."""

    naflex_loader: bool = False
    naflex_train_seq_lens: Tuple[int, ...] = (128, 256, 576, 784, 1024)
    naflex_max_seq_len: int = 576
    naflex_patch_sizes: Optional[Tuple[int, ...]] = None
    naflex_patch_size_probs: Optional[Tuple[float, ...]] = None
    naflex_loss_scale: str = 'linear'


@dataclass
class MiscConfig:
    """Miscellaneous training configuration."""

    seed: int = 42
    log_interval: int = 50
    val_interval: int = 1
    recovery_interval: int = 0
    checkpoint_hist: int = 10
    save_epochs: Tuple[int, ...] = ()  # keep a resumable milestone-N checkpoint after N completed epochs
    output: str = ''
    experiment: str = ''
    task: str = 'classification'  # 'classification' or 'multilabel'
    multilabel_threshold: float = 0.5  # sigmoid probability threshold for multi-label F1 metrics
    eval_metric: Optional[str] = None  # None = top1 for classification, map for multilabel
    tta: int = 0
    save_images: bool = False
    # WandB
    log_wandb: bool = False
    wandb_project: Optional[str] = None
    wandb_tags: List[str] = field(default_factory=list)
    wandb_resume_id: str = ''


@dataclass
class TrainConfig:
    """Complete training configuration aggregating all sub-configs.

    This is the top-level config used by training scripts. Each sub-config
    groups related parameters for clarity and modularity.

    Example usage with simple-parsing::

        from simple_parsing import ArgumentParser
        from timme.engine import TrainConfig

        parser = ArgumentParser()
        parser.add_arguments(TrainConfig, dest='cfg')
        args = parser.parse_args()
        cfg = args.cfg

    Example usage with YAML::

        device:
          amp: true
          channels_last: true
        model:
          model: resnet50
          pretrained: true
        data:
          path: /path/to/imagenet
        optimizer:
          opt: adamw
          lr: 3e-4
        scheduler:
          epochs: 100
    """

    device: DeviceConfig = field(default_factory=DeviceConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    loader: LoaderConfig = field(default_factory=LoaderConfig)
    augment: AugmentConfig = field(default_factory=AugmentConfig)
    mixup: MixupConfig = field(default_factory=MixupConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    ema: EMAConfig = field(default_factory=EMAConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    distillation: DistillationConfig = field(default_factory=DistillationConfig)
    ssl: SSLConfig = field(default_factory=SSLConfig)
    naflex: NaFlexConfig = field(default_factory=NaFlexConfig)
    misc: MiscConfig = field(default_factory=MiscConfig)
