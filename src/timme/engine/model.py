"""Model creation and setup utilities for timme engine.

Provides functions for creating models, configuring them for training,
and setting up model EMA (Exponential Moving Average).
"""

import logging
from argparse import Namespace
from typing import Any, Dict, Optional, Tuple, Union

import torch
import torch.nn as nn

from timme import create_encoder, create_model
from timm.data import resolve_data_config
from timm.layers import convert_splitbn_model
from timm.models import load_checkpoint, safe_model_name
from timm.utils import ModelEmaV3

from .config import DeviceConfig, EMAConfig, ModelConfig
from .device import DeviceEnv, is_primary

_logger = logging.getLogger(__name__)

try:
    from torch.nn import SyncBatchNorm
    from torch.nn.modules.batchnorm import _BatchNorm as TorchBatchNorm

    HAS_SYNC_BN = True
except ImportError:
    HAS_SYNC_BN = False


def convert_sync_batchnorm(model: nn.Module) -> nn.Module:
    """Convert BatchNorm layers to SyncBatchNorm.

    Args:
        model: Model with BatchNorm layers.

    Returns:
        Model with SyncBatchNorm layers.
    """
    if HAS_SYNC_BN:
        return SyncBatchNorm.convert_sync_batchnorm(model)
    return model


def model_input_kwargs(cfg: Union[ModelConfig, Namespace]) -> Dict[str, Any]:
    """Resolve model overrides in the same order as timm data config, with input_size taking precedence."""
    kwargs = dict(cfg.model_kwargs)
    if cfg.input_size is not None:
        kwargs['in_chans'] = cfg.input_size[0]
        kwargs['img_size'] = tuple(cfg.input_size[-2:])
    else:
        if cfg.in_chans is not None:
            kwargs['in_chans'] = cfg.in_chans
        if cfg.img_size is not None:
            kwargs['img_size'] = cfg.img_size
    return kwargs


def resolve_input_config(
        cfg: Union[ModelConfig, Namespace],
        model: nn.Module,
        model_kwargs: Dict[str, Any],
        use_test_size: bool = False,
        verbose: bool = False,
) -> Dict[str, Any]:
    """Keep loader dimensions and normalization consistent with the constructed model."""
    args = vars(cfg).copy()
    channels = model_kwargs.get('in_chans')
    if channels is not None:
        args['in_chans'] = channels
    size = model_kwargs.get('img_size')
    if size is not None:
        # A spatial override alone should preserve the pretrained channel count.
        if channels is None:
            pcfg = getattr(model, 'pretrained_cfg', None) or {}
            default_size = pcfg.get('test_input_size') if use_test_size else None
            default_size = default_size or pcfg.get('input_size')
            channels = default_size[0] if default_size else 3
        spatial = (size, size) if isinstance(size, int) else size
        args['input_size'] = (channels, *spatial)
    data_config = resolve_data_config(args, model=model, use_test_size=use_test_size)
    if size is None and channels is not None:
        # timm can take the entire default input_size, including RGB channels, from pretrained_cfg.
        data_config['input_size'] = (channels, *data_config['input_size'][-2:])
    if data_config['input_size'][0] == 1:
        for key in ('mean', 'std'):
            values = data_config[key]
            if len(values) > 1:
                data_config[key] = (sum(values) / len(values),)
    if verbose:
        _logger.info(f'Data config: {data_config}')
    return data_config


def create_train_model(
        cfg: ModelConfig,
        device_cfg: DeviceConfig,
        device_env: DeviceEnv,
        num_classes: Optional[int] = None,
        target: str = 'classifier',
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Create and configure a model for training.

    This function handles:
    - Model instantiation with appropriate settings
    - Head initialization (scale/bias)
    - Gradient checkpointing
    - BatchNorm configuration (split BN, sync BN)
    - Device and dtype placement
    - TorchScript compilation (if requested)

    Args:
        cfg: Model configuration.
        device_cfg: Device configuration (for sync BN, channels last, etc.).
        device_env: Device environment.
        num_classes: Override number of classes (uses model default if None).

    Returns:
        Tuple of (model, data_config) where data_config contains:
        - input_size: Tuple of (channels, height, width)
        - mean: Normalization mean
        - std: Normalization std
        - interpolation: Resize interpolation method
        - crop_pct: Center crop percentage

    Example::

        from timme.engine import ModelConfig, DeviceConfig, setup_device, create_train_model

        model_cfg = ModelConfig(model='resnet50', pretrained=True)
        device_cfg = DeviceConfig(amp=True)
        device_env = setup_device(device_cfg)
        model, data_config = create_train_model(model_cfg, device_cfg, device_env)
    """
    if target not in ('classifier', 'encoder'):
        raise ValueError(f"Unknown model target '{target}'. Expected 'classifier' or 'encoder'.")

    # Build factory kwargs for pretrained loading
    factory_kwargs = model_input_kwargs(cfg)
    if cfg.pretrained_path:
        factory_kwargs['pretrained_cfg_overlay'] = dict(file=cfg.pretrained_path)
        if target == 'classifier':
            factory_kwargs['pretrained_cfg_overlay']['num_classes'] = -1  # force head adaptation

    # Resolve num_classes
    effective_num_classes = num_classes if num_classes is not None else cfg.num_classes

    # Create model
    if target == 'encoder':
        model = create_encoder(
            cfg.model,
            pretrained=cfg.pretrained,
            drop_path_rate=cfg.drop_path_rate,
            drop_block_rate=cfg.drop_block_rate,
            bn_momentum=cfg.bn_momentum,
            bn_eps=cfg.bn_eps,
            scriptable=cfg.torchscript,
            checkpoint_path=cfg.initial_checkpoint,
            **factory_kwargs,
        )
    else:
        model = create_model(
            cfg.model,
            pretrained=cfg.pretrained,
            num_classes=effective_num_classes,
            drop_rate=cfg.drop_rate,
            drop_path_rate=cfg.drop_path_rate,
            drop_block_rate=cfg.drop_block_rate,
            global_pool=cfg.global_pool,
            bn_momentum=cfg.bn_momentum,
            bn_eps=cfg.bn_eps,
            scriptable=cfg.torchscript,
            checkpoint_path=cfg.initial_checkpoint,
            **factory_kwargs,
        )

    # Head initialization
    if target == 'encoder' and (cfg.head_init_scale is not None or cfg.head_init_bias is not None):
        if is_primary(device_env):
            _logger.warning('Ignoring head initialization for encoder-only model target.')
    elif cfg.head_init_scale is not None:
        with torch.no_grad():
            model.get_classifier().weight.mul_(cfg.head_init_scale)
            model.get_classifier().bias.mul_(cfg.head_init_scale)

    if target == 'classifier' and cfg.head_init_bias is not None:
        nn.init.constant_(model.get_classifier().bias, cfg.head_init_bias)

    # Gradient checkpointing
    if cfg.grad_checkpointing:
        model.set_grad_checkpointing(enable=True)

    if is_primary(device_env):
        param_count = sum(p.numel() for p in model.parameters())
        _logger.info(
            f'Model {safe_model_name(cfg.model)} created, param count: {param_count:,}'
        )

    # Resolve data config from model
    data_config = resolve_input_config(cfg, model, factory_kwargs, verbose=is_primary(device_env))

    # Split BatchNorm if configured
    if device_cfg.split_bn:
        model = convert_splitbn_model(model, 2)

    # Move model to device
    model.to(device=device_env.device, dtype=device_env.model_dtype)

    # Channels last memory format
    if device_cfg.channels_last:
        model.to(memory_format=torch.channels_last)

    # Synchronized BatchNorm for distributed training
    if device_env.distributed and device_cfg.sync_bn:
        model = convert_sync_batchnorm(model)
        if is_primary(device_env):
            _logger.info(
                'Converted model to use Synchronized BatchNorm. WARNING: You may have '
                'issues if using zero initialized BN layers (enabled by default for '
                'ResNets) while sync-bn enabled.'
            )

    # TorchScript compilation
    if cfg.torchscript:
        assert not cfg.torchcompile, 'Cannot use both torchscript and torchcompile'
        assert not device_cfg.sync_bn, 'Cannot use SyncBatchNorm with torchscripted model'
        model = torch.jit.script(model)

    return model, data_config


def resolve_ema_dtype(cfg: EMAConfig, model_dtype: Optional[torch.dtype]) -> Optional[torch.dtype]:
    """Resolve the dtype to keep model EMA weights in.

    A half precision EMA cannot hold the ``(1 - decay) * (model - ema)`` update at typical decay values. bfloat16
    EMA weights are updated with stochastic rounding (ModelEmaV3 default) so the update accumulates in expectation,
    float16 (or ``model_ema_force_fp32``) uses a float32 EMA at 2x the EMA memory.

    Args:
        cfg: EMA configuration.
        model_dtype: Dtype of the training model weights, None for float32.

    Returns:
        EMA dtype, or None to keep the model dtype.
    """
    if model_dtype == torch.float16 or (model_dtype == torch.bfloat16 and cfg.model_ema_force_fp32):
        return torch.float32
    return None


def setup_model_ema(
        model: nn.Module,
        cfg: EMAConfig,
        device_env: DeviceEnv,
        resume_path: str = '',
        seed: int = 0,
) -> Optional[ModelEmaV3]:
    """Setup model EMA (Exponential Moving Average).

    EMA maintains a shadow copy of model weights that are updated as an
    exponential moving average of the training weights. This often improves
    validation performance.

    Args:
        model: The training model.
        cfg: EMA configuration.
        device_env: Device environment.
        resume_path: Path to checkpoint for resuming EMA weights.
        seed: Seed for bfloat16 EMA stochastic rounding.

    Returns:
        ModelEmaV3 instance if EMA is enabled, None otherwise.

    Example::

        model_ema = setup_model_ema(model, ema_cfg, device_env, resume_path='checkpoint.pth')
        if model_ema is not None:
            # Use model_ema.module for evaluation
            eval_model = model_ema.module
    """
    if not cfg.model_ema:
        return None

    # Create EMA model
    # Important: Create after moving to device and AMP setup, but before DDP
    model_ema = ModelEmaV3(
        model,
        decay=cfg.model_ema_decay,
        use_warmup=cfg.model_ema_warmup,
        device='cpu' if cfg.model_ema_force_cpu else None,
        dtype=resolve_ema_dtype(cfg, device_env.model_dtype),
        stochastic_rounding_seed=seed,
    )

    # Load EMA weights from checkpoint if resuming
    if resume_path:
        load_checkpoint(model_ema.module, resume_path, use_ema=True)

    if is_primary(device_env):
        _logger.info(
            f'Model EMA enabled with decay={cfg.model_ema_decay}, '
            f'warmup={cfg.model_ema_warmup}, '
            f'force_cpu={cfg.model_ema_force_cpu}'
        )

    return model_ema


def get_model_num_classes(model: nn.Module) -> int:
    """Get number of classes from model.

    Args:
        model: Model instance.

    Returns:
        Number of output classes.

    Raises:
        AssertionError: If model doesn't have num_classes attribute.
    """
    assert hasattr(model, 'num_classes'), 'Model must have `num_classes` attr if not set on cmd line/config.'
    return model.num_classes


def get_naflex_patch_size(model: nn.Module) -> Optional[int]:
    """Get patch size from NaFlex-compatible model.

    Args:
        model: Model instance.

    Returns:
        Patch size if model has embeds.patch_size attribute, None otherwise.
    """
    if hasattr(model, 'get_patch_size'):
        return model.get_patch_size()
    if hasattr(model, 'encoder') and hasattr(model.encoder, 'patch_embed'):
        return getattr(model.encoder.patch_embed, 'patch_size', None)
    return getattr(getattr(model, 'embeds', None), 'patch_size', None)
