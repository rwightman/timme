#!/usr/bin/env python3
"""k-NN evaluation for self-supervised learning.

Evaluates learned representations by k-nearest neighbors classification.
No training required - just extracts features and classifies by voting.

Usage:
    python -m timme.apps.eval_knn \
        --model vit_tiny_patch16_224 \
        --checkpoint /path/to/checkpoint.pth \
        --data-dir /path/to/imagenet

    # With specific k values
    python -m timme.apps.eval_knn \
        --model vit_tiny_patch16_224 \
        --checkpoint /path/to/checkpoint.pth \
        --data-dir /path/to/imagenet \
        --k 1 5 10 20 100

    # NEPA checkpoints, evaluate with the causal attention used in training
    python -m timme.apps.eval_knn \
        --model vit_tiny_patch16_224 \
        --checkpoint /path/to/checkpoint.pth \
        --data-dir /path/to/imagenet \
        --causal
"""

import argparse
import logging
import time
from functools import partial

import torch
import torch.nn.functional as F

from timm.data import create_dataset, create_loader
from timm.utils import ParseKwargs, setup_default_logging

import timme
from timme.engine.model import model_input_kwargs, resolve_input_config
from timme.task.eval_task import FeatureEvalModel, knn_correct_counts, pool_features
from timme.task.nepa import NEPAFeatureModel

_logger = logging.getLogger('eval_knn')


parser = argparse.ArgumentParser(description='k-NN evaluation for SSL models')

# Model
parser.add_argument(
    '--model',
    '-m',
    metavar='NAME',
    default='vit_base_patch16_224',
    help='model architecture (default: vit_base_patch16_224)',
)
parser.add_argument(
    '--checkpoint',
    default='',
    type=str,
    metavar='PATH',
    help='path to checkpoint, or use --pretrained for registered weights',
)
parser.add_argument(
    '--use-ema',
    dest='use_ema',
    action='store_true',
    default=False,
    help='use EMA version of weights if present',
)
parser.add_argument(
    '--pretrained',
    action='store_true',
    default=False,
    help='use pretrained weights if no checkpoint specified',
)
parser.add_argument('--model-kwargs', nargs='*', default={}, action=ParseKwargs)
parser.add_argument(
    '--img-size',
    default=None,
    type=int,
    metavar='N',
    help='input image dimension, uses model default if empty',
)
parser.add_argument(
    '--in-chans',
    type=int,
    default=None,
    metavar='N',
    help='image input channels (default: None => 3)',
)
parser.add_argument(
    '--input-size',
    default=None,
    nargs=3,
    type=int,
    metavar='N',
    help='input all image dimensions (c h w, e.g. --input-size 3 224 224), uses model default if empty',
)
parser.add_argument(
    '--crop-pct',
    default=None,
    type=float,
    metavar='N',
    help='input image center crop pct',
)
parser.add_argument(
    '--crop-mode',
    default=None,
    type=str,
    metavar='N',
    help='input image crop mode (squash, border, center). Model default if None.',
)
parser.add_argument(
    '--mean',
    type=float,
    nargs='+',
    default=None,
    metavar='MEAN',
    help='override mean pixel value of dataset',
)
parser.add_argument(
    '--std',
    type=float,
    nargs='+',
    default=None,
    metavar='STD',
    help='override std deviation of dataset',
)
parser.add_argument(
    '--interpolation',
    default='',
    type=str,
    metavar='NAME',
    help='image resize interpolation type (overrides model)',
)

# Data
parser.add_argument('--data-dir', metavar='DIR', help='path to dataset')
parser.add_argument(
    '--dataset',
    default='',
    type=str,
    metavar='DATASET',
    help='dataset type (default: ImageFolder)',
)
parser.add_argument(
    '--dataset-download',
    action='store_true',
    default=False,
    help='allow download of dataset for torch/ datasets',
)
parser.add_argument(
    '--split',
    metavar='NAME',
    default='validation',
    help='dataset split to evaluate on (default: validation)',
)
parser.add_argument(
    '--train-split',
    metavar='NAME',
    default='train',
    help='dataset split for feature bank (default: train)',
)
parser.add_argument(
    '--num-classes',
    type=int,
    default=None,
    help='number of classes (default: auto from dataset)',
)
parser.add_argument(
    '--class-map',
    default='',
    type=str,
    metavar='FILENAME',
    help='path to class map file',
)

# k-NN parameters
parser.add_argument(
    '--k',
    nargs='+',
    type=int,
    default=[1, 5, 10, 20],
    help='k values for k-NN (default: 1 5 10 20)',
)
parser.add_argument(
    '--temperature',
    type=float,
    default=0.07,
    help='temperature for weighted k-NN (default: 0.07)',
)
parser.add_argument(
    '--use-weighted',
    action='store_true',
    default=False,
    help='use distance-weighted voting instead of majority vote',
)

# Feature extraction
parser.add_argument(
    '--feature-type',
    default='',
    type=str,
    choices=['', 'cls', 'token', 'avg', 'max', 'last'],
    help='feature pooling: cls/token (first token), avg (global average), max (global max), last (last token), '
    'default: encoder default pool, avg with --causal',
)
parser.add_argument(
    '--feature-layer',
    type=int,
    nargs='+',
    help='zero-based transformer block indices (negative counts from end). Score multiple layers in one pass.',
)
parser.add_argument(
    '--feature-norm',
    default='final',
    choices=['none', 'layer', 'final', 'next'],
    help='intermediate norm: raw, non-affine LayerNorm, encoder norm, or next block input norm (final at last)',
)
parser.add_argument(
    '--causal',
    action='store_true',
    default=False,
    help='extract features with causal attention, use for causally trained (NEPA) checkpoints',
)
parser.add_argument(
    '--prefix-bidirectional',
    action='store_true',
    default=False,
    help='with --causal, prefix tokens attend bidirectionally (match NEPA prefix_bidirectional training)',
)

# DataLoader
parser.add_argument(
    '-b',
    '--batch-size',
    default=256,
    type=int,
    metavar='N',
    help='batch size for feature extraction (default: 256)',
)
parser.add_argument(
    '-j',
    '--workers',
    default=8,
    type=int,
    metavar='N',
    help='number of data loading workers (default: 8)',
)
parser.add_argument(
    '--prefetcher',
    action='store_true',
    default=False,
    help='use fast prefetcher',
)
parser.add_argument(
    '--pin-mem',
    action='store_true',
    default=False,
    help='pin CPU memory in DataLoader',
)

# Device
parser.add_argument(
    '--device',
    default='cuda',
    type=str,
    help='device to use (default: cuda)',
)
parser.add_argument(
    '--amp',
    action='store_true',
    default=False,
    help='use AMP for feature extraction',
)
parser.add_argument(
    '--amp-dtype',
    default='float16',
    choices=['float16', 'bfloat16'],
    help='lower precision dtype for --amp (default: float16)',
)
parser.add_argument(
    '--channels-last',
    action='store_true',
    default=False,
    help='use channels_last memory format',
)
parser.add_argument(
    '--torchcompile',
    nargs='?',
    type=str,
    default=None,
    const='inductor',
    help='enable torch.compile, optionally selecting backend',
)
parser.add_argument(
    '--torchcompile-mode',
    type=str,
    default=None,
    help='torch.compile mode',
)

# Misc
parser.add_argument(
    '--log-interval',
    default=50,
    type=int,
    metavar='N',
    help='log every N batches (default: 50)',
)


def extract_features(
        model,
        encoder,
        loader,
        device,
        feature_type='',
        amp=False,
        channels_last=False,
        log_interval=50,
        desc='Extracting',
        amp_dtype: torch.dtype = torch.float16,
):
    """Extract features from a dataset.

    Args:
        model: Feature extractor (``FeatureEvalModel``) returning unpooled features
        encoder: Encoder providing traits for pooling
        loader: DataLoader for the dataset
        device: Device to use
        feature_type: Pooling type, see ``timme.task.eval_task.pool_features``
        amp: Use automatic mixed precision
        channels_last: Use channels_last memory format
        log_interval: Log progress every N batches
        desc: Description for logging
        amp_dtype: Autocast dtype when AMP is enabled

    Returns:
        Tuple of (features [N, D] or [N, layers, D] for a layer search, labels [N])
    """
    model.eval()

    all_features = []
    all_labels = []

    amp_autocast = partial(torch.autocast, device_type=device.type, dtype=amp_dtype) if amp else torch.no_grad

    num_batches = len(loader)
    num_samples = 0
    start_time = time.time()

    with torch.no_grad():
        for batch_idx, (images, labels) in enumerate(loader):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            if channels_last:
                images = images.contiguous(memory_format=torch.channels_last)

            with amp_autocast():
                features = model(images)
                if isinstance(features, list) and len(getattr(model, 'layers', ())) > 1:
                    features = torch.stack([pool_features(f, encoder, feature_type) for f in features], dim=1)
                else:
                    if isinstance(features, (tuple, list)):
                        features = features[0]
                    features = pool_features(features, encoder, feature_type)
                features = F.normalize(features.float(), dim=-1)

            features = features.cpu()
            if not torch.isfinite(features).all():
                raise ValueError(f'{desc}: non-finite features in batch {batch_idx}. Check weights and AMP dtype.')
            all_features.append(features)
            all_labels.append(labels.cpu())
            num_samples += len(labels)

            if (batch_idx + 1) % log_interval == 0 or batch_idx == num_batches - 1:
                elapsed = time.time() - start_time
                _logger.info(
                    f'{desc}: [{batch_idx + 1}/{num_batches}]  '
                    f'Time: {elapsed:.1f}s  '
                    f'Rate: {num_samples / elapsed:.1f} img/s'
                )

    features = torch.cat(all_features, dim=0)
    labels = torch.cat(all_labels, dim=0)

    return features, labels


def main():
    setup_default_logging()
    args = parser.parse_args()

    device = torch.device(args.device)

    encoder_kwargs = model_input_kwargs(args)
    # Create encoder
    _logger.info(f'Creating encoder: {args.model}')
    model = timme.create_encoder(
        args.model,
        pretrained=args.pretrained,
        checkpoint_path=args.checkpoint,
        checkpoint_use_ema=args.use_ema,
        **encoder_kwargs,
    )

    model = model.to(device)
    if args.channels_last:
        model = model.to(memory_format=torch.channels_last)

    encoder = model
    feature_type = args.feature_type
    if args.causal:
        # A causally trained encoder is out of distribution with bidirectional attention. The class token only
        # attends to itself under a causal mask, so default to average pooling.
        feature_model = NEPAFeatureModel(
            model, causal=True, prefix_bidirectional=args.prefix_bidirectional,
            layers=args.feature_layer, norm=args.feature_norm,
        )
        feature_type = feature_type or 'avg'
    else:
        feature_model = FeatureEvalModel(model, layers=args.feature_layer, norm=args.feature_norm)
    layers = feature_model.layers
    _logger.info(f"Feature pooling: {feature_type or 'encoder default'}, causal: {args.causal}")
    if layers:
        _logger.info(f'Feature layers: {layers}, norm: {args.feature_norm}')

    if args.torchcompile:
        feature_model = torch.compile(feature_model, backend=args.torchcompile, mode=args.torchcompile_mode)

    data_config = resolve_input_config(args, model, encoder_kwargs, verbose=True)

    def make_loader(split: str) -> torch.utils.data.DataLoader:
        dataset = create_dataset(
            root=args.data_dir,
            name=args.dataset,
            split=split,
            download=args.dataset_download,
            class_map=args.class_map,
            input_img_mode='L' if data_config['input_size'][0] == 1 else 'RGB',
        )
        _logger.info(f'{split}: {len(dataset)} samples')
        return create_loader(
            dataset,
            **data_config,
            batch_size=args.batch_size,
            use_prefetcher=args.prefetcher,
            num_workers=args.workers,
            pin_memory=args.pin_mem,
            device=device,
            persistent_workers=args.workers > 0,
        )

    train_loader = make_loader(args.train_split)
    eval_loader = make_loader(args.split)

    # Extract features
    _logger.info('Extracting train features...')
    train_features, train_labels = extract_features(
        feature_model,
        encoder,
        train_loader,
        device,
        feature_type=feature_type,
        amp=args.amp,
        amp_dtype=getattr(torch, args.amp_dtype),
        channels_last=args.channels_last,
        log_interval=args.log_interval,
        desc='Train',
    )
    _logger.info(f'Train features shape: {train_features.shape}')

    _logger.info('Extracting eval features...')
    eval_features, eval_labels = extract_features(
        feature_model,
        encoder,
        eval_loader,
        device,
        feature_type=feature_type,
        amp=args.amp,
        amp_dtype=getattr(torch, args.amp_dtype),
        channels_last=args.channels_last,
        log_interval=args.log_interval,
        desc='Eval',
    )
    _logger.info(f'Eval features shape: {eval_features.shape}')

    # timm datasets don't expose a class list, infer the count from the labels when not given
    num_classes = args.num_classes or int(max(train_labels.max(), eval_labels.max())) + 1
    _logger.info(f'Number of classes: {num_classes}')

    # k-NN classification
    if max(args.k) > len(train_labels):
        _logger.warning(f'Limiting k to the gallery size of {len(train_labels)}.')
    _logger.info(f'Running k-NN classification with k={args.k}...')
    best = {}
    for i, layer in enumerate(layers or [None]):
        correct = knn_correct_counts(
            train_features[:, i] if len(layers) > 1 else train_features,
            train_labels,
            eval_features[:, i] if len(layers) > 1 else eval_features,
            eval_labels,
            k_values=args.k,
            num_classes=num_classes,
            device=device,
            temperature=args.temperature if args.use_weighted else None,
        )

        label = f' (layer {layer})' if layer is not None else ''
        _logger.info(f'k-NN Results{label}:')
        for k, count in sorted(correct.items()):
            acc = 100.0 * count / len(eval_labels)
            _logger.info(f'  k={k:3d}: {acc:.2f}%')
            if len(layers) > 1 and (k not in best or acc > best[k][0]):
                best[k] = (acc, layer)
    for k, (acc, layer) in best.items():
        _logger.info(f'Best layer for k={k}: {layer} ({acc:.2f}%)')


if __name__ == '__main__':
    main()
