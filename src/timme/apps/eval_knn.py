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
from collections import OrderedDict
from functools import partial

import torch
import torch.nn.functional as F

import timme
from timme.arch import clean_state_dict
from timme.task.eval_task import FeatureEvalModel, pool_features
from timme.task.nepa import NEPAFeatureModel
from timm.data import create_dataset, create_loader, resolve_data_config
from timm.utils import setup_default_logging, ParseKwargs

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
    help='path to checkpoint (default: none, use pretrained)',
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

    Returns:
        Tuple of (features, labels) tensors
    """
    model.eval()

    all_features = []
    all_labels = []

    amp_autocast = partial(torch.autocast, device_type=device.type, dtype=torch.float16) if amp else torch.no_grad

    num_batches = len(loader)
    start_time = time.time()

    with torch.no_grad():
        for batch_idx, (images, labels) in enumerate(loader):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            if channels_last:
                images = images.contiguous(memory_format=torch.channels_last)

            with amp_autocast():
                features = model(images)
                if isinstance(features, (tuple, list)):
                    features = features[0]
                features = pool_features(features, encoder, feature_type)

                # L2 normalize features
                features = F.normalize(features.float(), dim=1)

            all_features.append(features.cpu())
            all_labels.append(labels.cpu())

            if (batch_idx + 1) % log_interval == 0 or batch_idx == num_batches - 1:
                elapsed = time.time() - start_time
                _logger.info(
                    f'{desc}: [{batch_idx + 1}/{num_batches}]  '
                    f'Time: {elapsed:.1f}s  '
                    f'Rate: {(batch_idx + 1) * loader.batch_size / elapsed:.1f} img/s'
                )

    features = torch.cat(all_features, dim=0)
    labels = torch.cat(all_labels, dim=0)

    return features, labels


def select_checkpoint_state_dict(checkpoint, use_ema: bool = False):
    """Select the model (or EMA) state dict from a loaded checkpoint container."""
    if not isinstance(checkpoint, dict):
        return checkpoint
    if use_ema:
        for key in ('state_dict_ema', 'model_ema'):
            if checkpoint.get(key) is not None:
                _logger.info(f'Selecting {key} from checkpoint')
                return checkpoint[key]
        _logger.warning(
            'EMA weights requested (--use-ema) but not found in checkpoint; falling back to regular weights'
        )
    for key in ('state_dict', 'model'):
        if checkpoint.get(key) is not None:
            return checkpoint[key]
    return checkpoint


def unwrap_encoder_state_dict(state_dict):
    """Normalize task/classifier checkpoint keys for loading into a bare encoder."""
    state_dict = clean_state_dict(OrderedDict(state_dict))
    source_prefixes = (
        'trainable_module.model.encoder.',
        'model.encoder.',
        'encoder.',
        'trainable_module.model.',
        'model.',
        'trainable_module.',
    )
    for prefix in source_prefixes:
        stripped = OrderedDict(
            (k[len(prefix) :], v)
            for k, v in state_dict.items()
            if k.startswith(prefix)
        )
        if stripped:
            state_dict = stripped
            break

    drop_prefixes = (
        'head.',
        'head_dist.',
        'fc.',
        'classifier.',
        'projector.',
        'pixel_decoder.',
        'teacher.',
        'criterion.',
    )
    return OrderedDict(
        (k, v)
        for k, v in state_dict.items()
        if not any(k.startswith(prefix) for prefix in drop_prefixes)
    )


def knn_classify(
        train_features,
        train_labels,
        test_features,
        test_labels,
        k_values,
        num_classes,
        temperature=0.07,
        use_weighted=False,
):
    """Perform k-NN classification.

    Args:
        train_features: Feature bank [N_train, D]
        train_labels: Labels for feature bank [N_train]
        test_features: Query features [N_test, D]
        test_labels: Ground truth labels [N_test]
        k_values: List of k values to evaluate
        num_classes: Number of classes
        temperature: Temperature for weighted voting
        use_weighted: Use distance-weighted voting

    Returns:
        Dictionary mapping k to accuracy
    """
    max_k = max(k_values)
    num_test = test_features.shape[0]

    # Move to GPU for faster computation if available
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train_features = train_features.to(device)
    train_labels = train_labels.to(device)

    results = {k: 0 for k in k_values}

    # Process in chunks to avoid OOM
    chunk_size = 256

    for start_idx in range(0, num_test, chunk_size):
        end_idx = min(start_idx + chunk_size, num_test)
        chunk_features = test_features[start_idx:end_idx].to(device)
        chunk_labels = test_labels[start_idx:end_idx].to(device)

        # Compute cosine similarity (features are already L2 normalized)
        similarity = chunk_features @ train_features.T  # [chunk, N_train]

        # Get top-k neighbors
        topk_sim, topk_idx = similarity.topk(max_k, dim=1)  # [chunk, max_k]
        topk_labels = train_labels[topk_idx]  # [chunk, max_k]

        for k in k_values:
            k_labels = topk_labels[:, :k]  # [chunk, k]

            if use_weighted:
                # Distance-weighted voting
                k_sim = topk_sim[:, :k]  # [chunk, k]
                weights = (k_sim / temperature).softmax(dim=1)  # [chunk, k]

                # Weighted vote
                votes = torch.zeros(end_idx - start_idx, num_classes, device=device)
                for i in range(k):
                    votes.scatter_add_(1, k_labels[:, i:i + 1], weights[:, i:i + 1])
                predictions = votes.argmax(dim=1)
            else:
                # Majority voting
                predictions = k_labels.mode(dim=1)[0]

            correct = (predictions == chunk_labels).sum().item()
            results[k] += correct

    # Convert to accuracy
    for k in k_values:
        results[k] = 100.0 * results[k] / num_test

    return results


def main():
    setup_default_logging()
    args = parser.parse_args()

    device = torch.device(args.device)

    # Resolve encoder kwargs so fixed-grid encoders match explicit --img-size / --input-size / --in-chans
    in_chans = args.in_chans
    if in_chans is None and args.input_size is not None:
        in_chans = args.input_size[0]
    encoder_kwargs = dict(args.model_kwargs)
    if in_chans is not None:
        encoder_kwargs.setdefault('in_chans', in_chans)
    input_size = tuple(args.input_size) if args.input_size is not None else None
    if input_size is not None:
        encoder_kwargs.setdefault('img_size', input_size[-2:])
    elif args.img_size is not None:
        encoder_kwargs.setdefault('img_size', args.img_size)
    elif encoder_kwargs.get('img_size') is not None:
        size = encoder_kwargs['img_size']
        ch = in_chans or encoder_kwargs.get('in_chans') or 3
        input_size = (ch, size, size) if isinstance(size, int) else (ch, *size)

    # Create encoder
    _logger.info(f'Creating encoder: {args.model}')
    model = timme.create_encoder(
        args.model,
        pretrained=args.pretrained and not args.checkpoint,
        **encoder_kwargs,
    )

    # Load checkpoint
    if args.checkpoint:
        _logger.info(f'Loading checkpoint: {args.checkpoint}')
        checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
        state_dict = select_checkpoint_state_dict(checkpoint, use_ema=args.use_ema)
        state_dict = unwrap_encoder_state_dict(state_dict)

        msg = model.load_state_dict(state_dict, strict=False)
        _logger.info(f'Loaded checkpoint: {msg}')

    model = model.to(device)
    if args.channels_last:
        model = model.to(memory_format=torch.channels_last)

    encoder = model
    feature_type = args.feature_type
    if args.causal:
        # A causally trained encoder is out of distribution with bidirectional attention. The class token only
        # attends to itself under a causal mask, so default to average pooling.
        feature_model = NEPAFeatureModel(model, causal=True, prefix_bidirectional=args.prefix_bidirectional)
        feature_type = feature_type or 'avg'
    else:
        feature_model = FeatureEvalModel(model)
    _logger.info(f"Feature pooling: {feature_type or 'encoder default'}, causal: {args.causal}")

    if args.torchcompile:
        feature_model = torch.compile(feature_model, backend=args.torchcompile, mode=args.torchcompile_mode)

    # Resolve data config
    data_args = dict(vars(args))
    if input_size is not None:
        data_args['input_size'] = input_size
    if in_chans is not None:
        data_args['in_chans'] = in_chans
    data_config = resolve_data_config(data_args, model=model)
    _logger.info(f'Data config: {data_config}')

    # Create datasets
    _logger.info(f'Creating train dataset from {args.train_split} split')
    train_dataset = create_dataset(
        root=args.data_dir,
        name=args.dataset,
        split=args.train_split,
        download=args.dataset_download,
        class_map=args.class_map,
    )

    _logger.info(f'Creating eval dataset from {args.split} split')
    eval_dataset = create_dataset(
        root=args.data_dir,
        name=args.dataset,
        split=args.split,
        download=args.dataset_download,
        class_map=args.class_map,
    )

    _logger.info(f'Train samples: {len(train_dataset)}, Eval samples: {len(eval_dataset)}')

    # Create data loaders
    train_loader = create_loader(
        train_dataset,
        input_size=data_config['input_size'],
        batch_size=args.batch_size,
        use_prefetcher=args.prefetcher,
        interpolation=data_config['interpolation'],
        mean=data_config['mean'],
        std=data_config['std'],
        num_workers=args.workers,
        crop_pct=data_config['crop_pct'],
        crop_mode=data_config.get('crop_mode'),
        pin_memory=args.pin_mem,
        device=device,
        persistent_workers=args.workers > 0,
    )

    eval_loader = create_loader(
        eval_dataset,
        input_size=data_config['input_size'],
        batch_size=args.batch_size,
        use_prefetcher=args.prefetcher,
        interpolation=data_config['interpolation'],
        mean=data_config['mean'],
        std=data_config['std'],
        num_workers=args.workers,
        crop_pct=data_config['crop_pct'],
        crop_mode=data_config.get('crop_mode'),
        pin_memory=args.pin_mem,
        device=device,
        persistent_workers=args.workers > 0,
    )

    # Extract features
    _logger.info('Extracting train features...')
    train_features, train_labels = extract_features(
        feature_model,
        encoder,
        train_loader,
        device,
        feature_type=feature_type,
        amp=args.amp,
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
        channels_last=args.channels_last,
        log_interval=args.log_interval,
        desc='Eval',
    )
    _logger.info(f'Eval features shape: {eval_features.shape}')

    # timm datasets don't expose a class list, infer the count from the labels when not given
    num_classes = args.num_classes or int(max(train_labels.max(), eval_labels.max())) + 1
    _logger.info(f'Number of classes: {num_classes}')

    # k-NN classification
    _logger.info(f'Running k-NN classification with k={args.k}...')
    results = knn_classify(
        train_features,
        train_labels,
        eval_features,
        eval_labels,
        k_values=args.k,
        num_classes=num_classes,
        temperature=args.temperature,
        use_weighted=args.use_weighted,
    )

    # Report results
    _logger.info('=' * 50)
    _logger.info('k-NN Results:')
    for k, acc in sorted(results.items()):
        _logger.info(f'  k={k:3d}: {acc:.2f}%')
    _logger.info('=' * 50)

    return results


if __name__ == '__main__':
    main()
