"""Evaluation task abstractions.

This module provides EvalTask classes that mirror TrainingTask but for evaluation.
Each EvalTask receives the full trainable_module (or EMA version) and handles:
- Per-batch forward passes with metric accumulation
- Running metric computation for logging during eval
- Final metric computation at end of eval epoch

Usage pattern:
    eval_task = task.get_eval_task(use_ema=True)
    eval_task.reset()  # Clear accumulators before eval epoch

    for input, target in eval_loader:
        result = eval_task(input, target)
        # result contains running metrics for logging (e.g., 'acc1', 'acc5')

    metrics = eval_task.compute_metrics()  # Final metrics for the epoch
"""

from typing import Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from timm.utils import unwrap_model


def _reduce_counts(counts: List[int], device: torch.device) -> List[int]:
    """Sum exact sample counts once, after all local batches have been processed."""
    if not dist.is_available() or not dist.is_initialized():
        return counts
    stats = torch.tensor(counts, dtype=torch.int64, device='cpu' if dist.get_backend() == 'gloo' else device)
    dist.all_reduce(stats)
    return stats.tolist()


class EvalTask(nn.Module):
    """Base class for evaluation tasks with metric accumulation.

    Receives the full trainable_module (or EMA version) so it can:
    - Access core model via .trainable_module.model for inference
    - Access other components (projector, decoder) for eval loss if needed
    - Decide internally what it needs for evaluation

    Subclasses must implement:
    - reset(): Clear accumulated metrics
    - forward(): Process batch and accumulate metrics, return running values
    - compute_metrics(): Compute final metrics from accumulated values

    Args:
        trainable_module: The trainable module from TrainingTask (or EMA version)
    """

    def __init__(self, trainable_module: nn.Module):
        super().__init__()
        self.trainable_module = trainable_module
        self.trainable_module.eval()
        self.max_samples: Optional[int] = None
        # A rank may have no batches. Parameterless modules can still participate in NCCL reductions.
        param = next(trainable_module.parameters(), None)
        if param is not None:
            self._device = param.device
        elif dist.is_available() and dist.is_initialized() and dist.get_backend() == 'nccl':
            self._device = torch.device('cuda', torch.cuda.current_device())
        else:
            self._device = torch.device('cpu')

    def _valid_rows(
            self,
            output: torch.Tensor,
            target: torch.Tensor,
            seen: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Discard sampler padding after the forward so all ranks run the same collectives."""
        if self.max_samples is None:
            return output, target
        count = max(0, self.max_samples - seen)
        return output[:count], target[:count]

    @property
    def model(self) -> nn.Module:
        """Convenience access to core model.

        Returns .model attribute of trainable_module if it exists,
        otherwise returns trainable_module itself.
        """
        module = unwrap_model(self.trainable_module)
        return getattr(module, 'model', module)

    def reset(self) -> None:
        """Reset accumulated metrics. Call before each eval epoch."""
        raise NotImplementedError

    def forward(
            self,
            input: torch.Tensor,
            target: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Process batch and accumulate metrics.

        Args:
            input: Input tensor [B, C, H, W]
            target: Target labels [B]

        Returns:
            Dictionary with running metrics for logging. All tasks should return
            at least 'output' for compatibility. May include running accuracy, loss, etc.
            Some tasks may only return basic info if per-step metrics are expensive.
        """
        raise NotImplementedError

    def compute_metrics(self) -> Dict[str, float]:
        """Compute final metrics from accumulated values.

        Call at end of eval loop. Returns metrics computed over the full
        evaluation set (e.g., accuracy, F1, mAP).

        Returns:
            Dictionary of metric_name -> metric_value (floats, not tensors)
        """
        raise NotImplementedError


def resolve_pool_type(model: nn.Module, pool: Optional[str] = '') -> Optional[str]:
    """Resolve a feature pooling type, '' / 'default' uses the encoder's ``default_pool_type`` trait.

    Encoder defaults that need head parameters (e.g. 'map' attention pooling) fall back to 'avg', 'token' falls
    back to 'avg' when the encoder has no class token.
    """
    if pool not in ('', 'default'):
        return pool
    traits = getattr(getattr(model, 'encoder', model), 'traits', None)
    default_pool = getattr(traits, 'default_pool_type', 'avg')
    if default_pool == 'token':
        has_cls = getattr(traits, 'has_cls_token', getattr(traits, 'num_prefix_tokens', 0) > 0)
        return 'token' if has_cls else 'avg'
    return default_pool if default_pool in ('avg', 'max') else 'avg'


def pool_features(
        features: torch.Tensor,
        model: nn.Module,
        pool: Optional[str] = '',
) -> torch.Tensor:
    """Pool encoder features to ``[B, D]``.

    Args:
        features: ``[B, N, D]`` tokens (ViT-style), ``[B, C, H, W]`` feature maps (CNN) or already pooled ``[B, D]``.
        model: Encoder (or classifier / wrapper with ``.encoder``) providing ``traits`` for prefix token handling.
        pool: 'avg', 'max', 'token' / 'cls' (first token), 'last' (last token), None (no pooling), or '' to use the
            encoder default (see ``resolve_pool_type``).

    Returns:
        Pooled features.
    """
    if features.dim() == 2:
        return features
    pool = resolve_pool_type(model, pool)
    if features.dim() == 4:
        # NCHW feature maps (CNN encoders) have no prefix / last token, always global pool
        return features.amax(dim=(2, 3)) if pool == 'max' else features.mean(dim=(2, 3))
    if features.dim() != 3:
        raise ValueError(f"Expected 2D, 3D or 4D features, got shape {features.shape}")

    if pool in ('avg', 'max'):
        traits = getattr(getattr(model, 'encoder', model), 'traits', None)
        num_prefix = getattr(traits, 'num_prefix_tokens', 0)
        include_prefix = getattr(traits, 'pool_include_prefix', False)
        if num_prefix and not include_prefix:
            features = features[:, num_prefix:]
        return features.amax(dim=1) if pool == 'max' else features.mean(dim=1)
    elif pool == 'last':
        return features[:, -1]
    elif pool in ('cls', 'token'):
        return features[:, 0]
    elif pool is None:
        return features
    raise ValueError(f"Unknown pooling strategy: {pool}")


def resolve_feature_layers(
        encoder: nn.Module,
        layers: Optional[Sequence[int]],
        norm: str,
) -> List[int]:
    """Validate block indices and resolve them in forward order, including negative indices."""
    if norm not in ('none', 'layer', 'final', 'next'):
        raise ValueError(f'Unknown feature norm {norm!r}.')
    if layers is None:
        if norm != 'final':
            raise ValueError('Selecting a feature norm requires a feature layer.')
        return []
    traits = getattr(encoder, 'traits', None)
    if traits is None or traits.intermediate_type != 'block':
        raise ValueError('Feature layer selection requires block-level intermediates.')
    depth = encoder.num_intermediates
    indices = sorted(i + depth if i < 0 else i for i in layers)
    if not indices or indices[0] < 0 or indices[-1] >= depth:
        raise ValueError(f'Expected feature layers in [{-depth}, {depth - 1}], got {layers}.')
    if len(set(indices)) != len(indices):
        raise ValueError(f'Duplicate feature layers in {layers}.')
    return indices


class FeatureEvalModel(nn.Module):
    """Return a single feature tensor or a list in forward order for a multi-layer search."""

    is_feature_eval_model = True

    def __init__(
            self,
            model: nn.Module,
            layers: Optional[Sequence[int]] = None,
            norm: str = 'final',
    ):
        super().__init__()
        self.model = model
        self.feature_layers = resolve_feature_layers(getattr(model, 'encoder', model), layers, norm)
        self.norm = norm

    def _intermediates(self, encoder: nn.Module, x: torch.Tensor, **kwargs) -> Union[torch.Tensor, List[torch.Tensor]]:
        out = encoder.forward_intermediates(
            x, indices=self.feature_layers, norm=self.norm, stop_early=True, output_fmt='NLC',
            intermediates_only=True, return_prefix_tokens=True, output_dict=True, **kwargs,
        )
        features = out['image_intermediates']
        # Keep the same prefix layout as final features so pooling handles CLS/registers exactly once.
        if 'image_intermediates_prefix' in out:
            features = [torch.cat((p, f), dim=1) for p, f in zip(out['image_intermediates_prefix'], features)]
        return features[0] if len(features) == 1 else features

    def forward(self, input: torch.Tensor) -> Union[torch.Tensor, List[torch.Tensor]]:
        if self.feature_layers:
            return self._intermediates(getattr(self.model, 'encoder', self.model), input)
        if hasattr(self.model, 'forward_features'):
            features = self.model.forward_features(input)
        else:
            features = self.model(input)
        # Ordinary multi-output encoders use their first output for evaluation.
        return features[0] if isinstance(features, (tuple, list)) else features

    def forward_features(self, input: torch.Tensor) -> Union[torch.Tensor, List[torch.Tensor]]:
        return self.forward(input)


class ClassificationEvalTask(EvalTask):
    """Evaluation for classification models with accuracy metrics.

    For classification, trainable_module IS the model. Accumulates predictions
    and targets for computing accuracy metrics.

    Running metrics: acc1, acc5 (incremental, updated each batch)
    Final metrics: acc1, acc5, loss, eval_samples

    Args:
        trainable_module: The trainable module from TrainingTask (or EMA version)
        topk: Tuple of k values for top-k accuracy (default: (1, 5))
        store_predictions: What to store for advanced metrics:
            - False: Don't store (default, memory efficient)
            - 'argmax': Store predicted class indices (for F1, confusion matrix)
            - 'logits': Store full logits (for calibration, soft metrics)

    Example:
        >>> eval_task = ClassificationEvalTask(model)
        >>> eval_task.reset()
        >>> for input, target in loader:
        >>>     result = eval_task(input, target)
        >>>     print(f"Running acc1: {result['acc1'].item():.2f}%")
        >>> metrics = eval_task.compute_metrics()
        >>> print(f"Final acc1: {metrics['acc1']:.2f}%")
    """

    def __init__(
            self,
            trainable_module: nn.Module,
            topk: Tuple[int, ...] = (1, 5),
            store_predictions: Union[bool, str] = False,
    ):
        self.topk = topk
        self.store_predictions = store_predictions
        super().__init__(trainable_module)
        self.reset()

    def reset(self) -> None:
        """Reset accumulated metrics."""
        self._correct = {k: 0 for k in self.topk}
        self._loss_sum = 0.
        self._total = 0

        if self.store_predictions:
            self._predictions: List[torch.Tensor] = []
            self._targets: List[torch.Tensor] = []

    def forward(
            self,
            input: torch.Tensor,
            target: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Forward pass with metric accumulation.

        Args:
            input: Input tensor [B, C, H, W]
            target: Target labels [B]

        Returns:
            Dictionary containing:
                - 'output': Model logits [B, num_classes]
                - 'acc1': Running top-1 accuracy (percentage)
                - 'acc5': Running top-5 accuracy (percentage, if in topk)
        """
        with torch.no_grad():
            output = self.trainable_module(input)
            if isinstance(output, (tuple, list)):
                output = output[0]
            output, target = self._valid_rows(output, target, self._total)
            batch_size = target.size(0)
            self._device = output.device
            self._loss_sum += F.cross_entropy(output.float(), target, reduction='sum')

            # Compute batch accuracy
            maxk = min(max(self.topk), output.size(1))
            _, pred = output.topk(maxk, dim=1, largest=True, sorted=True)
            pred = pred.t()
            correct = pred.eq(target.view(1, -1).expand_as(pred))

            # Accumulate correct counts
            for k in self.topk:
                self._correct[k] += correct[:k].sum()
            self._total += batch_size

            # Store predictions if requested
            if self.store_predictions == 'logits':
                self._predictions.append(output.cpu())
                self._targets.append(target.cpu())
            elif self.store_predictions == 'argmax':
                self._predictions.append(output.argmax(dim=1).cpu())
                self._targets.append(target.cpu())

            # Return running metrics
            result = {'output': output}
            for k in self.topk:
                result[f'acc{k}'] = 100.0 * self._correct[k] / max(1, self._total)
            return result

    def compute_metrics(self) -> Dict[str, float]:
        """Compute sample-weighted cross-entropy and top-k accuracy across ranks."""
        distributed = dist.is_available() and dist.is_initialized()
        device = self._device if not distributed or dist.get_backend() != 'gloo' else torch.device('cpu')
        counts = [self._total] + [int(n) for n in self._correct.values()]
        total, *correct = _reduce_counts(counts, device)
        loss_sum = torch.as_tensor(self._loss_sum, dtype=torch.float32, device=device).clone()
        if distributed:
            dist.all_reduce(loss_sum)
        metrics = {f'acc{k}': 100.0 * n / max(1, total) for k, n in zip(self.topk, correct)}
        metrics['loss'] = loss_sum.item() / max(1, total)
        metrics['eval_samples'] = float(total)
        return metrics

    def get_predictions(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get all stored predictions and targets.

        Only available if store_predictions was set to 'argmax' or 'logits'.

        Returns:
            Tuple of (predictions, targets)
            - If store_predictions='logits': predictions are [N, num_classes]
            - If store_predictions='argmax': predictions are [N]

        Raises:
            RuntimeError: If store_predictions was False or no data accumulated
        """
        if not self.store_predictions:
            raise RuntimeError("Predictions not stored. Set store_predictions='argmax' or 'logits'.")
        if not self._predictions:
            raise RuntimeError("No predictions accumulated. Run forward() first.")

        return torch.cat(self._predictions, dim=0), torch.cat(self._targets, dim=0)


class MultiLabelEvalTask(EvalTask):
    """Evaluation for multi-label classification: BCE loss, macro mAP, and micro / macro / sample F1.

    Wraps timm's MultiLabelClassificationEvaluator. Predictions are kept on CPU and gathered across ranks once in
    compute_metrics(), metrics are percentages (loss excepted).

    Running metrics: loss
    Final metrics: loss, map, micro_f1, macro_f1, sample_f1

    Args:
        trainable_module: The trainable module from TrainingTask (or EMA version)
        threshold: Sigmoid probability threshold for the F1 metrics.
    """

    def __init__(
            self,
            trainable_module: nn.Module,
            threshold: float = 0.5,
    ):
        from timm.task.evaluator import MultiLabelClassificationEvaluator

        super().__init__(trainable_module)
        self.evaluator = MultiLabelClassificationEvaluator(device=self._device, threshold=threshold)

    def reset(self) -> None:
        """Reset accumulated predictions and loss."""
        self.evaluator.reset()

    def forward(
            self,
            input: torch.Tensor,
            target: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Forward pass, accumulating predictions for the epoch metrics.

        Args:
            input: Input tensor [B, C, H, W]
            target: Dense targets [B, num_classes]

        Returns:
            Dictionary containing 'output' (logits) and the running 'loss'.
        """
        with torch.no_grad():
            output = self.trainable_module(input)
            if isinstance(output, (tuple, list)):
                output = output[0]
            self.evaluator.max_samples = self.max_samples
            self.evaluator.update(output, target)
        result = {'output': output}
        result.update({k: torch.tensor(v) for k, v in self.evaluator.summary().items()})
        return result

    def compute_metrics(self) -> Dict[str, float]:
        """Compute final metrics over the full evaluation set, gathered across distributed ranks."""
        distributed = dist.is_available() and dist.is_initialized()
        metrics = dict(self.evaluator.compute(distributed=distributed))
        metrics['eval_samples'] = float(_reduce_counts([self.evaluator.num_samples], self.evaluator.device)[0])
        return metrics


def knn_correct_counts(
        gallery: torch.Tensor,
        gallery_labels: torch.Tensor,
        queries: torch.Tensor,
        query_labels: torch.Tensor,
        k_values: Sequence[int],
        device: torch.device,
        num_classes: Optional[int] = None,
        temperature: Optional[float] = None,
) -> Dict[int, int]:
    """Count correct k-NN predictions, using majority votes or temperature-weighted cosine similarities."""
    if not k_values or min(k_values) < 1 or not len(gallery):
        raise ValueError('k-NN requires positive k values and a nonempty gallery.')
    if temperature is not None and temperature <= 0:
        raise ValueError('Weighted k-NN requires a positive temperature.')
    if num_classes is None:
        num_classes = int(gallery_labels.max().item()) + 1

    gallery = gallery.to(device=device, dtype=torch.float32)
    gallery_labels = gallery_labels.to(device=device, dtype=torch.long)
    max_k = min(max(k_values), len(gallery))
    correct = {k: torch.zeros((), dtype=torch.long, device=device) for k in k_values}
    # Bound the size of the query x gallery similarity matrix.
    for features, targets in zip(queries.split(256), query_labels.split(256)):
        similarities = features.to(device=device, dtype=torch.float32) @ gallery.T
        scores, indices = similarities.topk(max_k, dim=1)
        del similarities
        neighbors = gallery_labels[indices]
        targets = targets.to(device)
        for k in correct:
            labels = neighbors[:, :k]
            if temperature is None:
                predictions = labels.mode(dim=1).values
            else:
                weights = (scores[:, :k] / temperature).softmax(dim=1)
                votes = weights.new_zeros(len(features), num_classes)
                votes.scatter_add_(1, labels, weights)
                predictions = votes.argmax(dim=1)
            correct[k] += (predictions == targets).sum()
    return {k: count.item() for k, count in correct.items()}


class SSLEvalTask(EvalTask):
    """Evaluation for SSL models with feature extraction and optional KNN.

    Extracts and accumulates features from the core model for downstream
    evaluation like KNN classification or linear probing.

    Always accumulates features internally. If gallery is set via set_gallery(),
    computes KNN accuracy in compute_metrics().

    Running metrics: num_samples (KNN is expensive per-batch)
    Final metrics: knn_acc (if gallery set), eval_samples

    Args:
        trainable_module: The trainable module from TrainingTask (or EMA version)
        pool: Pooling strategy for features ('avg', 'max', 'last', 'cls', None, or '' for the encoder default)
        knn_k: Number of neighbors for KNN evaluation (default: 20)
        knn_temperature: Temperature for weighted KNN voting (default: 0.07)

    Example:
        >>> eval_task = SSLEvalTask(trainable_module, pool='avg')
        >>> eval_task.reset()
        >>> for input, target in loader:
        >>>     result = eval_task(input, target)
        >>> metrics = eval_task.compute_metrics()
        >>> print(f"Samples: {metrics['eval_samples']}")
    """

    def __init__(
            self,
            trainable_module: nn.Module,
            pool: Optional[str] = 'avg',
            knn_k: int = 20,
            knn_temperature: float = 0.07,
    ):
        self.pool = pool
        self.knn_k = knn_k
        self.knn_temperature = knn_temperature
        super().__init__(trainable_module)
        self.reset()

    def reset(self) -> None:
        """Reset accumulated features and targets."""
        self._features: List[torch.Tensor] = []
        self._targets: List[torch.Tensor] = []
        self._total = 0
        self._gallery_features: Optional[torch.Tensor] = None
        self._gallery_targets: Optional[torch.Tensor] = None

    def set_gallery(self, features: torch.Tensor, targets: torch.Tensor) -> None:
        """Set gallery (reference) features for KNN evaluation.

        Call this AFTER extracting features from training set,
        BEFORE running eval on validation set.

        Args:
            features: Gallery features [N_gallery, D] (should be L2 normalized)
            targets: Gallery labels [N_gallery]
        """
        self._gallery_features = features
        self._gallery_targets = targets

    def _pool_features(self, features: torch.Tensor) -> torch.Tensor:
        """Pool features to [B, D], see ``pool_features``."""
        return pool_features(features, self.model, self.pool)

    def forward(
            self,
            input: torch.Tensor,
            target: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Extract features and accumulate for KNN evaluation.

        Args:
            input: Input tensor [B, C, H, W] or [B, V, C, H, W] for multi-view
            target: Target labels [B]

        Returns:
            Dictionary containing:
                - 'features': Extracted features [B, D]
                - 'target': Target labels [B]
                - 'num_samples': Running total of accumulated samples
        """
        with torch.no_grad():
            # Handle multi-view input by taking first view
            if input.dim() == 5:
                input = input[:, 0]

            # Get features from core model
            if getattr(self.trainable_module, 'is_feature_eval_model', False):
                features = self.trainable_module(input)
            elif hasattr(self.model, 'forward_features'):
                features = self.model.forward_features(input)
            else:
                features = self.model(input)

            # Apply pooling
            features = self._pool_features(features)
            self._device = features.device
            features, target = self._valid_rows(features, target, self._total)

            # L2 normalize features for KNN
            features = F.normalize(features.float(), dim=1)

            # Accumulate (store on CPU to save GPU memory)
            self._features.append(features.cpu())
            self._targets.append(target.cpu())
            self._total += target.size(0)

            return {
                'features': features,
                'target': target,
                'num_samples': torch.tensor(self._total),
            }

    def compute_metrics(self) -> Dict[str, float]:
        """Compute KNN accuracy from accumulated features.

        If gallery was set via set_gallery(), computes KNN accuracy.
        Otherwise just returns sample count.

        Returns:
            Dictionary with knn_acc (if gallery set) and eval_samples
        """
        metrics = {'eval_samples': float(self._total)}

        if self._gallery_features is not None:
            correct = 0
            if self._total:
                features, targets = self.get_features()
                counts = knn_correct_counts(
                    self._gallery_features,
                    self._gallery_targets,
                    features,
                    targets,
                    [self.knn_k],
                    self._device,
                    temperature=self.knn_temperature,
                )
                correct = counts[self.knn_k]
            correct, total = _reduce_counts([correct, self._total], self._device)
            metrics['eval_samples'] = float(total)
            metrics['knn_acc'] = 100.0 * correct / max(1, total)
        return metrics

    def get_features(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get all accumulated features and targets.

        Useful for extracting gallery features or for linear probe training.

        Returns:
            Tuple of (features [N, D], targets [N])

        Raises:
            RuntimeError: If no features have been accumulated
        """
        if not self._features:
            raise RuntimeError("No features accumulated. Run forward() first.")

        return torch.cat(self._features, dim=0), torch.cat(self._targets, dim=0)
