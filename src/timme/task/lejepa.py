"""LeJEPA (Lean Joint-Embedding Predictive Architecture) training task.

LeJEPA is a self-supervised learning method that uses:
- SIGReg (Sketched Isotropic Gaussian Regularization) to constrain embeddings
- Invariance loss across multiple augmented views
- Single hyperparameter (lambda) for loss weighting

Reference:
    Balestriero & LeCun, "LeJEPA: Provable and Scalable Self-Supervised Learning
    Without the Heuristics", arXiv:2511.08544, 2025.
"""

import logging
from typing import Dict, Optional, Union

import torch
import torch.distributed as dist
import torch.nn as nn
from timm.layers import convert_sync_batchnorm
from timm.utils import unwrap_model

from timme.data import split_multicrop_input
from .task import TrainingTask
from .eval_task import FeatureEvalModel, SSLEvalTask, pool_features

_logger = logging.getLogger(__name__)


def _forward_features(model: nn.Module, input: torch.Tensor) -> torch.Tensor:
    if hasattr(model, 'forward_features'):
        return model.forward_features(input)
    return model(input)


def _all_reduce_mean(x: torch.Tensor) -> torch.Tensor:
    """Differentiable mean across ranks (the backward sums gradients, which DDP's grad averaging expects)."""
    from torch.distributed.nn.functional import all_reduce
    return all_reduce(x, op=dist.ReduceOp.SUM) / dist.get_world_size()


class SIGReg(nn.Module):
    """Sketched Isotropic Gaussian Regularization loss.

    Statistical test that constrains embeddings to follow an isotropic Gaussian
    distribution using random slicing and the Epps-Pulley characteristic function test.

    The loss measures deviation from Gaussianity by comparing the empirical
    characteristic function to the theoretical Gaussian characteristic function
    along random 1D projections.

    Following the reference implementation, the test is computed in float32 over the global batch: the empirical
    characteristic function is averaged across distributed ranks and the slice directions are drawn from a
    step-seeded generator so every rank tests the same directions.

    Args:
        num_knots: Number of quadrature points for numerical integration (default: 17)
        num_slices: Number of random 1D projections for slicing (default: 256)
        t_max: Maximum integration bound (default: 3.0)
        seed: Base seed for the per-step slice directions, must match across ranks.
        distributed: Reduce the statistic over all ranks when torch.distributed is initialized.

    Example:
        >>> sigreg = SIGReg(num_slices=256)
        >>> projections = torch.randn(4, 32, 128)  # [V, B, proj_dim]
        >>> loss = sigreg(projections)
    """

    def __init__(
            self,
            num_knots: int = 17,
            num_slices: int = 256,
            t_max: float = 3.0,
            seed: int = 0,
            distributed: bool = True,
    ):
        super().__init__()
        self.num_slices = num_slices
        self.seed = seed
        self.distributed = distributed
        self.step = 0
        self._generator: Optional[torch.Generator] = None

        # Quadrature weights for trapezoidal integration on [0, t_max]
        # We use symmetry of ECF to integrate on [0, t_max] and double
        t = torch.linspace(0, t_max, num_knots, dtype=torch.float32)
        dt = t_max / (num_knots - 1)
        weights = torch.full((num_knots,), 2 * dt, dtype=torch.float32)
        weights[[0, -1]] = dt  # Trapezoidal rule endpoints

        # Gaussian characteristic function: exp(-t^2 / 2)
        phi_gaussian = torch.exp(-t.square() / 2.0)

        self.register_buffer("t", t, persistent=False)
        self.register_buffer("phi_gaussian", phi_gaussian, persistent=False)
        self.register_buffer("weights", weights * phi_gaussian, persistent=False)

    def _slice_directions(self, dim: int, device: torch.device) -> torch.Tensor:
        """Unit-norm random directions [dim, num_slices], identical across ranks for a given step."""
        if self._generator is None or self._generator.device != device:
            self._generator = torch.Generator(device=device)
        self._generator.manual_seed(self.seed + self.step)
        self.step += 1
        A = torch.randn(dim, self.num_slices, device=device, dtype=torch.float32, generator=self._generator)
        return A / A.norm(p=2, dim=0, keepdim=True)

    def forward(self, proj: torch.Tensor) -> torch.Tensor:
        """Compute SIGReg loss.

        Args:
            proj: Projected embeddings [V, B, proj_dim] or [B, proj_dim]
                  where V is number of views, B is batch size

        Returns:
            Scalar loss value (test statistic averaged over views and slices)
        """
        # Handle both [V, B, D] and [B, D] inputs
        if proj.dim() == 2:
            proj = proj.unsqueeze(0)

        # The statistic measures O(1/sqrt(N)) deviations of cos / sin means, too fine for low precision
        with torch.autocast(device_type=proj.device.type, enabled=False):
            proj = proj.float()
            A = self._slice_directions(proj.size(-1), proj.device)

            # Project onto random directions and evaluate at quadrature points: [V, B, num_slices, num_knots]
            x_t = (proj @ A).unsqueeze(-1) * self.t.float()

            # ECF components E[cos(tx)] and E[sin(tx)], averaged over the batch: [V, num_slices, num_knots]
            cos_mean = x_t.cos().mean(dim=-3)
            sin_mean = x_t.sin().mean(dim=-3)

            num_samples = proj.size(-2)
            if self.distributed and dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
                # Test the global batch, every rank computes the same statistic
                cos_mean = _all_reduce_mean(cos_mean)
                sin_mean = _all_reduce_mean(sin_mean)
                num_samples *= dist.get_world_size()

            # Squared error from Gaussian ECF (which has sin component = 0)
            err = (cos_mean - self.phi_gaussian.float()).square() + sin_mean.square()

            # Weighted integration and scale by (global) sample count
            statistic = (err @ self.weights.float()) * num_samples

        return statistic.mean()


class LeJEPATrainableModule(nn.Module):
    """Trainable module for LeJEPA containing model and projector.

    Wraps the encoder model and adds a projector MLP. All trainable forward
    operations happen inside forward() for proper DDP/FSDP wrapping.

    Args:
        model: Backbone encoder model. Prefer a bare timme ImageEncoder.
        proj_dim: Output dimension of projector (default: 128)
        proj_hidden: Hidden dimension of projector MLP (default: 2048)
        proj_layers: Number of hidden layers in projector (default: 2)
        pool: Embedding pooling, '' uses the encoder's default_pool_type (see ``pool_features``).
    """

    def __init__(
            self,
            model: nn.Module,
            proj_dim: int = 128,
            proj_hidden: int = 2048,
            proj_layers: int = 2,
            pool: str = '',
    ):
        super().__init__()
        self.model = model  # Core encoder model
        self.pool = pool

        # Get encoder output dimension
        num_features = getattr(model, 'num_features', None)
        if num_features is None:
            num_features = getattr(model, 'output_dim', None)
        if num_features is None and hasattr(model, 'encoder'):
            num_features = getattr(model.encoder, 'output_dim', None)
        if num_features is None:
            raise ValueError(
                f"Model {model.__class__.__name__} must have 'num_features' or 'output_dim' attribute. "
                "timme encoders expose output_dim; timm classifiers usually expose num_features."
            )

        # Build projector MLP: Linear -> BN -> GELU -> ... -> Linear
        layers = []
        in_dim = num_features
        for i in range(proj_layers):
            layers.extend([
                nn.Linear(in_dim, proj_hidden),
                nn.BatchNorm1d(proj_hidden),
                nn.GELU(),
            ])
            in_dim = proj_hidden
        layers.append(nn.Linear(proj_hidden, proj_dim))

        self.projector = nn.Sequential(*layers)

    def _encode(self, views: torch.Tensor) -> torch.Tensor:
        """Encode and pool [B, V, C, H, W] views to [B * V, D] embeddings."""
        # timme encoders return features directly from forward()
        embeddings = _forward_features(self.model, views.flatten(0, 1))
        return pool_features(embeddings, self.model, self.pool)

    def forward(
            self,
            x: Union[torch.Tensor, Dict[str, torch.Tensor]],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass through encoder and projector.

        Args:
            x: Multi-view input images, [B, V, C, H, W] or a multi-crop dict with 'global' [B, Vg, C, H, W] and
                optional 'local' [B, Vl, C, h, w] views. Each resolution is encoded separately.

        Returns:
            Tuple of:
                - embeddings: Pooled encoder outputs [B*V, num_features] (for optional probe), global views first
                - projections: Projector outputs [V, B, proj_dim] with global views first (for loss computation)
        """
        global_views, local_views = split_multicrop_input(x)
        if global_views.dim() != 5:
            raise ValueError(
                f"LeJEPA expects multi-view input [B, V, C, H, W] but got shape {global_views.shape}. "
                f"Make sure you're using create_multiview_train_loader() or a multi-view dataset."
            )
        B = global_views.shape[0]
        groups = [global_views] if local_views is None else [global_views, local_views]
        embeddings = torch.cat([self._encode(views) for views in groups])  # [B*Vg (+ B*Vl), D]

        # Single projector pass over all views so projector BN statistics cover global + local crops
        projections = self.projector(embeddings)
        # Per group [B*V, proj_dim] -> [V, B, proj_dim], then concat views with global first
        projections = projections.split([B * views.shape[1] for views in groups])
        projections = torch.cat([p.unflatten(0, (B, -1)).transpose(0, 1) for p in projections])

        return embeddings, projections


class LeJEPATask(TrainingTask):
    """LeJEPA self-supervised training task.

    Combines SIGReg loss (ensures Gaussian embedding distribution) with
    invariance loss (views of same image should have similar embeddings).

    Loss = lambda * SIGReg + (1 - lambda) * Invariance

    Args:
        model: Encoder model. Prefer a bare timme ImageEncoder with output_dim.
        proj_dim: Projector output dimension (default: 128)
        proj_hidden: Projector hidden dimension (default: 2048)
        proj_layers: Number of projector hidden layers (default: 2)
        lamb: Loss weighting hyperparameter (default: 0.02)
            - Higher lambda = more weight on SIGReg (Gaussianity)
            - Lower lambda = more weight on invariance
        num_slices: Number of random projections for SIGReg (default: 256)
        num_knots: Quadrature points for SIGReg integration (default: 17)
        pool: Embedding pooling for training and kNN eval, '' uses the encoder's default_pool_type
        sync_bn: Convert projector BatchNorm to SyncBatchNorm (distributed training)
        seed: Base seed for SIGReg slice directions, must match across ranks
        device: Device for task components
        dtype: Data type for task components
        verbose: Whether to log task configuration

    Example:
        >>> # With a timme encoder
        >>> model = timme.create_encoder('vit_small_patch16_224', dynamic_img_size=True)
        >>> task = LeJEPATask(model, proj_dim=128, lamb=0.02)
        >>>
        >>> # Forward pass with multi-view input
        >>> x = torch.randn(32, 4, 3, 224, 224)  # [B, V, C, H, W]
        >>> output = task(x)
        >>> loss = output['loss']
        >>>
        >>> # Multi-crop: invariance pulls every view to the mean of the global views
        >>> x = {'global': torch.randn(32, 2, 3, 224, 224), 'local': torch.randn(32, 6, 3, 96, 96)}
        >>> output = task(x)
    """

    def __init__(
            self,
            model: nn.Module,
            proj_dim: int = 128,
            proj_hidden: int = 2048,
            proj_layers: int = 2,
            lamb: float = 0.02,
            num_slices: int = 256,
            num_knots: int = 17,
            pool: str = '',
            sync_bn: bool = False,
            seed: int = 0,
            device: Optional[torch.device] = None,
            dtype: Optional[torch.dtype] = None,
            verbose: bool = True,
    ):
        super().__init__(device=device, dtype=dtype, verbose=verbose)

        self.trainable_module = LeJEPATrainableModule(
            model=model,
            proj_dim=proj_dim,
            proj_hidden=proj_hidden,
            proj_layers=proj_layers,
            pool=pool,
        )
        if sync_bn:
            # The encoder is converted at creation, the projector is created here
            self.trainable_module.projector = convert_sync_batchnorm(self.trainable_module.projector)
        self.sigreg = SIGReg(num_knots=num_knots, num_slices=num_slices, seed=seed)
        self.lamb = lamb
        self.pool = pool

        # Move to device/dtype (encoder already on device, but projector and sigreg need moving)
        if device is not None or dtype is not None:
            self.trainable_module.projector.to(device=device, dtype=dtype)
            self.sigreg.to(device=device)

        if self.verbose:
            _logger.info(
                f"LeJEPATask: proj_dim={proj_dim}, proj_hidden={proj_hidden}, "
                f"proj_layers={proj_layers}, lambda={lamb}, num_slices={num_slices}, pool={pool or 'default'}"
            )

    def get_task_state(self, module: Optional[nn.Module] = None, ema: bool = False) -> dict[str, int]:
        # Count forwards, including each microbatch during gradient accumulation.
        return {} if ema else {'sigreg_step': self.sigreg.step}

    def load_task_state(
            self,
            state: Optional[dict[str, int]],
            strict: bool = True,
            module: Optional[nn.Module] = None,
            ema: bool = False,
    ) -> None:
        if not ema:
            self.sigreg.step = (state or {}).get('sigreg_step', 0)

    def get_eval_task(self, use_ema: bool = True) -> SSLEvalTask:
        """Get evaluation task for feature extraction.

        Args:
            use_ema: If True and EMA exists, use EMA weights for evaluation

        Returns:
            SSLEvalTask pooling the same embedding that is trained
        """
        if use_ema and self.has_ema():
            module = self.get_eval_model(ema=True)
        else:
            module = getattr(self, 'eval_feature_model', None)
            if module is None:
                module = self.get_trainable_module(use_ema=False)
        return SSLEvalTask(module, pool=self.pool)

    def compile(
            self,
            backend: str = 'inductor',
            mode: Optional[str] = None,
            **compile_kwargs,
    ) -> nn.Module:
        """Compile the DDP/train wrapper and keep a compiled eval encoder path."""
        trainable = self.get_trainable_module()
        self._maybe_disable_ddp_dynamo_optimizer(trainable)
        raw_trainable = unwrap_model(trainable)
        self.eval_feature_model = torch.compile(
            FeatureEvalModel(raw_trainable.model),
            backend=backend,
            mode=mode,
            **compile_kwargs,
        )
        self.trainable_module = torch.compile(
            trainable,
            backend=backend,
            mode=mode,
            **compile_kwargs,
        )
        return self.trainable_module

    def forward(
            self,
            input: Union[torch.Tensor, Dict[str, torch.Tensor]],
            target: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Forward pass with LeJEPA loss computation.

        Args:
            input: Multi-view input images [B, V, C, H, W], or a multi-crop dict with 'global' and 'local' views
            target: Ignored (self-supervised task)

        Returns:
            Dictionary containing:
                - 'loss': Combined LeJEPA loss (for optimization)
                - 'output': Encoder embeddings [V*B, num_features] (for metrics/probing)
                - 'sigreg_loss': SIGReg component (for logging)
                - 'inv_loss': Invariance component (for logging)
        """
        global_views, local_views = split_multicrop_input(input)
        num_global = global_views.shape[1]
        num_local = local_views.shape[1] if local_views is not None else 0
        if num_global < 1 or num_global + num_local < 2:
            raise ValueError('LeJEPA requires at least two views, including at least one global view.')
        embeddings, projections = self.trainable_module(input)

        # SIGReg loss - constrain every view's projections to an isotropic Gaussian
        sigreg_loss = self.sigreg(projections)

        # Invariance loss - all views (global + local) are pulled to the center of the global views
        # centers: [1, B, proj_dim], projections: [V, B, proj_dim]
        centers = projections[:num_global].mean(dim=0, keepdim=True)
        inv_loss = (centers - projections).square().mean()

        # Combined loss with single hyperparameter
        total_loss = sigreg_loss * self.lamb + inv_loss * (1.0 - self.lamb)

        return {
            'loss': total_loss,
            'output': embeddings,
            'sigreg_loss': sigreg_loss,
            'inv_loss': inv_loss,
        }
