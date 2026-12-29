"""iBOT self-distillation with a shared image and patch projection head."""

import math
from typing import Any, Dict, Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from ..arch import ImageEncoder
from .eval_task import SSLEvalTask
from .mim import mim_patch_size
from .task import TrainingTask


class _IBOTModule(nn.Module):
    def __init__(self, model: ImageEncoder, hidden_dim: int, out_dim: int) -> None:
        super().__init__()
        self.model = model
        self.projector = nn.Sequential(
            nn.Linear(model.embed_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 256),
        )
        self.prototypes = nn.Linear(256, out_dim, bias=False)
        self.projector.to(next(model.parameters()))
        self.prototypes.to(next(model.parameters()))

    def _project(self, x: torch.Tensor) -> torch.Tensor:
        return self.prototypes(F.normalize(self.projector(x), dim=-1))

    def _features(
            self,
            views: torch.Tensor,
            mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        tokens = self.model(views.flatten(0, 1), patch_mask=mask).unflatten(0, views.shape[:2])
        patches = tokens[:, :, self.model.num_prefix_tokens:]
        image = tokens[:, :, 0] if self.model.traits.has_cls_token else patches.mean(dim=2)
        return image, patches

    def forward(
            self,
            global_views: torch.Tensor,
            mask: Optional[torch.Tensor] = None,
            local_views: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        image, patches = self._features(global_views, mask)
        if local_views is not None:
            local_image, _ = self._features(local_views)
            image = torch.cat((image, local_image), dim=1)
        return self._project(image), self._project(patches)


class IBOTTask(TrainingTask):
    """Distill across crops for images and within each global crop for masked patches.

    The teacher sees only unmasked global views. For scheduled training, call
    set_epoch before each epoch and update_ema with the one-based global optimizer
    step after each update. Standalone callers can use update_ema() for fixed momentum.
    """

    def __init__(
            self,
            model: ImageEncoder,
            out_dim: int = 2048,
            hidden_dim: int = 2048,
            student_temp: float = 0.1,
            teacher_temp: float = 0.04,
            center_momentum: float = 0.9,
            teacher_momentum: float = 0.996,
            patch_weight: float = 1.,
            ema_dtype: Optional[torch.dtype] = None,
            seed: int = 0,
            warmup_teacher_temp: float = 0.04,
            warmup_teacher_temp_epochs: int = 0,
            teacher_momentum_end: Optional[float] = None,
            **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.patch_size = mim_patch_size(model, replace=True)
        if min(student_temp, teacher_temp, warmup_teacher_temp) <= 0 or patch_weight < 0:
            raise ValueError('iBOT temperatures must be positive and patch_weight nonnegative.')
        if warmup_teacher_temp_epochs < 0:
            raise ValueError('iBOT temperature warmup epochs must be nonnegative.')
        if not (0 <= center_momentum < 1 and 0 <= teacher_momentum < 1):
            raise ValueError('iBOT momentum values must be in [0, 1).')
        if teacher_momentum_end is not None and not teacher_momentum <= teacher_momentum_end <= 1:
            raise ValueError('iBOT final momentum must be between the initial momentum and 1.')
        self.student_temp = student_temp
        self.teacher_temp = teacher_temp
        self.teacher_temp_end = teacher_temp
        self.warmup_teacher_temp = warmup_teacher_temp
        self.warmup_teacher_temp_epochs = warmup_teacher_temp_epochs
        self.teacher_momentum = teacher_momentum
        self.teacher_momentum_end = teacher_momentum_end
        self.total_steps = 0
        self.center_momentum = center_momentum
        self.patch_weight = patch_weight
        self.pool = 'token' if model.traits.has_cls_token else 'avg'
        self.trainable_module = _IBOTModule(model, hidden_dim, out_dim)
        self.setup_ema(decay=teacher_momentum, dtype=ema_dtype, stochastic_rounding_seed=seed).requires_grad_(False)
        self.register_buffer('centers', torch.zeros(2, out_dim, device=next(model.parameters()).device))

    def set_epoch(self, epoch: int, num_epochs: int, updates_per_epoch: int) -> None:
        """Set teacher temperature and the full momentum horizon, including on resume."""
        self.total_steps = num_epochs * updates_per_epoch
        if epoch < self.warmup_teacher_temp_epochs:
            t = epoch / max(1, self.warmup_teacher_temp_epochs - 1)
            self.teacher_temp = self.warmup_teacher_temp + t * (self.teacher_temp_end - self.warmup_teacher_temp)
        else:
            self.teacher_temp = self.teacher_temp_end

    def update_ema(self, step: Optional[int] = None) -> None:
        """Apply teacher momentum from the first optimizer update."""
        if self.teacher_momentum_end is not None:
            if not self.total_steps or step is None or step < 1:
                raise ValueError('Scheduled iBOT momentum requires set_epoch and a positive optimizer step.')
            t = min(1., (step - 1) / max(1, self.total_steps - 1))
            weight = 0.5 * (1. - math.cos(math.pi * t))
            self.trainable_module_ema.decay = self.teacher_momentum + weight * (
                self.teacher_momentum_end - self.teacher_momentum
            )
        # ModelEmaV3 would otherwise copy the student on step one, discarding the initial teacher.
        super().update_ema()

    def prepare_distributed(self, device_ids: Optional[list] = None, **ddp_kwargs) -> 'IBOTTask':
        super().prepare_distributed(device_ids=device_ids, **ddp_kwargs)
        # DDP broadcasts the student after the teacher has already been copied.
        for tensor in self.trainable_module_ema.module.state_dict().values():
            dist.broadcast(tensor, src=0)
        return self

    def get_task_state(self, module: Optional[nn.Module] = None, ema: bool = False) -> Dict[str, Any]:
        return {} if ema else {'centers': self.centers.detach().clone()}

    def load_task_state(
            self,
            state: Optional[Dict[str, Any]],
            strict: bool = True,
            module: Optional[nn.Module] = None,
            ema: bool = False,
    ) -> None:
        if not ema:
            if state and 'centers' in state:
                self.centers.copy_(state['centers'])
            elif strict:
                raise ValueError('Missing iBOT centers in task checkpoint.')

    def get_eval_task(self, use_ema: bool = True) -> SSLEvalTask:
        return SSLEvalTask(self.get_trainable_module(use_ema=use_ema), pool=self.pool)

    @torch.no_grad()
    def _teacher_targets(self, views: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        teacher = self.get_eval_model(ema=True).eval()
        images, patches = teacher(views.to(dtype=next(teacher.parameters()).dtype))
        images, patches = images.float(), patches.float()
        image_probs = ((images - self.centers[0]) / self.teacher_temp).softmax(dim=-1)
        patch_probs = ((patches - self.centers[1]) / self.teacher_temp).softmax(dim=-1)
        if self.training:
            means = torch.stack((images.mean((0, 1)), patches.mean((0, 1, 2))))
            if dist.is_initialized():
                dist.all_reduce(means)
                means.div_(dist.get_world_size())
            self.centers.lerp_(means.to(self.centers.dtype), 1 - self.center_momentum)
        return image_probs, patch_probs

    def forward(
            self,
            input: Dict[str, torch.Tensor],
            target: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Consume global and optional local crops and boolean global_mask from MultiCropCollator."""
        views, mask = input['global'], input['global_mask']
        batch, num_global, _, h, w = views.shape
        if num_global < 2:
            raise ValueError('iBOT requires at least two global views.')
        if h % self.patch_size or w % self.patch_size:
            raise ValueError('iBOT global crops must consist of complete patches.')
        if mask.dtype != torch.bool or mask.shape != (batch, num_global, h * w // self.patch_size ** 2):
            raise ValueError('global_mask must be boolean with one entry per global patch.')
        teacher_image, teacher_patch = self._teacher_targets(views)
        images, patches = self.trainable_module(views, mask.flatten(0, 1), input.get('local'))
        image_logp = (images.float() / self.student_temp).log_softmax(dim=-1)
        patch_logp = (patches.float() / self.student_temp).log_softmax(dim=-1)

        # Skip same-view pairs for global image matching. Local crops match every teacher view.
        pairs = -(teacher_image.unsqueeze(2) * image_logp.unsqueeze(1)).sum(-1)
        same = torch.eye(num_global, images.shape[1], dtype=torch.bool, device=images.device)
        image_loss = pairs.masked_fill(same, 0).sum() / (batch * num_global * (images.shape[1] - 1))
        errors = -(teacher_patch * patch_logp).sum(-1)
        patch_loss = ((errors * mask).sum(-1) / mask.sum(-1).clamp_min(1)).mean()
        return dict(
            loss=image_loss + self.patch_weight * patch_loss,
            image_loss=image_loss,
            patch_loss=patch_loss,
            output=images,
        )
