"""iBOT self-distillation with a shared image and patch projection head."""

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

    The training loop calls update_ema after optimizer steps. Standalone callers
    should do the same. The teacher sees only unmasked global views.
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
            **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.patch_size = mim_patch_size(model, replace=True)
        if min(student_temp, teacher_temp) <= 0 or patch_weight < 0:
            raise ValueError('iBOT temperatures must be positive and patch_weight nonnegative.')
        if not (0 <= center_momentum < 1 and 0 <= teacher_momentum < 1):
            raise ValueError('iBOT momentum values must be in [0, 1).')
        self.student_temp = student_temp
        self.teacher_temp = teacher_temp
        self.center_momentum = center_momentum
        self.patch_weight = patch_weight
        self.pool = 'token' if model.traits.has_cls_token else 'avg'
        self.trainable_module = _IBOTModule(model, hidden_dim, out_dim)
        self.setup_ema(decay=teacher_momentum, dtype=ema_dtype, stochastic_rounding_seed=seed).requires_grad_(False)
        self.register_buffer('centers', torch.zeros(2, out_dim, device=next(model.parameters()).device))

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
        teacher = self.trainable_module_ema.eval()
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
