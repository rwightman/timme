"""Multi-view transforms for self-supervised learning.

Creates multiple augmented views of each image for contrastive/joint-embedding methods
like LeJEPA, DINO, SimCLR, etc.

Two batch layouts are produced:
- ``MultiViewCollator``: same-resolution views stacked as ``[B, V, C, H, W]``.
- ``MultiCropCollator``: DINO-style global + local crops at two resolutions, as a dict
  ``{'global': [B, Vg, C, H, W], 'local': [B, Vl, C, h, w]}``, plus optional iBOT / DINOv2
  style patch masks for the global crops as ``'global_mask': [B, Vg, N]``.
"""

from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

import torch


class MultiViewTransform:
    """Apply multiple transforms to create different views of an image.

    Each transform is applied independently to the same input image,
    producing multiple augmented views for self-supervised learning.

    Args:
        transforms: List of transform callables. Each transform is applied
            to the input image to produce one view.

    Example:
        >>> from timm.data import create_transform
        >>> # Create 2 views with same augmentation settings (different random samples)
        >>> t1 = create_transform(224, is_training=True, auto_augment='rand-m9-mstd0.5')
        >>> t2 = create_transform(224, is_training=True, auto_augment='rand-m9-mstd0.5')
        >>> multi_view = MultiViewTransform([t1, t2])
        >>> views = multi_view(pil_image)  # Returns list of 2 tensors
    """

    def __init__(self, transforms: List[Callable]):
        if not transforms:
            raise ValueError("transforms list cannot be empty")
        self.transforms = transforms
        self.num_views = len(transforms)

    def __call__(self, img):
        """Apply all transforms to the image.

        Args:
            img: Input image (PIL Image or tensor depending on transform expectations)

        Returns:
            List of transformed images, one per transform
        """
        return [t(img) for t in self.transforms]

    def __repr__(self):
        return f"{self.__class__.__name__}(num_views={self.num_views})"


class MultiViewCollator:
    """Collate function for multi-view datasets.

    Stacks multi-view samples into a single tensor of shape [B, V, C, H, W]
    where B is batch size and V is number of views.

    Args:
        stack_views: If True (default), stack views into [B, V, C, H, W].
            If False, return list of [B, C, H, W] tensors.
    """

    def __init__(self, stack_views: bool = True):
        self.stack_views = stack_views

    def __call__(self, batch):
        """Collate a batch of multi-view samples.

        Args:
            batch: List of (views, target) tuples where views is a list of tensors

        Returns:
            Tuple of (images, targets) where images is [B, V, C, H, W] tensor
        """
        views_list = []
        targets = []

        for views, target in batch:
            # views is a list of V tensors, each [C, H, W]
            views_list.append(torch.stack(views))  # [V, C, H, W]
            targets.append(target)

        if self.stack_views:
            images = torch.stack(views_list)  # [B, V, C, H, W]
        else:
            # Transpose to list of V tensors, each [B, C, H, W]
            num_views = len(views_list[0])
            images = [torch.stack([v[i] for v in views_list]) for i in range(num_views)]

        targets = torch.tensor(targets)
        return images, targets


class MultiCropTransform:
    """Global + local multi-crop views (DINO, DINOv2/v3, LeJEPA style).

    Global crops are large-scale, full-resolution views; local crops are small-scale, low-resolution
    views. Separate transform lists allow asymmetric augmentation per view (e.g. DINO's blur /
    solarize split across the two global crops).

    Args:
        global_transforms: One transform per global view.
        local_transforms: One transform per local view, may be empty.

    Example:
        >>> t = MultiCropTransform([g_t] * 2, [l_t] * 6)
        >>> views = t(pil_image)  # {'global': [2 tensors], 'local': [6 tensors]}
    """

    def __init__(
            self,
            global_transforms: Sequence[Callable],
            local_transforms: Sequence[Callable] = (),
    ):
        if not global_transforms:
            raise ValueError("global_transforms cannot be empty")
        self.global_transforms = list(global_transforms)
        self.local_transforms = list(local_transforms)
        self.num_global_views = len(self.global_transforms)
        self.num_local_views = len(self.local_transforms)

    def __call__(self, img) -> Dict[str, List[torch.Tensor]]:
        views = {'global': [t(img) for t in self.global_transforms]}
        if self.local_transforms:
            views['local'] = [t(img) for t in self.local_transforms]
        return views

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(num_global_views={self.num_global_views}, "
            f"num_local_views={self.num_local_views})"
        )


class MultiCropCollator:
    """Collate ``MultiCropTransform`` samples into a dict of view-stacked tensors.

    Returns ``({'global': [B, Vg, C, H, W], 'local': [B, Vl, C, h, w]}, targets)``, ``'local'``
    is only present when the transform produced local crops.

    Args:
        mask_generator: Optional patch mask generator (e.g. ``timme.data.PatchMaskGenerator``) called as
            ``mask_generator(batch_size=B * Vg, grid_size=(H // ph, W // pw))``. Adds
            ``'global_mask': [B, Vg, N]`` bool patch masks for the global crops (iBOT, DINOv2).
        patch_size: Encoder patch size, required with mask_generator.
    """

    def __init__(
            self,
            mask_generator: Optional[Callable] = None,
            patch_size: Optional[Union[int, Tuple[int, int]]] = None,
    ):
        if mask_generator is not None and patch_size is None:
            raise ValueError('MultiCropCollator needs patch_size to generate patch masks.')
        self.mask_generator = mask_generator
        self.patch_size = (patch_size, patch_size) if isinstance(patch_size, int) else patch_size

    def __call__(self, batch):
        targets = torch.tensor([target for _, target in batch])
        images = {
            k: torch.stack([torch.stack(views[k]) for views, _ in batch])
            for k in batch[0][0].keys()
        }
        if self.mask_generator is not None:
            B, Vg, _, H, W = images['global'].shape
            grid_size = (H // self.patch_size[0], W // self.patch_size[1])
            masks = self.mask_generator(batch_size=B * Vg, grid_size=grid_size)
            images['global_mask'] = masks.reshape(B, Vg, -1)
        return images, targets


def split_multicrop_input(
        input: Union[torch.Tensor, Dict[str, torch.Tensor]],
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Split a multi-view batch into ``(global [B, Vg, C, H, W], local [B, Vl, C, h, w] or None)``.

    A plain ``[B, V, C, H, W]`` tensor (``MultiViewCollator``) is treated as all global views.
    """
    if isinstance(input, dict):
        return input['global'], input.get('local')
    return input, None
