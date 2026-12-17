"""Patch masks for masked image modelling (BEiT, SimMIM, iBOT, DINOv2 style).

Masks follow the timm patch selection conventions (see ``timme.layers.patch_dropout``):

* ``patch_mask`` (B, N) bool, True replaces the patch embedding with the encoder's mask token
  (create the encoder with ``mask_token=True`` and call ``encoder(x, patch_mask=mask)``).
* ``keep_indices`` (B, K) for MAE style token dropping come from ``timme.layers.sample_keep_indices``,
  validity of ragged keep sets from ``timme.layers.keep_indices_valid``.

NaFlex batches are padded and each sample has its own patch grid. Pass ``patch_valid`` (and ``patch_coord`` for
block masks): mask ratios are relative to each sample's valid patches, blocks are drawn on each sample's grid and
padding is never masked. The loss should use ``patch_mask & patch_valid``.

Masks are generated on CPU, from a ``torch.Generator`` when given so they are reproducible.
"""

import math
import random
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple, Union

import torch

MaskRatio = Union[float, Tuple[float, float]]


def _make_rng(generator: Optional[torch.Generator] = None) -> random.Random:
    # python RNG for the per-patch loops, seeded from torch so torch.manual_seed / generators control it
    return random.Random(int(torch.randint(2 ** 62, (1,), generator=generator).item()))


def sample_mask_ratios(
        batch_size: int,
        mask_ratio: MaskRatio,
        mask_probability: float = 1.0,
        rng: Optional[random.Random] = None,
) -> List[float]:
    """Per-sample mask ratios, 0 for samples left unmasked (DINOv2 / iBOT style).

    Args:
        batch_size: Number of samples.
        mask_ratio: Fixed ratio, or a (min, max) range. Ranges are stratified over the masked samples (each masked
            sample draws from its own equal width sub-range) so a batch covers the whole range.
        mask_probability: Fraction of samples that are masked, int(batch_size * mask_probability) of them.
        rng: Python RNG.

    Returns:
        Mask ratio per sample, in a random sample order.
    """
    rng = rng or random.Random()
    num_masked = int(batch_size * mask_probability)
    if isinstance(mask_ratio, (tuple, list)):
        lo, hi = mask_ratio
        step = (hi - lo) / max(num_masked, 1)
        ratios = [rng.uniform(lo + i * step, lo + (i + 1) * step) for i in range(num_masked)]
    else:
        ratios = [float(mask_ratio)] * num_masked
    ratios += [0.] * (batch_size - num_masked)
    rng.shuffle(ratios)
    return ratios


def _valid_or_full(
        batch_size: int,
        num_patches: int,
        patch_valid: Optional[torch.Tensor],
) -> torch.Tensor:
    if patch_valid is None:
        return torch.ones(batch_size, num_patches, dtype=torch.bool)
    return patch_valid.to(device='cpu', dtype=torch.bool)


def random_patch_mask(
        batch_size: int,
        num_patches: int,
        mask_ratio: MaskRatio,
        mask_probability: float = 1.0,
        patch_valid: Optional[torch.Tensor] = None,
        generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Uniform random patch mask (SimMIM, MAE style ratio), int(ratio * num_valid) patches per sample.

    Args:
        batch_size: Number of samples.
        num_patches: Patch sequence length N (padded length for NaFlex batches).
        mask_ratio: Fixed ratio or (min, max) range, see `sample_mask_ratios`.
        mask_probability: Fraction of samples that are masked.
        patch_valid: Optional bool (B, N) validity mask, False for padding patches.
        generator: Optional torch RNG.

    Returns:
        Bool mask (B, N), True for masked patches.
    """
    rng = _make_rng(generator)
    valid = _valid_or_full(batch_size, num_patches, patch_valid)
    ratios = sample_mask_ratios(batch_size, mask_ratio, mask_probability, rng=rng)
    num_mask = torch.tensor([int(r * v) for r, v in zip(ratios, valid.sum(1).tolist())])
    noise = torch.rand(batch_size, num_patches, generator=generator)
    noise = torch.where(valid, noise, noise + 2.)  # valid patches rank first
    rank = noise.argsort(dim=1).argsort(dim=1)
    return rank < num_mask[:, None]


def _block_mask_2d(
        height: int,
        width: int,
        num_mask: int,
        min_num_patches: int,
        max_num_patches: Optional[int],
        log_aspect: Tuple[float, float],
        rng: random.Random,
) -> torch.Tensor:
    """BEiT blockwise masking on one (height, width) grid, up to num_mask patches."""
    mask = torch.zeros(height, width, dtype=torch.bool)
    max_block = max_num_patches or num_mask
    count = 0
    while count < num_mask:
        max_patches = min(num_mask - count, max_block)
        if max_patches < min_num_patches:
            # BEiT samples the block area from [min_num_patches, max_patches], top up the last few randomly
            free = (~mask).flatten().nonzero().flatten().tolist()
            for i in rng.sample(free, min(max_patches, len(free))):
                mask.view(-1)[i] = True
            break
        delta = 0
        for _ in range(10):
            target_area = rng.uniform(min_num_patches, max_patches)
            aspect = math.exp(rng.uniform(*log_aspect))
            h = int(round(math.sqrt(target_area * aspect)))
            w = int(round(math.sqrt(target_area / aspect)))
            if 0 < h <= height and 0 < w <= width:
                top = rng.randint(0, height - h)
                left = rng.randint(0, width - w)
                block = mask[top:top + h, left:left + w]
                new = h * w - int(block.sum())
                if 0 < new <= max_patches:
                    block.fill_(True)
                    delta = new
                    break
        if delta == 0:
            break
        count += delta
    return mask


def block_patch_mask(
        mask_ratio: MaskRatio,
        grid_size: Optional[Tuple[int, int]] = None,
        batch_size: Optional[int] = None,
        patch_coord: Optional[torch.Tensor] = None,
        patch_valid: Optional[torch.Tensor] = None,
        mask_probability: float = 1.0,
        min_num_patches: int = 4,
        max_num_patches: Optional[int] = None,
        min_aspect: float = 0.3,
        max_aspect: Optional[float] = None,
        generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """BEiT / iBOT / DINOv2 blockwise patch mask.

    Rectangular blocks with random area and aspect ratio are masked until each sample reaches
    int(ratio * num_valid) masked patches (or no further block fits).

    Args:
        mask_ratio: Fixed ratio or (min, max) range, see `sample_mask_ratios`.
        grid_size: Patch grid (H, W) shared by all samples (standard image batches).
        batch_size: Number of samples, required with grid_size.
        patch_coord: NaFlex patch coordinates (B, N, 2) as (y, x), each sample's grid is its max coordinate + 1.
        patch_valid: NaFlex bool validity mask (B, N), padding is never masked.
        mask_probability: Fraction of samples that are masked.
        min_num_patches: Minimum block area in patches.
        max_num_patches: Maximum block area in patches, unbounded if None.
        min_aspect: Minimum block aspect ratio, max_aspect defaults to 1 / min_aspect.
        generator: Optional torch RNG.

    Returns:
        Bool mask (B, H * W) for grid inputs, (B, N) aligned with patch_coord for NaFlex inputs.
    """
    rng = _make_rng(generator)
    log_aspect = (math.log(min_aspect), math.log(max_aspect or 1. / min_aspect))
    if patch_coord is None:
        assert grid_size is not None and batch_size is not None, 'grid_size and batch_size, or patch_coord required'
        height, width = grid_size
        ratios = sample_mask_ratios(batch_size, mask_ratio, mask_probability, rng=rng)
        masks = [
            _block_mask_2d(height, width, int(r * height * width), min_num_patches, max_num_patches, log_aspect, rng)
            for r in ratios
        ]
        return torch.stack(masks).flatten(1)

    patch_coord = patch_coord.to('cpu').long()
    B, N = patch_coord.shape[:2]
    valid = _valid_or_full(B, N, patch_valid)
    ratios = sample_mask_ratios(B, mask_ratio, mask_probability, rng=rng)
    out = torch.zeros(B, N, dtype=torch.bool)
    for b, r in enumerate(ratios):
        coord = patch_coord[b][valid[b]]
        if r == 0 or not len(coord):
            continue
        height, width = (int(c) + 1 for c in coord.amax(dim=0))
        grid = _block_mask_2d(height, width, int(r * len(coord)), min_num_patches, max_num_patches, log_aspect, rng)
        out[b, valid[b]] = grid[coord[:, 0], coord[:, 1]]
    return out


@dataclass
class PatchMaskGenerator:
    """Configurable patch mask generator, called per batch.

    Args:
        mode: 'block' (BEiT / iBOT / DINOv2 blockwise) or 'random' (SimMIM style uniform).
        mask_ratio: Fixed ratio or (min, max) range per masked sample.
        mask_probability: Fraction of samples that are masked (iBOT / DINOv2 mask half the global crops).
        min_num_patches: Minimum block area ('block' mode).
        max_num_patches: Maximum block area ('block' mode), unbounded if None.
        min_aspect: Minimum block aspect ratio ('block' mode).
        max_aspect: Maximum block aspect ratio ('block' mode), 1 / min_aspect if None.
    """
    mode: str = 'block'
    mask_ratio: MaskRatio = (0.1, 0.5)
    mask_probability: float = 0.5
    min_num_patches: int = 4
    max_num_patches: Optional[int] = None
    min_aspect: float = 0.3
    max_aspect: Optional[float] = None

    def __post_init__(self):
        if self.mode not in ('block', 'random'):
            raise ValueError(f"Unknown mask mode '{self.mode}', expected 'block' or 'random'.")
        if isinstance(self.mask_ratio, list):
            self.mask_ratio = tuple(self.mask_ratio)

    def __call__(
            self,
            batch_size: Optional[int] = None,
            grid_size: Optional[Sequence[int]] = None,
            patch_coord: Optional[torch.Tensor] = None,
            patch_valid: Optional[torch.Tensor] = None,
            generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """Generate a (B, N) bool patch mask.

        Args:
            batch_size: Number of samples (grid inputs).
            grid_size: Patch grid (H, W) of standard image batches.
            patch_coord: NaFlex patch coordinates (B, N, 2).
            patch_valid: NaFlex bool validity mask (B, N).
            generator: Optional torch RNG.
        """
        if self.mode == 'random':
            if patch_coord is not None or patch_valid is not None:
                ref = patch_valid if patch_valid is not None else patch_coord
                batch_size, num_patches = ref.shape[:2]
            else:
                assert grid_size is not None and batch_size is not None
                num_patches = grid_size[0] * grid_size[1]
            return random_patch_mask(
                batch_size,
                num_patches,
                self.mask_ratio,
                mask_probability=self.mask_probability,
                patch_valid=patch_valid,
                generator=generator,
            )
        return block_patch_mask(
            self.mask_ratio,
            grid_size=tuple(grid_size) if grid_size is not None else None,
            batch_size=batch_size,
            patch_coord=patch_coord,
            patch_valid=patch_valid,
            mask_probability=self.mask_probability,
            min_num_patches=self.min_num_patches,
            max_num_patches=self.max_num_patches,
            min_aspect=self.min_aspect,
            max_aspect=self.max_aspect,
            generator=generator,
        )
