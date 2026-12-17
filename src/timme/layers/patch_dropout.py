"""Patch selection for masked image modelling, adapted from timm's MIM hooks.

Optional tensors must be checked at runtime even in FX graphs. Wrap the helpers
as leaves so a placeholder for an absent mask never changes token selection.
"""

from typing import Optional, Tuple

import torch

from timm.layers import PatchDropoutWithIndices as _PatchDropoutWithIndices
from timm.layers import _assert, apply_keep_indices_nlc, register_notrace_function


def sample_keep_indices(
        batch_size: int,
        num_patches: int,
        prob: float,
        ordered: bool = False,
        device: Optional[torch.device] = None,
        patch_valid: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Sample unique patch indices, keeping the same fraction of each sample's valid patches.

    Padded batches have a fixed output length. Fill unused slots with indices
    of padding patches so their validity can be gathered like any other token.
    """
    num_keep = max(1, int(num_patches * (1. - prob)))
    if patch_valid is None:
        # Match timm's patch dropout RNG for ordinary images.
        indices = torch.randn(batch_size, num_patches, device=device).argsort(dim=1)[:, :num_keep]
    else:
        valid = patch_valid.to(torch.bool)
        noise = torch.rand(batch_size, num_patches, device=valid.device)
        order = torch.where(valid, noise, noise + 2.).argsort(dim=1)
        # In each row, take the first K valid entries followed by the first padding entries.
        count = valid.sum(dim=1, keepdim=True)
        keep = (count * num_keep // num_patches).clamp(min=1).minimum(count)
        slots = torch.arange(num_keep, device=valid.device)
        positions = torch.where(slots < keep, slots, slots + count - keep)
        indices = order.gather(1, positions)
    return indices.sort(dim=1).values if ordered else indices


def keep_indices_valid(
        keep_indices: torch.Tensor,
        patch_valid: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Mark both negative slots and indices pointing at padding as invalid."""
    valid = keep_indices >= 0
    if patch_valid is not None:
        valid = valid & patch_valid.bool().gather(1, keep_indices.clamp_min(0))
    return valid


def select_patch_tokens(
        x: torch.Tensor,
        keep_indices: torch.Tensor,
        num_prefix_tokens: int = 0,
) -> torch.Tensor:
    """Gather patches in the requested order while retaining all prefix tokens."""
    index = keep_indices.unsqueeze(-1).expand(-1, -1, x.shape[-1])
    kept = x[:, num_prefix_tokens:].gather(1, index)
    return torch.cat((x[:, :num_prefix_tokens], kept), dim=1) if num_prefix_tokens else kept


def scatter_patch_tokens(
        x: torch.Tensor,
        keep_indices: torch.Tensor,
        num_patches: int,
        fill: Optional[torch.Tensor] = None,
        patch_valid: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Restore kept patch tokens in raster order, discarding invalid slots after scatter."""
    batch, _, dim = x.shape
    valid = keep_indices_valid(keep_indices, patch_valid)
    index = keep_indices.masked_fill(~valid, num_patches).unsqueeze(-1).expand_as(x)
    # Send empty slots to one disposable position outside the grid.
    shape = (batch, num_patches + 1, dim)
    if fill is None:
        out = x.new_zeros(shape)
    else:
        values = fill.to(x.dtype).expand(batch, num_patches, dim)
        out = torch.cat((values, x.new_zeros(batch, 1, dim)), dim=1)
    return out.scatter(1, index, x)[:, :num_patches]


@register_notrace_function
@torch.fx.wrap
def _check_patch_selection(
        keep_indices: Optional[torch.Tensor],
        patch_mask: Optional[torch.Tensor],
        drop_active: bool,
        output_dict: bool = False,
        reshape: bool = False,
) -> Optional[torch.Tensor]:
    """Check the model output contract before selection, including optional FX inputs."""
    if drop_active and keep_indices is None and patch_mask is not None and not output_dict:
        raise ValueError(
            "With patch_mask and active patch dropout, pass explicit keep_indices or use "
            "forward_intermediates(..., output_fmt='NLC', output_dict=True) to recover sampled indices."
        )
    if reshape:
        _assert(keep_indices is None and not drop_active, 'Selected tokens require NLC output.')
    return keep_indices


@register_notrace_function
@torch.fx.wrap
def apply_patch_mask(
        x: torch.Tensor,
        patch_mask: Optional[torch.Tensor],
        mask_token: Optional[torch.Tensor],
        patch_valid: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Replace valid masked patches before adding position embeddings and prefix tokens."""
    if patch_mask is None:
        return x
    if mask_token is None:
        raise ValueError('A patch_mask requires mask_token=True.')
    mask = patch_mask.bool().reshape(x.shape[:-1])
    if patch_valid is not None:
        mask = mask & patch_valid.bool().reshape(x.shape[:-1])
    return torch.where(mask.unsqueeze(-1), mask_token.to(x.dtype), x)


@register_notrace_function
@torch.fx.wrap
def _select_patches(
        x: torch.Tensor,
        prob: float,
        num_prefix_tokens: int,
        ordered: bool,
        keep_indices: Optional[torch.Tensor],
        patch_valid: Optional[torch.Tensor],
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Apply explicit patch selection or ordinary patch dropout.

    Explicit indices override dropout in both train and eval. With patch_valid,
    negative slots are allowed. Gather validity separately with keep_indices_valid.
    Automatic dropout retains its original uniform sampling over the whole sequence.
    For per-image masked sampling pass sample_keep_indices(..., patch_valid=patch_valid).
    """
    if keep_indices is None:
        if not prob:
            return x, None
        keep_indices = sample_keep_indices(
            x.shape[0], x.shape[1] - num_prefix_tokens, prob, ordered, device=x.device,
        )
    index = keep_indices.clamp_min(0) if patch_valid is not None else keep_indices
    return select_patch_tokens(x, index, num_prefix_tokens), keep_indices


class PatchDropoutWithIndices(_PatchDropoutWithIndices):
    """Support explicit patch selection on releases without the MIM hooks."""

    def forward(
            self,
            x: torch.Tensor,
            keep_indices: Optional[torch.Tensor] = None,
            patch_valid: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        return _select_patches(
            x, self.prob if self.training else 0., self.num_prefix_tokens, self.ordered, keep_indices, patch_valid,
        )


@register_notrace_function
@torch.fx.wrap
def _select_rope_tokens(
        x: torch.Tensor,
        rope: torch.Tensor,
        keep_indices: Optional[torch.Tensor],
        patch_coord: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Align RoPE with selected patches, preserving depth for mixed EVA and heads for NaFlex."""
    if keep_indices is None:
        return rope
    batched = patch_coord is not None
    rope = apply_keep_indices_nlc(x, rope, keep_indices.clamp_min(0), pos_embed_has_batch=batched)
    if rope.ndim == 3:  # shared axial positions, add the head axis
        return rope.unsqueeze(1)
    if rope.ndim == 5:  # EVA stores all mixed RoPE blocks with depth first
        return rope.transpose(0, 1)
    return rope  # per-block (B, heads, N, C)
