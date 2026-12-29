"""Patch masking and selection, kept local until the timm MIM API stabilizes."""

from .patch_dropout import (
    PatchDropoutWithIndices,
    apply_patch_mask,
    keep_indices_valid,
    sample_keep_indices,
    scatter_patch_tokens,
    select_patch_tokens,
)

__all__ = [
    'PatchDropoutWithIndices',
    'apply_patch_mask',
    'keep_indices_valid',
    'sample_keep_indices',
    'scatter_patch_tokens',
    'select_patch_tokens',
]
