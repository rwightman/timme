"""Patch masking and selection, including support for timm releases without the MIM hooks."""

from timm import layers as _layers

from .patch_dropout import select_rope_tokens

if hasattr(_layers, 'apply_patch_mask'):
    from timm.layers import (
        PatchDropoutWithIndices,
        apply_patch_mask,
        assert_full_patch_grid,
        keep_indices_valid,
        sample_keep_indices,
        scatter_patch_tokens,
        select_patch_tokens,
    )
else:
    from .patch_dropout import (
        PatchDropoutWithIndices,
        apply_patch_mask,
        assert_full_patch_grid,
        keep_indices_valid,
        sample_keep_indices,
        scatter_patch_tokens,
        select_patch_tokens,
    )

__all__ = [
    'PatchDropoutWithIndices',
    'apply_patch_mask',
    'assert_full_patch_grid',
    'keep_indices_valid',
    'sample_keep_indices',
    'scatter_patch_tokens',
    'select_patch_tokens',
    'select_rope_tokens',
]
