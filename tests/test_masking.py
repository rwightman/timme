import pytest
import torch

from timme.data import (
    MultiCropCollator,
    PatchMaskGenerator,
    block_patch_mask,
    random_patch_mask,
    sample_mask_ratios,
)


def _naflex_coords(grids, num_patches):
    """Padded NaFlex style patch_coord / patch_valid for per-sample (H, W) grids."""
    coord = torch.zeros(len(grids), num_patches, 2, dtype=torch.long)
    valid = torch.zeros(len(grids), num_patches, dtype=torch.bool)
    for b, (h, w) in enumerate(grids):
        yx = torch.stack(torch.meshgrid(torch.arange(h), torch.arange(w), indexing='ij'), -1).reshape(-1, 2)
        coord[b, :h * w] = yx
        valid[b, :h * w] = True
    return coord, valid


def test_sample_mask_ratios():
    import random
    ratios = sample_mask_ratios(10, (0.1, 0.5), mask_probability=0.5, rng=random.Random(0))
    masked = sorted(r for r in ratios if r > 0)
    assert len(masked) == 5
    # stratified, one draw per equal width sub-range
    for i, r in enumerate(masked):
        assert 0.1 + i * 0.08 <= r <= 0.1 + (i + 1) * 0.08
    assert sample_mask_ratios(4, 0.3, rng=random.Random(0)) == [0.3] * 4


def test_random_patch_mask_counts_and_padding():
    _, valid = _naflex_coords([(4, 6), (3, 3), (2, 5)], 30)
    g = torch.Generator().manual_seed(0)
    mask = random_patch_mask(3, 30, 0.5, patch_valid=valid, generator=g)
    assert not (mask & ~valid).any()
    assert mask.sum(1).tolist() == [12, 4, 5]
    mask2 = random_patch_mask(3, 30, 0.5, patch_valid=valid, generator=torch.Generator().manual_seed(0))
    torch.testing.assert_close(mask, mask2)


@pytest.mark.parametrize('mask_ratio', [0.3, 0.5, (0.1, 0.5)])
def test_block_patch_mask_grid(mask_ratio):
    g = torch.Generator().manual_seed(0)
    torch.manual_seed(0)
    mask = block_patch_mask(mask_ratio, grid_size=(14, 14), batch_size=16, generator=g)
    assert mask.shape == (16, 196) and mask.dtype == torch.bool
    if not isinstance(mask_ratio, tuple):
        assert mask.sum(1).tolist() == [int(mask_ratio * 196)] * 16
    else:
        assert ((mask.sum(1) >= int(0.1 * 196)) & (mask.sum(1) <= int(0.5 * 196))).all()
    # blockwise: most masked patches have a masked 4-neighbour
    grid = mask.reshape(16, 14, 14)
    neigh = torch.zeros_like(grid)
    neigh[:, 1:] |= grid[:, :-1]
    neigh[:, :-1] |= grid[:, 1:]
    neigh[:, :, 1:] |= grid[:, :, :-1]
    neigh[:, :, :-1] |= grid[:, :, 1:]
    assert (grid & neigh).sum() > 0.9 * grid.sum()


def test_block_patch_mask_naflex():
    grids = [(4, 6), (3, 3), (6, 2)]
    coord, valid = _naflex_coords(grids, 30)
    g = torch.Generator().manual_seed(1)
    mask = block_patch_mask(0.5, patch_coord=coord, patch_valid=valid, generator=g)
    assert mask.shape == (3, 30)
    assert not (mask & ~valid).any()
    assert mask.sum(1).tolist() == [int(0.5 * h * w) for h, w in grids]
    # same mask regardless of how the padded sequence is ordered
    perm = torch.randperm(30)
    mask_p = block_patch_mask(
        0.5, patch_coord=coord[:, perm], patch_valid=valid[:, perm], generator=torch.Generator().manual_seed(1))
    torch.testing.assert_close(mask_p, mask[:, perm])


@pytest.mark.parametrize('mode', ['block', 'random'])
def test_patch_mask_generator(mode):
    gen = PatchMaskGenerator(mode=mode, mask_ratio=0.4, mask_probability=0.5)
    mask = gen(batch_size=8, grid_size=(8, 8), generator=torch.Generator().manual_seed(0))
    counts = mask.sum(1)
    assert (counts == 0).sum() == 4 and (counts == int(0.4 * 64)).sum() == 4
    coord, valid = _naflex_coords([(4, 6), (3, 3)], 30)
    mask = PatchMaskGenerator(mode=mode, mask_ratio=0.5, mask_probability=1.)(patch_coord=coord, patch_valid=valid)
    assert mask.sum(1).tolist() == [12, 4] and not (mask & ~valid).any()
    with pytest.raises(ValueError):
        PatchMaskGenerator(mode='bad')


def test_multicrop_collator_global_mask():
    batch = [
        ({'global': [torch.randn(3, 32, 48)] * 2, 'local': [torch.randn(3, 16, 16)] * 3}, i)
        for i in range(4)
    ]
    images, targets = MultiCropCollator()(batch)
    assert 'global_mask' not in images
    gen = PatchMaskGenerator(mode='random', mask_ratio=0.5, mask_probability=1.)
    images, targets = MultiCropCollator(mask_generator=gen, patch_size=16)(batch)
    assert images['global'].shape == (4, 2, 3, 32, 48)
    assert images['global_mask'].shape == (4, 2, 6) and images['global_mask'].dtype == torch.bool
    assert (images['global_mask'].sum(-1) == 3).all()
    with pytest.raises(ValueError, match='patch_size'):
        MultiCropCollator(mask_generator=gen)


def test_multicrop_global_mask_into_encoder():
    import timme
    encoder = timme.create_encoder('vit_tiny_patch16_224', depth=2, img_size=32, mask_token=True).eval()
    with torch.no_grad():
        encoder.mask_token.normal_()
    batch = [({'global': [torch.randn(3, 32, 32)] * 2}, i) for i in range(3)]
    gen = PatchMaskGenerator(mode='block', mask_ratio=0.5, mask_probability=0.5, min_num_patches=1)
    images, _ = MultiCropCollator(mask_generator=gen, patch_size=16)(batch)
    x = images['global'].flatten(0, 1)
    mask = images['global_mask'].flatten(0, 1)
    with torch.no_grad():
        out = encoder(x, patch_mask=mask)
        ref = encoder(x)
    unmasked = ~mask.any(1)
    assert unmasked.any() and (~unmasked).any()
    torch.testing.assert_close(out[unmasked], ref[unmasked])
    assert not torch.allclose(out[~unmasked], ref[~unmasked])

    # MAE style keep_indices round trip through the dict output
    from timme.layers import sample_keep_indices
    keep = sample_keep_indices(x.shape[0], 4, 0.5)
    with torch.no_grad():
        res = encoder.forward_intermediates(x, indices=1, output_fmt='NLC', output_dict=True, keep_indices=keep)
        torch.testing.assert_close(res['keep_indices'], keep)
        torch.testing.assert_close(res['image_features'], encoder(x, keep_indices=keep))
