"""Masked image modelling hooks on timme ViT / DeiT / EVA / NaFlexViT encoders, parity with timm.

Covers the mask token (`patch_mask`), caller `keep_indices`, train-mode patch dropout returning its indices
(`forward_intermediates(..., output_dict=True)`), and mask token checkpoint loading.
"""

import pytest
import torch

import timm
import timme
from timm.models.naflexvit import batch_patchify
from timme.layers import keep_indices_valid, sample_keep_indices, select_patch_tokens
from timme.models import _factory


_MODELS = [
    ('vit_tiny_patch16_224', dict(depth=2, img_size=64), 64, 16),
    ('deit_tiny_distilled_patch16_224', dict(depth=2, img_size=64), 64, 16),
    ('eva02_tiny_patch14_224', dict(depth=2, img_size=56), 56, 14),
]
_NAFLEX = 'naflexvit_base_patch16_gap'
_NAFLEX_KWARGS = dict(depth=2, embed_dim=64, num_heads=4)


def _timm_and_timme(name, **kwargs):
    """timm model and a timme encoder w/ identical weights (loaded through the timme checkpoint filter path)."""
    if not hasattr(timm.layers, 'apply_patch_mask'):
        pytest.skip('Reference parity requires timm with MIM hooks')
    tm = timm.create_model(name, mask_token=True, **kwargs)
    with torch.no_grad():
        mask_token = tm.embeds.mask_token if hasattr(tm, 'embeds') else tm.mask_token
        mask_token.normal_()
    enc = timme.create_encoder(name, mask_token=True, **kwargs)
    entry, _, _ = _factory._resolve(name)
    state_dict = _factory._make_filter_fn(entry, 'encoder')(dict(tm.state_dict()), enc)
    missing, _ = enc.load_state_dict(state_dict, strict=False)
    assert not missing
    return tm, enc


def _naflex_batch(num_pad=(0, 3, 9), grid=(4, 5), patch_size=16):
    B = len(num_pad)
    torch.manual_seed(0)
    patches, (gh, gw) = batch_patchify(torch.randn(B, 3, grid[0] * patch_size, grid[1] * patch_size), (patch_size,) * 2)
    ys, xs = torch.meshgrid(torch.arange(gh), torch.arange(gw), indexing='ij')
    coord = torch.stack([ys.flatten(), xs.flatten()], dim=-1).unsqueeze(0).expand(B, -1, -1).contiguous()
    valid = torch.ones(B, gh * gw, dtype=torch.bool)
    for b, n in enumerate(num_pad):
        if n:
            valid[b, -n:] = False
            coord[b, -n:] = 0
            patches[b, -n:] = 0
    return dict(patches=patches, patch_coord=coord, patch_valid=valid)


@pytest.mark.parametrize('name,kwargs,img_size,patch_size', _MODELS)
def test_mim_encoder_matches_timm(name, kwargs, img_size, patch_size):
    tm, enc = _timm_and_timme(name, **kwargs)
    tm.eval()
    enc.eval()
    B, N = 2, (img_size // patch_size) ** 2
    x = torch.randn(B, 3, img_size, img_size)
    mask = torch.rand(B, N) < 0.5
    keep = torch.rand(B, N).argsort(dim=-1)[:, :N // 2]
    with torch.no_grad():
        torch.testing.assert_close(enc(x), tm.forward_features(x))
        for args in (dict(patch_mask=mask), dict(keep_indices=keep), dict(patch_mask=mask, keep_indices=keep)):
            expected = tm.forward_features(x, **args)
            torch.testing.assert_close(enc(x, **args), expected)
            out = enc.forward_intermediates(x, indices=1, output_fmt='NLC', output_dict=True, **args)
            torch.testing.assert_close(out['image_features'], expected)
            assert ('keep_indices' in out) == ('keep_indices' in args)

        # out_indices encoders take the same kwargs
        enc_idx = timme.create_encoder(name, mask_token=True, out_indices=(0, 1), **kwargs).eval()
        enc_idx.load_state_dict(enc.state_dict())
        feats = enc_idx(x, keep_indices=keep, patch_mask=mask, output_fmt='NLC')
        _, ref = tm.forward_intermediates(x, indices=2, output_fmt='NLC', keep_indices=keep, patch_mask=mask)
        for a, b in zip(feats, ref):
            torch.testing.assert_close(a, b)


@pytest.mark.parametrize('name,kwargs,img_size,patch_size', _MODELS)
def test_mim_encoder_patch_dropout_matches_timm(name, kwargs, img_size, patch_size):
    tm, enc = _timm_and_timme(name, patch_drop_rate=0.5, **kwargs)
    tm.train()
    enc.train()
    assert enc.patch_drop.num_prefix_tokens == enc.num_prefix_tokens
    B, N = 2, (img_size // patch_size) ** 2
    x = torch.randn(B, 3, img_size, img_size)
    mask = torch.rand(B, N) < 0.5
    with torch.no_grad():
        with pytest.raises(ValueError, match='patch dropout'):
            enc(x, patch_mask=mask)
        torch.manual_seed(0)
        expected = tm.forward_intermediates(x, indices=1, output_fmt='NLC', output_dict=True, patch_mask=mask)
        torch.manual_seed(0)
        out = enc.forward_intermediates(x, indices=1, output_fmt='NLC', output_dict=True, patch_mask=mask)
        torch.testing.assert_close(out['keep_indices'], expected['keep_indices'])
        torch.testing.assert_close(out['image_features'], expected['image_features'])
        # the returned indices reproduce the dropout forward
        torch.testing.assert_close(
            enc(x, patch_mask=mask, keep_indices=out['keep_indices']), out['image_features'])


def test_naflexvit_mim_encoder_matches_timm():
    tm, enc = _timm_and_timme(_NAFLEX, **_NAFLEX_KWARGS)
    tm.eval()
    enc.eval()
    batch = _naflex_batch()
    valid = batch['patch_valid']
    B, N = valid.shape
    mask = torch.rand(B, N) < 0.5
    # ragged keep sets, -1 empty slots
    keep = torch.full((B, 6), -1, dtype=torch.long)
    for b, n in enumerate(valid.sum(1).tolist()):
        k = min(6, n // 2)
        keep[b, :k] = torch.randperm(n)[:k]
    with torch.no_grad():
        for args in (dict(patch_mask=mask), dict(keep_indices=keep), dict(patch_mask=mask, keep_indices=keep)):
            expected = tm.forward_features(**batch, **args)
            out = enc(batch, **args)
            torch.testing.assert_close(out['patches'], expected['patches'])
            torch.testing.assert_close(out['patch_valid'], expected['patch_valid'])
            # dict input keys
            torch.testing.assert_close(enc(dict(batch, **args))['patches'], expected['patches'])
        out = enc.forward_intermediates(batch, indices=1, output_fmt='NLC', output_dict=True, keep_indices=keep)
        torch.testing.assert_close(out['patch_valid'], keep_indices_valid(keep, valid))
        torch.testing.assert_close(out['keep_indices'], keep)
        assert out['patch_coord'].shape == (B, keep.shape[1], 2)

        # standard (B, C, H, W) input
        x = torch.randn(2, 3, 64, 64)
        std_mask = torch.rand(2, 16) < 0.5
        torch.testing.assert_close(enc(x, patch_mask=std_mask), tm.forward_features(x, patch_mask=std_mask))


def test_naflexvit_selected_teacher_targets() -> None:
    """A task can align a full teacher and sparse student without collecting intermediate features."""
    teacher = timme.create_encoder(_NAFLEX, **_NAFLEX_KWARGS).eval()
    student = timme.create_encoder(_NAFLEX, patch_drop_rate=0.5, **_NAFLEX_KWARGS).train()
    batch = _naflex_batch()
    valid = batch['patch_valid']
    keep = sample_keep_indices(*valid.shape, prob=0.75, patch_valid=valid)
    with torch.no_grad():
        full = teacher(batch)['patches'][:, teacher.num_prefix_tokens:]
        targets = select_patch_tokens(full, keep)
    out = student(batch, keep_indices=keep)
    pred = out['patches'][:, student.num_prefix_tokens:]
    selected = keep_indices_valid(keep, valid)
    torch.testing.assert_close(out['patch_valid'], selected)
    assert selected.sum(1).tolist() == [5, 4, 2]
    torch.testing.assert_close(targets[selected], full[torch.arange(len(keep))[:, None], keep][selected])
    error = (pred.float() - targets.float()).square().mean(-1)
    error[selected].mean().backward()
    grad = student.embeds.proj.weight.grad
    assert grad is not None and grad.isfinite().all() and grad.count_nonzero()


def test_naflexvit_mim_encoder_patch_dropout_matches_timm():
    tm, enc = _timm_and_timme(_NAFLEX, patch_drop_rate=0.5, **_NAFLEX_KWARGS)
    tm.train()
    enc.train()
    batch = _naflex_batch()
    mask = torch.rand(*batch['patch_valid'].shape) < 0.5
    with torch.no_grad():
        torch.manual_seed(0)
        expected = tm.forward_intermediates(batch, indices=1, output_fmt='NLC', output_dict=True, patch_mask=mask)
        torch.manual_seed(0)
        out = enc.forward_intermediates(batch, indices=1, output_fmt='NLC', output_dict=True, patch_mask=mask)
        for k in ('keep_indices', 'patch_valid', 'patch_coord', 'image_features'):
            torch.testing.assert_close(out[k], expected[k])
        with pytest.raises(ValueError, match='output_dict'):
            enc.forward_intermediates(batch, output_fmt='NLC')


@pytest.mark.parametrize('mask_token', [False, True])
def test_mim_encoder_dinov2_mask_token_checkpoint(mask_token):
    name = 'vit_base_patch14_reg4_dinov2'
    kwargs = dict(depth=1, embed_dim=64, num_heads=2, img_size=28)
    state_dict = dict(timm.create_model(name, **kwargs).state_dict())
    token = torch.randn(1, 64)  # original DINOv2 layout
    state_dict['mask_token'] = token
    enc = timme.create_encoder(name, mask_token=mask_token, **kwargs)
    entry, _, _ = _factory._resolve(name)
    filtered = _factory._make_filter_fn(entry, 'encoder')(state_dict, enc)
    enc.load_state_dict(filtered)
    if mask_token:
        torch.testing.assert_close(enc.mask_token, token.reshape(1, 1, 64))
    else:
        assert 'mask_token' not in filtered and enc.mask_token is None


@pytest.mark.parametrize('mask_token', [False, True])
def test_naflexvit_mask_token_checkpoint(mask_token):
    state_dict = dict(timm.create_model(_NAFLEX, **_NAFLEX_KWARGS).state_dict())
    token = torch.randn(1, 64)
    state_dict['mask_token'] = token
    enc = timme.create_encoder(_NAFLEX, mask_token=mask_token, **_NAFLEX_KWARGS)
    entry, _, _ = _factory._resolve(_NAFLEX)
    filtered = _factory._make_filter_fn(entry, 'encoder')(state_dict, enc)
    missing, unexpected = enc.load_state_dict(filtered, strict=False)
    assert not missing and not unexpected
    if mask_token:
        torch.testing.assert_close(enc.embeds.mask_token, token.reshape(1, 1, 64))


@pytest.mark.parametrize('name', ['vit_tiny_patch16_224', 'deit_tiny_distilled_patch16_224', 'eva02_tiny_patch14_224',
                                  _NAFLEX])
def test_mask_token_native_round_trip(name: str) -> None:
    """Native tokens must survive filtering without triggering an upstream pretraining conversion."""
    plain = timme.create_encoder(name, **_NAFLEX_KWARGS)
    masked = timme.create_encoder(name, mask_token=True, **_NAFLEX_KWARGS)
    entry, _, _ = _factory._resolve(name)
    convert = _factory._make_filter_fn(entry, 'encoder')
    masked.load_state_dict(convert(plain.state_dict(), masked))
    token = masked.embeds.mask_token if name == _NAFLEX else masked.mask_token
    assert not token.count_nonzero()
    with torch.no_grad():
        token.normal_()
    state = masked.state_dict()
    plain.load_state_dict(convert(state, plain))
    restored = timme.create_encoder(name, mask_token=True, **_NAFLEX_KWARGS)
    restored.load_state_dict(convert(state, restored))
    torch.testing.assert_close(restored.state_dict(), state)
