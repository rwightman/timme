"""NaFlexVit encoder tests: construction, NaFlex dict inputs, intermediates, pruning, timm parity."""

import pytest
import torch

import timm
import timme
from timm.models.naflexvit import batch_patchify
from timme.models import _factory
from timme.models.naflexvit import NAFLEXVIT_CFGS


# Small overrides applied to both timme and timm so tests stay fast on CPU.
_SMALL = dict(depth=2, embed_dim=64, num_heads=4)


def _naflex_batch(B: int = 2, H: int = 64, W: int = 48, patch_size: int = 16, num_pad: int = 2):
    """Pre-patchified NaFlex batch, last sample padded with ``num_pad`` invalid tokens."""
    torch.manual_seed(0)
    img = torch.randn(B, 3, H, W)
    patches, (gh, gw) = batch_patchify(img, (patch_size, patch_size))
    ys, xs = torch.meshgrid(torch.arange(gh), torch.arange(gw), indexing='ij')
    coord = torch.stack([ys.flatten(), xs.flatten()], dim=-1).unsqueeze(0).expand(B, -1, -1).contiguous()
    valid = torch.ones(B, gh * gw, dtype=torch.bool)
    if num_pad:
        valid[-1, -num_pad:] = False
        coord[-1, -num_pad:] = -1
        patches[-1, -num_pad:] = 0
    return dict(patches=patches, patch_coord=coord, patch_valid=valid), img


@pytest.mark.parametrize('name', sorted(NAFLEXVIT_CFGS))
def test_naflexvit_meta_construction(name):
    with torch.device('meta'):
        model = timme.create_model(name)
    assert model.encoder.output_dim == NAFLEXVIT_CFGS[name].embed_dim


@pytest.mark.parametrize('name', ['naflexvit_base_patch16_gap', 'naflexvit_base_patch16_map'])
def test_naflexvit_tensor_and_dict_forward(name):
    model = timme.create_model(name, num_classes=10, **_SMALL).eval()
    batch, img = _naflex_batch(num_pad=0)
    with torch.no_grad():
        out_img = model(img)
        out_dict = model(batch)
    assert out_img.shape == (2, 10)
    assert out_dict.shape == (2, 10)
    # identical tokens via both input paths when nothing is padded
    torch.testing.assert_close(out_img, out_dict, rtol=1e-4, atol=1e-4)


def test_naflexvit_forward_intermediates_dict():
    encoder = timme.create_encoder('naflexvit_base_patch16_gap', **_SMALL).eval()
    batch, _ = _naflex_batch(num_pad=2)
    N = batch['patches'].shape[1]
    with torch.no_grad():
        out = encoder.forward_intermediates(batch, output_fmt='NLC', output_dict=True)
        inter = encoder.forward_intermediates(batch, output_fmt='NLC', intermediates_only=True)
    assert len(out['image_intermediates']) == _SMALL['depth']
    assert all(y.shape == (2, N, _SMALL['embed_dim']) for y in out['image_intermediates'])
    assert torch.equal(out['patch_valid'], batch['patch_valid'])
    assert 'image_features' in out
    for a, b in zip(inter, out['image_intermediates']):
        torch.testing.assert_close(a, b)

    with pytest.raises(ValueError):
        encoder.forward_intermediates(batch, output_fmt='NCHW')

    # out_indices encoder path accepts dict input
    encoder_idx = timme.create_encoder('naflexvit_base_patch16_gap', out_indices=(0, 1), **_SMALL).eval()
    encoder_idx.load_state_dict(encoder.state_dict())
    with torch.no_grad():
        feats = encoder_idx(batch, output_fmt='NLC')
    assert len(feats) == 2
    torch.testing.assert_close(feats[-1], inter[-1])


def test_naflexvit_prune_intermediate_layers():
    encoder = timme.create_encoder('naflexvit_base_patch16_gap', depth=4, embed_dim=64, num_heads=4).eval()
    x = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        ref = encoder.forward_intermediates(x, indices=[1], intermediates_only=True)
    take = encoder.prune_intermediate_layers([1])
    assert take == [1]
    assert len(encoder.blocks) == 2
    with torch.no_grad():
        out = encoder.forward_intermediates(x, indices=[1], intermediates_only=True)
    torch.testing.assert_close(out[0], ref[0])


@pytest.mark.parametrize('dict_input', [False, True])
def test_naflexvit_matches_timm(dict_input):
    name = 'naflexvit_base_patch16_gap'
    tm = timm.create_model(name, pretrained=False, **_SMALL).eval()
    enc = timme.create_encoder(name, **_SMALL).eval()
    entry = _factory._FAMILIES['naflexvit']
    sd = _factory._make_filter_fn(entry, 'encoder')(dict(tm.state_dict()), enc)
    enc.load_state_dict(sd, strict=False)

    batch, img = _naflex_batch(num_pad=2 if dict_input else 0)
    with torch.no_grad():
        if dict_input:
            a = enc(batch)['patches']
            b = tm.forward_features(**batch)['patches']
        else:
            a = enc(img)
            b = tm.forward_features(img)
    torch.testing.assert_close(a, b)


def test_naflexvit_mixed_rope_naflex():
    # mixed RoPE exercises NaFlexRopeIterator in the NaFlex (dict) path
    encoder = timme.create_encoder(
        'naflexvit_base_patch16_gap',
        rope_type='mixed',
        pos_embed='none',
        **_SMALL,
    ).eval()
    batch, _ = _naflex_batch(num_pad=2)
    with torch.no_grad():
        out = encoder(batch)
    assert out['patches'].shape == (2, batch['patches'].shape[1] + 4, _SMALL['embed_dim'])


def test_naflexvit_no_weight_decay_prefixed():
    encoder = timme.create_encoder('naflexvit_base_patch16_gap', rope_type='mixed', pos_embed='none', **_SMALL)
    nwd = encoder.no_weight_decay()
    param_names = {n for n, _ in encoder.named_parameters()}
    rope_nwd = {n for n in nwd if n.startswith('rope.')}
    assert rope_nwd and rope_nwd <= param_names


@pytest.mark.parametrize('name', ['naflexvit_base_patch16_gap', 'naflexvit_base_patch16_map'])
def test_naflexvit_classifier_padded_matches_timm(name):
    # classifier heads must mask NaFlex padding tokens when pooling (avg and attention pool)
    tm = timm.create_model(name, pretrained=False, num_classes=7, **_SMALL).eval()
    model = timme.create_model(name, num_classes=7, **_SMALL).eval()
    sd = _factory._make_filter_fn(_factory._FAMILIES['naflexvit'], 'classifier')(dict(tm.state_dict()), model)
    model.load_state_dict(sd)
    batch, _ = _naflex_batch(num_pad=5)
    with torch.no_grad():
        torch.testing.assert_close(model(batch), tm(batch))


@pytest.mark.skipif(not hasattr(timm.layers, 'AttentionFlex'), reason='Requires timm AttentionFlex')
@pytest.mark.parametrize('backend', ['flex', 'varlen'])
@pytest.mark.parametrize('device', ['cpu', 'cuda'])
@pytest.mark.parametrize('rope_type', ['axial', 'mixed'])
@pytest.mark.parametrize('selected', [False, True])
def test_naflexvit_padded_attention(backend: str, device: str, rope_type: str, selected: bool) -> None:
    """Ragged MIM inputs, prefix tokens, checkpointing and intermediate taps share one layout."""
    from timm.layers.attention_flex import has_flex, has_varlen

    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    if not (has_varlen if backend == 'varlen' else has_flex):
        pytest.skip(f'{backend} unavailable')
    model = timme.create_model(
        'naflexvit_base_patch16_map', num_classes=7, mask_token=selected, rope_type=rope_type,
        attn_backend='sdpa', **_SMALL,
    ).to(device)
    model.set_grad_checkpointing()
    batch, _ = _naflex_batch(num_pad=3)
    if selected:
        batch['patch_mask'] = torch.ones_like(batch['patch_valid'])
        batch['keep_indices'] = torch.tensor([[8, 0, 4, 11], [1, 5, -1, 10]])
    batch = {k: v.to(device) for k, v in batch.items()}
    half = device == 'cuda' and backend == 'varlen'
    with torch.autocast(device, dtype=torch.bfloat16, enabled=half):
        with torch.no_grad():
            ref = model.forward_intermediates(batch, output_fmt='NLC', output_dict=True, norm=True)
            scores = model(batch)
        model.set_attn_backend(backend)
        out = model.forward_intermediates(batch, output_fmt='NLC', output_dict=True, norm=True)
        logits = model(batch)
    valid = out['patch_valid']
    if selected:
        assert valid.tolist() == [[True] * 4, [True, True, False, False]]
    else:
        torch.testing.assert_close(valid, batch['patch_valid'])
    atol = 0.05 if half else 1e-4
    for actual, expected in zip(out['image_intermediates'], ref['image_intermediates']):
        torch.testing.assert_close(actual[valid], expected[valid], atol=atol, rtol=0)
    torch.testing.assert_close(logits, scores, atol=atol, rtol=0)
    if half:
        assert not out['image_features'][:, model.encoder.num_prefix_tokens:][~valid].count_nonzero()
    logits.sum().backward()
    grad = model.encoder.embeds.mask_token.grad if selected else model.encoder.embeds.proj.weight.grad
    assert grad is not None and grad.isfinite().all() and grad.count_nonzero()


def test_naflexvit_disable_pretrained_pool(tmp_path) -> None:
    name = 'naflexvit_base_patch16_map'
    ref = timm.create_model(name, **_SMALL).eval()
    path = tmp_path / 'map.pth'
    torch.save(ref.state_dict(), path)
    model = timme.create_model(
        name, **_SMALL, pretrained=True, pretrained_cfg_overlay=dict(file=str(path)), global_pool='', num_classes=0,
    ).eval()
    assert not hasattr(model.head, 'attn_pool')
    x = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        torch.testing.assert_close(model(x), ref.forward_features(x))


@pytest.mark.skipif(not hasattr(timm.layers, 'AttentionFlex'), reason='Requires timm linear patch adaptation')
@pytest.mark.parametrize('channels_last', [False, True])
@pytest.mark.parametrize('encoder_only', [False, True])
def test_naflexvit_pretrained_linear_channels(tmp_path, channels_last: bool, encoder_only: bool) -> None:
    name = 'naflexvit_base_patch16_map'
    kwargs = dict(_SMALL, patchify_channels_last=channels_last)
    ref = timm.create_model(name, **kwargs)
    path = tmp_path / 'rgb.pth'
    torch.save(ref.state_dict(), path)
    factory = timme.create_encoder if encoder_only else timme.create_model
    model = factory(name, **kwargs, pretrained=True, pretrained_cfg_overlay=dict(file=str(path)), in_chans=1)
    encoder = model if encoder_only else model.encoder
    rgb = ref.embeds.proj.weight
    expected = rgb.view(64, -1, 3).sum(-1) if channels_last else rgb.view(64, 3, -1).sum(1)
    torch.testing.assert_close(encoder.embeds.proj.weight, expected)
