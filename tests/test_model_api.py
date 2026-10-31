"""Cross-family encoder API tests: meta-device construction, pruning, param grouping."""

import pytest
import torch

import timm
import timme
from timm.models import group_parameters


@pytest.mark.parametrize('name', timme.list_models())
def test_meta_device_construction(name):
    with torch.device('meta'):
        model = timme.create_model(name)
    assert model.encoder.output_dim > 0


def _timm_name(name):
    from timme.models._factory import _pretrained_lookup_name

    return _pretrained_lookup_name(name)


@pytest.mark.parametrize('name', [n for n in timme.list_models() if timm.is_model(_timm_name(n))])
def test_state_dict_matches_timm(name):
    """timm state_dict passed through the timme filter chain must exactly cover the timme model.

    Catches cfg drift vs timm (missing SE / LayerScale, pos_embed layout, head key mapping) that random-init
    construction alone does not.
    """
    from timme.models._factory import _make_filter_fn, _resolve

    entry, _, _ = _resolve(name)
    with torch.device('meta'):
        timm_model = timm.create_model(_timm_name(name), num_classes=1000)
        model = timme.create_model(name, num_classes=1000)
    state_dict = _make_filter_fn(entry)(dict(timm_model.state_dict()), model)
    expected = model.state_dict()
    if not timm_model.num_classes:
        # encoder-only timm counterpart (e.g. gemma4 *_enc pretrained alias), no head weights to compare
        expected = {k: v for k, v in expected.items() if k.startswith('encoder.')}
    assert sorted(state_dict) == sorted(expected)
    mismatched = [k for k, v in state_dict.items() if v.shape != expected[k].shape]
    assert not mismatched


def test_clip_resnet_attn_pool_head():
    """CLIP ResNet attention pool output projection maps to the head classifier (timm head.proj)."""
    model = timme.create_model('resnet50_clip', num_classes=1024)
    assert isinstance(model.head.attn_pool.proj, torch.nn.Identity)
    assert model.head.fc.in_features == model.head.pre_logits_dim == 2048
    assert model.pretrained_cfg['classifier'] == 'head.fc'


# (model, indices to prune to, expected encoder output channels)
_PRUNE_CASES = [
    ('resnet18', [0], 64),
    ('resnet50', [1], 256),
    ('resnet50', [-1], 2048),
    ('convnext_tiny', [1], 192),
    ('convnext_tiny', [-1], 768),
    ('mobilenetv3_small_100', [2], 24),
    ('levit_128', [1], 256),
    ('resnet33ts', [1], 256),
    ('resnet33ts', [-1], 1280),
    ('resnet50_clip_gap', [-1], 2048),
]


@pytest.mark.parametrize('name,indices,num_chs', _PRUNE_CASES)
def test_prune_intermediate_layers(name, indices, num_chs):
    encoder = timme.create_encoder(name).eval()
    x = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        ref = encoder.forward_intermediates(x, indices=indices, intermediates_only=True)
    encoder.prune_intermediate_layers(indices)
    assert encoder.output_dim == num_chs
    with torch.no_grad():
        out = encoder.forward_intermediates(x, indices=indices, intermediates_only=True)
        final = encoder(x)
    torch.testing.assert_close(out[-1], ref[-1])
    assert out[-1].shape[1 if out[-1].ndim == 4 else -1] == num_chs
    assert final.shape[1 if encoder.output_fmt == 'NCHW' else -1] == num_chs


def test_resnet_prune_grad_checkpointing():
    encoder = timme.create_encoder('resnet18')
    encoder.prune_intermediate_layers([2])
    encoder.set_grad_checkpointing(True)
    x = torch.randn(2, 3, 64, 64, requires_grad=True)
    encoder(x).sum().backward()
    feats = encoder.forward_intermediates(x, indices=[2], intermediates_only=True)
    assert feats[0].shape[1] == encoder.output_dim


def test_resnet_prune_to_stem_matches_tap():
    encoder = timme.create_encoder('resnet18').eval()
    encoder.prune_intermediate_layers([0])
    x = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        tap = encoder.forward_intermediates(x, indices=[0], intermediates_only=True)[0]
        final = encoder(x)
    assert final.shape == tap.shape


@pytest.mark.parametrize('name', ['resnet33ts', 'gernet_s', 'regnetz_b16', 'resnet50_clip_gap'])
def test_byobnet_intermediates_match_timm(name):
    from timme.models import _factory

    tm = timm.create_model(name).eval()
    enc = timme.create_encoder(name).eval()
    sd = _factory._make_filter_fn(_factory._FAMILIES['byobnet'], 'encoder')(dict(tm.state_dict()), enc)
    enc.load_state_dict(sd, strict=False)
    x = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        a = enc.forward_intermediates(x, intermediates_only=True)
        b = tm.forward_intermediates(x, intermediates_only=True)
    assert len(a) == len(b) == len(enc.feature_info.info)
    for y, z in zip(a, b):
        torch.testing.assert_close(y, z)


@pytest.mark.parametrize('name', [
    'vit_small_patch16_224',
    'vit_base_patch14_reg4_dinov2',
    'resnet50',
    'convnext_tiny',
    'levit_128',
    'mobilenetv3_small_100',
    'resnet33ts',
])
def test_group_matcher_matches_timm(name):
    model = timme.create_model(name)
    groups = group_parameters(model, model.group_matcher())
    timm_model = timm.create_model(name)
    timm_groups = group_parameters(timm_model, timm_model.group_matcher())
    assert len(groups) == len(timm_groups)
    assert len(groups) > 1


def test_vit_reg_token_no_weight_decay():
    model = timme.create_model('vit_base_patch14_reg4_dinov2')
    assert 'encoder.reg_token' in model.no_weight_decay()


def test_vit_set_input_size_rect_same_tokens():
    encoder = timme.create_encoder('vit_small_patch16_224', img_size=(256, 128))
    encoder.pos_embed.requires_grad_(False)
    prev = encoder.pos_embed.detach().clone()
    encoder.set_input_size(img_size=(128, 256))  # same token count, transposed grid
    assert encoder.patch_embed.grid_size == (8, 16)
    assert not encoder.pos_embed.requires_grad
    assert not torch.equal(prev, encoder.pos_embed)
