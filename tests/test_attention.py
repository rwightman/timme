"""Attention backend selection on split encoders and classifiers."""

import pytest
import torch

import timm
import timme
from timme.models import _factory

_HAS_FLEX = hasattr(timm.layers, 'AttentionFlex')
_SMALL = dict(depth=2, embed_dim=64, num_heads=4)
_VIT = 'vit_tiny_patch16_224'
_EVA = 'eva02_tiny_patch14_224'
_NAFLEX = 'naflexvit_base_patch16_map'


@pytest.mark.parametrize('name,size', [
    (_VIT, 64),
    ('deit_tiny_distilled_patch16_224', 64),
    (_EVA, 56),
    (_NAFLEX, 64),
])
@pytest.mark.parametrize('backend', ['eager', 'sdpa'])
@torch.no_grad()
def test_encoder_attention_matches_timm(name: str, size: int, backend: str) -> None:
    kwargs = dict(_SMALL, img_size=size)
    ref = timm.create_model(name, **kwargs, **(dict(attn_backend=backend) if _HAS_FLEX else {})).eval()
    encoder = timme.create_encoder(name, attn_backend=backend, **kwargs).eval()
    entry, _, _ = _factory._resolve(name)
    encoder.load_state_dict(_factory._make_filter_fn(entry, 'encoder')(ref.state_dict(), encoder))
    if _HAS_FLEX:
        assert all(isinstance(block.attn, timm.layers.AttentionFlex) for block in encoder.blocks)
    else:
        for module in ref.modules():
            if hasattr(module, 'fused_attn'):
                module.fused_attn = backend == 'sdpa'
    x = torch.randn(2, 3, size, size)
    args = {} if name == _NAFLEX else dict(is_causal=True)
    torch.testing.assert_close(encoder(x, **args), ref.forward_features(x, **args))
    assert type(encoder.cfg).from_json(encoder.cfg.to_json()) == encoder.cfg
    encoder.set_attn_backend('eager' if backend == 'sdpa' else 'sdpa')
    assert all(block.attn.fused_attn == (backend == 'eager') for block in encoder.blocks)
    torch.testing.assert_close(encoder(x, **args), ref.forward_features(x, **args), atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize('name', [_VIT, _EVA, _NAFLEX])
def test_attention_pool_switch(name: str) -> None:
    model = timme.create_model(name, **_SMALL, global_pool='map', attn_backend='eager')
    assert not model.head.attn_pool.fused_attn
    if _HAS_FLEX:
        timm.layers.set_attn_backend(model, 'sdpa')
    else:
        model.set_attn_backend('sdpa')
    assert model.head.attn_pool.fused_attn
    assert all(block.attn.fused_attn for block in model.encoder.blocks)
    model.set_attn_backend('eager')
    assert not model.head.attn_pool.fused_attn


@pytest.mark.parametrize('name', [_VIT, _EVA])
def test_attention_backend_validation(name: str) -> None:
    with pytest.raises(ValueError, match='NaFlexVit'):
        timme.create_encoder(name, **_SMALL, attn_backend='varlen')
    with pytest.raises(ValueError, match='attn_backend'):
        timme.create_encoder(name, **_SMALL, attn_backend='invalid')
    if not _HAS_FLEX:
        with pytest.raises(ValueError, match='AttentionFlex'):
            timme.create_encoder(name, **_SMALL, attn_layer='flex')
        return
    encoder = timme.create_encoder(name, **_SMALL, attn_layer='flex')
    assert isinstance(encoder.blocks[0].attn, timm.layers.AttentionFlex)
    with pytest.raises(ValueError, match='NaFlexVit'):
        encoder.set_attn_backend('varlen')


@pytest.mark.skipif(not _HAS_FLEX, reason='Requires timm AttentionFlex')
def test_naflex_layer_and_backend_validation() -> None:
    from timm.layers.attention_flex import has_flex, has_varlen

    default = timme.create_encoder(_NAFLEX, **_SMALL)
    assert isinstance(default.blocks[0].attn, timm.layers.AttentionFlex)
    legacy = timme.create_encoder(_NAFLEX, **_SMALL, attn_layer='legacy')
    assert isinstance(legacy.blocks[0].attn, timm.layers.Attention)
    legacy.load_state_dict(default.state_dict())
    if has_flex:
        with pytest.raises(ValueError, match='AttentionFlex'):
            legacy.set_attn_backend('flex')
        with pytest.raises(ValueError, match='attn_drop_rate'):
            timme.create_encoder(_NAFLEX, **_SMALL, attn_backend='flex', attn_drop_rate=0.1)
    if has_varlen:
        model = timme.create_model(_NAFLEX, **_SMALL, attn_backend='eager', drop_path_rate=0.1)
        with pytest.raises(ValueError, match='drop_path_rate'):
            model.set_attn_backend('varlen')
        assert not model.head.attn_pool.fused_attn and model.encoder.attn_backend == 'eager'
