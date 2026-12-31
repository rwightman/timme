"""Attention backend selection on split encoders and classifiers."""

from typing import Optional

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
    assert encoder.traits.supports_attn_mask
    assert encoder.traits.supports_is_causal == (name != _NAFLEX)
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


@pytest.mark.parametrize('name,size,kwargs', [
    (_VIT, 64, {}),
    ('deit_tiny_distilled_patch16_224', 64, {}),
    (_EVA, 56, {}),
    (_EVA, 56, dict(use_post_norm=True)),
    (_NAFLEX, 64, {}),
    ('qwen3_vit_88m', 64, dict(pos_embed_grid_size=4, output_pool='')),
])
@pytest.mark.parametrize('backend', [None, 'sdpa'])
def test_gated_attention(name: str, size: int, kwargs: dict, backend: Optional[str]) -> None:
    kwargs = dict(_SMALL, img_size=size, attn_backend=backend, **kwargs)
    encoder = timme.create_encoder(name, attn_gated=True, **kwargs)
    assert type(encoder.cfg).from_json(encoder.cfg.to_json()) == encoder.cfg
    x = torch.randn(2, 3, size, size)
    output = encoder(x)
    output.backward(torch.randn_like(output))
    for block in encoder.blocks:
        grad = block.attn.gate.weight.grad
        assert grad is not None and grad.isfinite().all() and grad.abs().sum() > 0

    with torch.no_grad():
        encoder.set_attn_backend('eager')
        torch.testing.assert_close(encoder(x), output, atol=2e-5, rtol=1e-4)


def test_vit_rejects_gated_diff_attention() -> None:
    with pytest.raises(ValueError, match='attn_gated'):
        timme.create_encoder(_VIT, **_SMALL, attn_layer='diff', attn_gated=True)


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


@pytest.mark.parametrize('name,kwargs', [
    ('qwen3_vit_88m', dict(pos_embed_grid_size=4)),
    ('deepseek_vit_412m', {}),
    ('gemma4_vit_167m', dict(head_dim=16, intermediate_size=128, position_embedding_size=16)),
])
@torch.no_grad()
def test_tower_attention_backends(name: str, kwargs: dict) -> None:
    kwargs = dict(_SMALL, patch_size=16, **kwargs)
    ref = timm.create_model(name, **kwargs).eval()
    model = timme.create_model(name, attn_backend='eager', **kwargs).eval()
    encoder = timme.create_encoder(name, output_pool='', attn_backend='eager', **kwargs).eval()
    assert not encoder.traits.supports_attn_mask
    assert not encoder.traits.supports_is_causal
    encoder.load_state_dict(ref.encoder.state_dict())
    model.encoder.load_state_dict(ref.encoder.state_dict())
    assert type(encoder.cfg).from_json(encoder.cfg.to_json()) == encoder.cfg

    x = torch.randn(2, 3, 96, 96)
    for block in ref.encoder.blocks:
        block.attn.fused_attn = False
    expected = ref.forward_features(x).flatten(1, -2)
    for enc in (encoder, model.encoder):
        assert all(not block.attn.fused_attn for block in enc.blocks)
        torch.testing.assert_close(enc(x), expected)

    model.set_attn_backend('sdpa')
    assert all(block.attn.fused_attn for block in model.encoder.blocks)
    torch.testing.assert_close(model.forward_features(x), expected, atol=2e-5, rtol=1e-4)
    if not _HAS_FLEX:
        with pytest.raises(ValueError, match='AttentionFlex'):
            encoder.set_attn_backend('flex')
    if hasattr(ref.encoder, 'set_attn_backend'):
        from timm.layers.attention_flex import has_flex

        if has_flex:
            encoder.set_attn_backend('flex')
            assert all(block.attn.attn_backend == 'flex' for block in encoder.blocks)
            torch.testing.assert_close(encoder(x), expected, atol=2e-5, rtol=1e-4)
    with pytest.raises(ValueError, match='varlen'):
        model.set_attn_backend('varlen')
    with pytest.raises(ValueError, match='varlen'):
        timme.create_encoder(name, attn_backend='varlen', **kwargs)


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
