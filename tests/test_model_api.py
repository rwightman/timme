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
    assert model.encoder.num_intermediates == len(model.encoder.feature_info)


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
    assert encoder.traits.intermediate_type == 'stage'
    original = len(encoder.feature_info)
    assert encoder.num_intermediates == original
    selected = encoder.prune_intermediate_layers(indices)
    assert encoder.num_intermediates == max(selected) + 1
    assert len(encoder.feature_info) == original
    assert encoder.output_dim == num_chs
    with torch.no_grad():
        out = encoder.forward_intermediates(x, indices=[-1], intermediates_only=True)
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


@pytest.mark.parametrize('name', [
    'resnet18',
    'vit_tiny_patch16_224',
    'deit_tiny_distilled_patch16_224',
    'qwen3_vit_88m',
])
def test_local_checkpoint_loads_native_classifier_and_encoder(name, tmp_path):
    kwargs = dict(depth=1, img_size=32) if 'vit' in name or 'deit' in name else {}
    src = timme.create_model(name, num_classes=10, **kwargs)
    ckpt = tmp_path / f'{name}.pth.tar'
    torch.save({'state_dict': src.state_dict()}, ckpt)

    # Same num_classes: encoder and head both restored exactly
    dst_same = timme.create_model(name, num_classes=10, checkpoint_path=str(ckpt), **kwargs)
    for k, v in src.state_dict().items():
        torch.testing.assert_close(dst_same.state_dict()[k], v)

    # Different num_classes: encoder restored, mismatched head skipped cleanly
    dst_diff = timme.create_model(name, num_classes=5, checkpoint_path=str(ckpt), **kwargs)
    for k, v in src.encoder.state_dict().items():
        torch.testing.assert_close(dst_diff.encoder.state_dict()[k], v)

    # num_classes=0: encoder restored cleanly
    dst_zero = timme.create_model(name, num_classes=0, checkpoint_path=str(ckpt), **kwargs)
    for k, v in src.encoder.state_dict().items():
        torch.testing.assert_close(dst_zero.encoder.state_dict()[k], v)

    # Bare encoder load from classifier checkpoint
    enc = timme.create_encoder(name, checkpoint_path=str(ckpt), **kwargs)
    for k, v in src.encoder.state_dict().items():
        torch.testing.assert_close(enc.state_dict()[k], v)


def test_local_checkpoint_loads_ssl_task_and_timm_flat(tmp_path):
    from timme.task import IBOTTask, MAETask, NEPATask

    # SSL task checkpoint -> both create_encoder and create_model (fine-tuning)
    for label, make_task, mask_token in [
        ('nepa', lambda e: NEPATask(e, verbose=False), False),
        ('mae', lambda e: MAETask(e, decoder_dim=32, decoder_depth=1, decoder_heads=2, verbose=False), False),
        ('ibot', lambda e: IBOTTask(e, hidden_dim=32, out_dim=32, verbose=False), True),
    ]:
        enc = timme.create_encoder(
            'vit_tiny_patch16_224', depth=1, embed_dim=64, num_heads=4, img_size=32, mask_token=mask_token,
        )
        task = make_task(enc)
        ckpt = tmp_path / f'{label}.pth.tar'
        torch.save(task.get_checkpoint_state(), ckpt)

        enc_loaded = timme.create_encoder(
            'vit_tiny_patch16_224', depth=1, embed_dim=64, num_heads=4, img_size=32, checkpoint_path=str(ckpt),
        )
        for k, v in enc_loaded.state_dict().items():
            torch.testing.assert_close(v, enc.state_dict()[k])

        cls_loaded = timme.create_model(
            'vit_tiny_patch16_224', depth=1, embed_dim=64, num_heads=4, img_size=32,
            num_classes=7, checkpoint_path=str(ckpt),
        )
        for k, v in cls_loaded.encoder.state_dict().items():
            torch.testing.assert_close(v, enc.state_dict()[k])

    # Upstream flat timm checkpoint still loads cleanly into both classifier and encoder
    timm_rn18 = timm.create_model('resnet18', num_classes=10)
    timm_ckpt = tmp_path / 'timm_rn18.pth'
    torch.save(timm_rn18.state_dict(), timm_ckpt)
    cls_rn18 = timme.create_model('resnet18', num_classes=10, checkpoint_path=str(timm_ckpt))
    torch.testing.assert_close(cls_rn18.encoder.conv1.weight, timm_rn18.conv1.weight)
    torch.testing.assert_close(cls_rn18.head.fc.weight, timm_rn18.fc.weight)


def test_top_level_exports_match_models_package():
    import timme.models as models_pkg

    for name in models_pkg.__all__:
        assert hasattr(timme, name), f'timme missing top-level export {name}'


def test_checkpoint_ema_and_grid_resize(tmp_path):
    name = 'vit_tiny_patch16_224'
    kwargs = dict(depth=1, embed_dim=64, num_heads=4)
    model = timme.create_model(name, num_classes=2, img_size=32, **kwargs)
    sd = model.state_dict()
    key = 'encoder.cls_token'
    ema = {**sd, key: torch.ones_like(sd[key])}
    path = tmp_path / 'checkpoint.pth'
    torch.save(dict(state_dict=sd, state_dict_ema=ema), path)
    kwargs.update(checkpoint_path=path, img_size=64, checkpoint_strict=True)
    encoder = timme.create_encoder(name, checkpoint_use_ema=True, **kwargs)
    assert encoder.pos_embed.shape[1] == 17
    torch.testing.assert_close(encoder.cls_token, ema[key])
    classifier = timme.create_model(name, num_classes=2, **kwargs)
    torch.testing.assert_close(classifier.encoder.cls_token, sd[key])
    assert classifier.encoder.pos_embed.shape[1] == 17
    with pytest.raises(RuntimeError, match='size mismatch'):
        timme.create_model(name, num_classes=3, **kwargs)


def test_local_checkpoint_rejects_unsafe_pickle(tmp_path):
    path = tmp_path / 'weights.pth'
    # A harmless, non-allowlisted object must not trigger a retry with unrestricted pickle.
    torch.save({'state_dict': {}, 'extra': object()}, path)
    with pytest.raises(RuntimeError, match='weights_only'):
        timme.create_encoder('vit_tiny_patch16_224', depth=1, checkpoint_path=path)


def test_encoder_safetensors(tmp_path):
    safetensors = pytest.importorskip('safetensors.torch')
    name = 'vit_tiny_patch16_224'
    encoder = timme.create_encoder(name, depth=1, img_size=32)
    path = tmp_path / 'encoder.safetensors'
    safetensors.save_file(encoder.state_dict(), path)
    loaded = timme.create_encoder(name, depth=1, img_size=32, checkpoint_path=path, checkpoint_use_ema=True)
    torch.testing.assert_close(loaded.state_dict(), encoder.state_dict())


@pytest.mark.parametrize('name,kwargs', [
    ('vit_tiny_patch16_224', dict(img_size=96)),
    ('deit_tiny_distilled_patch16_224', dict(img_size=96)),
    ('vit_small_patch16_dinov3', dict(img_size=96)),
    ('naflexvit_base_patch16_map', dict(img_size=96)),
    ('qwen3_vit_88m', dict(patch_size=16, pos_embed_grid_size=4)),
    ('deepseek_vit_412m', dict(patch_size=16)),
    ('gemma4_vit_167m', dict(patch_size=16, head_dim=16, intermediate_size=128, position_embedding_size=16)),
])
@torch.no_grad()
def test_intermediate_norms(name: str, kwargs: dict):
    encoder = timme.create_encoder(name, depth=2, embed_dim=64, num_heads=4, **kwargs).eval()
    assert encoder.traits.intermediate_type == 'block'
    assert encoder.num_intermediates == 2
    encoder.blocks[1].norm1.weight.uniform_(0.1, 0.9)
    images = torch.randn(2, 3, 96, 96)
    opts = dict(indices=[0, -1], output_fmt='NLC', intermediates_only=True)
    raw = encoder.forward_intermediates(images, **opts)
    final = encoder.forward_intermediates(images, norm=True, **opts)
    torch.testing.assert_close(encoder.forward_intermediates(images, norm='none', **opts), raw)
    torch.testing.assert_close(encoder.forward_intermediates(images, norm='final', **opts), final)
    first, last = encoder.forward_intermediates(images, norm='next', **opts)
    torch.testing.assert_close(first, encoder.blocks[1].norm1(raw[0]))
    expected_last = encoder.norm(raw[-1]) if hasattr(encoder, 'norm') else raw[-1]
    torch.testing.assert_close(last, expected_last)
    torch.testing.assert_close(final[-1], expected_last)
    layer = encoder.forward_intermediates(images, norm='layer', **opts)
    torch.testing.assert_close(layer[0], torch.nn.functional.layer_norm(raw[0], (64,)))
    encoder.prune_intermediate_layers([0])
    assert encoder.num_intermediates == 1
    assert len(encoder.feature_info) == 2


def test_intermediate_norm_errors():
    encoder = timme.create_encoder('eva02_tiny_patch14_224', img_size=28, depth=2, use_post_norm=True)
    images = torch.randn(1, 3, 28, 28)
    with pytest.raises(ValueError, match='pre-norm'):
        encoder.forward_intermediates(images, norm='next')
    with pytest.raises(ValueError, match='Unknown intermediate norm'):
        encoder.forward_intermediates(images, norm='invalid')
