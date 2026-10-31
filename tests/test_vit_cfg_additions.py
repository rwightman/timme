"""timm parity for ViT-family additions: RADIO (ViT / NaFlexViT), LingBot, Sapiens2, GenLIP-style NaFlex
(gated attn + MRoPE), key-only NaFlex attention masks and the Gemma4 classifier encoder_pool option."""

import pytest
import torch

import timm
import timme
from timm.models.naflexvit import NaFlexVit as TimmNaFlexVit, NaFlexVitCfg as TimmNaFlexVitCfg, batch_patchify
from timm.models.vision_transformer import checkpoint_filter_fn as timm_vit_filter_fn
from timme.models import _factory
from timme.models.naflexvit import NaFlexVit, NaFlexVitCfg


def _load_from_timm(name: str, model, timm_model, target: str = 'encoder'):
    """Load a timm model's weights into a timme model through the family filter chain."""
    family, _ = _factory._VARIANTS[name]
    sd = _factory._make_filter_fn(_factory._FAMILIES[family], target)(dict(timm_model.state_dict()), model)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    assert not missing and not unexpected, (missing, unexpected)


def _naflex_batch(B: int = 2, H: int = 64, W: int = 96, patch_size: int = 16, num_pad: int = 3):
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


@pytest.mark.parametrize('name,kwargs,input_size', [
    ('vit_base_patch16_radio_v3', dict(depth=2, img_size=256), (3, 256, 256)),
    ('vit_so400m_patch16_radio_v4', dict(depth=2, img_size=128), (3, 128, 128)),
    ('vit_small_patch16_lingbot', dict(depth=2), (3, 128, 96)),
    ('vit_giant_patch16_lingbot', dict(depth=2, embed_dim=192, num_heads=3), (3, 64, 64)),
    ('vit_base_patch16_sapiens2', dict(depth=2, num_kv_heads=(12, 12)), (3, 128, 96)),
    # GQA in the middle block only, mirroring Sapiens2's full-attn ends
    (
        'vit_large_patch16_sapiens2',
        dict(depth=3, embed_dim=128, num_heads=8, num_kv_heads=(8, 2, 8)),
        (3, 64, 48),
    ),
])
@torch.no_grad()
def test_classic_vit_additions_match_timm(name, kwargs, input_size):
    torch.manual_seed(0)
    tm = timm.create_model(name, pretrained=False, **kwargs).eval()
    enc = timme.create_encoder(name, **kwargs).eval()
    _load_from_timm(name, enc, tm)
    x = torch.randn(2, *input_size)
    torch.testing.assert_close(enc(x), tm.forward_features(x), rtol=0, atol=0)

    model = timme.create_model(name, num_classes=5, **kwargs).eval()
    tm_cls = timm.create_model(name, pretrained=False, num_classes=5, **kwargs).eval()
    _load_from_timm(name, model, tm_cls, target='classifier')
    torch.testing.assert_close(model(x), tm_cls(x), rtol=0, atol=0)


def test_sapiens2_gqa_layout():
    with torch.device('meta'):
        enc = timme.create_encoder('vit_large_patch16_sapiens2')
    kv_heads = enc.cfg.num_kv_heads
    assert len(kv_heads) == 24
    assert kv_heads[:8] == (16,) * 8 and kv_heads[-8:] == (16,) * 8 and kv_heads[8:16] == (8,) * 8
    assert enc.cfg.img_size == (1024, 768)


@pytest.mark.parametrize('align_corners', [True, False])
def test_vit_radio_load_resample_matches_timm(align_corners):
    """RADIO checkpoints are resampled bilinear / no antialias with per-checkpoint align_corners at load."""
    name = 'vit_base_patch16_radio_v3' if align_corners else 'vit_large_patch16_radio_v3'
    kwargs = dict(depth=1, embed_dim=64, num_heads=4)
    torch.manual_seed(0)
    src = timm.create_model(name, pretrained=False, img_size=256, **kwargs)
    tgt = timm.create_model(name, pretrained=False, img_size=160, **kwargs)
    enc = timme.create_encoder(name, img_size=160, **kwargs)
    sd = dict(src.state_dict())
    expected = timm_vit_filter_fn(
        sd, tgt, interpolation='bilinear', antialias=False, align_corners=align_corners)['pos_embed']
    actual = _factory._make_filter_fn(_factory._FAMILIES['vit'], 'encoder')(sd, enc)['pos_embed']
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    default = timm_vit_filter_fn(sd, tgt)['pos_embed']
    assert not torch.equal(actual, default)


@pytest.mark.parametrize('name', ['naflexvit_base_patch16_radio_v3', 'naflexvit_so400m_patch16_radio_v4'])
@torch.no_grad()
def test_naflexvit_radio_matches_timm(name):
    kwargs = dict(depth=2, embed_dim=64, num_heads=4)
    torch.manual_seed(0)
    tm = timm.create_model(name, pretrained=False, **kwargs).eval()
    enc = timme.create_encoder(name, **kwargs).eval()
    _load_from_timm(name, enc, tm)
    batch, img = _naflex_batch()
    # rectangular input exercises the AR-preserving, align_corners pos embed sampling of the 128x128 grid
    torch.testing.assert_close(enc(img), tm.forward_features(img), rtol=0, atol=0)
    torch.testing.assert_close(enc(batch)['patches'], tm.forward_features(**batch)['patches'], rtol=0, atol=0)


_GENLIP_STYLE = dict(
    patch_size=16,
    embed_dim=64,
    depth=2,
    num_heads=4,
    pos_embed='none',
    rope_type='mrope',
    rope_mrope_section=(2, 3, 3),
    attn_gated=True,
    qk_norm=True,
    global_pool='avg',
    fc_norm=True,
)


@pytest.mark.parametrize('extra', [
    {},  # GenLIP-style: gated attention + interleaved MRoPE
    dict(use_key_only_attn_mask=True),
    dict(rope_type='axial', rope_rotate_half=True, rope_mrope_section=None),
    dict(rope_type='dinov3', rope_rotate_half=True, rope_grid_offset=0.5, rope_mrope_section=None),
])
@torch.no_grad()
def test_naflexvit_rope_variants_match_timm(extra):
    cfg_kwargs = dict(_GENLIP_STYLE, **extra)
    torch.manual_seed(0)
    tm = TimmNaFlexVit(cfg=TimmNaFlexVitCfg(**cfg_kwargs), num_classes=0).eval()
    enc = NaFlexVit(cfg=NaFlexVitCfg(**cfg_kwargs)).eval()
    sd = _factory._make_filter_fn(_factory._FAMILIES['naflexvit'], 'encoder')(dict(tm.state_dict()), enc)
    missing, unexpected = enc.load_state_dict(sd, strict=False)
    assert not missing and not unexpected, (missing, unexpected)

    batch, img = _naflex_batch()
    torch.testing.assert_close(enc(img), tm.forward_features(img), rtol=0, atol=0)
    torch.testing.assert_close(enc(batch)['patches'], tm.forward_features(**batch)['patches'], rtol=0, atol=0)


def test_naflexvit_rope_coord_aug_train_only():
    enc = NaFlexVit(cfg=NaFlexVitCfg(**dict(_GENLIP_STYLE, rope_rescale_coords=2.0, rope_shift_coords=1.0)))
    assert enc.rope.rescale_coords == 2.0 and enc.rope.shift_coords == 1.0
    enc.eval()
    _, img = _naflex_batch(num_pad=0)
    with torch.no_grad():
        torch.testing.assert_close(enc(img), enc(img), rtol=0, atol=0)  # no augmentation in eval


def test_naflexvit_patchify_channels_last_flag():
    enc = timme.create_encoder('naflexvit_base_patch16_gap', depth=1, patchify_channels_last=False)
    assert enc.embeds.channels_last is False


@pytest.mark.parametrize('encoder_pool', ['', 'soft'])
@torch.no_grad()
def test_gemma4_classifier_encoder_pool_matches_timm(encoder_pool):
    torch.manual_seed(0)
    kwargs = dict(depth=2, num_classes=5, encoder_pool=encoder_pool)
    tm = timm.create_model('gemma4_vit_167m', pretrained=False, **kwargs).eval()
    model = timme.create_model('gemma4_vit_167m', **kwargs).eval()
    assert model.encoder.output_pool == ('soft' if encoder_pool == 'soft' else 'none')
    # timm classifier keys: encoder.* + head.{weight,bias} -> timme head.fc.*
    sd = {(f'head.fc.{k[5:]}' if k.startswith('head.') else k): v for k, v in tm.state_dict().items()}
    model.load_state_dict(sd, strict=True)
    x = torch.randn(2, 3, 192, 144)
    torch.testing.assert_close(model(x), tm(x), rtol=0, atol=0)
