import pytest
import timm
import torch

import timme
import timme.models.lcnetv2  # noqa: F401  (registers the family)
from timme.models.lcnetv2 import LCNETV2_CFGS, LCNetV2, LCNetV2Cfg


def _save_timm_sd(timm_model, tmp_path):
    path = tmp_path / 'timm.pth'
    torch.save(timm_model.state_dict(), path)
    return str(path)


@pytest.mark.parametrize('name', sorted(LCNETV2_CFGS))
def test_lcnetv2_builds_on_meta(name):
    with torch.device('meta'):
        model = timme.create_model(name)
        timme.create_encoder(name, out_indices=(0, 1, 2, 3))
    assert model.head.pre_logits_dim == 1280


def test_lcnetv2_cfg_json_round_trip():
    cfg = LCNetV2Cfg(scale=0.75, depths=(2, 2, 4, 2))
    assert LCNetV2Cfg.from_json(cfg.to_json()) == cfg


@torch.no_grad()
def test_lcnetv2_matches_timm(tmp_path):
    x = torch.randn(2, 3, 96, 128)
    tm = timm.create_model('lcnetv2_small', num_classes=10).eval()
    path = _save_timm_sd(tm, tmp_path)
    model = timme.create_model('lcnetv2_small', num_classes=10, checkpoint_path=path).eval()
    encoder = timme.create_encoder('lcnetv2_small', out_indices=(0, 1, 2, 3), checkpoint_path=path).eval()
    assert isinstance(encoder, LCNetV2)

    feats = model.forward_features(x)
    assert torch.equal(feats, tm.forward_features(x))
    # The bias-free conv_head + act is the pre-logits representation in both.
    assert torch.equal(model.forward_head(feats, pre_logits=True), tm.forward_head(feats, pre_logits=True))
    assert torch.equal(model(x), tm(x))
    expected = tm.forward_intermediates(x, intermediates_only=True)
    assert all(torch.equal(p, q) for p, q in zip(encoder(x), expected))


@torch.no_grad()
def test_lcnetv2_pretrained_matches_timm():
    name = 'lcnetv2_small.paddle_in1k'
    try:
        tm = timm.create_model(name, pretrained=True).eval()
    except Exception as exc:
        pytest.skip(f'pretrained weights for {name} are not available: {exc}')
    x = torch.randn(1, 3, 96, 96)
    assert torch.equal(timme.create_model(name, pretrained=True).eval()(x), tm(x))
