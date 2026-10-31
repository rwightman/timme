import pytest
import timm
import torch

import timme
import timme.models.iformer  # noqa: F401  (registers the family)
from timme.arch import DistilledImageClassifier
from timme.models.iformer import IFORMER_CFGS, IFormer, IFormerCfg


def _save_timm_sd(timm_model, tmp_path):
    path = tmp_path / 'timm.pth'
    torch.save(timm_model.state_dict(), path)
    return str(path)


@pytest.mark.parametrize('name', sorted(IFORMER_CFGS))
def test_iformer_builds_on_meta(name):
    with torch.device('meta'):
        model = timme.create_model(name)
        timme.create_encoder(name, out_indices=(0, 1, 2, 3))
    assert isinstance(model, DistilledImageClassifier) == name.endswith('_distilled')


def test_iformer_cfg_json_round_trip():
    cfg = IFORMER_CFGS['iformer_m_distilled']
    assert IFormerCfg.from_json(cfg.to_json()) == cfg


@pytest.mark.parametrize('name', ('iformer_t', 'iformer_m_distilled'))
@torch.no_grad()
def test_iformer_matches_timm(name, tmp_path):
    x = torch.randn(2, 3, 128, 160)
    tm = timm.create_model(name, num_classes=10).eval()
    path = _save_timm_sd(tm, tmp_path)
    model = timme.create_model(name, num_classes=10, checkpoint_path=path).eval()
    encoder = timme.create_encoder(name, out_indices=(0, 1, 2, 3), checkpoint_path=path).eval()
    assert isinstance(encoder, IFormer)

    assert torch.equal(model.forward_features(x), tm.forward_features(x))
    assert torch.equal(model(x), tm(x))
    expected = tm.forward_intermediates(x, intermediates_only=True)
    assert all(torch.equal(p, q) for p, q in zip(encoder(x), expected))


@torch.no_grad()
def test_iformer_pretrained_matches_timm():
    name = 'iformer_t.in1k'
    try:
        tm = timm.create_model(name, pretrained=True).eval()
    except Exception as exc:
        pytest.skip(f'pretrained weights for {name} are not available: {exc}')
    x = torch.randn(1, 3, 128, 128)
    model = timme.create_model(name, pretrained=True).eval()
    assert torch.equal(model(x), tm(x))
    # fuse() folds ConvNorm / RepCPE in place, numerically close to the unfused encoder.
    feats = model.forward_features(x)
    torch.testing.assert_close(model.encoder.fuse()(x), feats, rtol=1e-4, atol=1e-4)
