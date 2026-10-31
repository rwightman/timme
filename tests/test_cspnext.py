import pytest
import timm
import torch

import timme
import timme.models.cspnext  # noqa: F401  (registers the family)
from timme.models.cspnext import CSPNEXT_CFGS, CspNext, CspNextCfg


def _save_timm_sd(timm_model, tmp_path):
    path = tmp_path / 'timm.pth'
    torch.save(timm_model.state_dict(), path)
    return str(path)


@pytest.mark.parametrize('name', sorted(CSPNEXT_CFGS))
def test_cspnext_builds_on_meta(name):
    with torch.device('meta'):
        model = timme.create_model(name)
        timme.create_encoder(name, out_indices=(0, 1, 2, 3, 4))
    assert model.encoder.output_dim == int(1024 * CSPNEXT_CFGS[name].widen_factor)


def test_cspnext_cfg_json_round_trip():
    cfg = CspNextCfg(deepen_factor=0.33, widen_factor=0.5)
    assert CspNextCfg.from_json(cfg.to_json()) == cfg


@torch.no_grad()
def test_cspnext_matches_timm(tmp_path):
    x = torch.randn(2, 3, 96, 128)
    tm = timm.create_model('cspnext_tiny', num_classes=10).eval()
    path = _save_timm_sd(tm, tmp_path)
    model = timme.create_model('cspnext_tiny', num_classes=10, checkpoint_path=path).eval()
    encoder = timme.create_encoder('cspnext_tiny', out_indices=(0, 1, 2, 3, 4), checkpoint_path=path).eval()
    assert isinstance(encoder, CspNext)

    assert torch.equal(model.forward_features(x), tm.forward_features(x))
    assert torch.equal(model(x), tm(x))
    expected = tm.forward_intermediates(x, intermediates_only=True)
    assert all(torch.equal(p, q) for p, q in zip(encoder(x), expected))


def test_cspnext_prune_updates_output_dim():
    encoder = timme.create_encoder('cspnext_tiny').eval()
    encoder.prune_intermediate_layers([2])
    assert encoder.output_dim == 96
    assert encoder(torch.randn(1, 3, 64, 64)).shape == (1, 96, 8, 8)


@torch.no_grad()
def test_cspnext_pretrained_matches_timm():
    name = 'cspnext_tiny.rsb_a1_in1k'
    try:
        tm = timm.create_model(name, pretrained=True).eval()
    except Exception as exc:
        pytest.skip(f'pretrained weights for {name} are not available: {exc}')
    x = torch.randn(1, 3, 96, 96)
    assert torch.equal(timme.create_model(name, pretrained=True).eval()(x), tm(x))
