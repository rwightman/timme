import pytest
import timm
import torch

import timme
import timme.models.deepseek_vit  # noqa: F401  (registers the family)
from timme.models.deepseek_vit import DeepseekVit, DeepseekVitCfg


def _save_timm_sd(timm_model, tmp_path):
    path = tmp_path / 'timm.pth'
    torch.save(timm_model.state_dict(), path)
    return str(path)


def test_deepseek_builds_on_meta():
    with torch.device('meta'):
        model = timme.create_model('deepseek_vit_412m')
        encoder = timme.create_encoder('deepseek_vit_412m', output_pool='align', out_features=5120)
    assert model.encoder.output_dim == 1024
    assert encoder.output_dim == 5120


def test_deepseek_align_requires_out_features():
    with pytest.raises(ValueError, match='out_features'):
        timme.create_encoder('deepseek_vit_412m', depth=1, output_pool='align')


def test_deepseek_cfg_json_round_trip():
    cfg = DeepseekVitCfg(depth=4, output_pool='align', out_features=64)
    assert DeepseekVitCfg.from_json(cfg.to_json()) == cfg


@torch.no_grad()
def test_deepseek_classifier_matches_timm(tmp_path):
    x = torch.randn(2, 3, 70, 98)
    tm = timm.create_model('deepseek_vit_412m', depth=3, num_classes=10).eval()
    path = _save_timm_sd(tm, tmp_path)
    model = timme.create_model('deepseek_vit_412m', depth=3, num_classes=10, checkpoint_path=path).eval()
    encoder = timme.create_encoder('deepseek_vit_412m', depth=3, checkpoint_path=path).eval()

    expected = tm.forward_features(x).flatten(1, 2)  # timm NHWC -> timme NLC
    assert torch.equal(model.forward_features(x), expected)
    assert torch.equal(encoder(x), expected)
    assert torch.equal(model(x), tm(x))


@torch.no_grad()
def test_deepseek_align_and_intermediates_match_timm(tmp_path):
    x = torch.randn(2, 3, 70, 98)
    tm = timm.create_model('deepseek_vit_412m_enc', depth=3, out_features=64).eval()
    path = _save_timm_sd(tm, tmp_path)
    encoder = timme.create_encoder(
        'deepseek_vit_412m',
        depth=3,
        output_pool='align',
        out_features=64,
        checkpoint_path=path,
    ).eval()
    assert isinstance(encoder, DeepseekVit)
    assert torch.equal(encoder(x), tm(x))  # 5x7 grid -> padded 2x3 aligner grid

    expected = tm.forward_intermediates(x, indices=[0, 2], norm=True, intermediates_only=True)
    actual = encoder.forward_intermediates(x, indices=[0, 2], norm=True, intermediates_only=True)
    assert all(torch.equal(p, q) for p, q in zip(expected, actual))

    encoder.prune_intermediate_layers([1])
    assert encoder.aligner is None and encoder.output_dim == 1024
    assert encoder(x).shape == (2, 35, 1024)
