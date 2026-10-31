import pytest
import timm
import torch

import timme
import timme.models.qwen3_vit  # noqa: F401  (registers the family)
from timme.models.qwen3_vit import Qwen3Vit, Qwen3VitCfg

QWEN3_ARCHES = ('qwen3_vit_88m', 'qwen3_vit_306m', 'qwen3_vit_416m')


def _save_timm_sd(timm_model, tmp_path):
    """Load a timm state dict through timme's local-checkpoint filter chain."""
    path = tmp_path / 'timm.pth'
    torch.save(timm_model.state_dict(), path)
    return path


@pytest.mark.parametrize('name', QWEN3_ARCHES)
def test_qwen3_builds_on_meta(name):
    with torch.device('meta'):
        model = timme.create_model(name)
        encoder = timme.create_encoder(name, output_pool='merge', out_features=2048)
    assert model.encoder.output_dim == timme.models.qwen3_vit.QWEN3_CFGS[name].embed_dim
    assert encoder.output_dim == 2048


def test_qwen3_cfg_json_round_trip():
    cfg = Qwen3VitCfg(embed_dim=768, depth=12, num_heads=12, mlp_ratio=4.0, output_pool='merge')
    assert Qwen3VitCfg.from_json(cfg.to_json()) == cfg


@torch.no_grad()
def test_qwen3_classifier_matches_timm(tmp_path):
    x = torch.randn(2, 3, 64, 96)
    tm = timm.create_model('qwen3_vit_88m', depth=3, num_classes=10).eval()
    path = _save_timm_sd(tm, tmp_path)
    model = timme.create_model('qwen3_vit_88m', depth=3, num_classes=10, checkpoint_path=str(path)).eval()
    encoder = timme.create_encoder('qwen3_vit_88m', depth=3, checkpoint_path=str(path)).eval()

    expected = tm.forward_features(x).flatten(1, 2)  # timm NHWC -> timme NLC
    assert torch.equal(model.forward_features(x), expected)
    assert torch.equal(encoder(x), expected)
    assert torch.equal(model(x), tm(x))


@torch.no_grad()
def test_qwen3_merge_and_intermediates_match_timm(tmp_path):
    x = torch.randn(2, 3, 64, 96)
    tm = timm.create_model('qwen3_vit_88m_enc', depth=3, out_features=64).eval()
    path = _save_timm_sd(tm, tmp_path)
    encoder = timme.create_encoder(
        'qwen3_vit_88m',
        depth=3,
        output_pool='merge',
        out_features=64,
        checkpoint_path=str(path),
    ).eval()
    assert isinstance(encoder, Qwen3Vit)
    assert torch.equal(encoder(x), tm(x))

    expected = tm.forward_intermediates(x, indices=[0, 2], intermediates_only=True)
    actual = encoder.forward_intermediates(x, indices=[0, 2], intermediates_only=True)
    assert all(torch.equal(p, q) for p, q in zip(expected, actual))

    encoder.prune_intermediate_layers([1])
    assert encoder.merger is None and encoder.output_dim == 768
    assert encoder(x).shape == (2, 24, 768)


@torch.no_grad()
def test_qwen3_pretrained_matches_timm():
    name = 'qwen3_vit_88m.qwen3_5_0_8b'
    try:
        tm = timm.create_model(name, pretrained=True, num_classes=0).eval()
    except Exception as exc:
        pytest.skip(f'pretrained weights for {name} are not available: {exc}')
    x = torch.randn(1, 3, 64, 64)
    encoder = timme.create_encoder(name, pretrained=True).eval()
    assert torch.equal(encoder(x), tm.forward_features(x).flatten(1, 2))
    # Projector weights are not in the classifier repo; asking for them must fail loudly.
    with pytest.raises(RuntimeError, match='projector'):
        timme.create_encoder(name, pretrained=True, output_pool='merge')
