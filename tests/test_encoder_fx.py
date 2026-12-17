"""FX tracing of the ViT family encoders, with the optional masked image modelling args."""
import pytest
import torch

import timme
from timm.layers import get_notrace_functions, get_notrace_modules

_FX_ENCODERS = [
    ('vit_tiny_patch16_224', dict(depth=2, img_size=64), 64, 16),
    ('deit_tiny_distilled_patch16_224', dict(depth=2, img_size=64), 64, 16),
    ('eva02_tiny_patch14_224', dict(depth=2, img_size=56), 56, 14),
    ('naflexvit_base_patch16_gap', dict(depth=2, embed_dim=64, num_heads=2), 64, 16),
]


def _trace(encoder, tracer):
    if tracer == 'plain':
        return torch.fx.symbolic_trace(encoder)
    # timm's leaf modules / functions, as used by timm feature extraction
    tracer = torch.fx.Tracer(
        autowrap_functions=tuple(get_notrace_functions()), param_shapes_constant=True)
    tracer._leaf_modules = tuple(get_notrace_modules())
    tracer.is_leaf_module = lambda m, qn: isinstance(m, tracer._leaf_modules) or torch.fx.Tracer.is_leaf_module(
        tracer, m, qn)
    return torch.fx.GraphModule(encoder, tracer.trace(encoder))


def _flat(out):
    if isinstance(out, dict):
        # traced NaFlexViT always takes the NaFlex branch (patch_coord is a placeholder), returning its dict
        out = out['patches']
    return torch.cat([o.flatten(1) for o in out], 1) if isinstance(out, (list, tuple)) else out


@pytest.mark.parametrize('tracer', ['plain', 'timm'])
@pytest.mark.parametrize('out_indices', [None, (1,)])
@pytest.mark.parametrize('model_name,kwargs,img_size,patch_size', _FX_ENCODERS)
def test_encoder_fx_mask_args(model_name, kwargs, img_size, patch_size, out_indices, tracer):
    if model_name.startswith('naflex') and (tracer == 'plain' or out_indices is not None):
        # traced NaFlexViT always takes the NaFlex branch, not plain FX traceable and NCHW intermediates are
        # undefined for NaFlex inputs, as before the masked image modelling args
        pytest.skip('NaFlexViT is only FX traceable w/ timm leaves and without out_indices')
    encoder = timme.create_encoder(model_name, mask_token=True, out_indices=out_indices, **kwargs).eval()
    with torch.no_grad():
        mask_token = encoder.embeds.mask_token if model_name.startswith('naflex') else encoder.mask_token
        mask_token.normal_()
    gm = _trace(encoder, tracer)
    B, N = 2, (img_size // patch_size) ** 2
    x = torch.randn(B, 3, img_size, img_size)
    mask = torch.rand(B, N) < 0.5
    with torch.no_grad():
        torch.testing.assert_close(_flat(gm(x)), _flat(encoder(x)))
        torch.testing.assert_close(_flat(gm(x, patch_mask=mask)), _flat(encoder(x, patch_mask=mask)))
        assert not torch.allclose(_flat(gm(x, patch_mask=mask)), _flat(gm(x)))
        if out_indices is None:
            keep = torch.rand(B, N).argsort(dim=-1)[:, :N // 2]
            torch.testing.assert_close(_flat(gm(x, keep_indices=keep)), _flat(encoder(x, keep_indices=keep)))
        else:
            # NCHW intermediates can't hold selected tokens, checked in an FX leaf at graph runtime
            keep = torch.arange(N // 2).expand(B, -1)
            with pytest.raises(AssertionError, match='require NLC output'):
                gm(x, keep_indices=keep)


def test_naflex_fx_ragged_padding() -> None:
    torch.manual_seed(42)
    encoder = timme.create_encoder(
        'naflexvit_base_patch16_map', depth=2, embed_dim=64, num_heads=2, mask_token=True, init_values=1.,
    ).eval()
    gm = _trace(encoder, 'timm')
    x = torch.randn(2, 16, 16 * 16 * 3)
    kwargs = dict(
        patch_coord=torch.cartesian_prod(torch.arange(4), torch.arange(4)).expand(2, -1, -1),
        patch_valid=torch.arange(16)[None] < torch.tensor([[16], [8]]),
        patch_mask=torch.rand(2, 16) < 0.3,
        keep_indices=torch.tensor([[0, 5, 10], [3, 2, -1]]),
    )
    with torch.no_grad():
        torch.testing.assert_close(gm(x, **kwargs), encoder(x, **kwargs))
        n = encoder.num_prefix_tokens + 3
        mask = torch.zeros(n, n)
        torch.testing.assert_close(gm(x, **kwargs, attn_mask=mask), encoder(x, **kwargs, attn_mask=mask))
