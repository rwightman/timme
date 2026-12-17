"""Checkpoint compatibility for timm versions predating the MIM hooks."""

from types import SimpleNamespace
from typing import Callable, Dict, Union

import torch
import torch.nn as nn

from timm import layers


def filter_mask_token(
        filter_fn: Callable,
        state_dict: Dict[str, torch.Tensor],
        model: Union[nn.Module, SimpleNamespace],
        **kwargs,
) -> Dict[str, torch.Tensor]:
    """Preserve optional mask tokens across timm's family-specific checkpoint conversions."""
    if hasattr(layers, 'apply_patch_mask'):
        return filter_fn(state_dict, model, **kwargs)

    embeddings = getattr(model, 'embeds', model)
    key = 'mask_token' if embeddings is model else 'embeds.mask_token'
    token = embeddings.mask_token
    source = state_dict.get(key)
    if source is None:
        for name in (
                'mask_token', 'vision_encoder.mask_token', 'beit3.vision_embed.mask_token',
                'visual.trunk.mask_token', 'visual.mask_token',
        ):
            if name in state_dict:
                source = state_dict[name]
                break

    # Older filters use mask_token alone to identify DINOv2 or EVA pretraining weights.
    # Native tokens are 3-D and must not trigger either conversion.
    if 'mask_token' in state_dict and state_dict['mask_token'].ndim == 3 and 'lm_head.weight' not in state_dict:
        state_dict = dict(state_dict)
        del state_dict['mask_token']
    out = filter_fn(state_dict, model, **kwargs)
    out.pop('mask_token', None)
    out.pop('embeds.mask_token', None)
    if token is not None:
        out[key] = token.detach().clone() if source is None else source.reshape(token.shape)
    return out
