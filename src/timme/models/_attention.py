"""Attention selection shared by transformer encoders."""

from inspect import signature
from typing import Callable, Dict, Optional, Type, Union

import torch

from timm import layers

from ..arch import ImageEncoder

HAS_ATTENTION_FLEX = hasattr(layers, 'AttentionFlex')


def resolve_backend(backend: Optional[str], *, naflex: bool = False) -> str:
    """Resolve a backend with timm's global defaults and check model support."""
    if not naflex and backend == 'varlen':
        raise ValueError("attn_backend='varlen' requires NaFlexVit.")
    if HAS_ATTENTION_FLEX:
        return layers.resolve_attn_backend(backend)
    if backend in ('eager', 'sdpa'):
        return backend
    if backend in (None, '', 'auto'):
        return 'sdpa' if layers.use_fused_attn() else 'eager'
    raise ValueError(f"attn_backend={backend!r} requires timm with AttentionFlex support.")


def block_attn_kwargs(block: Type[torch.nn.Module], backend: Optional[str]) -> Dict[str, str]:
    """Let timm blocks select their attention implementation at construction when supported."""
    if backend is None:
        return {}
    backend = resolve_backend(backend)
    # Some timm blocks gained this argument after AttentionFlex landed. Older blocks use fused_attn.
    return dict(attn_backend=backend) if 'attn_backend' in signature(block).parameters else {}


def resolve_attention(
        layer: Optional[Union[str, Callable]],
        backend: Optional[str],
        attn_type: str = 'standard',
) -> Optional[Union[str, Callable]]:
    """Resolve ViT and EVA attention once per encoder, preserving old serialized ViT configs."""
    if layer == 'Attention':
        layer = layers.Attention
    if backend is not None:
        backend = resolve_backend(backend)
    if HAS_ATTENTION_FLEX:
        return layers.get_self_attn(attn_type, attn_layer=layer, attn_backend=backend)
    # timm 1.0.32 has no layer override for EvaBlock.
    if layer in (None, 'attn', 'legacy', 'standard'):
        return layers.Attention if attn_type == 'standard' else None
    if attn_type == 'standard' and (callable(layer) or layer == 'diff'):
        return layer
    raise ValueError(f"attn_layer={layer!r} requires timm with AttentionFlex support.")


class AttentionEncoder(ImageEncoder):
    """Switch transformer backends without changing parameters or checkpoint keys."""

    def _resolve_backend(self, backend: Optional[str]) -> str:
        return resolve_backend(backend)

    @torch.jit.ignore
    def set_attn_backend(self, backend: Optional[str] = None) -> None:
        """Set the active attention backend on all blocks."""
        backend = self._resolve_backend(backend)
        if HAS_ATTENTION_FLEX:
            layers.apply_attn_backend(self.blocks.modules(), backend)
        else:
            for module in self.blocks.modules():
                if hasattr(module, 'fused_attn'):
                    module.fused_attn = backend != 'eager'
        self.attn_backend = backend
