"""Attention selection and intermediate features shared by transformer encoders."""

from inspect import signature
from typing import Callable, Dict, List, Optional, Type, Union

import torch

from timm import layers
from timm.models._features import feature_take_indices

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
    """Shared attention backend and block intermediate support for transformer encoders."""

    @property
    def num_intermediates(self) -> int:
        return len(self.blocks)

    def prune_intermediate_layers(
            self,
            indices: Union[int, List[int]] = 1,
            prune_norm: bool = False,
    ) -> List[int]:
        take_indices, max_index = feature_take_indices(self.num_intermediates, indices)
        self.blocks = self.blocks[:max_index + 1]
        if prune_norm and hasattr(self, 'norm'):
            self.norm = torch.nn.Identity()
        return take_indices

    def _norm_intermediate(self, x: torch.Tensor, index: int, norm: Union[bool, str]) -> torch.Tensor:
        """Normalize a block readout without changing the residual stream."""
        if norm is False or norm == 'none':
            return x
        if norm is True or norm == 'final' or (norm == 'next' and index == len(self.blocks) - 1):
            final_norm = getattr(self, 'norm', None)
            return final_norm(x) if final_norm is not None else x
        if norm == 'layer':
            return torch.nn.functional.layer_norm(x, (x.shape[-1],))
        if norm != 'next':
            raise ValueError(f"Unknown intermediate norm {norm!r}, expected 'none', 'layer', 'final' or 'next'.")

        # Look up the original block even if stop_early truncated the forward pass.
        block = self.blocks[index + 1]
        if getattr(self.cfg, 'use_post_norm', False) or not hasattr(block, 'norm1'):
            raise ValueError("norm='next' requires a pre-norm block with an input norm.")
        if not hasattr(block, 'unshard'):
            return block.norm1(x)

        # Calling norm1 directly bypasses the FSDP2 block's forward hooks.
        block.unshard()
        try:
            return block.norm1(x)
        finally:
            block.reshard()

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
