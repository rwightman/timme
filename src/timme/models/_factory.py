"""Model factory for timme.

Public API:
  create_encoder(name, pretrained=False, out_indices=None, **kwargs) -> ImageEncoder
  create_model(name, pretrained=False, num_classes=1000, ...)         -> ImageClassifier

Internally this piggybacks on timm1 infrastructure:
  - timm.models._registry.get_pretrained_cfg(name)  — metadata (URL/hub/mean/std/input_size)
  - timm.models._builder.load_pretrained(...)       — URL/hub download, in_chans adapt,
                                                      classifier strip, load_state_dict

Families register themselves at import time via `register_family(...)`. Each entry
exposes a `build_classifier` and `build_encoder`, a `WeightLayout`, and an optional
`checkpoint_filter_fn` carried over from timm1 (pos_embed resize, key renames, etc.).

Weight loading chain:
  1. Fetch state_dict from URL / HF hub / file (timm handles this).
  2. Unwrap container keys ('state_dict', 'model', ...).
  3. Apply the family's timm1 checkpoint_filter_fn (still in timm1 namespace).
  4. Apply timme remap_state_dict to split into 'encoder.*' / 'head.*' keys.
  5. timm.load_pretrained adapts first_conv for in_chans and strips classifier
     for num_classes mismatch (we rewrite those keys to the timme namespace).
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from fnmatch import fnmatch
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn

from timm.models._builder import load_pretrained
from timm.models._helpers import load_state_dict as load_checkpoint_state_dict
from timm.models._registry import get_pretrained_cfg, split_model_name_tag

from ..arch import ImageEncoder, ImageClassifier, WeightLayout, clean_state_dict, remap_state_dict


_logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


@dataclass
class _FamilyEntry:
    build_classifier: Callable[..., ImageClassifier]
    build_encoder: Callable[..., ImageEncoder]
    weight_layout: WeightLayout
    checkpoint_filter_fn: Optional[Callable] = None


_FAMILIES: Dict[str, _FamilyEntry] = {}
_VARIANTS: Dict[str, Tuple[str, Any]] = {}  # variant arch name -> (family_name, cfg)
# timme arch name -> timm registry arch name used ONLY for pretrained_cfg lookup.
# Lets a timme arch carry a different (usually cleaner) name than the timm weights
# it loads — e.g. the encoder-first 'gemma4_vit_167m' pulls timm's
# 'gemma4_vit_167m_enc' weights. The pretrained tag (if any) is preserved.
_PRETRAINED_ALIASES: Dict[str, str] = {}


def register_family(
        family_name: str,
        variants: Dict[str, Any],
        build_classifier: Callable[..., ImageClassifier],
        build_encoder: Callable[..., ImageEncoder],
        weight_layout: WeightLayout,
        checkpoint_filter_fn: Optional[Callable] = None,
        pretrained_aliases: Optional[Dict[str, str]] = None,
) -> None:
    """Register a model family and all its variants.

    Args:
        family_name: short family identifier (e.g. 'resnet').
        variants: dict of {arch_name: cfg} — every arch name a user can request.
        build_classifier: callable(cfg, **kwargs) -> ImageClassifier.
        build_encoder: callable(cfg, out_indices, **kwargs) -> ImageEncoder.
        weight_layout: WeightLayout describing timm1 key split.
        checkpoint_filter_fn: optional timm1 per-family filter fn.
            Signature either (state_dict, model) or (state_dict,).
        pretrained_aliases: optional {timme_arch_name: timm_arch_name} map. When a
            requested arch is a key here, its pretrained_cfg is looked up under the
            mapped timm name instead (the tag, if any, is carried over). Use when
            the timme arch name intentionally differs from the timm weight name.
    """
    entry = _FamilyEntry(build_classifier, build_encoder, weight_layout, checkpoint_filter_fn)
    _FAMILIES[family_name] = entry
    for arch_name, cfg in variants.items():
        _VARIANTS[arch_name] = (family_name, cfg)
    if pretrained_aliases:
        _PRETRAINED_ALIASES.update(pretrained_aliases)


def _pretrained_lookup_name(name: str) -> str:
    """Map a timme model name to the timm registry name for pretrained_cfg lookup.

    Applies any per-arch alias from ``register_family(pretrained_aliases=...)``,
    preserving an explicit pretrained tag. Returns ``name`` unchanged when no
    alias applies.
    """
    arch, tag = split_model_name_tag(name)
    src_arch = _PRETRAINED_ALIASES.get(arch)
    if src_arch is None:
        return name
    return f'{src_arch}.{tag}' if tag else src_arch


def list_models(
        filter: Union[str, List[str], Tuple[str, ...]] = '',
        pretrained: bool = False,
        exclude_filters: Union[str, List[str], Tuple[str, ...]] = '',
) -> List[str]:
    """List registered timme arch names.

    Args mirror the commonly used subset of ``timm.list_models`` so reference
    validation scripts can use this registry directly.
    """
    names = sorted(_VARIANTS.keys())
    if filter:
        filters = (filter,) if isinstance(filter, str) else tuple(filter)
        names = [n for n in names if any(fnmatch(n, f) for f in filters)]
    if exclude_filters:
        excludes = (exclude_filters,) if isinstance(exclude_filters, str) else tuple(exclude_filters)
        names = [n for n in names if not any(fnmatch(n, f) for f in excludes)]
    if pretrained:
        names = [n for n in names if get_pretrained_cfg(_pretrained_lookup_name(n), allow_unregistered=True) is not None]
    return names


def is_registered(name: str) -> bool:
    arch, _ = split_model_name_tag(name)
    return arch in _VARIANTS


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _resolve(name: str) -> Tuple[_FamilyEntry, Any, Dict[str, Any]]:
    """Return (family_entry, cfg, pretrained_cfg_dict) for a model name.

    `name` may include a pretrained tag (e.g. 'resnet50.a1_in1k') — we split it
    to find the arch for the timme registry, and keep the full name for
    pretrained_cfg lookup via timm.
    """
    arch, _tag = split_model_name_tag(name)
    if arch not in _VARIANTS:
        raise RuntimeError(
            f"Model '{name}' not registered in timme (arch '{arch}' unknown). Available: {list_models()[:10]}..."
        )
    family_name, cfg = _VARIANTS[arch]
    entry = _FAMILIES[family_name]
    pcfg_obj = get_pretrained_cfg(_pretrained_lookup_name(name), allow_unregistered=True)
    pcfg = pcfg_obj.to_dict() if pcfg_obj is not None else {}
    return entry, cfg, pcfg


# Pretrained cfg keys that locate a weight file whose format custom_load describes.
_PRETRAINED_SOURCE_KEYS = ('file', 'url', 'hf_hub_id', 'hf_hub_filename')


def _merge_pretrained_cfg(
        pcfg: Dict[str, Any],
        pretrained_cfg: Optional[Union[str, Dict[str, Any], Any]] = None,
        pretrained_cfg_overlay: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Apply explicit pretrained cfg inputs using timm-compatible semantics."""
    if pretrained_cfg is not None:
        if isinstance(pretrained_cfg, str):
            # Honor pretrained name aliases here too, so a string override that
            # names a timme arch resolves the same repo as the default lookup.
            pcfg_obj = get_pretrained_cfg(_pretrained_lookup_name(pretrained_cfg), allow_unregistered=True)
            pcfg = pcfg_obj.to_dict() if pcfg_obj is not None else {}
        elif hasattr(pretrained_cfg, 'to_dict'):
            pcfg = pretrained_cfg.to_dict()
        elif isinstance(pretrained_cfg, dict):
            pcfg = dict(pretrained_cfg)
        else:
            raise TypeError(f"Unsupported pretrained_cfg type: {type(pretrained_cfg).__name__}")
    else:
        pcfg = dict(pcfg)
    if pretrained_cfg_overlay:
        pretrained_cfg_overlay = dict(pretrained_cfg_overlay)
        if any(pretrained_cfg_overlay.get(k) for k in _PRETRAINED_SOURCE_KEYS):
            # custom_load describes the format of the registry weight source. Supplying a non-empty source
            # resets it unless explicitly set (e.g. custom_load=True for a local copy of original .npz weights).
            pretrained_cfg_overlay.setdefault('custom_load', False)
        pcfg.update(pretrained_cfg_overlay)
    return pcfg


def _remap_single_key(key: str, layout: WeightLayout) -> str:
    """Compute the post-remap name for a single state_dict key."""
    for old_prefix, new_prefix in layout.renames:
        if key == old_prefix or key.startswith(old_prefix + '.'):
            key = new_prefix + key[len(old_prefix) :]
            break
    root = key.split('.', 1)[0]
    for old_root, target_prefix in (*layout.encoder, *layout.head):
        if root == old_root:
            return target_prefix + key[len(root) :]
    return key


def _adjust_pretrained_cfg(
        pcfg: Dict[str, Any],
        layout: WeightLayout,
        target: str = 'classifier',
) -> Dict[str, Any]:
    """Rewrite first_conv / classifier keys to match the timme namespace.

    For target='encoder', strip the leading 'encoder.' prefix so the
    keys land on a bare-encoder load (since the encoder's own state_dict
    has no namespace prefix).
    """
    out = dict(pcfg)

    def _rewrite(name: str) -> str:
        new = _remap_single_key(name, layout)
        if target == 'encoder' and new.startswith('encoder.'):
            return new[len('encoder.') :]
        if target == 'head':
            for ns in ('head.', 'head_dist.'):
                if new.startswith(ns):
                    return new[len(ns) :]
        return new

    for field in ('first_conv', 'classifier'):
        v = out.get(field)
        if v is None:
            continue
        if isinstance(v, str):
            out[field] = _rewrite(v)
        elif isinstance(v, (list, tuple)):
            out[field] = type(v)(_rewrite(x) for x in v)
    return out


def _apply_family_filter(
        entry: _FamilyEntry,
        state_dict: Dict[str, torch.Tensor],
        model: nn.Module,
) -> Dict[str, torch.Tensor]:
    if entry.checkpoint_filter_fn is None:
        return state_dict
    try:
        return entry.checkpoint_filter_fn(state_dict, model)
    except TypeError:
        return entry.checkpoint_filter_fn(state_dict)


def _strip_task_prefix(
        state_dict: Dict[str, torch.Tensor],
        model_keys: set[str],
        encoder_keys: set[str],
) -> Dict[str, torch.Tensor]:
    """Unwrap timme TrainingTask / SSL wrapper prefixes when they wrap known encoder/model keys."""
    for prefix in ('trainable_module.model.', 'trainable_module.', 'model.'):
        if not any(k.startswith(prefix) for k in state_dict):
            continue
        stripped = {k[len(prefix):]: v for k, v in state_dict.items() if k.startswith(prefix)}
        if any(k in model_keys or k in encoder_keys or k.startswith('encoder.') for k in stripped):
            return stripped
    return state_dict


def _make_filter_fn(entry: _FamilyEntry, target: str = 'classifier') -> Callable:
    """Build a filter_fn for timm.load_pretrained that handles both upstream timm and native timme checkpoints.

    1. Unwraps container state dicts and removes DDP / torch.compile wrappers.
    2. Unwraps native timme task prefixes (e.g. SSL ``model.*``) and detects native ``encoder.*`` / ``head.*``
       classifier checkpoints without re-remapping already-namespaced head keys.
    3. Applies the family's checkpoint_filter_fn (pos_embed resize, mask_token handling, etc.).
    4. Applies timme remap_state_dict for flat upstream checkpoints.
    """

    def _filter(state_dict, model):
        if isinstance(state_dict, dict):
            for k in ('state_dict', 'model', 'model_state'):
                if k in state_dict and isinstance(state_dict[k], dict):
                    state_dict = state_dict[k]
                    break
            state_dict = clean_state_dict(state_dict)

        encoder = getattr(model, 'encoder', model)
        model_keys = set(model.state_dict().keys())
        encoder_keys = set(encoder.state_dict().keys())
        state_dict = _strip_task_prefix(state_dict, model_keys, encoder_keys)

        enc_keys = [k for k in state_dict if k.startswith('encoder.')]
        if enc_keys:
            enc_sd = {k[len('encoder.'):]: state_dict[k] for k in enc_keys}
            if any(k in encoder_keys for k in enc_sd):
                enc_sd = _apply_family_filter(entry, enc_sd, encoder)
                if target == 'encoder':
                    return enc_sd
                out = {f'encoder.{k}': v for k, v in enc_sd.items()}
                non_enc_sd = {k: v for k, v in state_dict.items() if not k.startswith('encoder.')}
                if non_enc_sd:
                    if all(k in model_keys for k in non_enc_sd):
                        out.update(non_enc_sd)
                    else:
                        remapped_head = remap_state_dict(non_enc_sd, entry.weight_layout, target='classifier')
                        out.update({k: v for k, v in remapped_head.items() if k in model_keys})
                        out.update({k: v for k, v in non_enc_sd.items() if k in model_keys and k not in out})
                return out

        state_dict = _apply_family_filter(entry, state_dict, model)
        return remap_state_dict(state_dict, entry.weight_layout, target=target)

    return _filter


def _move_to_requested_device_dtype(model: nn.Module, kwargs: Dict[str, Any]) -> None:
    to_kwargs = {}
    if kwargs.get('device') is not None:
        to_kwargs['device'] = kwargs['device']
    if kwargs.get('dtype') is not None:
        to_kwargs['dtype'] = kwargs['dtype']
    if to_kwargs:
        model.to(**to_kwargs)


def _drop_none_kwargs(kwargs: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in kwargs.items() if v is not None}


def _apply_local_checkpoint(
        model: nn.Module,
        entry: _FamilyEntry,
        path: str,
        target: str = 'classifier',
        use_ema: bool = False,
        strict: bool = False,
) -> None:
    """Load a local checkpoint (timm or native timme) through the filter chain."""
    sd = load_checkpoint_state_dict(path, use_ema=use_ema, device='cpu', weights_only=True)
    sd = _make_filter_fn(entry, target=target)(sd, model)
    model_sd = model.state_dict()
    if target == 'classifier' and not strict:
        # Drop head weights with mismatched class count when initializing a classifier from another checkpoint.
        sd = {
            k: v
            for k, v in sd.items()
            if not (k.startswith(('head.', 'head_dist.')) and k in model_sd and v.shape != model_sd[k].shape)
        }
    if model_sd.keys().isdisjoint(sd):
        raise RuntimeError(f'No matching {target} weights in checkpoint {path!r}.')
    result = model.load_state_dict(sd, strict=strict)
    if result.missing_keys:
        _logger.warning('Missing keys on local checkpoint load: %s', result.missing_keys[:5])


# ---------------------------------------------------------------------------
# Public factory
# ---------------------------------------------------------------------------


def create_encoder(
        model_name: str,
        pretrained: bool = False,
        pretrained_cfg: Optional[Union[str, Dict[str, Any]]] = None,
        pretrained_cfg_overlay: Optional[Dict[str, Any]] = None,
        out_indices: Optional[Union[int, Tuple[int, ...]]] = None,
        checkpoint_path: Optional[str] = None,
        cache_dir: Optional[Union[str, "os.PathLike[str]"]] = None,
        checkpoint_use_ema: bool = False,
        checkpoint_strict: bool = False,
        **kwargs,
) -> ImageEncoder:
    """Create an image encoder (no classification head).

    With out_indices set, forward() returns intermediate features — this
    replaces the old `features_only=True` wrapper. Local checkpoints take precedence
    over pretrained weights. Set checkpoint_use_ema to prefer EMA weights when
    available and checkpoint_strict to require all encoder keys.
    """
    if isinstance(out_indices, int):
        out_indices = tuple(range(-out_indices, 0))
    elif out_indices is not None:
        out_indices = tuple(out_indices)

    entry, cfg, pcfg = _resolve(model_name)
    pcfg = _merge_pretrained_cfg(pcfg, pretrained_cfg, pretrained_cfg_overlay)
    kwargs = _drop_none_kwargs(kwargs)

    # Source img_size from pretrained_cfg if user didn't supply one.
    if 'img_size' not in kwargs and pcfg.get('input_size'):
        kwargs['img_size'] = pcfg['input_size'][-2:]

    encoder = entry.build_encoder(cfg=cfg, out_indices=out_indices, **kwargs)
    _move_to_requested_device_dtype(encoder, kwargs)
    encoder.pretrained_cfg = pcfg
    encoder.default_cfg = pcfg

    if checkpoint_path:
        _apply_local_checkpoint(
            encoder, entry, checkpoint_path, target='encoder', use_ema=checkpoint_use_ema, strict=checkpoint_strict,
        )
    elif pretrained and pcfg:
        adjusted_pcfg = _adjust_pretrained_cfg(pcfg, entry.weight_layout, target='encoder')
        filter_fn = _make_filter_fn(entry, target='encoder')
        # For encoder-only, strip classifier key — there's no head to load.
        adjusted_pcfg = dict(adjusted_pcfg, classifier=None)
        load_pretrained(
            encoder,
            pretrained_cfg=adjusted_pcfg,
            num_classes=pcfg.get('num_classes', 1000),
            in_chans=kwargs.get('in_chans', 3),
            filter_fn=filter_fn,
            strict=False,
            cache_dir=cache_dir,
        )

    return encoder


def create_model(
        model_name: str,
        pretrained: bool = False,
        pretrained_cfg: Optional[Union[str, Dict[str, Any]]] = None,
        pretrained_cfg_overlay: Optional[Dict[str, Any]] = None,
        num_classes: Optional[int] = None,
        global_pool: Optional[str] = None,
        drop_rate: float = 0.0,
        checkpoint_path: Optional[str] = None,
        cache_dir: Optional[Union[str, "os.PathLike[str]"]] = None,
        # Compat
        features_only: bool = False,
        out_indices: Optional[Union[int, Tuple[int, ...]]] = None,
        checkpoint_use_ema: bool = False,
        checkpoint_strict: bool = False,
        **kwargs,
) -> Union[ImageClassifier, ImageEncoder]:
    """Create a classification model (encoder + head).

    Backward-compatible with timm1's create_model. features_only=True delegates
    to create_encoder(), matching the old FeatureListNet behavior. Local checkpoints
    take precedence over pretrained weights. Set checkpoint_use_ema to prefer EMA
    weights when available and checkpoint_strict to require a matching classifier.
    """
    if features_only:
        if out_indices is None:
            out_indices = (0, 1, 2, 3, 4)
        return create_encoder(
            model_name,
            pretrained=pretrained,
            pretrained_cfg=pretrained_cfg,
            pretrained_cfg_overlay=pretrained_cfg_overlay,
            out_indices=out_indices,
            checkpoint_path=checkpoint_path,
            checkpoint_use_ema=checkpoint_use_ema,
            checkpoint_strict=checkpoint_strict,
            cache_dir=cache_dir,
            **kwargs,
        )

    entry, cfg, pcfg = _resolve(model_name)
    pcfg = _merge_pretrained_cfg(pcfg, pretrained_cfg, pretrained_cfg_overlay)
    kwargs = _drop_none_kwargs(kwargs)

    if 'img_size' not in kwargs and pcfg.get('input_size'):
        kwargs['img_size'] = pcfg['input_size'][-2:]
    if num_classes is None:
        num_classes = pcfg.get('num_classes', 1000)

    head_kwargs: Dict[str, Any] = dict(num_classes=num_classes, drop_rate=drop_rate)
    if global_pool is not None:
        head_kwargs['global_pool'] = global_pool

    model = entry.build_classifier(cfg=cfg, **head_kwargs, **kwargs)
    _move_to_requested_device_dtype(model, kwargs)
    adjusted_pcfg = _adjust_pretrained_cfg(pcfg, entry.weight_layout)
    model.pretrained_cfg = adjusted_pcfg
    model.default_cfg = adjusted_pcfg

    if checkpoint_path:
        _apply_local_checkpoint(model, entry, checkpoint_path, use_ema=checkpoint_use_ema, strict=checkpoint_strict)
    elif pretrained and pcfg:
        filter_fn = _make_filter_fn(entry)
        load_pretrained(
            model,
            pretrained_cfg=adjusted_pcfg,
            num_classes=num_classes,
            in_chans=kwargs.get('in_chans', 3),
            filter_fn=filter_fn,
            strict=True,
            cache_dir=cache_dir,
        )

    return model
