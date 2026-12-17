"""Fixed-grid masked image reconstruction tasks."""

from typing import Dict, Optional

import torch
import torch.nn as nn
from timm.layers import build_sincos2d_pos_embed
from timm.models.vision_transformer import Block

from ..arch import ImageEncoder
from ..layers import sample_keep_indices, scatter_patch_tokens
from .eval_task import SSLEvalTask
from .nepa import patchify
from .task import TrainingTask


def mim_patch_size(model: ImageEncoder, replace: bool) -> int:
    """Check the encoder's patch geometry and masking mode before training."""
    embeds = getattr(model, 'embeds', model)
    patch = getattr(getattr(model, 'patch_embed', embeds), 'patch_size', None)
    if not patch or not hasattr(model, 'patch_drop') or not hasattr(embeds, 'mask_token'):
        raise ValueError('MIM requires a ViT, DeiT, EVA or NaFlexViT encoder with patch masking support.')
    if replace and embeds.mask_token is None:
        raise ValueError('Create the encoder with mask_token=True for mask replacement.')
    if replace and model.patch_drop.prob:
        raise ValueError('Mask replacement requires patch_drop_rate=0 to preserve patch targets.')
    if not replace and embeds.mask_token is not None:
        raise ValueError('MAE uses a decoder mask token. Create the encoder with mask_token=False.')
    if isinstance(patch, int):
        return patch
    if patch[0] != patch[1]:
        raise ValueError('MIM tasks require square patches.')
    return patch[0]


class _MAEDecoder(nn.Module):
    """Restore raster order before adding decoder positions, retaining all prefix tokens."""

    def __init__(self, in_dim: int, out_dim: int, dim: int, depth: int, heads: int) -> None:
        super().__init__()
        if depth < 1 or heads < 1 or dim < 1 or dim % 4 or dim % heads:
            raise ValueError('MAE requires positive depth, heads and dimension divisible by four and by heads.')
        self.proj = nn.Linear(in_dim, dim)
        self.mask_token = nn.Parameter(torch.empty(1, 1, dim))
        nn.init.normal_(self.mask_token, std=0.02)
        self.blocks = nn.Sequential(*(Block(dim, num_heads=heads, qkv_bias=True) for _ in range(depth)))
        self.norm = nn.LayerNorm(dim)
        self.pred = nn.Linear(dim, out_dim)

    def forward(self, x: torch.Tensor, keep: torch.Tensor, height: int, width: int) -> torch.Tensor:
        x = self.proj(x)
        _, length, dim = x.shape
        prefix = length - keep.shape[1]
        patches = scatter_patch_tokens(x[:, prefix:], keep, height * width, fill=self.mask_token)
        pos = build_sincos2d_pos_embed([height, width], dim=dim, device=x.device, dtype=x.dtype)
        x = self.blocks(torch.cat((x[:, :prefix], patches + pos), dim=1))
        return self.pred(self.norm(x[:, prefix:]))


class _ReconstructionModule(nn.Module):
    def __init__(
            self,
            model: ImageEncoder,
            mask_ratio: float,
            norm_pix_loss: bool,
            decoder_cfg: Optional[dict] = None,
    ) -> None:
        super().__init__()
        if not 0 < mask_ratio < 1:
            raise ValueError('mask_ratio must be between zero and one.')
        self.model = model
        self.mask_ratio = mask_ratio
        self.norm_pix_loss = norm_pix_loss
        self.mae = decoder_cfg is not None
        self.patch_size = mim_patch_size(model, replace=not self.mae)
        pixels = model.in_chans * self.patch_size ** 2
        if self.mae:
            self.decoder = _MAEDecoder(model.embed_dim, pixels, **decoder_cfg)
        else:
            self.decoder = nn.Linear(model.embed_dim, pixels)
        self.decoder.to(next(model.parameters()))

    def forward(self, images: torch.Tensor) -> Dict[str, torch.Tensor]:
        batch, _, h, w = images.shape
        height, width = h // self.patch_size, w // self.patch_size
        count = height * width
        if count < 2 or h % self.patch_size or w % self.patch_size:
            raise ValueError('MIM requires an image grid of at least two complete patches.')
        keep = sample_keep_indices(batch, count, self.mask_ratio, device=images.device)
        mask = torch.ones(batch, count, dtype=torch.bool, device=images.device).scatter_(1, keep, False)
        if self.mae:
            tokens = self.model(images, keep_indices=keep)
            pred = self.decoder(tokens, keep, height, width)
        else:
            tokens = self.model(images, patch_mask=mask)
            pred = self.decoder(tokens[:, self.model.num_prefix_tokens:])

        target = patchify(images.float(), self.patch_size)
        if self.norm_pix_loss:
            var, mean = torch.var_mean(target, dim=-1, keepdim=True, unbiased=False)
            target = (target - mean) * torch.rsqrt(var + 1e-6)
        error = pred.float() - target
        error = error.square() if self.mae else error.abs()
        loss = (error.mean(dim=-1) * mask).sum() / mask.sum()
        return dict(loss=loss, output=pred, patch_mask=mask)


class _ReconstructionTask(TrainingTask):
    def forward(self, input: torch.Tensor, target: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        return self.trainable_module(input)

    def get_eval_task(self, use_ema: bool = True) -> SSLEvalTask:
        """Extract unmasked, average-pooled patch features."""
        return SSLEvalTask(self.get_trainable_module(use_ema=use_ema), pool='avg')


class MAETask(_ReconstructionTask):
    """Encode visible patches and predict missing pixels with a transformer decoder."""

    def __init__(
            self,
            model: ImageEncoder,
            mask_ratio: float = 0.75,
            decoder_dim: int = 256,
            decoder_depth: int = 4,
            decoder_heads: int = 8,
            norm_pix_loss: bool = True,
            **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        decoder_cfg = dict(dim=decoder_dim, depth=decoder_depth, heads=decoder_heads)
        self.trainable_module = _ReconstructionModule(model, mask_ratio, norm_pix_loss, decoder_cfg)


class SimMIMTask(_ReconstructionTask):
    """Replace random patch embeddings and regress masked pixels with a linear head and L1 loss."""

    def __init__(self, model: ImageEncoder, mask_ratio: float = 0.6, **kwargs) -> None:
        super().__init__(**kwargs)
        self.trainable_module = _ReconstructionModule(model, mask_ratio, norm_pix_loss=False)
