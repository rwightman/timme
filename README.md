# timme — timm, evolved

`timme` is an experimental refactor of [timm](https://github.com/huggingface/pytorch-image-models) that splits every image model into a reusable **encoder** and a separate **head**. It's a thin layer on top of timm that reuses timm's blocks, layers, hub integration, and pretrained-weight infrastructure, while exposing a cleaner API for feature extraction, head swapping, and weight remapping.

> **Status:** alpha / proof-of-concept. 15 model families wired (~169 variants). The shape of the public API is settling but not stable. Not production-ready.

## Why

timm models are wonderful but each one is a monolithic `nn.Module` with `forward_features` + `forward_head` baked together. That makes a few things awkward:

- using a backbone for downstream tasks (detection, segmentation, dense prediction) requires hand-rolling head removal,
- swapping a head (token-pool vs avg-pool vs attention-pool, distillation, MAP) requires reaching into model internals,
- intermediate features (`features_only=True`) go through a separate `FeatureListNet` wrapper rather than the model itself.

`timme` says: every model is `ImageClassifier(encoder, head)` where `encoder` IS the features (no `forward_features` indirection) and `head` is a swappable, well-typed module. Pretrained weights load via a small per-family `WeightLayout` that splits old monolithic state dicts into `encoder.*` / `head.*`.

## Install

```bash
python -m pip install -e .
```

The release baseline is `timm>=1.0.32` with `torch>=2.0`. To use AttentionFlex,
install a timm checkout that includes it, such as current main, in the same
environment.

```bash
python -m pip install -e ../pytorch-image-models
```

## Usage

Drop-in replacement for `timm.create_model`:

```python
import timme

# Pretrained classifier — same names as timm
model = timme.create_model('resnet50.a1_in1k', pretrained=True)
model.eval()

# Logits match timm bit-for-bit
import torch, timm
x = torch.randn(1, 3, 224, 224)
y2 = model(x)
y1 = timm.create_model('resnet50.a1_in1k', pretrained=True).eval()(x)
assert torch.equal(y1, y2)
```

Encoder-only (replaces `features_only=True`):

```python
encoder = timme.create_encoder('vit_base_patch16_224.augreg2_in21k_ft_in1k', pretrained=True)
features = encoder(x)                                 # (B, 197, 768) — NLC
encoder = timme.create_encoder('resnet50', pretrained=True, out_indices=(0, 1, 2, 3, 4))
stages = encoder(x)                                   # list of stage tensors
```

Swap heads or change `num_classes` / `in_chans`:

```python
model = timme.create_model('resnet50.a1_in1k', pretrained=True, num_classes=10)
model = timme.create_model('resnet50.a1_in1k', pretrained=True, in_chans=1)
```

### Attention backends

ViT, DeiT, EVA, NaFlexViT and the Qwen3, DeepSeek and Gemma4 vision towers
accept `attn_backend` through both factories and the training apps'
`model.model_kwargs`. The classifier setter also switches the dense attention
pool in the head when present.

```python
encoder = timme.create_encoder('vit_tiny_patch16_224', attn_backend='sdpa')
encoder.set_attn_backend('eager')
features = encoder(x, is_causal=True)
```

With timm main, NaFlexViT uses AttentionFlex by default. ViT, DeiT and EVA
keep their original attention layers unless you specify a backend or
`attn_layer='flex'`. Use `attn_layer='legacy'` to keep the original layers.
On timm 1.0.32, `'auto'`, `'eager'` and `'sdpa'` use the original layers.

ViT, DeiT, EVA, NaFlexViT and Qwen3 support `attn_gated=True` at construction.
This adds a learned elementwise sigmoid gate before each self-attention output
projection. The gate is independent of SwiGLU. It defaults to off. Use the
same setting when loading a checkpoint. See the [gated EVA-B/16 NEPA recipe](configs/ssl/nepa_eva_base_patch16.yaml).

On current timm main, an explicit backend selects AttentionFlex for Qwen3 and
DeepSeek. Gemma4 keeps its own attention layer. All three towers use SDPA for
dense inputs with `'flex'` and reject packed `'varlen'` attention.

For padded NaFlex batches, `'flex'` builds a block mask on GPU (PyTorch 2.6+).
`'varlen'` packs valid tokens on CUDA with fp16 or bf16 (PyTorch 2.11+) and
restores the padded layout for outputs and intermediate features. Both use
dense SDPA on CPU and require zero attention dropout. Packed attention also
requires zero drop path. A caller-supplied `attn_mask` overrides automatic
padding handling and must match the sequence after patch selection.

## Training And Eval Apps

Native task-style apps live under `timme.apps` and are installed as console scripts.
The intended naming is `train_{task}.py` and `eval_{task}.py`; today that means
classification training/eval, SSL training, and k-NN representation eval.

```bash
# console scripts
timme-train-cls --data.path /data/imagenet --model.model resnet50
timme-train-ssl --data.path /data/imagenet --model.model vit_tiny_patch16_224 --ssl.ssl_method nepa
timme-eval-cls --data-dir /data/imagenet/validation --model resnet50 --pretrained
timme-eval-knn --data-dir /data/imagenet --model vit_tiny_patch16_224 --checkpoint /path/to/last.pth.tar

# equivalent module entry points, useful from a source checkout
python -m timme.apps.train_cls --data.path /data/imagenet --model.model resnet50
python -m timme.apps.eval_cls --data-dir /data/imagenet/validation --model resnet50 --pretrained
```

Classification training:

```bash
torchrun --nproc-per-node=8 -m timme.apps.train_cls \
  --data.path /data/imagenet \
  --model.model resnet50 \
  --model.pretrained true \
  --loader.batch_size 128 \
  --scheduler.epochs 100 \
  --device.amp true
```

Override the train defaults when needed:

```bash
timme-train-cls \
  --data.path /data/imagenet \
  --model.model convnext_tiny \
  --optimizer.lr 5e-4 \
  --optimizer.weight_decay 0.05 \
  --model.torchcompile inductor
```

Both trainers default to DDP under `torchrun`. Use `--device.fsdp true` for FSDP2.
With `--model.torchcompile inductor`, FSDP2 compiles individual encoder blocks before
sharding. DDP can use the same path with `--model.torchcompile_strategy blocks`.
See [distributed training and precision](configs/ssl/README.md#distributed-training-and-precision)
for examples and the available precision settings.

The `model.torchcompile_strategy` options (`task`, `model`, `blocks`) follow
[OpenCLIP](https://github.com/mlfoundations/open_clip). The default `task` strategy
keeps timme's existing behavior of compiling the trainable module after DDP wrapping.
For NEPA and LeJEPA, the loss still runs eagerly.

- **TODO — `task`** Compile the training forward function, including the loss, and
  the evaluation forward function separately, as in OpenCLIP.
- **TODO — `step`** Add OpenCLIP's optional compiled training step covering the
  forward pass, loss, backward pass and optimizer update.

Self-supervised training is encoder-native: `timme-train-ssl` builds a bare
`timme.create_encoder(...)` via `create_train_model(..., target='encoder')`.
The SSL tasks train representations directly, without a classifier wrapper/head.
See the [SSL training recipes](configs/ssl/README.md) for LeJEPA, NEPA, MAE, SimMIM and iBOT.

```bash
# NEPA
timme-train-ssl \
  --data.path /data/imagenet \
  --model.model vit_tiny_patch16_224 \
  --ssl.ssl_method nepa \
  --scheduler.epochs 100 \
  --device.amp true

# LeJEPA multi-view training
timme-train-ssl \
  --data.path /data/imagenet \
  --model.model vit_small_patch16_224 \
  --ssl.ssl_method lejepa \
  --ssl.num_views 2 \
  --ssl.lejepa_lamb 0.02
```

Multi-crop (global + local views, DINO-style) is set with `ssl.num_local_views`.
Local crops are lower resolution, so ViT encoders need `dynamic_img_size`:

```yaml
# lejepa_multicrop.yaml, run with: timme-train-ssl -c lejepa_multicrop.yaml --data.path /data/imagenet
model:
  model: vit_small_patch16_224
  model_kwargs: {dynamic_img_size: true}
ssl:
  ssl_method: lejepa
  num_views: 2          # global views at the model input size
  num_local_views: 6    # local views, 96px at 224 (rounded to the patch size), scale (0.05, 0.32)
```

RoPE encoders (EVA02, DINOv3, NaFlexViT) support train-time coordinate augmentation
(as in DINOv3), set through the model config and applied by the encoder. It is
inactive in eval mode, so kNN eval and exported weights are unaffected:

```yaml
model:
  model: vit_small_patch16_dinov3
  model_kwargs: {rope_rescale_coords: 2.0}  # DINOv3 setting, also rope_shift_coords / rope_jitter_coords
```

### Masked image modelling

Run the masked tasks with the same training app and data layout as NEPA and LeJEPA.

```bash
timme-train-ssl --data.path /data/imagenet --model.model vit_tiny_patch16_224 --ssl.ssl_method mae
timme-train-ssl --data.path /data/imagenet --model.model vit_tiny_patch16_224 --ssl.ssl_method simmim
timme-train-ssl --data.path /data/imagenet --model.model vit_tiny_patch16_224 --ssl.ssl_method ibot
```

- **MAE** keeps 25% of the patches by default. A transformer decoder restores the grid
  and predicts normalized pixels with MSE on hidden patches. Configure `ssl.mae_mask_ratio`,
  `ssl.mae_decoder_dim`, `ssl.mae_decoder_depth`, `ssl.mae_decoder_heads` and `ssl.mae_norm_pix_loss`.
- **SimMIM** replaces random patch embeddings with a learned token. A linear layer
  predicts pixels with L1 loss on masked patches. The default `ssl.simmim_mask_ratio` is 0.6.
  Set `--ssl.simmim_mask_patch_size 32` for 32px cells, or omit it to mask individual encoder
  patches. The cell size must be a multiple of the patch size and divide both image dimensions.
- **iBOT** matches image predictions across views and patch predictions at masked
  positions in the same view. The student receives two or more global crops and optional
  local crops. The EMA teacher receives unmasked global crops. Use `ssl.ibot_mask_ratio`
  for the block mask range and `ssl.ibot_mask_probability` for the fraction of global
  crops masked. The [iBOT recipe](configs/ssl/ibot_vit_small_patch16.yaml) enables temperature
  warmup and cosine teacher momentum. Checkpoints include the teacher and both centers.
  Standalone loops using schedules call `task.set_epoch(epoch, num_epochs, updates_per_epoch)`
  before each epoch and `task.update_ema(step=global_step)` after each optimizer update,
  starting at step 1. With fixed momentum, `task.update_ema()` suffices.

These tasks accept fixed-grid image batches with square patches, including NaFlexViT
on ordinary images. Leave `naflex_loader` disabled. The app enables `mask_token` for
SimMIM and iBOT. Both require zero patch dropout. For iBOT local crops, use the
multi-crop configuration above with `ssl_method: ibot`. Set `ssl.ssl_eval_metric` to
`knn` for evaluation on unmasked encoder features.

#### Encoder hooks

ViT, DeiT, EVA and NaFlexViT support both masking modes. `mask_token=True` adds a
mask token, `patch_mask` (B, N) replaces patches before
the position embedding (BEiT / iBOT / DINOv2), and `keep_indices` (B, K) drops patches MAE
style. `PatchMaskGenerator` makes per-sample block or random masks, also on NaFlex batches
(`patch_coord` / `patch_valid`), and `MultiCropCollator(mask_generator=..., patch_size=16)`
adds `'global_mask'` for the global crops:

```python
from timme.data import PatchMaskGenerator

encoder = timme.create_encoder('vit_small_patch16_224', mask_token=True)
generator = PatchMaskGenerator(mask_ratio=(0.1, 0.5), mask_probability=1.0)
mask = generator(batch_size=x.shape[0], grid_size=(14, 14))
features = encoder(x, patch_mask=mask)
```

When a loss needs the indices, sample once in the task. Passing `keep_indices` overrides
random patch dropout. For example, a NaFlex student and a full-grid teacher with matching
patch grids and feature widths can share targets as follows. The teacher runs in eval mode. Both encoders receive the
same pre-patchified batch. Prefix tokens are excluded from patch indices.

```python
from timme.layers import keep_indices_valid, sample_keep_indices, select_patch_tokens

valid = batch['patch_valid']
keep = sample_keep_indices(*valid.shape, prob=0.75, patch_valid=valid)
with torch.no_grad():
    full = teacher(batch)['patches'][:, teacher.num_prefix_tokens:]
    targets = select_patch_tokens(full, keep)
pred = student(batch, keep_indices=keep)['patches'][:, student.num_prefix_tokens:]
selected = keep_indices_valid(keep, valid)
error = (pred.float() - targets.float()).square().mean(-1)
loss = error[selected].mean()
```

Here `prob` is the fraction dropped. Passing `patch_valid` samples a fraction of each
image's valid patches. Ordinary dropout samples over the padded sequence. For a dense
decoder, `scatter_patch_tokens` restores raster order and fills missing positions with
a learned token or zeros.

If the model samples dropout internally, use
`forward_intermediates(..., indices=1, output_fmt='NLC', output_dict=True)`
to recover the final features and `keep_indices`. With `patch_valid`, NaFlex also accepts
`-1` for empty slots and returns aligned validity and coordinates.

timme uses local masking helpers on all timm versions while the upstream API evolves.
Installing timm's `feat/mim-mask-hooks` branch also enables the encoder parity tests.

### Evaluate checkpoints

```bash
timme-eval-cls \
  --data-dir /data/imagenet/validation \
  --model resnet50 \
  --checkpoint output/train/model_best.pth.tar

timme-eval-knn \
  --data-dir /data/imagenet \
  --model vit_tiny_patch16_224 \
  --checkpoint output/ssl/model_best.pth.tar \
  --k 1 5 20 100

# NEPA checkpoints, causal attention as in training (avg pooled)
timme-eval-knn \
  --data-dir /data/imagenet \
  --model vit_tiny_patch16_224 \
  --checkpoint output/ssl/model_best.pth.tar \
  --causal

# Compare block outputs in one pass per batch, using a small class-balanced dataset
timme-eval-knn \
  --data-dir /data/imagenet-subset \
  --model vit_base_patch16_224 \
  --checkpoint output/ssl/last.pth.tar \
  --causal --feature-layer 1 2 3 4 5 --feature-norm next \
  --k 20 --use-weighted --amp --amp-dtype bfloat16
```

`--feature-layer` takes the same zero-based indices as `forward_intermediates(indices=[...])`.
Negative indices count from the end. With several indices, the app reports each layer's score
and the best layer per k. The feature bank grows linearly with the number of layers.
Use one index for the full evaluation. For NEPA training, set `--ssl.nepa_eval_layer 3`
and `--ssl.nepa_eval_norm next` to evaluate the fourth block with the fifth block's input norm.
Omitting the layer keeps final-feature evaluation. See [intermediate norms](ARCHITECTURE.md#intermediate-norms).

`timme-eval-knn` pools with the encoder's default (`--feature-type` overrides it). It also uses `timme.create_encoder(...)` and normalizes task,
DDP, and `torch.compile` checkpoint wrapper keys before loading into the bare
encoder. For DDP plus `torch.compile`, the apps apply distributed wrapping before
task compilation; when gradient checkpointing is enabled, timme disables Dynamo's
DDP optimizer guard path that is known to fail in recent PyTorch versions.

Config files are YAML dataclass trees with the same dotted keys as the CLI.
Save this example as `configs/nepa_vit.yaml`.

```yaml
model:
  model: vit_tiny_patch16_224
data:
  path: /data/imagenet
loader:
  batch_size: 256
optimizer:
  opt: adamw
  lr: 3e-4
  weight_decay: 0.01
scheduler:
  epochs: 100
  warmup_epochs: 5
ssl:
  ssl_method: nepa
```

```bash
timme-train-ssl -c configs/nepa_vit.yaml --data.path /data/imagenet
```

## What's implemented

Current model coverage is 169 variants across 15 families, all exact-matching
timm pretrained weights:

| family       | example variants                                                        |
|--------------|-------------------------------------------------------------------------|
| ResNet       | `resnet18`, `resnet50`, `resnet101`, `resnet50d`, `seresnet50`          |
| ViT          | `vit_tiny/small/base/large_patch16_224/384`, CLIP/DINOv2/TIPSv2, C-RADIOv3/v4 |
| ConvNeXt     | `convnext_tiny/small/base/large`, `convnextv2_base`                     |
| MobileNetV3  | `mobilenetv3_large_100`, `mobilenetv3_small_100`                        |
| ByobNet      | ~48 variants — gernet, resnet51q, regnetz, eca_resnet, etc.             |
| DeiT         | `deit_*`, `deit3_*`, distilled `deit_*_distilled_*`                     |
| LeViT        | `levit_128/192/256/384`, conv-mode variants                             |
| NaFlexViT    | `naflexvit_base/so150m2/so400m_patch16_*` (gap, par_gap, map, siglip), C-RADIOv3/v4 |
| EVA / EVA02  | `eva_giant_patch14_*`, `eva02_*`, CLIP, DINOv3, LingBot, Sapiens2 ViTs  |
| Gemma4 ViT   | `gemma4_vit_167m`, Gemma 4 vision tower                                 |
| Qwen3 ViT    | `qwen3_vit_88m/306m/416m`, Qwen3-VL / 3.5 vision towers                 |
| DeepSeek ViT | `deepseek_vit_412m`, DeepSeek-V4 vision tower                           |
| CSPNeXt      | `cspnext_tiny/s/m/l/x` (RTMDet backbone)                                |
| PP-LCNetV2   | `lcnetv2_small/base/large`                                              |
| iFormer      | `iformer_t/s/m/l/l2/h`, distilled `iformer_*_distilled`                 |

See the [architecture guide](ARCHITECTURE.md) for how encoders, heads and training tasks fit together,
how checkpoints load, and how to add a model.

Native apps currently include:

- `timme.apps.train_cls` / `timme-train-cls`: classification, distillation, DDP, AMP, EMA, mixup/cutmix, update-step scheduling.
- `timme.apps.eval_cls` / `timme-eval-cls`: classifier validation.
- `timme.apps.train_ssl` / `timme-train-ssl`: encoder-native NEPA, LeJEPA, MAE, SimMIM and iBOT training.
- `timme.apps.eval_knn` / `timme-eval-knn`: encoder-native k-NN representation eval.
- `timme.apps.sweep` / `timme-sweep`: lightweight config sweep runner.

## Scope and Direction

`timme` is an experimental companion to [timm](https://github.com/huggingface/pytorch-image-models).
timm is a mature, widely used library with a strong emphasis on stability and backwards compatibility.
timme provides a place to explore new ideas with fewer constraints on API design, model architecture,
and training infrastructure.

The intent is to continue building on timm's extensive collection of layers, model components, and
pretrained weights. Ideas that prove useful here may find their way back into timm.

### Current areas of interest

- **Model composition** — reusable encoders, interchangeable heads, and more flexible feature extraction.
- **Training infrastructure** — task-oriented training and evaluation, distributed training, and compilation.
- **Representation learning** — self-supervised learning, masked image modeling, and other pretraining approaches.
- **Model coverage** — expanding support for architectures of interest as needed.

Expect experimentation, occasional breaking changes, and some ideas that go nowhere.

## License

Apache-2.0. Built on timm (also Apache-2.0). See `LICENSE`.
