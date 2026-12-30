# timme architecture

The encoder produces image features. A classification head turns those features into logits.
A self-supervised task uses the encoder directly and owns any extra modules needed for its loss.

```text
create_model(name)     → ImageClassifier
                         ├── encoder   ImageEncoder
                         └── head      classification head

create_encoder(name)   → ImageEncoder
```

See the [README](README.md) for supported models and usage, and the [SSL recipes](configs/ssl/README.md)
for training configurations.

## From a model name to a forward pass

Importing [timme.models](src/timme/models/__init__.py) registers each family's variant configs,
builders and weight layout. [The factory](src/timme/models/_factory.py) resolves the architecture
in timme and looks up pretrained metadata in timm. For example, `resnet50.a1_in1k` selects
`RESNET_CFGS['resnet50']` and the `a1_in1k` metadata. A family's `pretrained_aliases` can change the
metadata lookup while preserving the tag and the timme architecture.

[ImageEncoder](src/timme/arch/encoder.py) exposes features through `forward`. For a classifier,
`forward_features` runs that same encoder and `forward_head` applies the head.

```python
import torch
import timme

model = timme.create_model('resnet18').eval()
x = torch.randn(1, 3, 224, 224)
with torch.no_grad():
    features = model.encoder(x)                                # (1, 512, 7, 7)
    embedding = model.forward_head(features, pre_logits=True)  # (1, 512)
    logits = model.forward_head(features)                      # (1, 1000)
    torch.testing.assert_close(logits, model(x))
```

- For a fixed set of intermediate features, use `timme.create_encoder('resnet18', out_indices=(0, 2, 4))`.
  The encoder returns a list. An integer such as `out_indices=2` selects the last two features.
- To choose features per call, use `encoder.forward_intermediates(x, indices=[0, 2])`. By default
  it returns the final features and the requested intermediates. Set `intermediates_only=True`
  to get just the list.

[ArchTraits](src/timme/arch/traits.py) describes the final feature layout, width, prefix tokens and
pooling defaults. [ImageClassifier](src/timme/arch/classifier.py) checks the layout against the head's
`accepted_fmts` at construction. The shared heads accept [spatial maps](src/timme/heads/spatial.py)
(`NCHW`) or [token sequences](src/timme/heads/token.py) (`NLC`). For NaFlex batches the encoder
returns a dictionary and the classifier passes `patches` and `patch_valid` to the head for masked pooling.

`DistilledImageClassifier` passes the same features to `head` and `head_dist`. Each head selects or
pools its own inputs. For example, distilled DeiT selects the class and distillation tokens separately.
Distilled training returns both predictions and evaluation averages them.

### Intermediate features and attention masks

`encoder.traits.intermediate_type` describes what each index selects. ViT exposes individual
transformer blocks (`'block'`). ResNet and LeViT expose stage outputs (`'stage'`), which can
include a stem. LeViT can return final tokens in NLC format while its stage outputs are NCHW.

Use `encoder.num_intermediates` for the current number of selectable outputs, independent of
`out_indices`. After pruning a 12-block ViT with `prune_intermediate_layers([3])`, this count is
4 and index `-1` selects block 3. The original count remains available as `len(encoder.feature_info)`.

`supports_is_causal` and `supports_attn_mask` describe the arguments callers can pass to both
`forward` and `forward_intermediates`. NEPA prefers native causal attention and falls back to an
explicit mask. Bidirectional prefix attention requires an explicit mask. Training also requires
access to the patch embeddings before position information is added.

### Intermediate norms

Block-based encoders accept a normalization mode for `forward_intermediates`. For example, to
read the fourth block of a causally trained ViT at the input to the fifth block's attention, use

```python
patches = encoder.forward_intermediates(
    images, indices=[3], norm='next', is_causal=True, output_fmt='NLC',
    intermediates_only=True, stop_early=True,
)[0]
embedding = torch.nn.functional.normalize(patches.float().mean(dim=1), dim=-1)
```

| `norm` | Applied to each selected block output before separating prefix tokens |
|---|---|
| `False` or `'none'` | Raw output (default) |
| `True` or `'final'` | Encoder's final norm, if present |
| `'layer'` | LayerNorm without learned scale or bias |
| `'next'` | Next block's input norm, falling back to the encoder's final norm at the last block |

`'next'` requires pre-norm blocks. It reads the original block list even when `stop_early=True`,
so the next block's attention and MLP never need to run. With no final norm the last block returns
raw tokens. These modes leave the residual stream and the final feature path unchanged.

## From a checkpoint to model weights

**Upstream timm weights.** The factory unwraps the state dict, removes DDP and compile wrappers,
and runs the family's checkpoint filter in the original namespace. Then
[`remap_state_dict`](src/timme/arch/weights.py) applies the family's `WeightLayout`. It applies
explicit renames first, routes keys by their root and drops unrecognized roots.

| Upstream key | Classifier target | Bare encoder target |
| --- | --- | --- |
| ResNet `conv1.weight` | `encoder.conv1.weight` | `conv1.weight` |
| ResNet `fc.weight` | `head.fc.weight` | omitted |
| ViT `head.weight` | `head.fc.weight` | omitted |

A string such as `'conv1'` keeps its name under the assigned namespace. A pair such as
`('head', 'head.fc')` specifies the full destination. For pretrained loads, the factory also
rewrites `first_conv` and `classifier` metadata so timm can adapt input channels and class counts.
The factories' `checkpoint_path` argument also runs the upstream filter and remapping steps.

**Native training checkpoints.** [TrainingTask](src/timme/task/task.py) saves its evaluation module
under `state_dict`. Extra state such as LeJEPA's SIGReg step or iBOT's centers lives in `task_state`.
EMA copies use the `_ema` suffix. Use [training resume](src/timme/engine/checkpoint.py) to restore
the task and optimizer. Both evaluation apps pass `checkpoint_path` to the factory, which accepts
PyTorch weights and safetensors. Local weights take precedence over `pretrained=True`.
`checkpoint_use_ema=True` prefers EMA weights when available. Classifier evaluation sets
`checkpoint_strict=True` to require a matching head. For k-NN, `create_encoder` extracts the
encoder weights from a task or classifier checkpoint and applies the family's grid resizing rules.

## From a batch to a loss

The [training apps](src/timme/apps/) assemble loaders, models and tasks. The [engine](src/timme/engine/)
provides the shared training loop, optimizer setup, scheduling and validation. A task's forward pass
returns a dictionary with `loss` for backpropagation and optional outputs or metrics.

- [Classification](src/timme/apps/train_cls.py) builds a classifier. The task handles the criterion
  and any teacher used for distillation.
- [SSL](src/timme/apps/train_ssl.py) calls `create_train_model(..., target='encoder')` and passes the
  bare encoder to `create_ssl_task`. The optimizer takes `task.get_trainable_module()` so it includes
  task-specific parameters such as the LeJEPA projector or MAE decoder.

Both apps call [`prepare_training`](src/timme/engine/parallel.py) for EMA, distributed setup,
compilation, optimizer construction and resume. [`TrainingTask`](src/timme/task/task.py) selects the
same encoder blocks for compilation and FSDP2 sharding. Sharding precedes optimizer construction.
DDP wraps the trainable module after any model or block compilation and before task compilation.
`task.evaluation()` supplies the eval task and input dtype, gathering root weights for feature
extraction that bypasses the training forward.

### Patch masking and attention

The [data pipeline](src/timme/data/) creates multi-crop batches and can supply masks with the global
views. The [patch helpers](src/timme/layers/patch_dropout.py) handle selection and reconstruction.
The task chooses which patches to train on, and the encoder keeps their positions aligned.

- [MAE](src/timme/task/mim.py) passes `keep_indices` to encode only visible patches. Indices exclude
  prefix tokens. The decoder restores the grid before predicting pixels.
- [SimMIM](src/timme/task/mim.py) and [iBOT](src/timme/task/ibot.py) pass `patch_mask` to replace
  embeddings with a learned mask token while keeping the grid intact.

Use `output_fmt='NLC'` for intermediates after patch selection or with variable NaFlex grids.
Set `output_dict=True` to recover sampled indices and, for NaFlex, aligned coordinates and validity.
See [encoder hooks](README.md#encoder-hooks) for examples.

[Attention backend selection](src/timme/models/_attention.py) is shared by the supported encoders.
For a classifier, call `model.set_attn_backend(...)` so the head's attention pool stays in sync.
The [backend guide](README.md#attention-backends) covers family and input restrictions.

## Adding a model

1. For another variant of an existing family, start with its `*_CFGS` dictionary. For a new family,
   follow [ResNet](src/timme/models/resnet.py) or [ViT](src/timme/models/vision_transformer.py).
   Define the config, encoder, traits, feature taps and both builders.
2. Map the upstream weights with `WeightLayout`. Add a checkpoint filter if the source needs conversion
   before remapping. Call `register_family` and import the module in [models/__init__.py](src/timme/models/__init__.py).
3. Run [the model API tests](tests/test_model_api.py) for construction and state-dict coverage.
   With matching weights and inputs in eval mode, compare `encoder(x)` with timm's `forward_features(x)`
   and compare classifier logits separately.
