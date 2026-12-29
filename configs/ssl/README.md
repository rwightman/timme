# Self-supervised ViT training

These are starting points for ImageNet-1k pretraining from scratch. They use timme's
native SSL tasks, BF16 autocast, FP32 parameters, AdamW and a cosine schedule.
Run from the repository root with an editable install and images in
`$DATA/train/<class>/`. The commands assume two GPUs with BF16 support.
Run each experiment separately.

```bash
export DATA=/data/imagenet
torchrun --standalone --nproc-per-node=2 -m timme.apps.train_ssl \
    -c configs/ssl/lejepa_vit_large_patch16.yaml --data.path "$DATA" \
    --misc.experiment lejepa-l16

torchrun --standalone --nproc-per-node=2 -m timme.apps.train_ssl \
    -c configs/ssl/nepa_vit_large_patch14.yaml --data.path "$DATA" \
    --misc.experiment nepa-l14

torchrun --standalone --nproc-per-node=2 -m timme.apps.train_ssl \
    -c configs/ssl/mae_vit_large_patch16.yaml --data.path "$DATA" \
    --misc.experiment mae-l16

torchrun --standalone --nproc-per-node=2 -m timme.apps.train_ssl \
    -c configs/ssl/simmim_vit_base_patch16.yaml --data.path "$DATA" \
    --misc.experiment simmim-b16

torchrun --standalone --nproc-per-node=2 -m timme.apps.train_ssl \
    -c configs/ssl/ibot_vit_small_patch16.yaml --data.path "$DATA" \
    --misc.experiment ibot-s16
```

For a short check, add `--loader.batch_size 2 --scheduler.stop_epoch 1`.
Resume with the same experiment name and batch size, remove the stop limit and
add `--model.resume auto`. To rank checkpoints by weighted 20-NN accuracy,
add `--ssl.ssl_eval_metric knn --ssl.ssl_eval_interval 10` from the first run.
This uses the train split as the gallery and validation as the query set.
The default ranks by training loss and skips feature evaluation.

## LeJEPA

[ViT-L/16 recipe](lejepa_vit_large_patch16.yaml) · [Paper, sections 5 and 6](https://arxiv.org/pdf/2511.08544#page=12) · [Reference loss](https://github.com/galilai-group/lejepa/blob/main/MINIMAL.md)

Each image supplies two 224px global crops and six 96px local crops. The encoder
handles each resolution separately. One projector processes all views together.
Every view predicts the mean of the two global projections. SIGReg tests each
view across the distributed batch using 256 slices and 17 quadrature points.

The batch is 32 images per GPU, or 64 images per SIGReg draw on two GPUs.
Gradient accumulation changes the optimizer batch size but leaves each statistical
test at the microbatch size. The crop scales and 100-epoch schedule (10 warmup
plus 90 cosine) are choices for this recipe. Keep the seed fixed on resume so
the saved draw counter continues the same sequence.

## NEPA

[ViT-L/14 recipe](nepa_vit_large_patch14.yaml) · [Paper](https://arxiv.org/abs/2512.16922) · [Released configuration](https://github.com/SihanXU/nepa/blob/main/configs/pretrain/nepa-large-patch14-224/config.json) · [Training script](https://github.com/SihanXU/nepa/blob/main/scripts/pretrain/nepa_l.sh)

The DINOv3 encoder variant supplies 2D RoPE and LayerScale. The recipe sets the
patch size to 14, removes registers, enables QK normalization and uses the
released GELU MLP. It retains timme's normalization defaults and excludes prefix
tokens from prediction. The 256 image patches give 255 shifted targets.
For a similar-size SwiGLU ablation, add `swiglu_mlp: true` and
`mlp_ratio: 2.6666666666666665` under `model.model_kwargs` in a copy of the YAML.

The recipe uses 128 images per GPU, 40 warmup epochs and 1,560 cosine epochs.
The fixed learning rate of 0.0003 assumes a global batch of 256. The authors'
launcher scales that rate linearly with global batch and uses 4,096 images per
update. Revisit the rate when changing batch size. This recipe enables EMA and
uses causal mean-pooled patch features for kNN. Pass `--causal` when evaluating
the same encoder separately with `timme-eval-knn`.

## MAE

[ViT-L/16 recipe](mae_vit_large_patch16.yaml) · [Reference training](https://github.com/facebookresearch/mae/blob/main/PRETRAIN.md)

The encoder sees 49 of the 196 patches. An eight-block, 512-wide decoder with
16 attention heads restores the full grid. Only hidden patches contribute to
normalized pixel MSE. This uses timme's standard ViT with learned encoder
positions and fixed sine/cosine decoder positions. Training runs for 40 warmup
and 760 cosine epochs. The peak learning rate scales linearly from 0.00015 per
256 images, including gradient accumulation.

## SimMIM

[ViT-B/16 recipe](simmim_vit_base_patch16.yaml) · [Reference configuration](https://github.com/microsoft/SimMIM/blob/main/configs/vit_base__800ep/simmim_pretrain__vit_base__img224__800ep.yaml)

The recipe uses 224px crops and a 32px mask grid. At a mask ratio of 0.6,
30 of 49 cells are masked. Each cell covers four adjacent 16px patches.
The linear decoder predicts pixels for individual encoder patches. SimMIM
initializes a zero mask token with a truncated normal (standard deviation 0.02)
and keeps any nonzero token supplied by the encoder. Training
uses 10 warmup and 790 cosine epochs with a fixed peak learning rate of 0.0001.

For finer masks, append `--ssl.simmim_mask_patch_size 16` to the command above.
An 8px encoder supports 8px, 16px and 32px cells. Omit the setting from the
YAML to use the encoder patch size. Both image dimensions must be divisible
by the cell size, with at least two cells in total.

## iBOT

[ViT-S/16 recipe](ibot_vit_small_patch16.yaml) · [Reference training](https://github.com/bytedance/ibot#pre-training)

The student receives two 224px global crops and ten 96px local crops. Half
of the global crops get block masks covering roughly 10–50% of their patches.
The teacher receives unmasked global crops. Images and patches share an
8,192-way projection head with separate running centers.

Teacher temperature rises linearly from 0.04 to 0.07 over the first 30 epochs.
Teacher momentum follows a cosine curve from 0.996 to 1.0 over optimizer
updates. The learning rate scales linearly from 0.0005 per 256 images, with
10 warmup and 790 cosine epochs. Weight decay stays at 0.04. Keep the batch
size and accumulation settings unchanged when resuming a scheduled run.
