"""Masked training objectives on small encoders with no pretrained weights."""

import pytest
import torch
import torch.nn.functional as F

import timme
from timme.layers import scatter_patch_tokens, select_patch_tokens
from timme.task import IBOTTask, MAETask, SimMIMTask
from timme.task.nepa import patchify


def _encoder(name: str = 'vit_tiny_patch16_224', **kwargs) -> timme.ImageEncoder:
    return timme.create_encoder(name, depth=1, embed_dim=64, num_heads=4, **kwargs)


def test_patch_token_restore() -> None:
    x = torch.arange(12.).view(2, 6, 1)
    keep = torch.tensor([[2, 1, 0], [3, -1, 1]])
    valid = torch.tensor([[True, False, True, True], [True, True, True, True]])
    kept = select_patch_tokens(x, keep.clamp_min(0), num_prefix_tokens=2)
    torch.testing.assert_close(kept[:, :2], x[:, :2])
    fill = torch.full((1, 1, 1), -1., requires_grad=True)
    restored = scatter_patch_tokens(kept[:, 2:], keep, 4, fill=fill, patch_valid=valid)
    assert restored.squeeze(-1).tolist() == [[2, -1, 4, -1], [-1, 9, -1, 11]]
    restored.sum().backward()
    assert fill.grad.item() == 4


@pytest.mark.parametrize(('model_name', 'patch'), [
    ('vit_tiny_patch16_224', 16),
    ('deit_tiny_distilled_patch16_224', 16),
    ('eva02_tiny_patch14_224', 14),
    ('naflexvit_base_patch16_gap', 16),
])
@pytest.mark.parametrize('mae', [True, False])
def test_masked_reconstruction(model_name: str, patch: int, mae: bool, tmp_path) -> None:
    size = (2 * patch, 4 * patch)
    encoder = _encoder(model_name, img_size=size, mask_token=not mae)
    if mae:
        task = MAETask(encoder, decoder_dim=32, decoder_depth=1, decoder_heads=4)
        mask_token = task.trainable_module.decoder.mask_token
    else:
        task = SimMIMTask(encoder, mask_ratio=0.5)
        mask_token = getattr(encoder, 'embeds', encoder).mask_token
    images = torch.randn(2, 3, *size)
    lengths = []
    handle = encoder.register_forward_hook(lambda module, args, out: lengths.append(out.shape[1]))
    result = task(images)
    handle.remove()
    assert lengths == [encoder.num_prefix_tokens + (2 if mae else 8)]
    mask = result['patch_mask']
    assert mask.sum(1).tolist() == ([6, 6] if mae else [4, 4])
    target = patchify(images, patch)
    if mae:
        target = F.layer_norm(target, (target.shape[-1],), eps=1e-6)
    criterion = F.mse_loss if mae else F.l1_loss
    torch.testing.assert_close(result['loss'], criterion(result['output'][mask], target[mask]))
    result['output'].retain_grad()
    result['loss'].backward()
    assert not result['output'].grad[~mask].count_nonzero()
    assert mask_token.grad.isfinite().all() and mask_token.grad.count_nonzero()
    assert task.get_eval_task()(images, torch.arange(2))['features'].shape == (2, 64)
    path = tmp_path / 'mim.pth'
    torch.save(task.get_checkpoint_state(), path)
    loaded = _encoder(model_name, img_size=size, mask_token=not mae, checkpoint_path=path, checkpoint_strict=True)
    torch.testing.assert_close(loaded.state_dict(), encoder.state_dict())


@pytest.mark.parametrize(('patch', 'cell'), [(16, 32), (16, 16), (8, 16), (8, 8)])
def test_simmim_mask_grid(patch: int, cell: int) -> None:
    size = (64, 96)
    encoder = _encoder(img_size=size, patch_size=patch, mask_token=True)
    assert not encoder.mask_token.count_nonzero()
    task = SimMIMTask(encoder, mask_patch_size=cell, mask_ratio=0.5)
    assert encoder.mask_token.count_nonzero()
    images = torch.randn(2, 3, *size)
    result = task(images)
    mask = result['patch_mask']
    scale = cell // patch
    blocks = mask.view(2, size[0] // cell, scale, size[1] // cell, scale)
    assert torch.equal(blocks, blocks[:, :, :1, :, :1].expand_as(blocks))
    assert mask.sum(1).tolist() == [mask.shape[1] // 2] * 2
    torch.testing.assert_close(result['loss'], F.l1_loss(result['output'][mask], patchify(images, patch)[mask]))


def test_simmim_preserves_learned_token() -> None:
    encoder = _encoder(mask_token=True)
    token = torch.randn_like(encoder.mask_token)
    encoder.load_state_dict({'mask_token': token}, strict=False)
    SimMIMTask(encoder)
    torch.testing.assert_close(encoder.mask_token, token)


def _ibot(**kwargs) -> IBOTTask:
    encoder = _encoder(img_size=32, dynamic_img_size=True, mask_token=True)
    return IBOTTask(encoder, hidden_dim=32, out_dim=16, teacher_momentum=0.8, **kwargs)


def _views() -> dict:
    return {
        'global': torch.randn(2, 2, 3, 32, 32),
        'local': torch.randn(2, 1, 3, 16, 16),
        'global_mask': torch.tensor([[[1, 0, 0, 1], [0, 0, 0, 0]], [[0, 1, 0, 0], [0, 1, 1, 0]]], dtype=torch.bool),
    }


def test_ibot_matches_cross_view_and_masked_targets() -> None:
    task, views = _ibot(), _views()
    teacher = task.trainable_module_ema
    mask = views['global_mask']
    with torch.no_grad():
        images, patches = teacher(views['global'])
        student, tokens = task.trainable_module(views['global'], mask.flatten(0, 1), views['local'])
        probs = (images / task.teacher_temp).softmax(-1)
        logp = (student / task.student_temp).log_softmax(-1)
        image_loss = torch.stack([
            -(probs[:, i] * logp[:, j]).sum(-1) for i in range(2) for j in range(3) if i != j
        ]).mean()
        probs = (patches / task.teacher_temp).softmax(-1)
        logp = (tokens / task.student_temp).log_softmax(-1)
        patch_loss = torch.stack([
            -(probs[b, v, m] * logp[b, v, m]).sum(-1).mean() if m.any() else torch.tensor(0.)
            for b in range(2) for v, m in enumerate(mask[b])
        ]).mean()
    result = task(views)
    torch.testing.assert_close(result['image_loss'], image_loss)
    torch.testing.assert_close(result['patch_loss'], patch_loss)
    torch.testing.assert_close(result['loss'], image_loss + patch_loss)
    result['loss'].backward()
    assert task.trainable_module.model.mask_token.grad.count_nonzero()
    assert all(p.grad is None and not p.requires_grad for p in teacher.parameters())
    assert task.centers[0].count_nonzero() and task.centers[1].count_nonzero()
    task.eval()
    saved = task.centers.clone()
    views['global_mask'].zero_()
    assert task(views)['patch_loss'] == 0
    torch.testing.assert_close(saved, task.centers)


def test_ibot_momentum_and_resume() -> None:
    task, views = _ibot(), _views()
    optimizer = torch.optim.SGD(task.trainable_module.parameters(), lr=0.01)
    before = task.trainable_module_ema.module.prototypes.weight.clone()
    task(views)['loss'].backward()
    optimizer.step()
    task.update_ema(step=1)
    after = task.trainable_module_ema.module.prototypes.weight
    torch.testing.assert_close(after, before.lerp(task.trainable_module.prototypes.weight, 0.2))
    assert not torch.equal(after, before)
    state = task.get_checkpoint_state()
    ema = task.get_checkpoint_state(ema=True)
    other = _ibot()
    other.load_checkpoint_state(state['state_dict'], state['task_state'])
    other.load_checkpoint_state(ema['state_dict_ema'], ema=True)
    torch.testing.assert_close(task.state_dict(), other.state_dict())
    assert other.get_eval_task().model is other.trainable_module_ema.module.model
    assert other.get_eval_task(False).model is other.trainable_module.model


def test_ibot_teacher_schedule() -> None:
    kwargs = dict(teacher_temp=0.07, warmup_teacher_temp_epochs=3, teacher_momentum_end=1.)
    task = _ibot(**kwargs)
    for epoch, temp in enumerate((0.04, 0.055, 0.07, 0.07)):
        task.set_epoch(epoch, num_epochs=4, updates_per_epoch=2)
        assert task.teacher_temp == pytest.approx(temp)

    # Global optimizer steps determine the cosine phase, even when starting mid-schedule.
    resumed = _ibot(**kwargs)
    resumed.set_epoch(2, num_epochs=4, updates_per_epoch=2)
    task.update_ema(step=1)
    assert task.trainable_module_ema.decay == 0.8
    task.update_ema(step=5)
    resumed.update_ema(step=5)
    assert 0.9 < task.trainable_module_ema.decay < 1.
    assert resumed.trainable_module_ema.decay == task.trainable_module_ema.decay
    task.update_ema(step=8)
    assert task.trainable_module_ema.decay == 1.


def test_mim_invalid_configuration() -> None:
    with pytest.raises(ValueError, match='mask_token=True'):
        SimMIMTask(_encoder())
    with pytest.raises(ValueError, match='patch_drop_rate'):
        IBOTTask(_encoder(mask_token=True, patch_drop_rate=0.2))
    with pytest.raises(ValueError, match='mask_ratio'):
        MAETask(_encoder(), mask_ratio=1.)
    with pytest.raises(ValueError, match='complete patches'):
        MAETask(_encoder())(torch.randn(1, 3, 31, 32))
    encoder = _encoder(mask_token=True)
    for cell in (0, 8, 24):
        with pytest.raises(ValueError, match='mask_patch_size'):
            SimMIMTask(encoder, mask_patch_size=cell)
    for size in ((32, 32), (64, 80)):
        with pytest.raises(ValueError, match='complete patches'):
            SimMIMTask(encoder, mask_patch_size=32)(torch.randn(1, 3, *size))
