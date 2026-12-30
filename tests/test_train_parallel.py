"""Native trainer compilation, FSDP2, and portable checkpoint tests."""

from contextlib import suppress
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

import timme
from timme.engine import (
    DeviceConfig,
    DeviceEnv,
    TrainConfig,
    prepare_training,
    setup_checkpoint_saver,
    setup_device,
    train_one_epoch,
)
from timme.task import ClassificationTask, IBOTTask, NEPATask


def _env(rank: int = 0, distributed: bool = False) -> DeviceEnv:
    return DeviceEnv(
        device=torch.device('cuda', rank) if distributed else torch.device('cpu'),
        world_size=2 if distributed else 1,
        rank=rank,
        local_rank=rank,
        distributed=distributed,
        amp_autocast=suppress,
        loss_scaler=None,
        model_dtype=torch.bfloat16 if distributed else None,
    )


@pytest.mark.parametrize('strategy', ['task', 'model', 'blocks'])
def test_compile_strategy(strategy: str) -> None:
    cfg = TrainConfig()
    cfg.model.torchcompile = 'eager'
    cfg.model.torchcompile_strategy = strategy
    model = timme.create_model('vit_tiny_patch16_224', depth=1, img_size=32, num_classes=4)
    task = ClassificationTask(model)
    keys = list(model.state_dict())
    optimizer, _ = prepare_training(task, cfg, _env(), batch_size=2)
    task(torch.randn(2, 3, 32, 32), torch.tensor([0, 1]))['loss'].backward()
    optimizer.step()
    assert list(task.get_checkpoint_state()['state_dict']) == keys
    assert (model.encoder.blocks[0]._compiled_call_impl is not None) == (strategy == 'blocks')
    assert (model._compiled_call_impl is not None) == (strategy == 'model')


def test_parallel_config_errors() -> None:
    with pytest.raises(ValueError, match='AMP off'):
        setup_device(DeviceConfig(fsdp=True, fsdp_dtype='bfloat16', amp=True))
    with pytest.raises(ValueError, match='requires device.fsdp'):
        setup_device(DeviceConfig(fsdp_dtype='bfloat16'))

    task = ClassificationTask(torch.nn.Linear(2, 2))
    cfg = TrainConfig()
    cfg.device.fsdp = True
    with pytest.raises(ValueError, match='torchrun'):
        prepare_training(task, cfg, _env(), batch_size=2)
    with pytest.raises(ValueError, match='encoder with blocks'):
        task.compile_blocks()


def _fsdp_worker(rank: int, directory: Path) -> None:
    from torch.distributed.fsdp import FSDPModule

    torch.cuda.set_device(rank)
    dist.init_process_group('nccl', init_method=(directory / 'init').as_uri(), rank=rank, world_size=2)
    try:
        env = _env(rank, distributed=True)
        cfg = TrainConfig()
        cfg.device.fsdp = True
        cfg.device.model_dtype = 'bfloat16'
        cfg.model.torchcompile = 'eager'
        cfg.model.grad_accum_steps = 2
        cfg.optimizer.clip_grad = 1.
        torch.manual_seed(11 + rank)

        def make_task() -> IBOTTask:
            encoder = timme.create_encoder(
                'vit_tiny_patch16_224', img_size=32, depth=1, embed_dim=64, num_heads=4, mask_token=True,
            ).to(device=env.device, dtype=env.model_dtype)
            encoder.set_grad_checkpointing()
            return IBOTTask(encoder, hidden_dim=32, out_dim=32, device=env.device, dtype=env.model_dtype)

        task = make_task()
        optimizer, _ = prepare_training(task, cfg, env, batch_size=2)
        for root in (task.trainable_module, task.trainable_module_ema.module):
            assert isinstance(root, FSDPModule)
            assert isinstance(root.model.blocks[0], FSDPModule)
            assert root.model.blocks[0]._compiled_call_impl is not None
        batch = {
            'global': torch.randn(2, 2, 3, 32, 32, device=env.device, dtype=env.model_dtype),
            'global_mask': torch.rand(2, 2, 4, device=env.device) < 0.5,
        }
        loader = [(batch, None)] * 2
        train_one_epoch(0, task, loader, optimizer, env, cfg)
        for group in optimizer.param_groups:
            group['initial_lr'] = group['lr']
        saver = setup_checkpoint_saver(task, optimizer, cfg, str(directory), env)
        saver.save_checkpoint(0)
        saver.save_milestone(1)
        dist.barrier()

        restored = make_task()
        opt, epoch = prepare_training(restored, cfg, env, batch_size=2, resume_path=str(directory / 'last.pth.tar'))
        assert epoch == 1
        torch.testing.assert_close(restored.centers, task.centers)
        for p, q in zip(task.parameters(), restored.parameters()):
            torch.testing.assert_close(p.to_local(), q.to_local())
        for p, q in zip(task.trainable_module.parameters(), restored.trainable_module.parameters()):
            torch.testing.assert_close(optimizer.state[p]['exp_avg'].to_local(), opt.state[q]['exp_avg'].to_local())
        train_one_epoch(epoch, restored, loader, opt, env, cfg)

        # Native mixed precision must cast the fixed K bias with Q/V and gather the root for k-NN.
        encoder = timme.create_encoder(
            'vit_large_patch16_dinov3_qkvb', depth=2, embed_dim=64, num_heads=4, qk_norm=True, img_size=32,
        ).to(env.device)
        nepa = NEPATask(encoder, device=env.device, eval_layer=0, eval_norm='next')
        nepa.prepare_fsdp(param_dtype=torch.bfloat16)
        images = torch.randn(2, 3, 32, 32, device=env.device)
        nepa(images)['loss'].backward()
        with nepa.evaluation() as (eval_task, dtype):
            assert dtype == torch.bfloat16
            features = eval_task(images.to(dtype), torch.arange(2, device=env.device))['features']
            assert features.isfinite().all()
        assert hasattr(encoder.blocks[1].norm1.weight, 'to_local')
        nepa.train()
        nepa(images)['loss'].backward()
    finally:
        dist.destroy_process_group()


def test_fsdp_blocks_ema_resume(tmp_path: Path) -> None:
    if torch.cuda.device_count() < 2 or not dist.is_nccl_available() or not torch.cuda.is_bf16_supported():
        pytest.skip('requires two BF16 CUDA devices and NCCL')
    if not hasattr(pytest.importorskip('torch.distributed.fsdp'), 'fully_shard'):
        pytest.skip('requires FSDP2')
    mp.spawn(_fsdp_worker, args=(tmp_path,), nprocs=2)
    checkpoint = torch.load(tmp_path / 'last.pth.tar', map_location='cpu', weights_only=True)
    for key in ('state_dict', 'state_dict_ema'):
        assert all(type(v) is torch.Tensor for v in checkpoint[key].values())
