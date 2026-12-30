"""CPU tests for the training engine: schedulers, grad accumulation, checkpoint saver, task metadata."""

import csv
import os
from contextlib import suppress

import pytest
import torch
import torch.nn as nn

from timm import utils

from timme.engine import (
    TrainConfig,
    check_naflex_config,
    check_run_config,
    resolve_ema_dtype,
    resolve_end_epoch,
    resolve_resume_path,
    scheduled_epochs,
    setup_checkpoint_saver,
)
from timme.engine.config import EMAConfig, SchedulerConfig
from timme.engine.device import DeviceEnv
from timme.engine.optim import create_train_scheduler
from timme.engine.train import train_one_epoch
from timme.task import FeatureDistillationTask, LogitDistillationTask, TrainingTask
from timme.task.checkpoint_saver import CheckpointSaver


def _cpu_device_env(model_dtype=None):
    return DeviceEnv(
        device=torch.device('cpu'),
        world_size=1,
        rank=0,
        local_rank=0,
        distributed=False,
        amp_autocast=suppress,
        loss_scaler=None,
        model_dtype=model_dtype,
    )


class TinyFeatureModel(nn.Module):
    def __init__(self, in_chans=3, num_classes=3, hidden=5):
        super().__init__()
        self.num_classes = num_classes
        self.in_chans = in_chans
        self.num_features = hidden
        self.pretrained_cfg = {'mean': (0.5, 0.5, 0.5), 'std': (0.25, 0.25, 0.25)}
        self.stem = nn.Linear(in_chans, hidden)
        self.head = nn.Linear(hidden, num_classes)

    def forward_features(self, x):
        return self.stem(x.mean((2, 3)))

    def forward_head(self, x, pre_logits=False):
        return x if pre_logits else self.head(x)

    def forward(self, x):
        return self.forward_head(self.forward_features(x))


class SumTask(TrainingTask):
    """Loss is ``w * x.sum()`` so the per micro-batch gradient of ``w`` is the summed input."""

    def __init__(self):
        super().__init__(verbose=False)
        self.trainable_module = nn.Linear(1, 1, bias=False)
        nn.init.zeros_(self.trainable_module.weight)

    def get_trainable_module(self, ema: bool = False):
        return None if ema else self.trainable_module

    def forward(self, input, target):
        return {'loss': self.trainable_module.weight.sum() * input.sum()}


# --- Schedulers ---

@pytest.mark.parametrize('sched', ['cosine', 'step', 'wsd', 'rsqrt', 'constant'])
def test_scheduler_config_defaults_create(sched):
    cfg = SchedulerConfig(sched=sched, epochs=10, warmup_epochs=1)
    assert cfg.decay_epochs is None
    optimizer = torch.optim.SGD(nn.Linear(2, 2).parameters(), lr=0.1)
    scheduler, num_epochs = create_train_scheduler(optimizer, cfg, updates_per_epoch=10, device_env=_cpu_device_env())
    assert scheduler is not None
    assert num_epochs == 11  # warmup is always a prefix in timme
    if sched == 'step':
        assert scheduler.decay_t == 900  # 90 epoch default decay interval, stepped per update
    elif sched in ('wsd', 'rsqrt'):
        assert scheduler.decay_t == 20  # 0.2 of the 10 epoch schedule, stepped per update


def test_scheduler_wsd_decay_fn_passthrough():
    cfg = SchedulerConfig(sched='wsd', epochs=10, warmup_epochs=0, lr_decay_fn='linear', decay_epochs=0.5)
    optimizer = torch.optim.SGD(nn.Linear(2, 2).parameters(), lr=0.1)
    scheduler, _ = create_train_scheduler(optimizer, cfg, updates_per_epoch=4, device_env=_cpu_device_env())
    assert scheduler.decay_t == 20
    assert scheduler.decay_fn == 'linear'


def test_scheduler_plateau_rejected():
    optimizer = torch.optim.SGD(nn.Linear(2, 2).parameters(), lr=0.1)
    with pytest.raises(ValueError, match='plateau'):
        create_train_scheduler(optimizer, SchedulerConfig(sched='plateau'), 10, _cpu_device_env())


# --- Grad accumulation ---

@pytest.mark.parametrize('num_batches,accum_steps', [(13, 8), (22, 8), (8, 3), (6, 3), (5, 1)])
def test_grad_accum_remainder(num_batches, accum_steps):
    cfg = TrainConfig()
    cfg.loader.prefetcher = False
    cfg.model.grad_accum_steps = accum_steps
    cfg.misc.log_interval = 1000
    task = SumTask()
    optimizer = torch.optim.SGD(task.trainable_module.parameters(), lr=1.0)

    step_grads = []
    orig_step = optimizer.step

    def _step(*args, **kwargs):
        step_grads.append(task.trainable_module.weight.grad.item())
        return orig_step(*args, **kwargs)

    optimizer.step = _step

    class _Sched:
        updates = []

        def step_update(self, num_updates, metric=None):
            self.updates.append(num_updates)

    sched = _Sched()
    loader = [(torch.ones(2, 1), torch.zeros(2)) for _ in range(num_batches)]
    metrics = train_one_epoch(
        epoch=0,
        task=task,
        loader=loader,
        optimizer=optimizer,
        device_env=_cpu_device_env(),
        cfg=cfg,
        lr_scheduler=sched,
    )

    expected_updates = (num_batches + accum_steps - 1) // accum_steps
    assert sched.updates == list(range(1, expected_updates + 1))
    # Every update averages its micro-batches, each micro-batch contributes input.sum() == 2 to the gradient
    assert step_grads == pytest.approx([2.0] * expected_updates)
    # Logged loss is the unscaled per micro-batch loss, w is -2 * i after i updates w/ lr 1.0 so the loss is -4 * i
    assert metrics['loss'] == pytest.approx(
        sum(-4.0 * i for i in range(expected_updates) for _ in range(min(accum_steps, num_batches - i * accum_steps)))
        / num_batches
    )


# --- Checkpoint saver ---

def _make_saver(tmp_path, max_history=3, decreasing=False):
    model = nn.Linear(2, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    return CheckpointSaver(
        model,
        optimizer,
        checkpoint_dir=str(tmp_path),
        recovery_dir=str(tmp_path),
        max_history=max_history,
        decreasing=decreasing,
    )


def test_checkpoint_saver_metric_none(tmp_path):
    saver = _make_saver(tmp_path)
    assert saver.save_checkpoint(0, None) == (None, None)
    assert saver.save_checkpoint(1, None) == (None, None)
    # Ranked checkpoint goes ahead of unranked ones, mixing None and floats doesn't compare None
    assert saver.save_checkpoint(2, 0.5) == (0.5, 2)
    assert saver.save_checkpoint(3, None) == (0.5, 2)
    names = [os.path.basename(f) for f, _ in saver.checkpoint_files]
    # History full: the ranked checkpoint stays, the oldest unranked is evicted
    assert names == ['checkpoint-2.pth.tar', 'checkpoint-3.pth.tar', 'checkpoint-1.pth.tar']
    assert not os.path.exists(tmp_path / 'checkpoint-0.pth.tar')


def test_checkpoint_saver_state_round_trip(tmp_path):
    saver = _make_saver(tmp_path, max_history=2)
    for epoch, metric in enumerate([0.1, 0.5, 0.3]):
        saver.save_checkpoint(epoch, metric)
    assert saver.best_metric == 0.5 and saver.best_epoch == 1
    assert [m for _, m in saver.checkpoint_files] == [0.5, 0.3]

    # Resume in place from last, a fresh saver restores history and best tracking
    resumed = _make_saver(tmp_path, max_history=2)
    assert resumed.load_state_dict_from_checkpoint(str(tmp_path / 'last.pth.tar'))
    assert resumed.best_metric == 0.5 and resumed.best_epoch == 1
    assert resumed.checkpoint_files == saver.checkpoint_files

    # A worse epoch neither overwrites model_best nor survives in a full history
    best_mtime = os.path.getmtime(tmp_path / 'model_best.pth.tar')
    assert resumed.save_checkpoint(3, 0.2) == (0.5, 1)
    assert os.path.getmtime(tmp_path / 'model_best.pth.tar') == best_mtime
    assert not os.path.exists(tmp_path / 'checkpoint-3.pth.tar')


def test_setup_checkpoint_saver_restores_in_place(tmp_path):
    saver = _make_saver(tmp_path)
    saver.save_checkpoint(0, 1.0)
    cfg = TrainConfig()
    model = nn.Linear(2, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    restored = setup_checkpoint_saver(
        model, optimizer, cfg, str(tmp_path), _cpu_device_env(), resume_path=str(tmp_path / 'last.pth.tar'),
    )
    assert restored.best_metric == 1.0 and restored.best_epoch == 0

    other_dir = tmp_path / 'other'
    other_dir.mkdir()
    fresh = setup_checkpoint_saver(
        model, optimizer, cfg, str(other_dir), _cpu_device_env(), resume_path=str(tmp_path / 'last.pth.tar'),
    )
    assert fresh.best_metric is None and not fresh.checkpoint_files


def test_trim_summary_on_resume(tmp_path):
    filename = str(tmp_path / 'summary.csv')
    for epoch in range(3):
        utils.update_summary(epoch, {'loss': 1.0}, {'top1': 0.5}, filename=filename)
    utils.trim_summary(filename, 2)
    utils.update_summary(2, {'loss': 1.0}, {'top1': 0.5}, filename=filename)
    with open(filename, newline='') as f:
        rows = list(csv.reader(f))
    assert rows[0][0] == 'epoch'
    assert [r[0] for r in rows[1:]] == ['0', '1', '2']


# --- Task metadata / distillation ---

def test_task_apply_keeps_device_dtype_in_sync():
    task = SumTask().to(dtype=torch.float64)

    # moves that don't specify dtype must keep the current dtype
    for args, kwargs in [(('cpu',), {}), ((), {}), ((), {'memory_format': torch.channels_last})]:
        assert task.to(*args, **kwargs) is task
        assert task.dtype == next(task.parameters()).dtype == torch.float64

    # dtype-only move must keep the current device
    task.to('meta').to(torch.float32)
    assert task.device == next(task.parameters()).device == torch.device('meta')
    assert task.dtype == next(task.parameters()).dtype == torch.float32

    # conversions that bypass .to(), directly or via a parent module
    task.half()
    assert task.dtype == next(task.parameters()).dtype == torch.float16
    nn.Sequential(task).double()
    assert task.dtype == next(task.parameters()).dtype == torch.float64


@pytest.mark.parametrize('task_cls', [LogitDistillationTask, FeatureDistillationTask])
def test_distillation_train_keeps_teacher_in_eval(task_cls):
    teacher = TinyFeatureModel(hidden=6)
    teacher.stem = nn.Sequential(teacher.stem, nn.BatchNorm1d(6), nn.Dropout(0.5))
    task = task_cls(TinyFeatureModel(hidden=4), teacher, criterion=nn.CrossEntropyLoss(), verbose=False)
    for mode in (True, False, True):
        assert (task.train() if mode else task.eval()) is task
        assert all(module.training is mode for module in task.get_trainable_module().modules())
        assert all(not module.training for module in task.teacher.modules())


# --- Config validation ---

def test_naflex_config_rejects_incompatible_options():
    cfg = TrainConfig()
    cfg.naflex.naflex_loader = True
    check_naflex_config(cfg)
    cfg.loader.prefetcher = False
    with pytest.raises(ValueError, match='prefetcher'):
        check_naflex_config(cfg)
    cfg.loader.prefetcher = True
    cfg.device.channels_last = True
    with pytest.raises(ValueError, match='channels_last'):
        check_naflex_config(cfg)


def test_resolve_ema_dtype():
    assert resolve_ema_dtype(EMAConfig(), None) is None
    assert resolve_ema_dtype(EMAConfig(), torch.float32) is None
    assert resolve_ema_dtype(EMAConfig(), torch.bfloat16) is None
    assert resolve_ema_dtype(EMAConfig(model_ema_force_fp32=True), torch.bfloat16) == torch.float32
    assert resolve_ema_dtype(EMAConfig(), torch.float16) == torch.float32


def test_run_config_checks():
    cfg = TrainConfig()
    check_run_config(cfg)
    cfg.model.resume = 'auto'
    with pytest.raises(ValueError, match='experiment'):
        check_run_config(cfg)
    cfg.misc.experiment = 'exp'
    check_run_config(cfg)
    cfg.scheduler.stop_epoch = 0
    with pytest.raises(ValueError, match='stop_epoch'):
        check_run_config(cfg)
    cfg.scheduler.stop_epoch = None
    cfg.misc.save_epochs = (0,)
    with pytest.raises(ValueError, match='save_epochs'):
        check_run_config(cfg)


def test_resolve_resume_path_auto(tmp_path):
    cfg = TrainConfig()
    cfg.model.resume = 'auto'
    cfg.misc.output = str(tmp_path)
    cfg.misc.experiment = 'exp'
    assert resolve_resume_path(cfg) == ''  # nothing to resume, start a new run
    (tmp_path / 'exp').mkdir()
    (tmp_path / 'exp' / 'last.pth.tar').write_bytes(b'')
    assert resolve_resume_path(cfg) == str(tmp_path / 'exp' / 'last.pth.tar')
    cfg.model.resume = 'some/checkpoint.pth'
    assert resolve_resume_path(cfg) == 'some/checkpoint.pth'


def test_resolve_end_epoch():
    assert resolve_end_epoch(None, 0, 10) == 10
    assert resolve_end_epoch(4, 2, 10) == 4
    with pytest.raises(ValueError):
        resolve_end_epoch(11, 0, 10)
    with pytest.raises(ValueError):
        resolve_end_epoch(1, 2, 10)


def test_scheduled_epochs():
    assert scheduled_epochs(SchedulerConfig(epochs=100, warmup_epochs=5, cooldown_epochs=3)) == 108
    assert scheduled_epochs(SchedulerConfig(sched='wsd', epochs=43, decay_epochs=8, warmup_epochs=5)) == 48


def _cls_eval_dist_worker(rank, world_size, init_file, result_file):
    import torch.distributed as dist

    from timm.data.distributed_sampler import OrderedDistributedSampler
    from timme.engine import validate, validate_with_task
    from timme.task.eval_task import ClassificationEvalTask, MultiLabelEvalTask

    dist.init_process_group('gloo', init_method=f'file://{init_file}', rank=rank, world_size=world_size)
    try:
        eval_task = ClassificationEvalTask(nn.Identity(), topk=(1, 2))
        if rank == 0:
            # 2 samples, both top-1 correct
            logits = torch.tensor([[5.0, 0.0, 0.0], [0.0, 5.0, 0.0]])
            targets = torch.tensor([0, 1])
        else:
            # 4 samples, none top-1 correct, 2 top-2 correct
            logits = torch.tensor([
                [5.0, 2.0, 0.0],
                [5.0, 2.0, 0.0],
                [5.0, 0.0, 2.0],
                [5.0, 0.0, 2.0],
            ])
            targets = torch.tensor([1, 1, 1, 1])
        eval_task(logits, targets)
        metrics = eval_task.compute_metrics()

        # The empty rank starts with a Python scalar even when the other rank has accumulated FP32 loss.
        eval_task.reset()
        logits, targets = torch.eye(2), torch.arange(2)
        default_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.float64)
        try:
            if rank == 0:
                eval_task(logits, targets)
            uneven = eval_task.compute_metrics()
            assert uneven['eval_samples'] == 2
            assert uneven['loss'] == pytest.approx(nn.functional.cross_entropy(logits, targets))
        finally:
            torch.set_default_dtype(default_dtype)

        # Rank 1's final batch contains only the padded (correct) example.
        logits = torch.eye(3)[[0, 1, 1, 2, 2]]
        targets = torch.zeros(5, dtype=torch.long)
        env = _cpu_device_env()
        env.distributed, env.rank, env.world_size = True, rank, world_size
        for multi in (False, True):
            labels = nn.functional.one_hot(targets, num_classes=3).float() if multi else targets
            dataset = torch.utils.data.TensorDataset(logits, labels)
            loader = torch.utils.data.DataLoader(dataset, batch_size=2, sampler=OrderedDistributedSampler(dataset))
            if multi:
                task = MultiLabelEvalTask(nn.Identity())
            else:
                task = ClassificationEvalTask(nn.Identity(), store_predictions='logits')
            result = validate_with_task(task, loader, env, TrainConfig())
            assert result['eval_samples'] == 5
            if multi:
                assert result['loss'] == pytest.approx(nn.functional.binary_cross_entropy_with_logits(logits, labels))
            else:
                assert result['top1'] == 20.
                assert result['top5'] == 100.
                assert result['loss'] == pytest.approx(nn.functional.cross_entropy(logits, labels))
                assert len(task.get_predictions()[0]) == loader.sampler.num_valid_samples
                legacy = validate(nn.Identity(), loader, nn.CrossEntropyLoss(), env, TrainConfig())
                for key in ('loss', 'top1', 'top5'):
                    assert legacy[key] == pytest.approx(result[key])
        if rank == 0:
            torch.save(metrics, result_file)
    finally:
        dist.destroy_process_group()


def test_classification_eval_task_reduces_across_ranks(tmp_path):
    import torch.multiprocessing as mp

    result_file = str(tmp_path / 'cls_eval_result.pt')
    mp.spawn(
        _cls_eval_dist_worker,
        args=(2, str(tmp_path / 'init'), result_file),
        nprocs=2,
        join=True,
    )
    metrics = torch.load(result_file)
    assert metrics['eval_samples'] == 6.0
    assert metrics['acc1'] == pytest.approx(100.0 * 2.0 / 6.0)
    assert metrics['acc2'] == pytest.approx(100.0 * 4.0 / 6.0)
