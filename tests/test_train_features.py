"""CPU tests for training features: loss selection, multi-label tasks / eval, scheduled resolution loaders."""

import os
from contextlib import suppress

import pytest
import torch
import torch.nn as nn

from timm.loss import (
    AsymmetricLossMultiLabel,
    BinaryCrossEntropy,
    JsdCrossEntropy,
    LabelSmoothingCrossEntropy,
    SoftTargetCrossEntropy,
)
from timm.task.evaluator import MultiLabelClassificationEvaluator

from timme.engine import (
    TrainConfig,
    check_task_config,
    create_train_loss,
    create_train_optimizer,
    is_multi_label,
    resolve_eval_metric,
    resolve_smoothing,
    set_loader_epoch,
)
from timme.engine.device import DeviceEnv
from timme.engine.train import train_one_epoch
from timme.task import ClassificationTask, MultiLabelClassificationTask, MultiLabelEvalTask, TrainingTask


def _cpu_device_env():
    return DeviceEnv(
        device=torch.device('cpu'),
        world_size=1,
        rank=0,
        local_rank=0,
        distributed=False,
        amp_autocast=suppress,
        loss_scaler=None,
        model_dtype=None,
    )


def _legacy_loss(cfg):
    """The train_cls loss selection before create_classification_loss, for backward compatibility checks."""
    mixup_active = cfg.mixup.mixup > 0 or cfg.mixup.cutmix > 0 or cfg.mixup.cutmix_minmax is not None
    smoothing = 0.1 if cfg.mixup.smoothing is None else cfg.mixup.smoothing
    if cfg.loss.jsd_loss:
        return JsdCrossEntropy(num_splits=cfg.augment.aug_splits, smoothing=smoothing)
    if mixup_active:
        if cfg.loss.bce_loss:
            return BinaryCrossEntropy(
                target_threshold=cfg.loss.bce_target_thresh,
                sum_classes=cfg.loss.bce_sum,
                pos_weight=cfg.loss.bce_pos_weight,
            )
        return SoftTargetCrossEntropy()
    if smoothing:
        if cfg.loss.bce_loss:
            return BinaryCrossEntropy(
                smoothing=smoothing,
                target_threshold=cfg.loss.bce_target_thresh,
                sum_classes=cfg.loss.bce_sum,
                pos_weight=cfg.loss.bce_pos_weight,
            )
        return LabelSmoothingCrossEntropy(smoothing=smoothing)
    return nn.CrossEntropyLoss()


def _cfg(**overrides):
    cfg = TrainConfig()
    for path, value in overrides.items():
        group, name = path.split('__')
        setattr(getattr(cfg, group), name, value)
    return cfg


# --- Loss selection ---

@pytest.mark.parametrize('overrides', [
    {},
    {'mixup__smoothing': 0.0},
    {'mixup__smoothing': 0.2},
    {'mixup__mixup': 0.8},
    {'mixup__cutmix': 1.0, 'loss__bce_loss': True},
    {'loss__bce_loss': True},
    {'loss__bce_loss': True, 'loss__bce_target_thresh': 0.2, 'loss__bce_sum': True, 'loss__bce_pos_weight': 2.0},
    {'loss__jsd_loss': True, 'augment__aug_splits': 3},
])
def test_loss_matches_legacy_selection(overrides):
    cfg = _cfg(**overrides)
    torch.manual_seed(0)
    logits = torch.randn(6, 5)
    target = torch.randint(0, 5, (6,))
    if cfg.mixup.mixup or cfg.mixup.cutmix:
        target = torch.softmax(torch.randn(6, 5), dim=-1)
    if cfg.loss.jsd_loss:
        logits = torch.randn(6 * 3 // 3 * 3, 5)[:6]
        target = target[:2]
    legacy, loss = _legacy_loss(cfg), create_train_loss(cfg, num_classes=5)
    assert type(loss) is type(legacy)
    assert torch.allclose(loss(logits, target), legacy(logits, target))


def test_loss_type_selection_and_deprecation_conflicts():
    assert isinstance(create_train_loss(_cfg(loss__loss='bce'), 5), BinaryCrossEntropy)
    assert isinstance(create_train_loss(_cfg(loss__loss='ce', mixup__smoothing=0.), 5), nn.CrossEntropyLoss)
    with pytest.raises(ValueError, match='conflicts'):
        create_train_loss(_cfg(loss__loss='ce', loss__bce_loss=True), 5)
    with pytest.raises(ValueError, match='conflicts'):
        create_train_loss(_cfg(loss__bce_pos_weight=2.0, loss__loss_pos_weight='3.0'), 5)
    with pytest.raises(ValueError, match='class_stats'):
        create_train_loss(_cfg(misc__task='multilabel', model__num_classes=5, loss__loss='db'), 5)


def test_loss_class_weights(tmp_path):
    cfg = _cfg(loss__loss='bce', loss__loss_class_weight='1,2,3')
    loss = create_train_loss(cfg, num_classes=3)
    assert isinstance(loss, BinaryCrossEntropy)
    with pytest.raises(ValueError, match='entries'):
        create_train_loss(cfg, num_classes=5)


# --- Task config ---

def test_task_defaults():
    cfg = TrainConfig()
    assert not is_multi_label(cfg)
    assert resolve_smoothing(cfg) == 0.1
    assert resolve_eval_metric(cfg) == 'top1'
    cfg.misc.task = 'multilabel'
    cfg.model.num_classes = 4
    assert is_multi_label(cfg)
    assert resolve_smoothing(cfg) == 0.
    assert resolve_eval_metric(cfg) == 'map'
    check_task_config(cfg)
    assert isinstance(create_train_loss(cfg, 4), BinaryCrossEntropy)
    cfg.loss.loss = 'asl'
    assert isinstance(create_train_loss(cfg, 4), AsymmetricLossMultiLabel)


@pytest.mark.parametrize('overrides, match', [
    ({'misc__task': 'segmentation'}, 'misc.task'),
    ({'misc__task': 'multilabel'}, 'num_classes'),
    ({'misc__task': 'multilabel', 'model__num_classes': 4, 'distillation__kd_model_name': 'resnet50'}, 'distill'),
    ({'misc__task': 'multilabel', 'model__num_classes': 4, 'misc__multilabel_threshold': 1.0}, 'threshold'),
    ({'data__target_format': 'multihot'}, 'multihot'),
    ({'loss__loss': 'zlpr'}, 'multi'),
])
def test_task_config_rejects(overrides, match):
    with pytest.raises(ValueError, match=match):
        check_task_config(_cfg(**overrides))


# --- Multi-label task / eval ---

def test_classification_task_criterion_kwargs():
    task = ClassificationTask(nn.Linear(4, 3), criterion_kwargs=dict(smoothing=0.1), verbose=False)
    assert isinstance(task.criterion, LabelSmoothingCrossEntropy)
    with pytest.raises(ValueError, match='either'):
        ClassificationTask(nn.Linear(4, 3), nn.CrossEntropyLoss(), criterion_kwargs=dict(smoothing=0.1))


def test_multilabel_task_and_eval():
    torch.manual_seed(0)
    model = nn.Linear(4, 3)
    task = MultiLabelClassificationTask(model, threshold=0.4, verbose=False)
    assert isinstance(task.criterion, BinaryCrossEntropy)
    input = torch.randn(10, 4)
    target = (torch.rand(10, 3) > 0.5).float()
    result = task(input, target)
    assert result['output'].shape == (10, 3)
    result['loss'].backward()
    with pytest.raises(ValueError, match='dense'):
        task(input, torch.randint(0, 3, (10,)))

    eval_task = task.get_eval_task(use_ema=False)
    assert isinstance(eval_task, MultiLabelEvalTask)
    eval_task.reset()
    for i in range(0, 10, 4):
        eval_task(input[i:i + 4], target[i:i + 4])
    metrics = eval_task.compute_metrics()

    reference = MultiLabelClassificationEvaluator(threshold=0.4)
    with torch.no_grad():
        reference.update(model(input), target)
    expected = reference.compute()
    for name in ('loss', 'map', 'micro_f1', 'macro_f1', 'sample_f1'):
        assert metrics[name] == pytest.approx(expected[name])
    assert metrics['eval_samples'] == 10


# --- Loaders ---

class _Recorder:
    def __init__(self):
        self.epochs = []

    def set_epoch(self, epoch):
        self.epochs.append(epoch)


class _Loader:
    def __init__(self, dataset=None, batch_sampler=None, sampler=None):
        self.dataset = dataset or object()
        self.batch_sampler = batch_sampler or object()
        self.sampler = sampler or object()


def test_set_loader_epoch():
    dataset, batch_sampler, sampler = _Recorder(), _Recorder(), _Recorder()
    set_loader_epoch(_Loader(dataset, batch_sampler, sampler), 3)
    assert dataset.epochs == [3] and batch_sampler.epochs == [3] and sampler.epochs == []
    set_loader_epoch(_Loader(sampler=sampler), 4)  # non-distributed samplers with set_epoch get it too
    assert sampler.epochs == [4]
    set_loader_epoch(_Loader(), 5)  # nothing to set


@pytest.fixture
def image_folder(tmp_path):
    from PIL import Image

    gen = torch.Generator().manual_seed(0)
    for c in range(2):
        os.makedirs(tmp_path / 'train' / f'c{c}')
        for i in range(16):
            pixels = (torch.rand(24, 24, 3, generator=gen) * 255).to(torch.uint8).numpy()
            Image.fromarray(pixels).save(tmp_path / 'train' / f'c{c}' / f'{i}.png')
    return str(tmp_path)


def test_scheduled_resolution_loader(image_folder):
    from timme.engine import create_train_loader

    cfg = TrainConfig()
    cfg.data.path = image_folder
    cfg.loader.prefetcher = False
    cfg.loader.workers = 0
    cfg.loader.batch_size = 4
    cfg.loader.train_img_sizes = (16, 24)
    cfg.loader.train_batch_sizes = (8, 4)
    cfg.loader.train_size_schedule = 'progressive'
    cfg.scheduler.epochs = 4
    data_config = {
        'input_size': (3, 24, 24), 'mean': (0.5,) * 3, 'std': (0.5,) * 3, 'interpolation': 'bilinear',
        'crop_pct': 1.0,
    }
    loader, _, _ = create_train_loader(cfg, data_config, _cpu_device_env(), num_classes=2)
    sampler = loader.batch_sampler
    assert hasattr(sampler, 'set_epoch')
    assert 4 <= sampler.average_batch_size <= 8
    set_loader_epoch(loader, 0)
    sizes = {tuple(x.shape[-2:]): x.shape[0] for x, _ in loader}
    assert set(sizes) <= {(16, 16), (24, 24)}
    for (h, _), batch_size in sizes.items():
        assert batch_size <= (8 if h == 16 else 4)


@pytest.mark.parametrize('target_format, target, expected', [
    (None, [0, 2], [1., 0., 1.]),
    ('multihot', [0., 1., 1.], [0., 1., 1.]),
])
def test_multilabel_dataset_targets(monkeypatch, target_format, target, expected):
    import timme.engine.data as engine_data

    calls = []
    monkeypatch.setattr(engine_data, 'create_dataset', lambda *args, **kwargs: calls.append(kwargs))
    cfg = TrainConfig()
    cfg.data.path = '/data'
    cfg.data.target_format = target_format
    cfg.misc.task = 'multilabel'
    cfg.model.num_classes = 3
    engine_data.create_train_dataset(cfg, {'input_size': (3, 24, 24)})
    engine_data.create_eval_dataset(cfg, {'input_size': (3, 24, 24)})
    for kwargs in calls:
        assert kwargs['target_format'] == target_format
        assert kwargs['target_transform'](target).tolist() == expected
    cfg.misc.task = 'classification'
    cfg.data.target_format = None
    engine_data.create_train_dataset(cfg, {'input_size': (3, 24, 24)})
    assert calls[-1]['target_transform'] is None


class _SumTask(TrainingTask):
    def __init__(self):
        super().__init__(verbose=False)
        self.trainable_module = nn.Linear(1, 1, bias=False)
        nn.init.zeros_(self.trainable_module.weight)

    def get_trainable_module(self, ema: bool = False):
        return None if ema else self.trainable_module

    def forward(self, input, target):
        return {'loss': self.trainable_module.weight.sum() * input.mean()}


@pytest.mark.parametrize('mode, expected', [('none', [1., 1.]), ('linear', [2., 0.5]), ('sqrt', [2 ** .5, .5 ** .5])])
def test_variable_batch_loss_scale(mode, expected):
    cfg = TrainConfig()
    cfg.loader.prefetcher = False
    cfg.loader.variable_batch_loss_scale = mode
    cfg.misc.log_interval = 1000
    task = _SumTask()
    optimizer = torch.optim.SGD(task.trainable_module.parameters(), lr=0.)
    grads = []
    orig_step = optimizer.step

    def _step(*args, **kwargs):
        grads.append(task.trainable_module.weight.grad.item())
        return orig_step(*args, **kwargs)

    optimizer.step = _step
    loader = [(torch.ones(8, 1), torch.zeros(8)), (torch.ones(2, 1), torch.zeros(2))]
    train_one_epoch(0, task, loader, optimizer, _cpu_device_env(), cfg, batch_size_reference=4.)
    assert grads == pytest.approx(expected)


def test_opt_foreach_passthrough():
    cfg = TrainConfig()
    cfg.optimizer.opt = 'adamw'
    cfg.optimizer.opt_foreach = False
    optimizer = create_train_optimizer(nn.Linear(2, 2), cfg.optimizer, _cpu_device_env(), batch_size=8)
    assert optimizer.defaults['foreach'] is False


@pytest.mark.parametrize('ssl', [False, True])
def test_train_checkpoint_ranking(image_folder, tmp_path, ssl):
    import csv

    from timme.apps.train_cls import train_cls
    from timme.apps.train_ssl import train_ssl

    cfg = TrainConfig()
    cfg.device.device = 'cpu'
    cfg.model.model = 'vit_tiny_patch16_224'
    cfg.model.model_kwargs = dict(depth=1, embed_dim=32, num_heads=2)
    cfg.model.num_classes = 2
    cfg.model.img_size = 32
    cfg.scheduler.epochs = 2
    cfg.scheduler.warmup_epochs = 0
    cfg.loader.batch_size = 16
    cfg.loader.workers = 0
    cfg.loader.prefetcher = False
    cfg.data.path = image_folder
    cfg.misc.output = str(tmp_path)
    cfg.misc.experiment = 'ranking'
    if ssl:
        cfg.ssl.ssl_method = 'nepa'
        cfg.ssl.ssl_eval_metric = 'knn'
        cfg.ssl.eval_data.probe.split = 'train'
        cfg.ssl.ssl_eval_interval = 1
        cfg.misc.val_interval = 2
        best = train_ssl(cfg)
    else:
        cfg.data.val.split = ''
        best = train_cls(cfg)

    with open(tmp_path / 'ranking' / 'summary.csv') as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
    if ssl:
        assert best == max(float(row['eval_knn_acc']) for row in rows)
    else:
        assert best == min(float(row['train_loss']) for row in rows)
