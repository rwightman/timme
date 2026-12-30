from collections import OrderedDict
from contextlib import suppress

import pytest
import torch

import timme
from timme.arch import ImageClassifier, ImageEncoder, clean_state_dict
from timme.engine.config import DeviceConfig, ModelConfig
from timme.engine.device import DeviceEnv
from timme.engine.model import create_train_model, model_input_kwargs, resolve_input_config
from timme.task import LeJEPATask, NEPATask


def _cpu_env() -> DeviceEnv:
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


def test_create_train_model_can_target_classifier_or_encoder():
    device_env = _cpu_env()

    classifier, _ = create_train_model(
        ModelConfig(model='resnet18', num_classes=7),
        DeviceConfig(device='cpu'),
        device_env,
        target='classifier',
    )
    assert isinstance(classifier, ImageClassifier)
    assert classifier.num_classes == 7

    encoder, _ = create_train_model(
        ModelConfig(model='resnet18'),
        DeviceConfig(device='cpu'),
        device_env,
        target='encoder',
    )
    assert isinstance(encoder, ImageEncoder)
    assert not hasattr(encoder, 'head')


def test_lejepa_uses_bare_timme_encoder_for_train_and_eval():
    encoder = timme.create_encoder('vit_tiny_patch16_224', img_size=32)
    task = LeJEPATask(
        encoder,
        proj_dim=8,
        proj_hidden=16,
        proj_layers=1,
        num_slices=4,
        num_knots=5,
        verbose=False,
    )

    assert isinstance(task.trainable_module.model, ImageEncoder)

    output = task(torch.randn(2, 2, 3, 32, 32))
    assert output['loss'].ndim == 0
    assert output['output'].shape[0] == 4

    eval_task = task.get_eval_task(use_ema=False)
    eval_output = eval_task(torch.randn(2, 3, 32, 32), torch.tensor([0, 1]))
    assert eval_output['features'].shape[0] == 2


def test_nepa_uses_bare_timme_encoder_for_train_and_eval():
    encoder = timme.create_encoder('vit_tiny_patch16_224', img_size=32)
    task = NEPATask(encoder, shift=False, verbose=False)

    assert isinstance(task.trainable_module.model, ImageEncoder)
    assert task.trainable_module.encoder is encoder

    output = task(torch.randn(2, 3, 32, 32))
    assert output['loss'].ndim == 0
    assert output['output'].dim() == 3

    eval_task = task.get_eval_task(use_ema=False)
    eval_output = eval_task(torch.randn(2, 3, 32, 32), torch.tensor([0, 1]))
    assert eval_output['features'].shape[0] == 2


def test_ssl_compile_keeps_encoder_eval_path():
    if not hasattr(torch, 'compile'):
        pytest.skip('torch.compile is not available')

    encoder = timme.create_encoder('vit_tiny_patch16_224', img_size=32)
    task = LeJEPATask(
        encoder,
        proj_dim=8,
        proj_hidden=16,
        proj_layers=1,
        num_slices=4,
        num_knots=5,
        verbose=False,
    )

    task.compile(backend='eager')
    eval_task = task.get_eval_task(use_ema=False)
    eval_output = eval_task(torch.randn(2, 3, 32, 32), torch.tensor([0, 1]))
    assert eval_output['features'].shape[0] == 2


def test_clean_state_dict_strips_compile_and_ddp_wrappers():
    state_dict = OrderedDict([
        ('module._orig_mod.blocks.0._orig_mod.norm.weight', torch.ones(1)),
    ])
    normalized = clean_state_dict(state_dict)
    assert list(normalized) == ['blocks.0.norm.weight']


@pytest.mark.parametrize('prefix', ['model.', 'module._orig_mod.model.encoder.', 'trainable_module.model.encoder.'])
def test_eval_knn_checkpoint_keys_normalize_to_bare_encoder(tmp_path, prefix: str) -> None:
    kwargs = dict(img_size=32, depth=1, embed_dim=64, num_heads=4)
    encoder = timme.create_encoder('vit_tiny_patch16_224', **kwargs)
    sd = {prefix + k.replace('blocks.0.', 'blocks.0._orig_mod.'): v for k, v in encoder.state_dict().items()}
    sd['projector.0.weight'] = torch.zeros(1)
    sd['model.head.fc.weight'] = torch.zeros(1)
    path = tmp_path / 'encoder.pth'
    torch.save(sd, path)
    loaded = timme.create_encoder('vit_tiny_patch16_224', checkpoint_path=path, checkpoint_strict=True, **kwargs)
    torch.testing.assert_close(loaded.state_dict(), encoder.state_dict())


def test_lejepa_knn_eval_pools_cnn_feature_maps():
    encoder = timme.create_encoder('resnet18')
    task = LeJEPATask(
        encoder,
        proj_dim=8,
        proj_hidden=16,
        proj_layers=1,
        num_slices=4,
        num_knots=5,
        verbose=False,
    )
    eval_task = task.get_eval_task(use_ema=False)
    eval_output = eval_task(torch.randn(2, 3, 64, 64), torch.tensor([0, 1]))
    assert eval_output['features'].shape == (2, encoder.output_dim)


@pytest.mark.parametrize(('kwargs', 'size'), [
    (dict(img_size=32), (3, 32, 32)),
    (dict(input_size=(3, 32, 48), img_size=64), (3, 32, 48)),
    (dict(model_kwargs={'img_size': 48}), (3, 48, 48)),
    (dict(in_chans=1), (1, 224, 224)),
    (dict(model_kwargs={'img_size': 32, 'in_chans': 1}), (1, 32, 32)),
])
def test_ssl_encoder_matches_loader_size(kwargs: dict, size: tuple) -> None:
    encoder, data_config = create_train_model(
        ModelConfig(model='vit_tiny_patch16_224', **kwargs),
        DeviceConfig(device='cpu'),
        _cpu_env(),
        target='encoder',
    )
    assert data_config['input_size'] == size
    assert len(data_config['mean']) == len(data_config['std']) == size[0]
    assert encoder(torch.randn(1, *size)).shape[1] == 1 + size[1] * size[2] // 256


def test_spatial_override_preserves_pretrained_channels():
    model = torch.nn.Identity()
    model.pretrained_cfg = dict(input_size=(1, 32, 32), mean=(0.5,), std=(0.25,))
    cfg = ModelConfig(img_size=48)
    data_config = resolve_input_config(cfg, model, model_input_kwargs(cfg))
    assert data_config['input_size'] == (1, 48, 48)
