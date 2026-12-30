import os
import sys
import tempfile

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from timm.data.distributed_sampler import OrderedDistributedSampler

import timme
from timme.apps import eval_knn
from timme.apps.eval_knn import extract_features, parser as eval_knn_parser
from timme.data import MultiCropCollator, MultiCropTransform, patchify_image
from timme.engine.config import TrainConfig
from timme.engine.data import resolve_local_crop_size
from timme.engine.device import DeviceEnv, input_batch_size, input_channels_last, input_to_device
from timme.engine.validate import validate_knn
from timme.task import LeJEPATask, NEPATask
from timme.task.eval_task import FeatureEvalModel, SSLEvalTask, knn_correct_counts, pool_features
from timme.task.lejepa import SIGReg
from timme.task.nepa import NEPAFeatureModel, forward_embeddings, patchify, prediction_loss


def _lejepa(encoder, **kwargs):
    return LeJEPATask(
        encoder,
        proj_dim=8,
        proj_hidden=16,
        proj_layers=1,
        num_slices=4,
        num_knots=5,
        verbose=False,
        **kwargs,
    )


# --- SIGReg


def test_sigreg_seeded_directions_match_and_advance():
    proj = torch.randn(2, 64, 16)
    a, b = SIGReg(num_slices=8, seed=3), SIGReg(num_slices=8, seed=3)
    loss_a0, loss_b0 = a(proj), b(proj)
    assert torch.equal(loss_a0, loss_b0)
    # Directions advance with the step, so the next call tests different slices
    assert not torch.equal(a(proj), loss_a0)
    assert a.step == 2


def test_sigreg_float32_under_autocast():
    sigreg = SIGReg(num_slices=8)
    proj = torch.randn(2, 64, 16, dtype=torch.bfloat16, requires_grad=True)
    with torch.autocast(device_type='cpu', dtype=torch.bfloat16):
        loss = sigreg(proj)
    assert loss.dtype == torch.float32
    loss.backward()
    assert proj.grad is not None


def test_sigreg_separates_gaussian_from_non_gaussian():
    torch.manual_seed(0)
    sigreg = SIGReg(num_slices=64)
    gaussian = sigreg(torch.randn(1, 2048, 32))
    collapsed = sigreg(torch.randn(1, 2048, 1).expand(1, 2048, 32) * 0.1)
    assert collapsed > 10 * gaussian


def _sigreg_dist_worker(rank, world_size, init_file, proj, ref_loss, ref_grad, result_file):
    dist.init_process_group('gloo', init_method=f'file://{init_file}', rank=rank, world_size=world_size)
    try:
        local = proj.chunk(world_size, dim=1)[rank].clone().requires_grad_(True)
        loss = SIGReg(num_slices=16, seed=7)(local)
        loss.backward()
        # DDP averages parameter gradients, mimic it for the input gradient of each shard
        grad = local.grad / world_size
        grads = [torch.zeros_like(grad) for _ in range(world_size)]
        dist.all_gather(grads, grad)
        ok = torch.allclose(loss, ref_loss, rtol=1e-4, atol=1e-6)
        ok = ok and torch.allclose(torch.cat(grads, dim=1), ref_grad, rtol=1e-3, atol=1e-7)
        if rank == 0:
            torch.save({'ok': bool(ok), 'loss': loss.item(), 'ref': ref_loss.item()}, result_file)
    finally:
        dist.destroy_process_group()


def test_sigreg_distributed_matches_global_batch():
    torch.manual_seed(0)
    proj = torch.randn(2, 64, 12)
    full = proj.clone().requires_grad_(True)
    ref_loss = SIGReg(num_slices=16, seed=7, distributed=False)(full)
    ref_loss.backward()

    with tempfile.TemporaryDirectory() as tmp:
        init_file = os.path.join(tmp, 'init')
        result_file = os.path.join(tmp, 'result.pt')
        mp.spawn(
            _sigreg_dist_worker,
            args=(2, init_file, proj, ref_loss.detach(), full.grad, result_file),
            nprocs=2,
            join=True,
        )
        result = torch.load(result_file)
    assert result['ok'], result


# --- LeJEPA


def test_lejepa_resume_restores_next_sigreg_draw():
    def create_task():
        encoder = timme.create_encoder('vit_tiny_patch16_224', img_size=32, depth=1)
        return _lejepa(encoder, seed=7)

    task = create_task()
    x = torch.randn(3, 2, 3, 32, 32)
    task(x)
    task(x)
    checkpoint = task.get_checkpoint_state()
    resumed = create_task()
    resumed.load_checkpoint_state(**checkpoint)
    assert resumed.sigreg.step == 2
    resumed.load_task_state(None, ema=True)
    expected = task(x)['loss']
    actual = resumed(x)['loss']
    torch.testing.assert_close(actual, expected)
    expected.backward()
    actual.backward()
    torch.testing.assert_close(
        task.trainable_module.projector[0].weight.grad,
        resumed.trainable_module.projector[0].weight.grad,
    )
    resumed.load_checkpoint_state(checkpoint['state_dict'])  # Older checkpoints omit task state.
    assert resumed.sigreg.step == 0


def test_lejepa_requires_two_views_including_a_global_view():
    task = _lejepa(timme.create_encoder('vit_tiny_patch16_224', img_size=32, depth=1))
    x = torch.randn(2, 1, 3, 32, 32)
    with pytest.raises(ValueError, match='at least two views'):
        task(x)
    with pytest.raises(ValueError, match='global view'):
        task({'global': x[:, :0], 'local': x.expand(-1, 2, -1, -1, -1)})
    assert torch.isfinite(task({'global': x, 'local': x.flip(-1)})['loss'])


def test_lejepa_multicrop_centers_on_global_views():
    encoder = timme.create_encoder('vit_tiny_patch16_224', img_size=32, dynamic_img_size=True)
    task = _lejepa(encoder)
    x = {'global': torch.randn(3, 2, 3, 32, 32), 'local': torch.randn(3, 4, 3, 16, 16)}
    embeddings, projections = task.trainable_module(x)
    assert embeddings.shape == (3 * 6, encoder.output_dim)
    assert projections.shape == (6, 3, 8)

    out = task(x)
    # Same module in train mode, projector BN uses batch stats so a recompute is deterministic
    _, projections = task.trainable_module(x)
    expected = (projections[:2].mean(dim=0, keepdim=True) - projections).square().mean()
    assert torch.allclose(out['inv_loss'], expected, atol=1e-6)


def test_lejepa_view_order_matches_stacked_input():
    encoder = timme.create_encoder('resnet18')
    task = _lejepa(encoder).eval()
    x = torch.randn(2, 3, 3, 32, 32)
    embeddings, projections = task.trainable_module(x)
    # projections[v, b] comes from image b, view v
    single = task.trainable_module.projector(
        pool_features(encoder(x[1, 2:3]), encoder, '')
    )
    assert torch.allclose(projections[2, 1], single[0], atol=1e-5)


def test_lejepa_eval_pools_the_trained_embedding():
    encoder = timme.create_encoder('vit_tiny_patch16_224', img_size=32)
    assert encoder.traits.default_pool_type == 'token'
    task = _lejepa(encoder).eval()
    x = torch.randn(2, 1, 3, 32, 32)
    embeddings, _ = task.trainable_module(x)
    eval_task = task.get_eval_task(use_ema=False)
    features = eval_task(x[:, 0], torch.tensor([0, 1]))['features']
    assert torch.allclose(features, torch.nn.functional.normalize(embeddings, dim=1), atol=1e-5)


def test_lejepa_sync_bn_converts_projector_only():
    encoder = timme.create_encoder('resnet18')
    task = _lejepa(encoder, sync_bn=True)
    assert any(isinstance(m, torch.nn.SyncBatchNorm) for m in task.trainable_module.projector.modules())
    assert not any(isinstance(m, torch.nn.SyncBatchNorm) for m in encoder.modules())


# --- multi-crop data / device helpers


def test_multicrop_transform_and_collator():
    def g_t(img):
        return torch.zeros(3, 32, 32)

    def l_t(img):
        return torch.zeros(3, 16, 16)

    transform = MultiCropTransform([g_t] * 2, [l_t] * 5)
    batch = [(transform(None), i) for i in range(4)]
    images, targets = MultiCropCollator()(batch)
    assert images['global'].shape == (4, 2, 3, 32, 32)
    assert images['local'].shape == (4, 5, 3, 16, 16)
    assert targets.tolist() == [0, 1, 2, 3]

    images, _ = MultiCropCollator()([(MultiCropTransform([g_t])(None), 0)])
    assert set(images) == {'global'}


def test_resolve_local_crop_size():
    assert resolve_local_crop_size(224, patch_size=16) == 96
    assert resolve_local_crop_size(224, patch_size=14) == 98
    assert resolve_local_crop_size(224, local_crop_size=112, patch_size=16) == 112
    assert resolve_local_crop_size(224) == 96


def test_input_helpers_handle_dict_and_view_batches():
    batch = {'global': torch.randn(2, 3, 3, 8, 8, dtype=torch.float64), 'mask': torch.ones(2, 4, dtype=torch.bool)}
    moved = input_to_device(batch, torch.device('cpu'), torch.float32)
    assert moved['global'].dtype == torch.float32
    assert moved['mask'].dtype == torch.bool
    assert input_batch_size(moved) == 2

    cl = input_channels_last(moved)
    assert torch.equal(cl['global'], moved['global'])
    assert cl['global'].flatten(0, 1).is_contiguous(memory_format=torch.channels_last)


# --- NEPA


def test_nepa_ema_updates_each_parameter_once():
    encoder = timme.create_encoder('vit_tiny_patch16_224', img_size=32, depth=1)
    task = NEPATask(encoder, verbose=False)
    with torch.no_grad():
        encoder.patch_embed.proj.weight.zero_()
        ema = task.setup_ema(decay=0.9)
        encoder.patch_embed.proj.weight.fill_(1.)
        task.update_ema()
    weight = ema.module.encoder.patch_embed.proj.weight
    torch.testing.assert_close(weight, torch.full_like(weight, 0.1))


def test_nepa_checkpoint_registers_encoder_once():
    encoder = timme.create_encoder('vit_tiny_patch16_224', img_size=32, depth=1)
    task = NEPATask(encoder, verbose=False)
    task.setup_ema()
    expected = {'model.' + key for key in encoder.state_dict()}
    for ema in (False, True):
        state = task.get_checkpoint_state(ema=ema)['state_dict_ema' if ema else 'state_dict']
        assert state.keys() == expected
        task.load_checkpoint_state(state, ema=ema)


def test_nepa_shift_requires_two_patches():
    x = torch.randn(2, 1, 8)
    with pytest.raises(ValueError, match='at least two patches'):
        prediction_loss(x, x)
    torch.testing.assert_close(prediction_loss(x, x, shift=False), torch.tensor(-1.))


def test_nepa_pixel_decoder_requires_causal_attention():
    encoder = timme.create_encoder('vit_tiny_patch16_224', img_size=32, depth=1)
    with pytest.raises(ValueError, match='shift=True'):
        NEPATask(encoder, shift=False, pixel_decoder_cfg={'depth': 0}, verbose=False)


def test_nepa_pixel_decoder_follows_encoder():
    encoder = timme.create_encoder('vit_tiny_patch16_224', img_size=32, depth=1).to('meta', torch.bfloat16)
    task = NEPATask(encoder, pixel_decoder_cfg={'depth': 0}, verbose=False)
    for param in task.pixel_decoder.parameters():
        assert param.device.type == 'meta'
        assert param.dtype == torch.bfloat16


def test_nepa_targets_exclude_position_embedding():
    encoder = timme.create_encoder('vit_tiny_patch16_224', img_size=32)
    x = torch.randn(2, 3, 32, 32)
    target, output = forward_embeddings(encoder, x)
    assert torch.equal(target, encoder.patch_embed(x))
    assert output.shape[1] == encoder.num_prefix_tokens + target.shape[1]


def test_nepa_grad_checkpointing_on_causal_path(monkeypatch):
    import timme.task.nepa as nepa

    encoder = timme.create_encoder('vit_tiny_patch16_224', img_size=32)
    task = NEPATask(encoder, shift=True, verbose=False)
    x = torch.randn(2, 3, 32, 32)
    result = task(x)
    assert not result['target_embeddings'].requires_grad
    ref = result['loss']

    calls = []
    orig_checkpoint = nepa.checkpoint

    def _checkpoint(*args, **kwargs):
        calls.append(kwargs)
        return orig_checkpoint(*args, **kwargs)

    monkeypatch.setattr(nepa, 'checkpoint', _checkpoint)
    encoder.set_grad_checkpointing(True)
    loss = task(x)['loss']
    assert len(calls) == len(encoder.blocks)
    assert all(c.get('is_causal') for c in calls)
    assert torch.allclose(loss, ref, atol=1e-6)


def test_nepa_eval_uses_training_attention():
    encoder = timme.create_encoder('vit_tiny_patch16_224', img_size=32).eval()
    x = torch.randn(2, 3, 32, 32)
    causal = NEPATask(encoder, shift=True, verbose=False)
    eval_model = causal.get_eval_task(use_ema=False).trainable_module
    assert isinstance(eval_model, NEPAFeatureModel) and eval_model.causal
    with torch.no_grad():
        expected = forward_embeddings(encoder, x, is_causal=True)[1]
        assert torch.allclose(eval_model(x), expected, atol=1e-5)

    bidir = NEPATask(encoder, shift=True, eval_causal=False, eval_pool='last', verbose=False)
    eval_task = bidir.get_eval_task(use_ema=False)
    assert not eval_task.trainable_module.causal and eval_task.pool == 'last'
    with torch.no_grad():
        assert torch.allclose(eval_task.trainable_module(x), encoder(x), atol=1e-5)


@torch.no_grad()
def test_nepa_explicit_mask_fallback():
    encoder = timme.create_encoder('vit_tiny_patch16_224', img_size=32, depth=2).eval()
    images = torch.randn(2, 3, 32, 32)
    expected = encoder(images, is_causal=True)
    encoder.traits.supports_is_causal = False
    task = NEPATask(encoder, eval_layer=-1, eval_norm='next', verbose=False)
    calls = []
    handle = encoder.blocks[0].register_forward_pre_hook(
        lambda module, args, kwargs: calls.append(kwargs), with_kwargs=True,
    )
    try:
        train = task(images)['output']
        features = task.get_eval_task(use_ema=False).trainable_module(images)
    finally:
        handle.remove()
    assert len(calls) == 2
    assert all(c.get('attn_mask') is not None and not c.get('is_causal') for c in calls)
    torch.testing.assert_close(train, expected, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(features, expected, atol=1e-5, rtol=1e-4)


def test_nepa_mask_requirements():
    encoder = timme.create_encoder('vit_tiny_patch16_224', img_size=32, depth=1, reg_tokens=2)
    encoder.traits.supports_attn_mask = False
    NEPATask(encoder, verbose=False)
    with pytest.raises(ValueError, match='bidirectional prefix'):
        NEPATask(encoder, prefix_bidirectional=True, verbose=False)
    encoder.traits.supports_is_causal = False
    with pytest.raises(ValueError, match='is_causal or attn_mask'):
        NEPAFeatureModel(encoder)
    with pytest.raises(ValueError, match='is_causal or attn_mask'):
        NEPATask(encoder, verbose=False)
    NEPATask(encoder, shift=False, verbose=False)

    naflex = timme.create_encoder('naflexvit_base_patch16_map', img_size=32, depth=1)
    with pytest.raises(TypeError, match='patch and position embeddings'):
        NEPATask(naflex, verbose=False)


def test_nepa_rejects_patch_dropout():
    encoder = timme.create_encoder('vit_tiny_patch16_224', img_size=32, patch_drop_rate=0.25)
    with pytest.raises(ValueError, match='patch dropout'):
        NEPATask(encoder, verbose=False)


def test_nepa_patchify_matches_timm():
    images = torch.randn(3, 3, 32, 48)
    expected = torch.stack([patchify_image(img, (16, 16), include_info=False) for img in images])
    assert torch.equal(patchify(images, 16), expected)


def test_nepa_prediction_loss_float32_and_perfect_prediction():
    target = torch.randn(2, 5, 8)
    h_out = torch.cat([torch.randn(2, 1, 8), target], dim=1).bfloat16()
    loss = prediction_loss(target, h_out, shift=False, num_prefix_tokens=1)
    assert loss.dtype == torch.float32
    assert torch.allclose(loss, torch.tensor(-1.0), atol=1e-2)


def test_nepa_pixel_decoder_runs():
    encoder = timme.create_encoder('vit_tiny_patch16_224', img_size=32)
    task = NEPATask(encoder, pixel_decoder_cfg=dict(hidden_dim=32, depth=1), verbose=False)
    out = task(torch.randn(2, 3, 32, 32))
    assert out['pixel_loss'].dtype == torch.float32
    out['loss'].backward()


@pytest.mark.parametrize('name,img_size', [('eva02_tiny_patch14_224', 56), ('vit_small_patch16_dinov3', 64)])
def test_nepa_rope_coord_aug_train_only(name, img_size):
    # RoPE coordinate augmentation lives in the encoder's rope module, NEPA picks it up via _pos_embed
    encoder = timme.create_encoder(name, img_size=img_size, rope_shift_coords=1.0, rope_rescale_coords=2.0)
    task = NEPATask(encoder, verbose=False)
    x = torch.randn(2, 3, img_size, img_size)
    # A small LayerScale can round distinct token sequences to the same scalar loss.
    assert not torch.equal(task(x)['output'], task(x)['output'])
    task.eval()
    assert torch.equal(task(x)['output'], task(x)['output'])


def test_eval_knn_causal_feature_extraction():
    encoder = timme.create_encoder('vit_tiny_patch16_224', img_size=32).eval()
    x = torch.randn(4, 3, 32, 32)
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x, torch.arange(4)), batch_size=2)
    features, labels = extract_features(
        NEPAFeatureModel(encoder, causal=True), encoder, loader, torch.device('cpu'), feature_type='avg',
    )
    with torch.no_grad():
        expected = forward_embeddings(encoder, x, is_causal=True)[1][:, encoder.num_prefix_tokens:].mean(1)
    assert torch.allclose(features, torch.nn.functional.normalize(expected, dim=1), atol=1e-5)
    assert labels.tolist() == [0, 1, 2, 3]


# --- distributed kNN eval


def _knn_dist_worker(rank, world_size, init_file, result_file):
    dist.init_process_group('gloo', init_method=f'file://{init_file}', rank=rank, world_size=world_size)
    try:
        cfg = TrainConfig()
        cfg.loader.prefetcher = False
        env = DeviceEnv(
            device=torch.device('cpu'),
            world_size=world_size,
            rank=rank,
            local_rank=rank,
            distributed=True,
            amp_autocast=torch.no_grad,
            loss_scaler=None,
            model_dtype=None,
        )
        eye = torch.eye(2)
        # Gallery split across ranks: e0 -> class 0, e1 -> class 1
        gallery = [(eye[rank:rank + 1], torch.tensor([rank]))]
        # Rank 0 queries are classified correctly, rank 1 queries are all wrong
        probe = [(eye[0:1].expand(3, 2), torch.full((3,), rank))]
        eval_task = SSLEvalTask(torch.nn.Identity(), pool='avg', knn_k=1)
        metrics = validate_knn(eval_task, gallery, probe, env, cfg)

        # A padded copy of class 0 in the gallery would change the weighted majority to class 0.
        labels = torch.tensor([0, 1, 1])
        data = torch.utils.data.TensorDataset(torch.ones(3, 2), labels)
        loader = torch.utils.data.DataLoader(data, batch_size=1, sampler=OrderedDistributedSampler(data))
        eval_task.knn_k = 5
        padded = validate_knn(eval_task, loader, loader, env, cfg)
        assert padded['eval_samples'] == 3
        assert padded['knn_acc'] == pytest.approx(200. / 3)
        if rank == 0:
            torch.save(metrics, result_file)
    finally:
        dist.destroy_process_group()


def test_validate_knn_reduces_across_ranks():
    with tempfile.TemporaryDirectory() as tmp:
        result_file = os.path.join(tmp, 'result.pt')
        mp.spawn(_knn_dist_worker, args=(2, os.path.join(tmp, 'init'), result_file), nprocs=2, join=True)
        metrics = torch.load(result_file)
    assert metrics['eval_samples'] == 6
    assert metrics['knn_acc'] == pytest.approx(50.0)


def test_ssl_eval_task_knn_vectorized_matches_reference():
    torch.manual_seed(0)
    gallery_f = torch.nn.functional.normalize(torch.randn(50, 16), dim=1)
    gallery_y = torch.randint(0, 7, (50,))
    query_f = torch.nn.functional.normalize(torch.randn(30, 16), dim=1)
    query_y = torch.randint(0, 7, (30,))

    # Reference weighted k-NN
    k, temp = 5, 0.07
    sim = query_f @ gallery_f.t()
    sim_topk, idx_topk = sim.topk(k, dim=1)
    weights = (sim_topk / temp).softmax(dim=1)
    neighbor_y = gallery_y[idx_topk]
    votes = torch.zeros(query_f.size(0), 7)
    for c in range(7):
        votes[:, c] = (weights * (neighbor_y == c).float()).sum(dim=1)
    expected_acc = 100.0 * (votes.argmax(dim=1) == query_y).float().mean().item()

    for device in ['cpu', 'cuda'] if torch.cuda.is_available() else ['cpu']:
        correct = knn_correct_counts(
            gallery_f, gallery_y, query_f, query_y, [k], torch.device(device), temperature=temp,
        )
        assert 100. * correct[k] / len(query_y) == pytest.approx(expected_acc)


def test_eval_knn_cli_data_args():
    args = eval_knn_parser.parse_args([
        '--model', 'vit_large_patch16_dinov3_qkvb',
        '--img-size', '224',
        '--mean', '0.5', '0.5', '0.5',
        '--std', '0.5', '0.5', '0.5',
        '--crop-pct', '1.0',
        '--crop-mode', 'center',
        '--interpolation', 'bicubic',
        '--use-ema',
        '--causal',
        '--feature-layer', '3', '-2',
        '--feature-norm', 'next',
        '--amp', '--amp-dtype', 'bfloat16',
    ])
    assert args.img_size == 224
    assert args.mean == [0.5, 0.5, 0.5]
    assert args.std == [0.5, 0.5, 0.5]
    assert args.crop_pct == 1.0
    assert args.crop_mode == 'center'
    assert args.interpolation == 'bicubic'
    assert args.use_ema is True
    assert args.causal is True
    assert args.feature_layer == [3, -2]
    assert args.feature_norm == 'next'
    assert args.amp and args.amp_dtype == 'bfloat16'


@pytest.mark.parametrize('size_args', [
    ['--input-size', '1', '32', '32', '--prefetcher'],
    ['--in-chans', '1', '--img-size', '32', '--mean', '0.5', '--std', '0.5'],
])
def test_eval_knn_grayscale(tmp_path, monkeypatch, size_args):
    from PIL import Image

    for split in ('train', 'validation'):
        folder = tmp_path / split / 'a'
        folder.mkdir(parents=True)
        Image.new('L', (32, 32), 100).save(folder / 'sample.png')
    monkeypatch.setattr(sys, 'argv', [
        'eval_knn', '--model', 'vit_tiny_patch16_224', '--model-kwargs', 'depth=1', 'img_size=64',
        '--data-dir', str(tmp_path), '--device', 'cpu', '-j', '0', *size_args,
    ])
    # The console entry point must exit successfully, including when k exceeds the gallery size.
    assert eval_knn.main() is None


@pytest.mark.parametrize('causal', [True, False])
@torch.no_grad()
def test_nepa_eval_layer(causal: bool):
    encoder = timme.create_encoder('vit_small_patch16_dinov3', depth=3, img_size=32).eval()
    encoder.blocks[1].norm1.weight.normal_()
    images = torch.randn(3, 3, 32, 32)
    task = NEPATask(encoder, eval_layer=0, eval_norm='next', eval_causal=causal, verbose=False)
    task.setup_ema(decay=0.9)
    encoder.blocks[1].norm1.bias.normal_()
    for ema in (False, True):
        evaluator = task.get_eval_task(use_ema=ema)
        model = evaluator.model
        raw = model.forward_intermediates(
            images, indices=[0], output_fmt='NLC', intermediates_only=True, is_causal=causal,
        )[0]
        expected = model.blocks[1].norm1(raw).mean(1)
        actual = evaluator(images, torch.arange(len(images)))['features']
        torch.testing.assert_close(actual, torch.nn.functional.normalize(expected, dim=1))


@torch.no_grad()
def test_knn_layer_search_single_pass():
    encoder = timme.create_encoder('vit_tiny_patch16_224', depth=4, img_size=32, reg_tokens=2).eval()
    images = torch.randn(5, 3, 32, 32)
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(images, torch.arange(5)), batch_size=3)
    calls = []
    handles = [block.register_forward_hook(lambda *_: calls.append(1)) for block in encoder.blocks]
    model = NEPAFeatureModel(encoder, prefix_bidirectional=True, layers=[-2, 0], norm='next')
    # Wrapping the extractor hides its attributes, but must preserve all selected layers.
    multi, labels = extract_features(
        torch.nn.Sequential(model), encoder, loader, torch.device('cpu'), feature_type='avg',
    )
    assert len(calls) == 3 * len(loader)
    for handle in handles:
        handle.remove()
    assert model.feature_layers == [0, 2]
    assert multi.shape == (5, 2, encoder.embed_dim)
    assert labels.tolist() == list(range(5))
    for i, layer in enumerate(model.feature_layers):
        single = NEPAFeatureModel(encoder, prefix_bidirectional=True, layers=[layer], norm='next')
        features, _ = extract_features(single, encoder, loader, torch.device('cpu'), feature_type='avg')
        torch.testing.assert_close(multi[:, i], features)


@torch.no_grad()
def test_knn_layer_traits():
    encoder = timme.create_encoder('vit_tiny_patch16_224', depth=3, img_size=32)
    encoder.prune_intermediate_layers([1])
    assert FeatureEvalModel(encoder, layers=[-1]).feature_layers == [1]
    with pytest.raises(ValueError, match='feature layers'):
        FeatureEvalModel(encoder, layers=[2])

    # A list of stage outputs is distinct from an explicit search over token blocks.
    cnn = timme.create_encoder('resnet18', out_indices=(0, 1)).eval()
    with pytest.raises(ValueError, match='Feature layer selection'):
        FeatureEvalModel(cnn, layers=[0])
    images = torch.randn(2, 3, 32, 32)
    torch.testing.assert_close(FeatureEvalModel(cnn)(images), cnn(images)[0])


def test_knn_layer_errors():
    encoder = timme.create_encoder('vit_tiny_patch16_224', depth=2)
    with pytest.raises(ValueError, match='Duplicate'):
        NEPAFeatureModel(encoder, layers=[0, -2])
    with pytest.raises(ValueError, match='feature layers'):
        NEPATask(encoder, eval_layer=2)
    with pytest.raises(ValueError, match='requires a feature layer'):
        NEPATask(encoder, eval_norm='next')


def test_knn_nonfinite_features():
    encoder = torch.nn.Identity()
    loader = [(torch.full((2, 4), float('nan')), torch.arange(2))]
    with pytest.raises(ValueError, match='non-finite features'):
        extract_features(encoder, encoder, loader, torch.device('cpu'))
