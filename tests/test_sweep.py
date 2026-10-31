"""Sweep runner planning, scheduling, resume and results tests.

A fake train script stands in for train_cls, it honours the config keys the sweep sets (output / experiment, resume,
stop_epoch, save_epochs) and writes a summary.csv plus checkpoint files, so the orchestration is exercised end to end
without training.
"""

import csv
import json
import math
import os
import sys
import textwrap
import time

import pytest
import yaml

from timme.apps.sweep import (
    GpuPool,
    SweepError,
    SweepJob,
    SweepState,
    collect_results,
    find_sweep_dir,
    plan_sweep,
    run_sweep,
    summary_rows,
)

SRC_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src')

FAKE_TRAIN = textwrap.dedent('''
    import csv, json, os, sys, time
    import yaml
    from timme.engine import SchedulerConfig, scheduled_epochs

    cfg = yaml.safe_load(open(sys.argv[sys.argv.index('-c') + 1]))
    fake = cfg.get('fake', {})
    out = os.path.join(cfg['misc']['output'], cfg['misc']['experiment'])
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(cfg['misc']['output'], 'calls.jsonl'), 'a') as f:
        f.write(json.dumps({
            'experiment': cfg['misc']['experiment'], 'resume': cfg['model'].get('resume'),
            'gpus': os.environ.get('CUDA_VISIBLE_DEVICES'), 'start': time.time(),
        }) + '\\n')
    fail_flag = fake.get('fail_once')
    if fail_flag and not os.path.exists(fail_flag):
        open(fail_flag, 'w').close()
        sys.exit(3)
    time.sleep(fake.get('sleep', 0.))
    num_epochs = scheduled_epochs(SchedulerConfig(**cfg.get('scheduler', {})))
    end = cfg['scheduler'].get('stop_epoch') or num_epochs
    resume = cfg['model'].get('resume', '')
    if resume == 'auto':
        last = os.path.join(out, 'last.json')
        start = json.load(open(last))['epochs'] if os.path.exists(last) else 0
    elif resume:
        start = json.load(open(resume))['epochs']
    else:
        start = 0
    path = os.path.join(out, 'summary.csv')
    rows = list(csv.DictReader(open(path))) if os.path.exists(path) else []
    rows = [r for r in rows if int(r['epoch']) < start]
    for epoch in range(start, end):
        value = fake.get('nan_at') == epoch and float('nan') or fake.get('metric', 50.) + epoch
        rows.append({'epoch': epoch, 'train_loss': 1. / (epoch + 1), 'eval_top1': value})
        with open(os.path.join(out, 'last.json'), 'w') as f:
            json.dump({'epochs': epoch + 1}, f)
        if epoch + 1 in (cfg['misc'].get('save_epochs') or []):
            with open(os.path.join(out, f'milestone-{epoch + 1}.pth.tar'), 'w') as f:
                json.dump({'epochs': epoch + 1}, f)
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['epoch', 'train_loss', 'eval_top1'])
        writer.writeheader()
        writer.writerows(rows)
    with open(os.path.join(cfg['misc']['output'], 'calls.jsonl'), 'a') as f:
        f.write(json.dumps({'experiment': cfg['misc']['experiment'], 'end': time.time()}) + '\\n')
''')


@pytest.fixture
def fake_train(tmp_path, monkeypatch):
    script = tmp_path / 'fake_train.py'
    script.write_text(FAKE_TRAIN)
    monkeypatch.setenv('PYTHONPATH', SRC_DIR + os.pathsep + os.environ.get('PYTHONPATH', ''))
    return str(script)


def _write_spec(tmp_path, base, parameters, wsd=None, execution=None, name='sweep.yaml'):
    spec = {
        'base_config': base,
        'sweep': {'method': 'grid', 'metric': {'name': 'top1', 'goal': 'maximize'}, 'parameters': parameters},
        'execution': dict({'max_workers': 1, 'gpus': [], 'output_dir': str(tmp_path / 'out')}, **(execution or {})),
    }
    if wsd:
        spec['wsd'] = wsd
    path = tmp_path / name
    path.write_text(yaml.safe_dump(spec))
    return str(path)


def _base(epochs=3, **fake):
    return {
        'scheduler': {'epochs': epochs, 'warmup_epochs': 0, 'cooldown_epochs': 0},
        'model': {'model': 'resnet18'},
        'fake': fake,
    }


def _calls(trial_dir):
    with open(os.path.join(trial_dir, 'calls.jsonl')) as f:
        return [c for c in (json.loads(line) for line in f) if 'start' in c]


def _interval(trial_dir):
    with open(os.path.join(trial_dir, 'calls.jsonl')) as f:
        calls = [json.loads(line) for line in f]
    start = next(c for c in calls if 'start' in c)
    end = next(c for c in calls if 'end' in c)
    return start['gpus'], start['start'], end['end']


def test_plain_sweep_runs_and_ranks(tmp_path, fake_train):
    spec = _write_spec(tmp_path, _base(), {'fake.metric': {'values': [10., 30., 20.]}})
    results = run_sweep(spec, train_script=fake_train)
    assert [r.status for r in results] == ['completed'] * 3
    assert results[1].metrics['eval_top1'] == 32.  # final epoch 2 of metric 30
    assert results[1].metrics['best_eval_top1'] == 32.
    sweep_dir = os.path.dirname(results[0].output_dir.rstrip('/').rsplit('/', 1)[0])
    with open(os.path.join(sweep_dir, 'sweep_report.json')) as f:
        report = json.load(f)
    assert report['completed_jobs'] == 3
    assert [r['trial'] for r in report['top_results']] == ['trial_0001', 'trial_0002', 'trial_0000']


def test_nan_ranks_last_and_is_never_best(tmp_path, fake_train):
    # trial 1 diverges at its final epoch, its best value comes from the finite epochs
    spec = _write_spec(tmp_path, _base(nan_at=2), {'fake.metric': {'values': [10., 90.]}})
    results = run_sweep(spec, train_script=fake_train)
    assert all(math.isnan(r.metrics['eval_top1']) for r in results)
    assert results[1].metrics['best_eval_top1'] == 91.
    sweep_dir = os.path.dirname(os.path.dirname(results[0].output_dir))
    with open(os.path.join(sweep_dir, 'sweep_report.json')) as f:
        report = json.load(f)
    assert report['best_by_budget'] == {}  # no finite final value to call best


def test_collect_results_sorts_nan_last(tmp_path):
    jobs = []
    for i, values in enumerate([[1., 5.], [2., float('nan')], [3., 4.]]):
        trial_dir = tmp_path / f'trial_{i}'
        (trial_dir / 'train').mkdir(parents=True)
        with open(trial_dir / 'train' / 'summary.csv', 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['epoch', 'eval_top1'])
            writer.writerows([[e, v] for e, v in enumerate(values)])
        jobs.append(SweepJob(
            job_id=f'trial_{i}/train', trial_id=f'trial_{i}', trial_index=i, repeat=0, kind='train', params={},
            config={}, trial_dir=str(trial_dir), experiment='train', end_epoch=2,
        ))
    state = SweepState(sweep_id='x', config_path='')
    results, metric_col = collect_results(jobs, state, {'name': 'top1', 'goal': 'maximize'})
    assert metric_col == 'eval_top1'
    assert [r['trial'] for r in results] == ['trial_0', 'trial_2', 'trial_1']
    assert results[2]['best_eval_top1'] == 2.  # nan epoch skipped for best
    results, _ = collect_results(jobs, state, {'name': 'top1', 'goal': 'minimize'})
    assert [r['trial'] for r in results] == ['trial_2', 'trial_0', 'trial_1']


def test_summary_rows_dedupes_resumed_epochs(tmp_path):
    path = tmp_path / 'summary.csv'
    path.write_text('epoch,eval_top1\n0,1\n1,2\n1,3\n2,4\n')
    rows = summary_rows(str(path))
    assert [(r['epoch'], r['eval_top1']) for r in rows] == [('0', '1'), ('1', '3'), ('2', '4')]


def test_failed_jobs_retried_on_resume(tmp_path, fake_train):
    flag = str(tmp_path / 'failed_once')
    spec = _write_spec(tmp_path, _base(fail_once=flag), {'fake.metric': {'values': [10.]}})
    results = run_sweep(spec, train_script=fake_train)
    assert results[0].status == 'failed'
    assert 'Exit code 3' in results[0].error
    results = run_sweep(spec, train_script=fake_train, resume=True)
    assert results[0].status == 'completed'
    # one sweep dir, the failed job ran again there and completed jobs aren't re-run on another resume
    assert len(os.listdir(tmp_path / 'out')) == 1
    num_calls = len(_calls(os.path.dirname(results[0].output_dir)))
    run_sweep(spec, train_script=fake_train, resume=True)
    assert len(_calls(os.path.dirname(results[0].output_dir))) == num_calls


def test_interrupted_run_is_not_complete(tmp_path, fake_train):
    # a train app exits cleanly when interrupted, a run short of its end epoch must not count as completed
    spec = _write_spec(tmp_path, _base(epochs=3), {'scheduler.cooldown_epochs': {'values': [0]}})
    results = run_sweep(spec, train_script=fake_train, dry_run=True)
    run_dir = results[0].output_dir
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, 'summary.csv'), 'w') as f:
        f.write('epoch,eval_top1\n0,1\n')
    with open(os.path.join(run_dir, 'last.json'), 'w') as f:
        json.dump({'epochs': 1}, f)
    results = run_sweep(spec, train_script=fake_train, resume=True)
    assert results[0].status == 'completed'
    calls = _calls(os.path.dirname(run_dir))
    assert calls[-1]['resume'] == 'auto'  # continued in place
    assert [r['epoch'] for r in summary_rows(os.path.join(run_dir, 'summary.csv'))] == ['0', '1', '2']


def test_resume_selects_sweep_of_matching_config(tmp_path, fake_train):
    spec_a = _write_spec(tmp_path, _base(), {'fake.metric': {'values': [1.]}}, name='a.yaml')
    spec_b = _write_spec(tmp_path, _base(), {'fake.metric': {'values': [2.]}}, name='b.yaml')
    dir_a = os.path.dirname(os.path.dirname(run_sweep(spec_a, train_script=fake_train)[0].output_dir))
    time.sleep(1.1)  # sweep dirs are named by second
    dir_b = os.path.dirname(os.path.dirname(run_sweep(spec_b, train_script=fake_train)[0].output_dir))
    assert dir_a != dir_b
    with open(os.path.join(dir_a, 'sweep_state.json')) as f:
        hash_a = json.load(f)['sweep_hash']
    assert find_sweep_dir(str(tmp_path / 'out'), hash_a) == dir_a  # not the newest dir
    results = run_sweep(spec_a, train_script=fake_train, resume=True)
    assert results[0].output_dir.startswith(dir_a)
    with pytest.raises(SweepError):
        run_sweep(spec_b, train_script=fake_train, sweep_dir=dir_a)


def test_gpu_pool_assigns_free_gpus(tmp_path, fake_train):
    # one long and several short jobs on 2 GPUs, queued jobs take whichever GPU is free so no GPU is ever shared
    # (round robin assignment at submit time would queue every other short job onto the busy GPU)
    spec = _write_spec(
        tmp_path,
        _base(epochs=1),
        {'fake.sleep': {'values': [8.0, 0.0, 0.0, 0.0, 0.0]}},
        execution={'max_workers': 2, 'gpus': [0, 1]},
    )
    results = run_sweep(spec, train_script=fake_train)
    assert all(r.status == 'completed' for r in results)
    runs = [_interval(os.path.dirname(r.output_dir)) for r in results]
    for i, (gpus_i, start_i, end_i) in enumerate(runs):
        for gpus_j, start_j, end_j in runs[i + 1:]:
            if start_i < end_j and start_j < end_i:
                assert gpus_i != gpus_j
    long_gpus, long_start, long_end = runs[0]
    overlapping = [r for r in runs[1:] if r[1] < long_end and long_start < r[2]]
    assert len(overlapping) >= 2  # several short jobs ran while the long one held its GPU


def test_gpu_pool_groups():
    pool = GpuPool([0, 1, 2, 3], gpus_per_job=2)
    assert len(pool) == 2
    assert pool.acquire() == (0, 1)
    with pytest.raises(SweepError):
        GpuPool([0], gpus_per_job=2)
    assert GpuPool(None).acquire() is None


def test_wsd_plan(tmp_path):
    base = {'scheduler': {'warmup_epochs': 2, 'cooldown_epochs': 1}}
    config = {
        'sweep': {'parameters': {'optimizer.lr': {'values': [0.1]}}},
        'wsd': {'points': [20, 10], 'decay_epochs': [4], 'decay_fn': ['1-sqrt', 'linear']},
    }
    jobs = {j.name: j for j in plan_sweep(config, base, str(tmp_path))}
    assert sorted(jobs) == [
        'decay-p10-d4-1-sqrt', 'decay-p10-d4-linear', 'decay-p20-d4-1-sqrt', 'decay-p20-d4-linear',
        'stable-10', 'stable-20',
    ]
    stable_10, stable_20 = jobs['stable-10'], jobs['stable-20']
    assert stable_20.deps == [stable_10.job_id]
    assert stable_10.config['scheduler']['stop_epoch'] == 10
    assert stable_10.config['scheduler']['epochs'] == stable_20.config['scheduler']['epochs'] == 20 + 1 - 2
    assert stable_10.config['misc']['save_epochs'] == [10, 20]
    assert stable_10.run_dir == stable_20.run_dir
    assert stable_10.artifacts == [os.path.join(stable_10.run_dir, 'milestone-10.pth.tar')]

    cooldown = jobs['decay-p10-d4-linear']
    assert cooldown.deps == [stable_10.job_id]
    assert cooldown.config['model']['resume'] == stable_10.artifacts[0]
    assert cooldown.config['scheduler']['epochs'] == 10 + 4 - 2
    assert cooldown.config['scheduler']['lr_decay_fn'] == 'linear'
    assert cooldown.end_epoch == 10 + 4 + 1


def test_wsd_horizon_matches_scheduler():
    # the stable phase of a cooldown's schedule ends exactly at its point, so it continues the trunk
    import torch
    from timm.scheduler import create_scheduler_v2
    from timme.engine import SchedulerConfig
    from timme.engine.optim import _train_scheduler_kwargs

    point, decay, warmup = 10, 4, 2
    cfg = SchedulerConfig(sched='wsd', epochs=point + decay - warmup, decay_epochs=decay, warmup_epochs=warmup)
    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.)
    scheduler, num_epochs = create_scheduler_v2(optimizer, **_train_scheduler_kwargs(cfg), updates_per_epoch=10)
    assert num_epochs == point + decay
    assert scheduler._get_lr(point * 10)[0] == 1.
    assert scheduler._get_lr(point * 10 + 1)[0] < 1.


@pytest.mark.parametrize('config, match', [
    ({'parameters': {'misc.output': {'values': ['x']}}}, 'set by the sweep'),
    ({'parameters': {'scheduler.epochs': {'values': [10]}}, 'wsd': True}, 'set by the sweep'),
    ({'parameters': {}, 'wsd': True, 'base': {'scheduler': {'sched': 'step'}}}, 'sched=wsd'),
    ({'parameters': {}, 'wsd': True, 'base': {'scheduler': {'warmup_epochs': 10}}}, 'after the warmup'),
])
def test_plan_rejects(tmp_path, config, match):
    sweep = {'sweep': {'parameters': config['parameters']}}
    if config.get('wsd'):
        sweep['wsd'] = {'points': [5]}
    with pytest.raises(SweepError, match=match):
        plan_sweep(sweep, config.get('base', {}), str(tmp_path))


def test_wsd_sweep_runs(tmp_path, fake_train):
    spec = _write_spec(
        tmp_path,
        {'scheduler': {'warmup_epochs': 1}, 'model': {'model': 'resnet18'}, 'fake': {}},
        {'fake.metric': {'values': [10.]}},
        wsd={'points': [2, 3], 'decay_epochs': [1]},
    )
    results = {r.job: r for r in run_sweep(spec, train_script=fake_train)}
    assert all(r.status == 'completed' for r in results.values())
    calls = _calls(os.path.dirname(results['stable-2'].output_dir))
    assert [c['experiment'] for c in calls] == ['stable', 'decay-p2-d1-1-sqrt', 'stable', 'decay-p3-d1-1-sqrt']
    assert calls[1]['resume'].endswith('milestone-2.pth.tar')
    assert results['decay-p3-d1-1-sqrt'].metrics['epoch'] == 3.  # cooldown continued from the epoch-3 milestone
    rows = summary_rows(os.path.join(results['stable-3'].output_dir, 'summary.csv'))
    assert [r['epoch'] for r in rows] == ['0', '1', '2']  # trunk segments share one summary, no repeats
