#!/usr/bin/env python3
"""Hyperparameter sweep runner for timme training apps.

Supports grid and random search over training config values, optionally with warmup-stable-decay (WSD) branching
where one stable trunk per hyperparameter combination feeds many independent cooldown branches resumed from its
milestone checkpoints. Each job runs as an isolated subprocess (``train_cls -c <config>``) on a pool of local GPUs,
and every generated job config can be re-run by hand.

CLI usage::

    # As a module
    python -m timme.apps.sweep sweeps/lr_sweep.yaml

    # As installed script
    timme-sweep sweeps/lr_sweep.yaml

    # Resume the newest sweep of this config: completed jobs are skipped, failed / interrupted jobs are retried and
    # continue from their own last.pth.tar
    timme-sweep sweeps/lr_sweep.yaml --resume

    # Write the job configs and plan without running anything
    timme-sweep sweeps/lr_sweep.yaml --dry-run

    # Re-collect results for the newest sweep of this config
    timme-sweep sweeps/lr_sweep.yaml --report

    # Custom training script
    timme-sweep sweeps/lr_sweep.yaml --train-script timme.apps.train_ssl

Sweep config format (YAML)::

    base_config:
      path: configs/resnet50.yaml  # or an inline (nested) training config

    sweep:
      method: grid  # or 'random'
      num_trials: 20  # for random search
      seed: 42
      repeats: 1  # > 1 repeats each trial with misc.seed + repeat
      metric:
        name: top1  # a summary.csv metric, eval_ / train_ prefix optional
        goal: maximize
      parameters:
        optimizer.lr:
          values: [0.01, 0.05, 0.1]
        optimizer.weight_decay:
          distribution: log_uniform  # uniform, log_uniform, int_uniform, choice (options: [...])
          min: 1e-5
          max: 1e-3

    wsd:  # optional, omit for a plain sweep
      points: [40, 80]  # completed stable epochs to branch cooldowns from
      decay_epochs: [8, 16]  # default: 20% of the last point
      decay_fn: [1-sqrt, linear]

    execution:
      max_workers: 4
      gpus: [0, 1, 2, 3]
      gpus_per_job: 1  # > 1 launches each job with torch.distributed.run
      output_dir: ./output/sweeps

A WSD trunk is trained once to the last point with ``scheduler.stop_epoch`` segments, saving ``milestone-<point>``
checkpoints (``misc.save_epochs``). Each cooldown resumes a milestone with a schedule horizon of point + decay epochs,
since the WSD stable phase is the same at any horizon the cooldown continues the trunk exactly.

Programmatic usage::

    from timme.apps.sweep import run_sweep

    results = run_sweep('sweeps/lr_sweep.yaml', resume=False)
    for r in results:
        print(f"Trial {r.trial_id} {r.job}: {r.status}, metrics={r.metrics}")
"""

import argparse
import copy
import csv
import dataclasses
import hashlib
import itertools
import json
import logging
import math
import os
import random
import subprocess
import sys
import threading
from collections import OrderedDict, deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Deque, Dict, Iterator, List, Optional, Tuple

import yaml

_logger = logging.getLogger('sweep')

STATE_FILE = 'sweep_state.json'
STATE_VERSION = 2

# config keys the sweep sets for every job, they can't be swept
RESERVED_KEYS = {'misc.output', 'misc.experiment', 'model.resume', 'scheduler.stop_epoch', 'misc.save_epochs'}
# additionally derived from the WSD points for every job of a WSD sweep
WSD_RESERVED_KEYS = {'scheduler.sched', 'scheduler.epochs', 'scheduler.decay_epochs', 'scheduler.lr_decay_fn'}


class SweepError(Exception):
    pass


@dataclass
class SweepJob:
    """One training run of a sweep.

    A plain sweep has one ``train`` job per trial. A WSD sweep has one ``wsd_stable`` trunk segment per point,
    sharing the trial's ``stable`` experiment dir, and one ``wsd_cooldown`` job per point and decay setting.
    """

    job_id: str  # '<trial>/<name>'
    trial_id: str
    trial_index: int
    repeat: int
    kind: str  # 'train', 'wsd_stable', 'wsd_cooldown'
    params: Dict[str, Any]
    config: Dict[str, Any]  # full nested training config, written to the job's config file
    trial_dir: str
    experiment: str  # output sub-directory of the run within trial_dir
    end_epoch: int  # completed epochs when the job is done
    deps: List[str] = field(default_factory=list)
    artifacts: List[str] = field(default_factory=list)  # files that must exist for the job to be complete
    wsd: Optional[Dict[str, Any]] = None

    @property
    def name(self) -> str:
        return self.job_id.split('/', 1)[1]

    @property
    def run_dir(self) -> str:
        return os.path.join(self.trial_dir, self.experiment)

    @property
    def config_path(self) -> str:
        return os.path.join(self.trial_dir, 'configs', f'{self.name}.yaml')

    @property
    def log_path(self) -> str:
        return os.path.join(self.trial_dir, 'logs', f'{self.name}.log')


@dataclass
class SweepResult:
    """Result of a single sweep job."""

    trial_id: str
    params: Dict[str, Any]
    metrics: Dict[str, float]
    output_dir: str
    status: str  # 'completed', 'failed', 'skipped', 'pending'
    error: Optional[str] = None
    job: str = 'train'


@dataclass
class SweepState:
    """Persistent state for sweep resumption, the status of every job by id."""

    sweep_id: str
    config_path: str
    sweep_hash: str = ''
    jobs: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    def status(self, job_id: str) -> str:
        return self.jobs.get(job_id, {}).get('status', 'pending')

    def save(self, path: str) -> None:
        """Atomically save sweep state to file."""
        tmp_path = f'{path}.tmp'
        with open(tmp_path, 'w') as f:
            json.dump(
                {
                    'version': STATE_VERSION,
                    'sweep_id': self.sweep_id,
                    'config_path': self.config_path,
                    'sweep_hash': self.sweep_hash,
                    'jobs': self.jobs,
                },
                f,
                indent=2,
            )
        os.replace(tmp_path, path)

    @classmethod
    def load(cls, path: str) -> 'SweepState':
        """Load sweep state from file. States of older versions have no hash and never match a config."""
        with open(path, 'r') as f:
            data = json.load(f)
        return cls(
            sweep_id=data['sweep_id'],
            config_path=data.get('config_path', ''),
            sweep_hash=data.get('sweep_hash', ''),
            jobs=data.get('jobs', {}) if data.get('version') == STATE_VERSION else {},
        )


# ---------------------------------------------------------------------------
# spec -> trials
# ---------------------------------------------------------------------------


def load_sweep_config(config_path: str) -> dict:
    """Load sweep configuration from YAML file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f) or {}


def numeric(value: Any) -> Any:
    """YAML 1.1 reads 1e-4 as a string, convert numeric strings the way the command line would."""
    if isinstance(value, str):
        for convert in (int, float):
            try:
                return convert(value)
            except ValueError:
                pass
    return value


def generate_grid_trials(parameters: Dict[str, dict]) -> Iterator[Dict[str, Any]]:
    """Generate all parameter combinations for grid search.

    Args:
        parameters: Dict mapping param names to {'values': [...]}.

    Yields:
        Dict mapping param names to values for each combination.
    """
    param_names = list(parameters.keys())
    param_values = []
    for name in param_names:
        if 'values' not in parameters[name]:
            raise SweepError(f"Grid search parameter {name} needs 'values', distributions are random search only.")
        param_values.append([numeric(v) for v in parameters[name]['values']])

    for combination in itertools.product(*param_values):
        yield dict(zip(param_names, combination))


def generate_random_trials(
        parameters: Dict[str, dict],
        num_trials: int,
        seed: int = 42,
) -> Iterator[Dict[str, Any]]:
    """Generate random parameter combinations.

    Supported distributions:
        - values: [list] - uniform choice from list
        - distribution: uniform, min: float, max: float
        - distribution: log_uniform, min: float, max: float
        - distribution: int_uniform, min: int, max: int
        - distribution: choice, options: [list]

    Args:
        parameters: Dict mapping param names to distribution specs.
        num_trials: Number of trials to generate.
        seed: Random seed for reproducibility.

    Yields:
        Dict mapping param names to sampled values.
    """
    rng = random.Random(seed)

    for _ in range(num_trials):
        trial_params = {}
        for name, param_cfg in parameters.items():
            if 'values' in param_cfg:
                trial_params[name] = numeric(rng.choice(param_cfg['values']))
            elif 'distribution' in param_cfg:
                dist = param_cfg['distribution']
                if dist == 'choice':
                    trial_params[name] = numeric(rng.choice(param_cfg['options']))
                    continue
                lo, hi = numeric(param_cfg['min']), numeric(param_cfg['max'])
                if dist == 'uniform':
                    trial_params[name] = rng.uniform(lo, hi)
                elif dist == 'log_uniform':
                    trial_params[name] = math.exp(rng.uniform(math.log(lo), math.log(hi)))
                elif dist == 'int_uniform':
                    trial_params[name] = rng.randint(int(lo), int(hi))
                else:
                    raise SweepError(f'Unknown distribution: {dist}')
            else:
                raise SweepError(f"Parameter {name} must have 'values' or 'distribution'")
        yield trial_params


def set_config_value(config: dict, path: str, value: Any) -> None:
    """Set a dotted config path (e.g. 'optimizer.lr' -> config['optimizer']['lr'])."""
    keys = path.split('.')
    target = config
    for key in keys[:-1]:
        target = target.setdefault(key, {})
    target[keys[-1]] = value


def get_config_value(config: dict, path: str, default: Any = None) -> Any:
    """Get a dotted config path, ``default`` when any part is missing."""
    target = config
    for key in path.split('.'):
        if not isinstance(target, dict) or key not in target:
            return default
        target = target[key]
    return target


def create_trial_config(
        base_config: dict,
        trial_params: Dict[str, Any],
) -> dict:
    """Merge trial parameters into base config.

    Parameters use dot notation (e.g., 'optimizer.lr' -> config['optimizer']['lr']).

    Args:
        base_config: Base configuration dict.
        trial_params: Trial-specific parameter overrides.

    Returns:
        Merged configuration dict.
    """
    config = copy.deepcopy(base_config)
    for param_path, value in trial_params.items():
        set_config_value(config, param_path, value)
    return config


def load_base_config(config: dict, spec_dir: str = '.') -> dict:
    """Base training config of a sweep, from a file path or inline."""
    base = config.get('base_config') or {}
    if 'path' in base:
        path = base['path'] if os.path.isabs(base['path']) else os.path.join(spec_dir, base['path'])
        if not os.path.isfile(path) and os.path.isfile(base['path']):
            path = base['path']  # relative to the working directory
        with open(path, 'r') as f:
            return yaml.safe_load(f) or {}
    return copy.deepcopy(base)


def sweep_hash(config: dict, base_config: dict, train_script: str) -> str:
    """Identity of what a sweep trains, used to match a sweep dir on resume.

    Execution (GPUs, workers) and reporting (metric) settings are left out, they don't change the runs.
    """
    sweep_cfg = {k: v for k, v in (config.get('sweep') or {}).items() if k != 'metric'}
    identity = {'base': base_config, 'sweep': sweep_cfg, 'wsd': config.get('wsd'), 'train_script': train_script}
    return hashlib.sha1(json.dumps(identity, sort_keys=True, default=str).encode()).hexdigest()[:12]


def _scheduler_config(config: dict):
    """The SchedulerConfig a training config resolves to, for warmup / cooldown / epoch budget math."""
    from timme.engine.config import SchedulerConfig

    sched = dict(config.get('scheduler') or {})
    names = {f.name for f in dataclasses.fields(SchedulerConfig)}
    unknown = sorted(set(sched) - names)
    if unknown:
        raise SweepError(f'Unknown scheduler config keys {unknown}.')
    return SchedulerConfig(**{k: numeric(v) for k, v in sched.items()})


def _scheduled_epochs(config: dict) -> int:
    from timme.engine.optim import scheduled_epochs

    try:
        return scheduled_epochs(_scheduler_config(config))
    except (ValueError, AssertionError) as e:
        raise SweepError(f'Invalid schedule configuration: {e}') from e


def normalize_wsd(wsd: Dict[str, Any]) -> Dict[str, Any]:
    """Validate and normalize the WSD block."""
    points = wsd.get('points')
    if not points or not all(isinstance(p, int) and p > 0 for p in points):
        raise SweepError('wsd.points must be a non-empty list of positive completed epoch counts.')
    points = sorted(set(points))
    decay_epochs = wsd.get('decay_epochs') or [max(1, round(0.2 * points[-1]))]
    if not isinstance(decay_epochs, (list, tuple)):
        decay_epochs = [decay_epochs]
    if not all(isinstance(d, int) and d > 0 for d in decay_epochs):
        raise SweepError('wsd.decay_epochs must be positive integers.')
    decay_fn = wsd.get('decay_fn') or ['1-sqrt']
    if isinstance(decay_fn, str):
        decay_fn = [decay_fn]
    return {'points': points, 'decay_epochs': sorted(set(decay_epochs)), 'decay_fn': list(decay_fn)}


def _check_reserved(keys, where: str, wsd: bool) -> None:
    reserved = RESERVED_KEYS | (WSD_RESERVED_KEYS if wsd else set())
    clash = sorted(set(keys) & reserved)
    if clash:
        raise SweepError(f'{clash} in {where} are set by the sweep and cannot be specified directly.')


def _wsd_horizon(point: int, decay_epochs: int, warmup_epochs: int) -> int:
    """``scheduler.epochs`` that places a ``decay_epochs`` long WSD decay right after ``point`` completed epochs.

    timme always treats warmup as a schedule prefix, the factory adds it back to the total.
    """
    return point + decay_epochs - warmup_epochs


def _value_slug(value: Any) -> str:
    if isinstance(value, float):
        return f'{value:g}'
    return ''.join(c if c.isalnum() or c in '.-' else '_' for c in str(value))


def plan_sweep(
        config: dict,
        base_config: dict,
        sweep_dir: str,
) -> List[SweepJob]:
    """Expand a sweep config into the jobs to run. Pure, writes nothing.

    Args:
        config: Sweep configuration.
        base_config: Base training configuration.
        sweep_dir: Absolute output directory of the sweep.

    Returns:
        Jobs in launch order, dependencies before dependents.
    """
    sweep_cfg = config.get('sweep') or {}
    wsd = normalize_wsd(config['wsd']) if config.get('wsd') else None
    parameters = sweep_cfg.get('parameters') or {}
    # A base config may be a full saved training config, the keys the sweep sets are overridden rather than rejected
    _check_reserved(parameters, 'sweep.parameters', wsd is not None)
    if wsd is not None:
        sched = get_config_value(base_config, 'scheduler.sched')
        if sched not in (None, 'cosine', 'wsd'):  # cosine: the config default
            raise SweepError(f'A WSD sweep sets scheduler.sched=wsd, the base config has sched={sched}.')
        if get_config_value(base_config, 'model.no_resume_opt'):
            raise SweepError('WSD cooldowns must restore optimizer state, remove model.no_resume_opt.')
        if get_config_value(base_config, 'loader.train_size_schedule') == 'progressive':
            raise SweepError('WSD branches change scheduler.epochs, which also drives the progressive resolution '
                             'schedule. Use a constant loader.train_size_schedule.')

    method = sweep_cfg.get('method', 'grid')
    if method == 'grid':
        all_params = list(generate_grid_trials(parameters))
    elif method == 'random':
        all_params = list(generate_random_trials(parameters, sweep_cfg.get('num_trials', 20), sweep_cfg.get('seed', 42)))
    else:
        raise SweepError(f'Unknown sweep method: {method}')
    repeats = int(sweep_cfg.get('repeats', 1) or 1)
    if repeats > 1 and 'misc.seed' in parameters:
        raise SweepError('Use either sweep.repeats or a misc.seed parameter, not both.')

    jobs = []
    for index, params in enumerate(all_params):
        for repeat in range(repeats):
            trial_params = dict(params)
            if repeats > 1:
                trial_params['misc.seed'] = get_config_value(base_config, 'misc.seed', 42) + repeat
            trial_id = f'trial_{index:04d}' + (f'_r{repeat}' if repeats > 1 else '')
            trial_dir = os.path.join(sweep_dir, trial_id)
            trial_cfg = create_trial_config(base_config, trial_params)

            def _job(name, kind, experiment, overrides, end_epoch, deps=(), artifacts=(), wsd_info=None):
                cfg = create_trial_config(trial_cfg, overrides)
                set_config_value(cfg, 'misc.output', trial_dir)
                set_config_value(cfg, 'misc.experiment', experiment)
                return SweepJob(
                    job_id=f'{trial_id}/{name}',
                    trial_id=trial_id,
                    trial_index=index,
                    repeat=repeat,
                    kind=kind,
                    params=trial_params,
                    config=cfg,
                    trial_dir=trial_dir,
                    experiment=experiment,
                    end_epoch=end_epoch,
                    deps=list(deps),
                    artifacts=list(artifacts),
                    wsd=wsd_info,
                )

            if wsd is None:
                end_epoch = _scheduled_epochs(trial_cfg)
                jobs.append(_job('train', 'train', 'train', {'model.resume': 'auto'}, end_epoch))
                continue

            sched_cfg = _scheduler_config(trial_cfg)
            points = wsd['points']
            if points[0] <= sched_cfg.warmup_epochs:
                raise SweepError(
                    f'The first WSD point ({points[0]}) must be after the warmup '
                    f'({sched_cfg.warmup_epochs} epochs in {trial_id}).'
                )
            # The trunk runs one WSD schedule to the last point (+ a 1 epoch decay that is never reached), stopping
            # at each point. The stable phase is identical at any horizon, so the trunk can be extended later.
            trunk = {
                'scheduler.sched': 'wsd',
                'scheduler.epochs': _wsd_horizon(points[-1], 1, sched_cfg.warmup_epochs),
                'scheduler.decay_epochs': 1,
                'scheduler.lr_decay_fn': wsd['decay_fn'][0],
                'misc.save_epochs': list(points),
                'model.resume': 'auto',
            }
            prev_id = None
            for point in points:
                milestone = os.path.join(trial_dir, 'stable', f'milestone-{point}.pth.tar')
                stable = _job(
                    f'stable-{point}',
                    'wsd_stable',
                    'stable',
                    dict(trunk, **{'scheduler.stop_epoch': point}),
                    end_epoch=point,
                    deps=[prev_id] if prev_id else [],
                    artifacts=[milestone],
                    wsd_info={'point': point},
                )
                jobs.append(stable)
                prev_id = stable.job_id
                for decay_epochs in wsd['decay_epochs']:
                    for decay_fn in wsd['decay_fn']:
                        name = f'decay-p{point}-d{decay_epochs}-{_value_slug(decay_fn)}'
                        cooldown = {
                            'scheduler.sched': 'wsd',
                            'scheduler.epochs': _wsd_horizon(point, decay_epochs, sched_cfg.warmup_epochs),
                            'scheduler.decay_epochs': decay_epochs,
                            'scheduler.lr_decay_fn': decay_fn,
                            'model.resume': milestone,  # in-place 'auto' once the cooldown has its own checkpoint
                        }
                        jobs.append(_job(
                            name,
                            'wsd_cooldown',
                            name,
                            cooldown,
                            end_epoch=point + decay_epochs + sched_cfg.cooldown_epochs,
                            deps=[stable.job_id],
                            wsd_info={'point': point, 'decay_epochs': decay_epochs, 'decay_fn': decay_fn},
                        ))

    ids = [j.job_id for j in jobs]
    if len(set(ids)) != len(ids):
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        raise SweepError(f'Duplicate job ids {dupes[:3]}, make the swept values distinguishable.')
    return jobs


# ---------------------------------------------------------------------------
# job state
# ---------------------------------------------------------------------------


def summary_rows(path: str) -> List[Dict[str, Any]]:
    """Rows of a summary.csv, one per epoch. A resumed run may repeat an epoch, the latest row is kept."""
    if not os.path.isfile(path):
        return []
    by_epoch: Dict[int, Dict[str, Any]] = OrderedDict()
    with open(path, newline='') as f:
        for row in csv.DictReader(f):
            try:
                by_epoch[int(float(row['epoch']))] = row
            except (KeyError, ValueError, TypeError):
                continue
    return [by_epoch[k] for k in sorted(by_epoch)]


def completed_epochs(job: SweepJob) -> int:
    """Completed epochs recorded in the summary of a job's run dir."""
    rows = summary_rows(os.path.join(job.run_dir, 'summary.csv'))
    return int(float(rows[-1]['epoch'])) + 1 if rows else 0


def job_complete_on_disk(job: SweepJob) -> bool:
    """A job is complete when its run reached its end epoch and left its artifacts.

    The exit code alone isn't enough, the training apps exit cleanly when interrupted.
    """
    return completed_epochs(job) >= job.end_epoch and all(os.path.isfile(a) for a in job.artifacts)


def _tail(path: str, num_chars: int = 2000) -> str:
    try:
        with open(path, 'rb') as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - num_chars))
            return f.read().decode(errors='replace')
    except OSError:
        return ''


# ---------------------------------------------------------------------------
# execution
# ---------------------------------------------------------------------------


class GpuPool:
    """Free GPU groups, a job takes a group when it starts and returns it when it ends.

    Jobs of different length don't leave a GPU idle while another job queues for a busy one.
    """

    def __init__(self, gpus: Optional[List[int]], gpus_per_job: int = 1):
        if not gpus:
            self.groups: Deque[Optional[Tuple[int, ...]]] = deque([None])  # CPU / default device, one job at a time
            return
        if len(gpus) < gpus_per_job:
            raise SweepError(f'gpus_per_job={gpus_per_job} needs at least that many gpus, got {gpus}.')
        groups = [tuple(gpus[i:i + gpus_per_job]) for i in range(0, len(gpus) - gpus_per_job + 1, gpus_per_job)]
        self.groups = deque(groups)

    def __len__(self) -> int:
        return len(self.groups)

    def acquire(self) -> Optional[Tuple[int, ...]]:
        return self.groups.popleft()

    def release(self, group: Optional[Tuple[int, ...]]) -> None:
        self.groups.append(group)


class SweepRunner:
    """Run the jobs of a sweep on a GPU pool, launching each as soon as its dependencies completed."""

    def __init__(
            self,
            jobs: List[SweepJob],
            state: SweepState,
            state_path: str,
            gpus: Optional[List[int]] = None,
            gpus_per_job: int = 1,
            max_workers: int = 1,
            train_script: str = 'timme.apps.train_cls',
            timeout: Optional[float] = 86400,
    ):
        self.jobs = OrderedDict((j.job_id, j) for j in jobs)
        self.state = state
        self.state_path = state_path
        self.pool = GpuPool(gpus, gpus_per_job)
        self.gpus_per_job = gpus_per_job
        self.max_workers = max(1, min(max_workers, len(self.pool)))
        self.train_script = train_script
        self.timeout = timeout
        self._procs: Dict[str, subprocess.Popen] = {}
        self._lock = threading.Lock()

    def command(self, job: SweepJob) -> List[str]:
        """Command line for a job, ``python -m <module>`` for module paths, a script path otherwise."""
        target = ['-m', self.train_script] if not self.train_script.endswith('.py') else [self.train_script]
        launcher = [sys.executable]
        if self.gpus_per_job > 1:
            launcher += ['-m', 'torch.distributed.run', '--standalone', f'--nproc_per_node={self.gpus_per_job}']
        return launcher + target + ['-c', job.config_path]

    def job_config(self, job: SweepJob) -> dict:
        """The config a job launches with. An interrupted cooldown continues from its own last checkpoint."""
        cfg = job.config
        if job.kind == 'wsd_cooldown' and os.path.isfile(os.path.join(job.run_dir, 'last.pth.tar')):
            cfg = create_trial_config(cfg, {'model.resume': 'auto'})
        return cfg

    def write_job_files(self, job: SweepJob) -> None:
        os.makedirs(os.path.dirname(job.config_path), exist_ok=True)
        with open(job.config_path, 'w') as f:
            yaml.safe_dump(self.job_config(job), f, default_flow_style=False, sort_keys=False)
        params_path = os.path.join(job.trial_dir, 'params.json')
        if not os.path.exists(params_path):
            with open(params_path, 'w') as f:
                json.dump(job.params, f, indent=2)

    def run_job(self, job: SweepJob, gpus: Optional[Tuple[int, ...]]) -> Dict[str, Any]:
        """Run one job to completion as a subprocess, stdout / stderr appended to the job's log file."""
        self.write_job_files(job)
        os.makedirs(os.path.dirname(job.log_path), exist_ok=True)
        env = os.environ.copy()
        if gpus is not None:
            env['CUDA_VISIBLE_DEVICES'] = ','.join(str(g) for g in gpus)
        cmd = self.command(job)
        _logger.info(f'Starting {job.job_id} on {"GPU " + str(list(gpus)) if gpus is not None else "default device"}')
        returncode, error = None, None
        with open(job.log_path, 'a') as log:
            log.write(f'\n===== {datetime.now().isoformat(timespec="seconds")} {" ".join(cmd)}\n')
            log.flush()
            try:
                proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
            except OSError as e:
                return {'status': 'failed', 'error': f'Launch failed: {e}', 'gpus': list(gpus or [])}
            with self._lock:
                self._procs[job.job_id] = proc
            try:
                returncode = proc.wait(timeout=self.timeout)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
                error = f'Timeout ({self.timeout}s)'
            finally:
                with self._lock:
                    self._procs.pop(job.job_id, None)

        if error is None and returncode != 0:
            error = f'Exit code {returncode}:\n' + _tail(job.log_path)
        if error is None and not job_complete_on_disk(job):
            error = (
                f'Run ended after {completed_epochs(job)} of {job.end_epoch} epochs'
                + ('' if all(os.path.isfile(a) for a in job.artifacts) else f', missing {job.artifacts}')
            )
        return {
            'status': 'completed' if error is None else 'failed',
            'error': error,
            'returncode': returncode,
            'gpus': list(gpus or []),
            'log': job.log_path,
        }

    def _deps_status(self, job: SweepJob) -> str:
        statuses = [self.state.status(d) for d in job.deps]
        if any(s in ('failed', 'skipped') for s in statuses):
            return 'failed'
        return 'ready' if all(s == 'completed' for s in statuses) else 'waiting'

    def _record(self, job_id: str, result: Dict[str, Any]) -> None:
        self.state.jobs[job_id] = result
        self.state.save(self.state_path)

    def terminate(self) -> None:
        with self._lock:
            procs = list(self._procs.values())
        for proc in procs:
            proc.terminate()
        for proc in procs:
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                proc.kill()

    def run(self) -> None:
        pending = [j for j in self.jobs.values() if self.state.status(j.job_id) != 'completed']
        # a job finished by an earlier worker that died before recording it
        for job in list(pending):
            if self._deps_status(job) == 'ready' and job_complete_on_disk(job):
                self._record(job.job_id, {'status': 'completed', 'error': None})
                pending.remove(job)
        _logger.info(f'{len(pending)} of {len(self.jobs)} jobs to run on {self.max_workers} workers')

        running = {}
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            try:
                while True:
                    for job in list(pending):
                        if len(running) >= self.max_workers:
                            break
                        deps = self._deps_status(job)
                        if deps == 'failed':
                            pending.remove(job)
                            self._record(job.job_id, {'status': 'skipped', 'error': 'A dependency failed.'})
                        elif deps == 'ready':
                            pending.remove(job)
                            group = self.pool.acquire()
                            running[executor.submit(self.run_job, job, group)] = (job, group)
                    if not running:
                        break
                    done, _ = wait(running, return_when=FIRST_COMPLETED)
                    for future in done:
                        job, group = running.pop(future)
                        self.pool.release(group)
                        try:
                            result = future.result()
                        except Exception as e:  # a bug in the runner, keep the sweep going
                            result = {'status': 'failed', 'error': repr(e)}
                        self._record(job.job_id, result)
                        _logger.info(f'{job.job_id} {result["status"]}' + (
                            f': {result["error"].splitlines()[0]}' if result.get('error') else ''))
            except BaseException:
                _logger.warning('Sweep interrupted, stopping running jobs. Resume with --resume.')
                self.terminate()
                for job, _ in running.values():
                    self.state.jobs[job.job_id] = {'status': 'interrupted', 'error': 'Sweep interrupted.'}
                self.state.save(self.state_path)
                raise


# ---------------------------------------------------------------------------
# results
# ---------------------------------------------------------------------------


def _metric_column(row: Dict[str, Any], metric_name: str) -> Optional[str]:
    for candidate in (f'eval_{metric_name}', f'train_{metric_name}', metric_name):
        if candidate in row:
            return candidate
    return None


def _maximize(metric_cfg: dict, metric_col: str) -> bool:
    """Direction for the column results were collected on, which may be a loss fallback for the planned metric."""
    if metric_col.endswith(metric_cfg['name']):
        return metric_cfg.get('goal', 'maximize') == 'maximize'
    return not metric_col.endswith('loss')


def _to_float(value: Any) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def collect_results(
        jobs: List[SweepJob],
        state: SweepState,
        metric_cfg: dict,
) -> Tuple[List[Dict[str, Any]], str]:
    """One row per job with a summary, with the final and best values of the sweep metric.

    Without a validation set the summaries have no eval metrics, results then rank on train_loss so the sweep still
    reports. A diverged (nan) epoch is never the best, and runs with a nan final value rank last.

    Returns:
        Result rows, best first within each epoch budget, and the summary column ranked on.
    """
    metric_name = metric_cfg['name']
    results, metric_col = [], None
    for job in jobs:
        rows = summary_rows(os.path.join(job.run_dir, 'summary.csv'))
        if not rows:
            continue
        if metric_col is None:
            metric_col = _metric_column(rows[-1], metric_name)
            if metric_col is None and 'train_loss' in rows[-1]:
                _logger.warning(f'No {metric_name} in the summary of {job.job_id} (no validation set?), '
                                f'ranking by train_loss instead.')
                metric_col = 'train_loss'
            if metric_col is None:
                raise SweepError(f'Metric {metric_name} not found in {job.run_dir}, columns: {list(rows[-1])}')
        maximize = _maximize(metric_cfg, metric_col)
        # WSD trunk segments share one summary, a segment's rows are those up to its own end epoch
        values = []
        for r in rows:
            epoch, value = int(float(r['epoch'])), _to_float(r.get(metric_col))
            if value is not None and epoch < job.end_epoch:
                values.append((value, epoch))
        if not values:
            continue
        final_value, final_epoch = values[-1]
        finite = [v for v in values if not math.isnan(v[0])] or values
        best_value, best_epoch = (max if maximize else min)(finite, key=lambda v: (v[0], -v[1]))  # ties: earlier
        final_row = next(r for r in rows if int(float(r['epoch'])) == final_epoch)
        row = OrderedDict(trial=job.trial_id, job=job.name, kind=job.kind, repeat=job.repeat)
        row.update(job.params)
        wsd = job.wsd or {}
        if job.kind != 'train':
            row.update(point=wsd.get('point', ''), decay_epochs=wsd.get('decay_epochs', ''),
                       decay_fn=wsd.get('decay_fn', ''))
        row.update({
            'budget': job.end_epoch,
            'completed_epochs': final_epoch + 1,
            metric_col: final_value,
            f'best_{metric_col}': best_value,
            'best_epoch': best_epoch,
            'status': state.status(job.job_id),
            'dir': job.run_dir,
            '_metrics': {k: v for k, v in ((k, _to_float(v)) for k, v in final_row.items()) if v is not None},
        })
        results.append(row)
    metric_col = metric_col or metric_name
    if results:
        sign = -1 if _maximize(metric_cfg, metric_col) else 1
        # best first within each budget, nan (diverged) last
        results.sort(key=lambda r: (r['budget'], math.isnan(r[metric_col]), sign * r[metric_col]))
    return results, metric_col


def generate_sweep_report(
        jobs: List[SweepJob],
        state: SweepState,
        sweep_dir: str,
        metric_cfg: dict,
) -> List[Dict[str, Any]]:
    """Write sweep_report.json and sweep_results.csv for the jobs of a sweep.

    Returns:
        Result rows (see collect_results).
    """
    results, metric_col = collect_results(jobs, state, metric_cfg)
    statuses = [state.status(j.job_id) for j in jobs]
    report = {
        'sweep_id': state.sweep_id,
        'total_jobs': len(jobs),
        'completed_jobs': statuses.count('completed'),
        'failed_jobs': statuses.count('failed'),
        'skipped_jobs': statuses.count('skipped'),
        'metric': metric_col,
        'goal': 'maximize' if _maximize(metric_cfg, metric_col) else 'minimize',
        'best_by_budget': {},
        'top_results': [],
    }
    public = [OrderedDict((k, v) for k, v in r.items() if not k.startswith('_')) for r in results]
    for r in public:
        budget = str(r['budget'])
        if r['status'] == 'completed' and budget not in report['best_by_budget'] and not math.isnan(r[metric_col]):
            report['best_by_budget'][budget] = r
    report['top_results'] = public[:20]

    report_path = os.path.join(sweep_dir, 'sweep_report.json')
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2, default=str)
    _logger.info(f'Sweep report saved to {report_path}')
    for budget, best in report['best_by_budget'].items():
        _logger.info(f'Best at {budget} epochs: {best["trial"]}/{best["job"]} with {metric_col}={best[metric_col]:.4f}')

    if public:
        csv_path = os.path.join(sweep_dir, 'sweep_results.csv')
        columns = list(dict.fromkeys(k for r in public for k in r))
        with open(csv_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=columns)
            writer.writeheader()
            for r in public:
                writer.writerow({k: r.get(k, '') for k in columns})
        _logger.info(f'Sweep results CSV saved to {csv_path}')
    return results


# ---------------------------------------------------------------------------
# entry points
# ---------------------------------------------------------------------------


def find_sweep_dir(base_output_dir: str, config_hash: str) -> Optional[str]:
    """Newest sweep dir under ``base_output_dir`` planned from the same sweep config."""
    candidates = []
    for state_path in Path(base_output_dir).glob(f'*/{STATE_FILE}'):
        try:
            state = SweepState.load(str(state_path))
        except (OSError, ValueError, KeyError):
            continue
        if state.sweep_hash == config_hash:
            candidates.append((state_path.stat().st_mtime, str(state_path.parent)))
    return max(candidates)[1] if candidates else None


def run_sweep(
        config_path: str,
        resume: bool = False,
        train_script: str = 'timme.apps.train_cls',
        sweep_dir: Optional[str] = None,
        dry_run: bool = False,
        report_only: bool = False,
) -> List[SweepResult]:
    """Run hyperparameter sweep.

    Args:
        config_path: Path to sweep configuration YAML.
        resume: Continue the newest sweep planned from this config (or ``sweep_dir``). Completed jobs are skipped,
            failed and interrupted ones run again and continue from their own last checkpoint.
        train_script: Training script/module to use.
        sweep_dir: Explicit sweep directory, created or resumed.
        dry_run: Write the plan and job configs, run nothing.
        report_only: Collect results of an existing sweep, run nothing.

    Returns:
        List of SweepResult, one per job.

    Example::

        from timme.apps.sweep import run_sweep

        results = run_sweep('sweeps/lr_sweep.yaml')
        best = max(results, key=lambda r: r.metrics.get('eval_top1', 0))
        print(f"Best trial: {best.trial_id}, params: {best.params}")
    """
    config = load_sweep_config(config_path)
    sweep_cfg = config.get('sweep') or {}
    exec_cfg = config.get('execution') or {}
    metric_cfg = dict(sweep_cfg.get('metric') or {'name': 'top1'})
    metric_cfg.setdefault('goal', 'minimize' if 'loss' in metric_cfg['name'] else 'maximize')
    if metric_cfg['goal'] not in ('maximize', 'minimize'):
        raise SweepError(f"sweep.metric.goal must be maximize or minimize, got {metric_cfg['goal']}.")

    base_config = load_base_config(config, os.path.dirname(os.path.abspath(config_path)))
    config_hash = sweep_hash(config, base_config, train_script)
    base_output_dir = exec_cfg.get('output_dir', './output/sweeps')

    if sweep_dir is None and (resume or report_only):
        sweep_dir = find_sweep_dir(base_output_dir, config_hash)
        if sweep_dir is None:
            if report_only:
                raise SweepError(f'No sweep of {config_path} found under {base_output_dir}.')
            _logger.info(f'No sweep of {config_path} found under {base_output_dir}, starting a new one.')
    if sweep_dir is None:
        sweep_dir = os.path.join(base_output_dir, datetime.now().strftime('%Y%m%d-%H%M%S'))
    sweep_dir = os.path.abspath(sweep_dir)
    os.makedirs(sweep_dir, exist_ok=True)

    state_path = os.path.join(sweep_dir, STATE_FILE)
    if os.path.exists(state_path):
        state = SweepState.load(state_path)
        if state.sweep_hash != config_hash:
            raise SweepError(
                f'{sweep_dir} was planned from a different sweep config, plan changes need a new sweep directory.'
            )
        _logger.info(f'Resuming sweep {sweep_dir}')
    else:
        state = SweepState(sweep_id=os.path.basename(sweep_dir), config_path=config_path, sweep_hash=config_hash)

    jobs = plan_sweep(config, base_config, sweep_dir)
    _logger.info(f'Planned {len(jobs)} jobs ({len({j.trial_id for j in jobs})} trials)')
    state.save(state_path)

    runner = SweepRunner(
        jobs,
        state,
        state_path,
        gpus=exec_cfg.get('gpus', [0]),
        gpus_per_job=int(exec_cfg.get('gpus_per_job', 1) or 1),
        max_workers=exec_cfg.get('max_workers', 1),
        train_script=train_script,
        timeout=exec_cfg.get('timeout', 86400),
    )
    if dry_run:
        for job in jobs:
            runner.write_job_files(job)
        _logger.info(f'Wrote job configs under {sweep_dir}, nothing run (dry run).')
    elif not report_only:
        runner.run()

    results = generate_sweep_report(jobs, state, sweep_dir, metric_cfg)
    by_job = {(r['trial'], r['job']): r for r in results}
    out = []
    for job in jobs:
        r = by_job.get((job.trial_id, job.name))
        metrics = dict(r['_metrics']) if r else {}
        if r:
            metrics.update({k: r[k] for k in r if k.startswith('best_')}, best_epoch=r['best_epoch'])
        job_state = state.jobs.get(job.job_id, {})
        out.append(SweepResult(
            trial_id=job.trial_id,
            params=job.params,
            metrics=metrics,
            output_dir=job.run_dir,
            status=state.status(job.job_id),
            error=job_state.get('error'),
            job=job.name,
        ))
    return out


def main():
    """CLI entrypoint for hyperparameter sweeps."""
    parser = argparse.ArgumentParser(description='Hyperparameter sweep runner for timme training')
    parser.add_argument('config', type=str, help='Sweep configuration YAML file')
    parser.add_argument('--resume', action='store_true', help='Resume the newest sweep of this config')
    parser.add_argument('--sweep-dir', type=str, default=None, help='Explicit sweep directory to create or resume')
    parser.add_argument('--dry-run', action='store_true', help='Write job configs without running them')
    parser.add_argument('--report', action='store_true', help='Collect results of an existing sweep, run nothing')
    parser.add_argument(
        '--train-script',
        type=str,
        default='timme.apps.train_cls',
        help='Training script/module to use (default: timme.apps.train_cls)',
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    )
    try:
        run_sweep(
            args.config,
            resume=args.resume,
            train_script=args.train_script,
            sweep_dir=args.sweep_dir,
            dry_run=args.dry_run,
            report_only=args.report,
        )
    except SweepError as e:
        _logger.error(str(e))
        sys.exit(1)
    except KeyboardInterrupt:
        sys.exit(130)


if __name__ == '__main__':
    main()
