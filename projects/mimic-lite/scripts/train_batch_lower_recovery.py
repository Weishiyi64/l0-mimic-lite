#!/usr/bin/env python3
"""Seven L0 fine-tunes from the ORIGINAL base PT, with a shared wall-time budget.

Run through train_batch_lower_recovery.sh for the configured Conda environment.
All GPU work uses canonical train.py. --prepare-only never launches the simulator;
--check-only exercises two updates per stage and never launches production training.
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import time

from omegaconf import OmegaConf

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT.parents[1]
SCRIPTS = PROJECT / 'scripts'
TASKS = (
    'tracking-act-0002-l0', 'tracking-act-0003-l0',
    'tracking-act-0004-respect-l0', 'tracking-act-0004-standup-l0',
    'tracking-act-0010-l0', 'tracking-act-0015-l0', 'tracking-act-0023-l0',
)


def run(command, log: Path, *, env=None):
    log.parent.mkdir(parents=True, exist_ok=True)
    print(f'RUN {shlex.join(map(str, command))}\nLOG {log}', flush=True)
    with log.open('w') as stream:
        result = subprocess.run(list(map(str, command)), cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, env=env)
    if result.returncode:
        print(log.read_text(errors='replace')[-8000:], file=sys.stderr)
        raise RuntimeError(f'Exit {result.returncode}: see {log}')


def check_gpu(gpu, min_free_mb=12288):
    """Admit by available VRAM; another compute process is not a rejection."""
    if min_free_mb <= 0:
        raise ValueError('Minimum free GPU memory must be positive')
    subprocess.run(['nvidia-smi'], check=True)
    result = subprocess.check_output(['nvidia-smi', '-i', gpu, '--query-gpu=uuid,memory.free',
                                      '--format=csv,noheader,nounits'], text=True).strip()
    if '\n' in result or len(result.split(',')) != 2:
        raise ValueError('Select exactly one physical GPU index or UUID')
    uuid, available = [item.strip() for item in result.split(',')]
    if not uuid.startswith('GPU-'):
        raise ValueError('Select exactly one physical GPU index or UUID')
    try:
        free_mb = int(available)
    except ValueError as error:
        raise RuntimeError(f'Could not read GPU {gpu} free memory: {available}') from error
    if free_mb < min_free_mb:
        raise RuntimeError(f'GPU {gpu} has {free_mb} MiB free; requires at least {min_free_mb} MiB')
    print(f'GPU_READY {gpu}: {free_mb} MiB free, required {min_free_mb} MiB', flush=True)
    return free_mb


def load_recipe(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    seen, batch, configs, weights, common = set(), {}, {task: {} for task in TASKS}, {}, {}
    for row in rows:
        scope, key = row['scope'], row['parameter']
        if (scope, key) in seen:
            raise ValueError(f'Duplicate recipe key: {scope}/{key}')
        seen.add((scope, key))
        value = json.loads(row['value_json'])
        if scope == 'batch':
            if key not in ('budget_hours', 'reserve_minutes'):
                raise ValueError(f'Unknown batch key: {key}')
            batch[key] = value
        elif scope == 'all' or scope in TASKS:
            if key == 'budget_weight':
                weights[scope] = value
            else:
                (common if scope == 'all' else configs[scope])[key] = value
        else:
            raise ValueError(f'Unknown recipe scope: {scope}')
    configs = {task: {**common, **configs[task]} for task in TASKS}
    weights = {task: weights.get(task, weights.get('all', 0)) for task in TASKS}
    if any(not math.isfinite(v) or v <= 0 for v in weights.values()):
        raise ValueError('Every task requires a positive budget_weight')
    if set(batch) != {'budget_hours', 'reserve_minutes'}:
        raise ValueError('Missing batch budget/reserve')
    return batch, configs, weights


def dump_csv(cfg, path):
    def flatten(value, prefix=''):
        if isinstance(value, dict):
            for key, child in value.items():
                yield from flatten(child, f'{prefix}.{key}' if prefix else key)
        else:
            yield prefix, json.dumps(value, ensure_ascii=False, allow_nan=False)
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['parameter', 'value_json'])
        writer.writerows(flatten(OmegaConf.to_container(cfg, resolve=True)))


def audit_reference_limits(motion_path, manifest_path, factor, output):
    """Read-only joint-name audit; never modify reference poses or MJCF ranges."""
    import mujoco
    import numpy as np
    manifest = json.loads(manifest_path.read_text())
    names = manifest['qpos_names'][7:]
    model = mujoco.MjModel.from_xml_path(str(ROOT / 'l0_v5_description/mjcf/l0.xml'))
    with np.load(motion_path, allow_pickle=False) as data:
        q = data['qpos'][:, 7:]
    rows = []
    for column, name in enumerate(names):
        if not re.fullmatch(r'.*_(hip_.*|knee|ankle_.*)_joint', name):
            continue
        index = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        assert index >= 0
        low, high = model.jnt_range[index]
        mid, width = (low + high) / 2, high - low
        def violation(soft):
            return np.maximum(mid - width*soft/2 - q[:, column], 0) + np.maximum(q[:, column] - mid - width*soft/2, 0)
        rows.append({'joint': name, 'hard_min_rad': float(low), 'hard_max_rad': float(high),
                     'reference_min_rad': float(q[:, column].min()), 'reference_max_rad': float(q[:, column].max()),
                     'hard_violation_max_rad': float(violation(1).max()),
                     'old_soft_violation_max_rad': float(violation(.9).max()),
                     'new_soft_violation_max_rad': float(violation(factor).max())})
    with output.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    hard = [(r['joint'], r['hard_violation_max_rad']) for r in rows if r['hard_violation_max_rad'] > 1e-6]
    if hard:
        print(f'REFERENCE_LIMIT_MISMATCH {motion_path.name}: {hard}. '
              'The source reference exceeds V5 physical limits; exact tracking is not feasible within these ranges.', flush=True)


def prepare(task, changes, args):
    from mimic_lite_learning.training_control import last_reward_change, validate_options
    exp = args.batch_root / task
    records = exp / 'records'
    records.mkdir(parents=True)
    run([sys.executable, SCRIPTS / 'prepare_l0_motion_finetune.py', '--task', task,
         '--checkpoint', args.base_pt, '--dataset-root', args.dataset_root,
         '--output-dir', exp, '--num-envs', changes['task.num_envs'],
         '--total-iters', changes['total_iters']], records / 'preparation.log')
    folder = exp / 'configs'
    source = OmegaConf.load(folder / 'base_resolved.yaml')
    task_config = OmegaConf.load(folder / 'task_resolved.yaml')
    asset = PROJECT / 'mimic_lite/assets/l0_v2.py'
    names = next(ast.literal_eval(n.value) for n in ast.parse(asset.read_text()).body
                 if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and
                     t.id == 'L0_V2_JOINT_NAMES' for t in n.targets))
    lower = [n for n in names if re.fullmatch(r'.*_(hip_.*|knee|ankle_.*)_joint', n)]
    assert len(names) == 21 and len(lower) == 12
    for name in ('finetune', 'evaluation'):
        cfg = OmegaConf.load(folder / f'{name}.yaml')
        OmegaConf.set_struct(cfg, False)
        for key, value in changes.items():
            # Only existing Hydra fields are accepted. A typo must not become
            # an unused setting that looks successfully configured.
            node = cfg
            for part in key.split('.'):
                node = node[part]
            OmegaConf.update(cfg, key, value, merge=False)
        assert cfg.task.name == task_config.name and cfg.backend == 'mjlab'
        assert cfg.checkpoint_load_mode == 'transfer'
        assert Path(cfg.checkpoint_path).resolve() == args.base_pt
        assert cfg.task.command.use_motion_upper_body and cfg.task.command.upper_motion_probability == 1
        assert cfg.algo.freeze_rollout_vecnorm and cfg.algo.load_noise_scale is None
        assert not cfg.algo.pace_enabled and not cfg.algo.star_enabled
        assert 0 < cfg.algo.adaptive_lr_min <= cfg.algo.policy_lr <= cfg.algo.adaptive_lr_max
        assert cfg.algo.critic_lr > 0 and cfg.algo.max_grad_norm > 0
        assert cfg.training_control.early_stop and cfg.training_control.select_best
        validate_options(OmegaConf.to_container(cfg.training_control, resolve=True))
        ready = last_reward_change(cfg.task)
        ready = ready + cfg.training_control.reward_settle_iters if ready else 0
        assert cfg.total_iters > max(ready, cfg.training_control.min_iters)
        reward = cfg.task.reward.tracking.joint_pos
        assert reward._target_ == 'mimic_lite.joint_pos_tracking_product'
        selected = [n for n in names if any(re.fullmatch(p, n) for p in reward.joint_names)]
        assert selected == lower, selected
        assert reward.weight > 0 and reward.sigma > 0  # Positive tracking reward.
        for key in ('observation', 'input', 'robot', 'randomization', 'l0_action_scaling', 'sim'):
            assert cfg.task[key] == source.task[key], f'Unexpected interface/physics change: {key}'
        # Diagnostic-only terms: group and terms stay disabled for optimization.
        metrics = cfg.task.reward.tracking_metrics
        assert not metrics._enabled_
        for key, joints in [('lower_joint_pos', lower), *[(f'joint_{n}', [n]) for n in lower]]:
            metrics[key] = {'_target_': 'mimic_lite.joint_pos_error', 'joint_names': joints,
                            'weight': 1.0, 'enabled': False}
        if name == 'evaluation':
            cfg.checkpoint_load_mode = 'eval'
            cfg.task.num_envs = cfg.training_control.eval_num_envs
            cfg.task.command.start_from_zero = True
            cfg.training_control.early_stop = cfg.training_control.select_best = False
        cfg.exp_name = task + '_lower_recovery'
        cfg.wandb.tags = ['base_10000_restart', 'lower_recovery', 'early_stop', 'select_best']
        cfg.wandb.mode, cfg.wandb.id = 'offline', None
        OmegaConf.save(cfg, folder / f'{name}.yaml')
    cfg = OmegaConf.load(folder / 'finetune.yaml')
    dump_csv(cfg, exp / 'training_config_resolved.csv')
    run([sys.executable, SCRIPTS / 'train.py', '--config-path', folder, '--config-name',
         'finetune', '--cfg', 'job', '--resolve'], records / 'config_resolution.log')
    OmegaConf.save(cfg, records / 'finetune_resolved.yaml', resolve=True)
    prep = json.loads((folder / 'preparation.json').read_text())
    manifest = args.dataset_root / f'ACT-{task.split("-")[2]}' / 'manifest.json'
    # The manifest is next to this repository's single-motion NPZ files.
    paths = [Path(prep['motion']), manifest, asset]
    (records / 'input_sha256.json').write_text(json.dumps(
        {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}, indent=2) + '\n')
    audit_reference_limits(Path(prep['motion']), manifest,
                           cfg.task.reward.loco.joint_pos_limits.soft_factor,
                           records / 'reference_joint_limits.csv')
    return exp


def finite_checkpoint(path):
    import torch
    from collections.abc import Mapping
    state = torch.load(path, map_location='cpu', weights_only=False)
    def visit(value):
        if isinstance(value, torch.Tensor):
            if not torch.isfinite(value).all():
                raise FloatingPointError(f'Nonfinite tensor in {path}')
            return 1
        if isinstance(value, Mapping):
            return sum(visit(v) for v in value.values())
        if isinstance(value, (tuple, list)):
            return sum(visit(v) for v in value)
        return 0
    assert 'cfg' in state and visit(state['policy']) > 0


def preflight(exp, gpu):
    cfg = OmegaConf.load(exp / 'configs/finetune.yaml')
    for stage in ('smoke', 'capacity'):
        check_gpu(gpu)
        extra = ['task.num_envs=16', 'training_control.early_stop=false',
                 'training_control.select_best=false'] if stage == 'smoke' else []
        run([sys.executable, SCRIPTS / 'train.py', '--config-path', exp / 'configs',
             '--config-name', 'finetune', 'total_iters=2', 'checkpoint_interval=2',
             'upload_interval=2', 'training_control.max_train_seconds=0',
             '++strict_checkpoint_loading=true', 'wandb.mode=disabled',
             f'hydra.run.dir={exp / stage}', *extra], exp / 'records' / f'{stage}.log')
        finite_checkpoint(exp / stage / 'checkpoint_latest.pt')
        rows = [json.loads(s) for s in (exp / stage / 'metrics.jsonl').read_text().splitlines()]
        rows = [r for r in rows if 'actor/lr' in r]
        assert len(rows) == 2
        assert all(cfg.algo.adaptive_lr_min <= r['actor/lr'] <= cfg.algo.adaptive_lr_max for r in rows)
        assert all(r['critic/lr'] == cfg.algo.critic_lr for r in rows)
        assert all('reward.tracking_metrics/lower_joint_pos' in r for r in rows)
    control = exp / 'capacity/training_control'
    status = json.loads((control / 'status.json').read_text())
    assert status['reason'] == 'budget_exhausted' and status['actual_updates'] == 2, status
    assert (exp / 'capacity/checkpoint_best.pt').is_file()
    assert (exp / 'capacity/checkpoint_latest.pt').resolve() == (exp / 'capacity/checkpoint_best.pt').resolve()
    for label in ('baseline', 'iteration_2'):
        row = next(iter(json.loads((control / label / 'report.json').read_text())['clips'].values()))
        assert [s['seed'] for s in row['seeds']] == list(cfg.training_control.eval_seeds)
        assert all(s['num_envs'] == cfg.training_control.eval_num_envs for s in row['seeds'])
        assert row['completion_rate'] >= cfg.training_control.completion_rate_min
        assert row['abnormal_termination_rate'] <= cfg.training_control.abnormal_termination_rate_max
    (exp / 'records/preflight_pass.json').write_text(json.dumps(status, indent=2) + '\n')
    print(f'PREFLIGHT_PASS {exp.name}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', default='0')
    parser.add_argument('--batch-root', type=Path, default=PROJECT / 'experiments' /
                        (time.strftime('%Y%m%d_%H%M%S') + '_batch_lower_recovery'))
    parser.add_argument('--config-csv', type=Path, default=PROJECT / 'cfg/recipes/l0_batch_lower_recovery.csv')
    parser.add_argument('--base-pt', type=Path, default=ROOT / 'checkpoints/base_o47xcbco/checkpoint_10000.pt')
    parser.add_argument('--dataset-root', type=Path, default=ROOT / 'dataset')
    parser.add_argument('--budget-hours', type=float, help='Total including preparation/checks; default 12.5 from CSV')
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--prepare-only', action='store_true')
    modes.add_argument('--check-only', action='store_true')
    parser.add_argument('--check-tasks', help='Comma-separated subset for --check-only; default all seven')
    args = parser.parse_args()
    for name in ('batch_root', 'config_csv', 'base_pt', 'dataset_root'):
        setattr(args, name, getattr(args, name).resolve())
    if args.batch_root.exists():
        parser.error(f'Existing batch directory; use a new --batch-root: {args.batch_root}')
    if args.check_tasks and not args.check_only:
        parser.error('--check-tasks is only supported with --check-only')
    selected = args.check_tasks.split(',') if args.check_tasks else list(TASKS)
    if len(set(selected)) != len(selected) or not set(selected) <= set(TASKS):
        parser.error('Unknown/duplicate --check-tasks')
    batch, configs, weights = load_recipe(args.config_csv)
    hours = args.budget_hours if args.budget_hours is not None else batch['budget_hours']
    if not math.isfinite(hours) or hours <= 0 or not 0 <= batch['reserve_minutes'] < hours * 60:
        parser.error('Invalid time budget/reserve')
    os.environ.update(CUDA_VISIBLE_DEVICES=args.gpu, L0_DATASET_ROOT=str(args.dataset_root),
                      HF_HUB_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1', MIMIC_LITE_LOCAL_ASSETS_ONLY='1')
    started = time.monotonic()
    deadline = started + hours * 3600
    finite_checkpoint(args.base_pt)
    records = args.batch_root / 'records'
    records.mkdir(parents=True)
    shutil.copy2(args.config_csv, records / 'recipe.csv')
    for path in (Path(__file__), Path(__file__).with_suffix('.sh')):
        shutil.copy2(path, records / path.name)
    for command, name in ((['git', 'rev-parse', 'HEAD'], 'source_commit.txt'),
                          (['git', 'status', '--short'], 'source_status.txt')):
        (records / name).write_text(subprocess.check_output(command, cwd=ROOT, text=True))
    (records / 'base_sha256.json').write_text(json.dumps({str(args.base_pt):
        hashlib.sha256(args.base_pt.read_bytes()).hexdigest()}, indent=2) + '\n')
    (records / 'launch_command.txt').write_text(shlex.join([sys.executable, *sys.argv]) + '\n')
    total_weight = sum(weights.values())
    with (args.batch_root / 'budget_plan.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['task', 'budget_weight', 'initial_share_minutes_before_checks', 'max_updates', 'initial_checkpoint'])
        for task in TASKS:
            writer.writerow([task, weights[task], round((hours*60-batch['reserve_minutes'])*weights[task]/total_weight, 1),
                             configs[task]['total_iters'], str(args.base_pt)])
    experiments = {task: prepare(task, configs[task], args) for task in TASKS}
    if args.prepare_only:
        print(f'PREPARED all seven tasks; no simulation/training: {args.batch_root}')
        return
    for task in selected:
        preflight(experiments[task], args.gpu)
    if args.check_only:
        print(f'CHECKS_COMPLETE {selected}; production training NOT launched: {args.batch_root}')
        return
    outcomes = []
    for index, task in enumerate(TASKS):
        # All checks have finished. Redistribute early-stop savings to remaining
        # tasks, while reserving time for construction, final saves and eval overshoot.
        remaining = deadline - time.monotonic() - batch['reserve_minutes'] * 60
        if remaining < 60:
            raise RuntimeError(f'Batch time budget exhausted before {task}; completed tasks remain saved')
        seconds = max(1, int(remaining * weights[task] / sum(weights[t] for t in TASKS[index:])))
        exp = experiments[task]
        cfg = OmegaConf.load(exp / 'configs/finetune.yaml')
        cfg.training_control.max_train_seconds = seconds
        OmegaConf.save(cfg, exp / 'configs/finetune.yaml')
        OmegaConf.save(cfg, exp / 'records/finetune_resolved.yaml', resolve=True)
        dump_csv(cfg, exp / 'training_config_resolved.csv')
        check_gpu(args.gpu)
        run([sys.executable, SCRIPTS / 'train.py', '--config-path', exp / 'configs',
             '--config-name', 'finetune', 'wandb.mode=offline', f'hydra.run.dir={exp / "train"}'],
            exp / 'records/train.log')
        finite_checkpoint(exp / 'train/checkpoint_latest.pt')
        status = json.loads((exp / 'train/training_control/status.json').read_text())
        outcome = {'task': task, 'allocated_seconds': seconds, **status}
        outcomes.append(outcome)
        (args.batch_root / 'outcomes.json').write_text(json.dumps(outcomes, indent=2) + '\n')
        print(f'DONE {task}: {status["reason"]}, updates={status["actual_updates"]}, '
              f'best={status.get("best_iteration")}', flush=True)
    print(f'BATCH_COMPLETE elapsed={(time.monotonic()-started)/3600:.2f} h: {args.batch_root}')
    print('Validation/export/sim2sim is separate from this training budget. For each task run:')
    print(f'bash {SCRIPTS / "validate_pretrained_finetune.sh"} --exp <task-directory> '
          f'--base-pt {args.base_pt} --gpu {args.gpu}')


if __name__ == '__main__':
    main()
