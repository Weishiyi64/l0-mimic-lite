#!/usr/bin/env python3
"""Evaluate every configured training motion for opt-in checkpoint selection.

This is a separate process/environment; it cannot reset the training simulation
or consume its RNG. Legacy eval.py and validate_pretrained_finetune.sh are unchanged.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

import active_adaptation as aa


def verify_loaded_actor(policy, checkpoint_state):
    """Canonical loaders can warn on a skipped module; selection must fail closed."""
    from active_adaptation.helpers import verify_policy_checkpoint
    verify_policy_checkpoint(policy, checkpoint_state, ("actor", "vecnorms"))


def evaluation_config(source, case: dict, checkpoint: Path, seed: int):
    cfg = OmegaConf.create(OmegaConf.to_container(source, resolve=True))
    OmegaConf.set_struct(cfg, False)
    cfg.checkpoint_path, cfg.checkpoint_load_mode = str(checkpoint), "eval"
    cfg.seed, cfg.headless, cfg.device = seed, True, "cuda:0"
    cfg.app.headless = True
    cfg.app.enable_cameras = cfg.task.enable_cameras = False
    cfg.task.num_envs = cfg.training_control.eval_num_envs
    cfg.task.max_episode_length = max(int(cfg.task.max_episode_length), case["frames"] + 50)
    cfg.task.command.start_from_zero = True
    cfg.task.command.rewind_prob = 0.0
    cfg.task.command.eval_at_full_curriculum = True
    cfg.task.command.motion_cfgs = {"selection": {
        "path": case["dataset"], "filenames": [case["filename"]],
        "weight": 1.0, "full_motion": True, "shard": False}}
    for key, value in (("motion_role_path", None), ("flight_acquisition_fraction", 0.0)):
        if key in cfg.task.command:
            cfg.task.command[key] = value
    for schedule in cfg.task.get("reward_weight_schedule", []):
        final = sorted(schedule.points, key=lambda point: point[0])[-1][1]
        cfg.task.reward[schedule.group][schedule.term].weight = final
    cfg.task.reward_weight_schedule = []
    for key in ("pace_enabled", "star_enabled"):
        if key in cfg.algo:
            cfg.algo[key] = False
    cfg.training_control.early_stop = cfg.training_control.select_best = False
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, help="Evaluate only this configured seed in an isolated worker")
    args = parser.parse_args()
    source = OmegaConf.load(args.config)
    result = {"checkpoint": str(args.checkpoint.resolve()), "clips": {},
              "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}
    try:
        seeds = list(source.training_control.eval_seeds)
        if args.seed is not None:
            if args.seed not in seeds:
                raise ValueError("Worker seed must belong to training_control.eval_seeds")
            seeds = [args.seed]
            # aa.init writes command_history.json without locking. Isolate that
            # startup log so concurrent seed/GPU workers cannot corrupt it.
            aa.CACHE_DIR = args.output.parent / f"seed_{args.seed}_runtime"
            aa.CACHE_DIR.mkdir(parents=True, exist_ok=True)
        aa.init(source, auto_rank=False)
        from active_adaptation.helpers import make_env_policy
        from mimic_lite_learning.selection_metrics import evaluate_first_episodes
        from mimic_lite_learning.training_control import ERROR_KEYS, ENDPOINT_KEYS

        result["checkpoint_sha256"] = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
        checkpoint_state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        for case in json.loads(args.panel.read_text()):
            samples = []
            for seed in seeds:
                cfg = evaluation_config(source, case, args.checkpoint, int(seed))
                # Startup randomization occurs during environment construction,
                # before make_env_policy calls env.set_seed.
                random.seed(int(seed))
                np.random.seed(int(seed))
                torch.manual_seed(int(seed))
                torch.cuda.reset_peak_memory_stats()
                env, policy = make_env_policy(cfg)
                try:
                    verify_loaded_actor(policy, checkpoint_state)
                    sample = evaluate_first_episodes(env, policy, case["frames"] + 10)
                    sample["gpu_peak_allocated_mb"] = torch.cuda.max_memory_allocated() / (1024 ** 2)
                    sample["seed"] = int(seed)
                    samples.append(sample)
                finally:
                    env.close()
                    del env, policy
                    gc.collect()
                    torch.cuda.empty_cache()
            keys = (*ERROR_KEYS, *ENDPOINT_KEYS, "progress", "first_episode_steps_mean")
            row = {key: sum(sample[key] for sample in samples) / len(samples) for key in keys}
            # Each seed and each motion must meet the safety/completion gate.
            row.update(completion_rate=min(sample["completion_rate"] for sample in samples),
                       abnormal_termination_rate=max(sample["abnormal_termination_rate"] for sample in samples),
                       seeds=samples, frames=case["frames"], sha256=case["sha256"])
            result["clips"][case["name"]] = row
            print("SELECTION_CLIP", case["name"], json.dumps(row, sort_keys=True), flush=True)
    except Exception as error:
        result["error"] = str(error)
        result["error_kind"] = "nonfinite" if isinstance(error, FloatingPointError) else "evaluation_error"
        raise
    finally:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
