#!/usr/bin/env python3
"""Compare base, best <= N, final best and last of one completed motion run.

Evaluate deterministic first episodes on held-out seeds. Report bidirectional
Gaussian KL on common observations from early-best and final-best rollouts,
separating mean and variance terms. No training files are modified.
With --compare-experiment, compare the selected best checkpoints of two
compatible LR trials instead of four checkpoints within a single run.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import random

import numpy as np
import torch
from omegaconf import OmegaConf

from train_batch_lower_recovery import check_gpu
from train_emotion_batch import record_source, sha256, write_json
from mimic_lite_learning.checkpoint_comparison import (
    PolicyComparison, PolicyProbe, select_checkpoints, validate_lr_trial_pair,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, required=True, help="Completed single-motion experiment directory")
    parser.add_argument("--compare-experiment", type=Path,
                        help="Compare both selected best checkpoints; requires a compatible LR trial of the same motion")
    parser.add_argument("--output", type=Path, required=True, help="New JSON report path; refuses overwrite")
    parser.add_argument("--before", type=int, default=2000, help="Early selected-best iteration cutoff (inclusive)")
    parser.add_argument("--seeds", type=int, nargs="+", default=[31415, 27182, 16180], help="Held-out evaluation seeds")
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--gpu", default="0", help="Physical GPU index or UUID")
    parser.add_argument("--min-free-gpu-mb", type=int, default=4096,
                        help="Free VRAM required before evaluation, MiB (default: 4096)")
    args = parser.parse_args()
    args.experiment, args.output = args.experiment.resolve(), args.output.resolve()
    if args.output.exists():
        parser.error("Output already exists; choose a new report path")
    if args.num_envs < 1 or args.before < 0 or args.min_free_gpu_mb <= 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Require positive num-envs/memory threshold, nonnegative before and unique seeds")
    paths = select_checkpoints(args.experiment, args.before)
    source = OmegaConf.load(args.experiment / "train/cfg.yaml")
    if set(args.seeds) & set(source.training_control.eval_seeds):
        parser.error("Comparison seeds must be held out from model selection")
    if source.algo.get("rollout_amp_dtype") is not None:
        parser.error("This comparison supports the current ordinary, full-precision emotion PPO actor")
    panel = json.loads((args.experiment / "train/training_control/panel.json").read_text())
    checked_panel = list(panel)
    if args.compare_experiment is not None:
        args.compare_experiment = args.compare_experiment.resolve()
        other = OmegaConf.load(args.compare_experiment / "train/cfg.yaml")
        other_panel = json.loads((args.compare_experiment / "train/training_control/panel.json").read_text())
        validate_lr_trial_pair(source, other, panel, other_panel)
        if set(args.seeds) & set(other.training_control.eval_seeds):
            parser.error("Comparison seeds must be held out from both experiments' model selection")
        paths = {"baseline_best": paths["final_best"],
                 "trial_best": select_checkpoints(args.compare_experiment, args.before)["final_best"]}
        checked_panel.extend(other_panel)
    for case in checked_panel:
        if sha256(Path(case["dataset"]) / case["filename"]) != case["sha256"]:
            raise ValueError("Evaluation motion changed since training")
    source.training_control.eval_num_envs = args.num_envs
    os.environ.update(CUDA_VISIBLE_DEVICES=args.gpu, HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                      MIMIC_LITE_LOCAL_ASSETS_ONLY="1", MUJOCO_GL="egl")
    check_gpu(args.gpu, args.min_free_gpu_mb)
    import active_adaptation as aa
    aa.init(source, auto_rank=False)
    from active_adaptation.helpers import make_env_policy
    from eval_training_control import evaluation_config, verify_loaded_actor
    from mimic_lite.assets.l0_v2 import L0_V2_JOINT_NAMES
    from mimic_lite_learning.selection_metrics import evaluate_first_episodes

    states = {name: torch.load(path, map_location="cpu", weights_only=False, mmap=True)
              for name, path in paths.items()}
    result = {"experiment": str(args.experiment), "before": args.before, "seeds": args.seeds,
              "compare_experiment": str(args.compare_experiment) if args.compare_experiment else None,
              "comparison_mode": "cross_experiment_best" if args.compare_experiment else "within_experiment",
              "checkpoints": {name: {"path": str(path), "sha256": sha256(path)} for name, path in paths.items()},
              "semantics": {"kl": "raw diagonal Gaussian, summed over 21 joints, averaged over active first-episode observations",
                            "observations": "same raw inputs to every actor; results separated by rollout driver and seed",
                            "target_delta": "mean action difference times action scale, before delay and smoothing; radians"},
              "evaluations": {}}
    record_source(args.output.parent / (args.output.stem + "_records"))
    try:
        for driver, path in paths.items():
            result["evaluations"][driver] = {}
            for case in panel:
                samples = []
                for seed in args.seeds:
                    cfg = evaluation_config(source, case, path, seed)
                    random.seed(seed)
                    np.random.seed(seed)
                    torch.manual_seed(seed)
                    env, policy = make_env_policy(cfg)
                    comparison = None
                    try:
                        verify_loaded_actor(policy, states[driver])
                        if args.compare_experiment is not None or driver in ("early_best", "final_best"):
                            action = env.base_env.input_managers["action"]
                            if list(action.joint_names) != list(L0_V2_JOINT_NAMES):
                                raise ValueError("Action order is not canonical L0")
                            probes = {name: PolicyProbe(policy, state) for name, state in states.items()}
                            comparison = PolicyComparison(probes, action.joint_names, action.action_scaling)
                        sample = evaluate_first_episodes(env, policy, case["frames"] + 10, comparison)
                        sample["seed"] = seed
                        if comparison is not None:
                            sample["policy_comparison"] = comparison.summary()
                            if "early_best" in paths and paths["early_best"] == paths["final_best"]:
                                same = sample["policy_comparison"]["pairs"]["early_best__final_best"]
                                if same["forward"]["kl_sum_mean"] != 0 or same["target_mae_rad"] != 0:
                                    raise ValueError("Identical checkpoints produced different policy outputs")
                        samples.append(sample)
                        print("COMPARED", driver, case["name"], seed,
                              "joint_mae", sample["joint_pos_mae_rad"], flush=True)
                    finally:
                        env.close()
                        del env, policy, comparison
                        if "probes" in locals():
                            del probes
                        gc.collect()
                        torch.cuda.empty_cache()
                result["evaluations"][driver][case["name"]] = samples
                write_json(args.output, result)
        result["complete"] = True
    except Exception as error:
        result["error"] = str(error)
        raise
    finally:
        write_json(args.output, result)


if __name__ == "__main__":
    main()
