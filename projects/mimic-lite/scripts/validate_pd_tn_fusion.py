#!/usr/bin/env python3
"""Record a fixed-seed L0 rollout for eager/fused comparison.

Run each mode in a separate process with the same resolved training config.
The fused mode also compares every applied torque against the installed MJLab
PD + original TN path and profiles one warmed compute per actuator group.
This diagnostic deliberately synchronizes/copies data; it is not a speed test.
Check nvidia-smi before launch, as for the other evaluation entry points.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random

import numpy as np
import torch
from omegaconf import OmegaConf

import active_adaptation as aa


@torch.inference_mode()
def validate(args):
    cfg = OmegaConf.load(args.config)
    OmegaConf.set_struct(cfg, False)
    cfg.task.num_envs, cfg.seed = args.num_envs, args.seed
    batched = args.mode in ("two_group_serial", "two_group_dual")
    cfg.task.sim.fuse_pd_tn = args.mode != "eager"
    cfg.task.sim.actuator_submit_mode = args.mode if batched else "groups"
    cfg.task.sim.actuator_check_outputs = batched
    cfg.task.sim.actuator_timing = False
    cfg.task.sim.actuator_cpu_ids = args.cpu_ids if args.mode == "two_group_dual" else []
    cfg.checkpoint_load_mode, cfg.headless = "eval", True
    cfg.app.headless, cfg.app.enable_cameras = True, False
    cfg.training_control.early_stop = cfg.training_control.select_best = False
    cfg.wandb.mode = "disabled"
    OmegaConf.resolve(cfg)
    OmegaConf.save(cfg, args.output_dir / "config.yaml")
    aa.CACHE_DIR = args.output_dir
    aa.init(cfg, auto_rank=False)
    from mjlab.actuator import IdealPdActuator
    from torchrl.envs.utils import ExplorationType, set_exploration_type
    from active_adaptation.learning.modules.vecnorm import VecNorm
    from active_adaptation.helpers import make_env_policy, verify_policy_checkpoint
    from mimic_lite.assets.tn_actuator import TnMotorActuator

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    env, policy = make_env_policy(cfg)
    try:
        checkpoint = torch.load(cfg.checkpoint_path, map_location="cpu", weights_only=False)
        verify_policy_checkpoint(policy, checkpoint, ("actor", "vecnorms"))
        del checkpoint
        env.eval()
        policy.eval()
        robot = env.base_env.scene.articulations["robot"]
        actuators = [act for act in robot.actuators if isinstance(act, TnMotorActuator)]
        if not actuators:
            raise ValueError("Validation requires L0 PD/TN actuators")
        reports, original_computes = [], []
        for act in actuators:
            original = act.compute
            original_computes.append(original)
            if args.mode == "fused":
                if act._compute_pd_tn is None:
                    raise ValueError("Requested fusion was not enabled")
                report = {"motor": act.cfg.motor_type, "joints": act._target_names,
                          "calls": 0, "elements": 0,
                          "max_abs_error": torch.zeros((), device=env.device),
                          "different_elements": torch.zeros((), dtype=torch.int64, device=env.device),
                          "outside_tolerance": torch.zeros((), dtype=torch.bool, device=env.device)}
                reports.append(report)

                def checked(cmd, act=act, original=original, report=report):
                    fused = original(cmd)
                    act._joint_vel.copy_(cmd.vel)
                    eager = IdealPdActuator.compute(act, cmd)
                    error = (fused - eager).abs()
                    report["max_abs_error"] = torch.maximum(report["max_abs_error"], error.max())
                    report["different_elements"] += (fused != eager).sum()
                    report["outside_tolerance"] |= (
                        ~torch.isfinite(fused) | ~torch.isfinite(eager) |
                        (error > 1e-5 + 1e-6 * eager.abs())
                    ).any()
                    report["calls"] += 1
                    report["elements"] += fused.numel()
                    return fused

                act.compute = checked

        trace = {}

        def record(key, tensor):
            trace.setdefault(key, []).append(tensor.detach().cpu().clone())

        rollout = policy.get_rollout_policy("eval")
        with VecNorm.freeze(), set_exploration_type(ExplorationType.DETERMINISTIC):
            carry = env.reset()
            for _ in range(args.steps):
                for key in ("policy", "command"):
                    record(key, carry[key])
                carry = rollout(carry)
                record("action", carry["action"])
                td, carry = env.step_and_maybe_reset(carry)
                for key in ("reward", "done", "terminated", "truncated"):
                    record(key, td["next", key])
                for key in ("joint_pos", "joint_vel", "root_link_pos_w", "root_link_quat_w"):
                    record(key, getattr(robot.data, key))
                for name in env.base_env.termination_funcs:
                    record(f"termination/{name}", td["next", "stats", "termination", name])
        trace = {key: torch.stack(values) for key, values in trace.items()}
        if not all(torch.isfinite(value).all() for value in trace.values()):
            raise FloatingPointError("Non-finite rollout data")
        torch.save(trace, args.output_dir / "trajectory.pt")

        kernel_counts = {}
        if args.mode == "fused":
            commands = [act.get_command(robot.data) for act in actuators]
            for mode in ("eager", "fused"):
                torch.cuda.synchronize()
                with torch.profiler.profile(activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ]) as prof:
                    for act, cmd, original in zip(actuators, commands, original_computes):
                        if mode == "eager":
                            act._joint_vel.copy_(cmd.vel)
                            IdealPdActuator.compute(act, cmd)
                        else:
                            original(cmd)
                    torch.cuda.synchronize()
                trace_path = args.output_dir / f"{mode}_compute_trace.json"
                prof.export_chrome_trace(str(trace_path))
                # CUDA events also contain compiled-region annotations/copies.
                # Only Chrome's kernel category represents kernel launches.
                events = json.loads(trace_path.read_text())["traceEvents"]
                kernel_counts[mode] = sum(event.get("cat") == "kernel" for event in events)
            if kernel_counts["fused"] != len(actuators):
                raise AssertionError(f"Expected one CUDA kernel per group: {kernel_counts}")

        for report in reports:
            for key in ("max_abs_error", "different_elements", "outside_tolerance"):
                report[key] = report[key].item()
            if report["outside_tolerance"]:
                raise AssertionError(f"Torque mismatch: {report}")
        if batched:
            executor = robot.actuator_executor
            if not executor.checked_calls or executor.checked_calls != executor.calls:
                raise AssertionError("Missing same-step torque comparisons")
            reports.append({"calls": executor.calls, "checked_calls": executor.checked_calls,
                            "max_abs_error": executor.max_error,
                            "group_joints": [group["names"] for group in executor.groups]})
        result = {"mode": args.mode, "steps": args.steps, "num_envs": args.num_envs,
                  "seed": args.seed, "checkpoint": str(cfg.checkpoint_path),
                  "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                  "physics_dt": env.base_env.physics_dt, "control_dt": env.base_env.step_dt,
                  "torque_checks": reports, "compute_kernel_counts": kernel_counts,
                  "trajectory_shapes": {key: list(value.shape) for key, value in trace.items()}}
        (args.output_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2), flush=True)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--mode", choices=("eager", "fused", "two_group_serial", "two_group_dual"), required=True)
    parser.add_argument("--cpu-ids", type=int, nargs=2, default=[])
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--num-envs", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.steps <= 0 or args.num_envs <= 0:
        parser.error("steps and num-envs must be positive")
    args.config = args.config.resolve()
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    os.chdir(args.output_dir)
    validate(args)


if __name__ == "__main__":
    main()
