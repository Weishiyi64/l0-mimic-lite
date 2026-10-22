#!/usr/bin/env python3
"""User-run CPU/build/smoke/parity/performance gates for three actuator modes.

Uses an existing resolved L0 training config and checkpoint. All GPU jobs are
serial, memory-admitted, offline and isolated from the source experiment.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import shutil
import sys

from omegaconf import OmegaConf

from train_batch_lower_recovery import check_gpu, finite_checkpoint, run

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT.parents[1]
SCRIPTS = PROJECT / "scripts"
MODES = ("groups", "two_group_serial", "two_group_dual")


def training_config(source, directory, mode, num_envs, iters, *, timing=False,
                    profile=False, stages=False, cpus=()):
    cfg = OmegaConf.create(OmegaConf.to_container(source, resolve=True))
    OmegaConf.set_struct(cfg, False)
    cfg.device = "cuda:0"
    cfg.task.num_envs = num_envs
    cfg.task.sim.fuse_pd_tn = True
    cfg.task.sim.actuator_submit_mode = mode
    cfg.task.sim.actuator_timing = timing
    cfg.task.sim.actuator_check_outputs = False
    cfg.task.sim.actuator_cpu_ids = list(cpus) if mode == "two_group_dual" else []
    cfg.total_iters = iters
    # eval and transfer filter identical checkpoint keys in helpers.py. eval
    # additionally CPU-stages stored optimizer tensors. train.py still trains.
    cfg.checkpoint_load_mode = "eval"
    cfg.strict_checkpoint_loading = True
    cfg.training_control.early_stop = cfg.training_control.select_best = False
    cfg.wandb.mode = "disabled"
    cfg.wandb.id = None
    cfg.wandb.name = cfg.exp_name = f"actuator_{mode}"
    if "tensorboard" in cfg:
        cfg.tensorboard.log_dir = str(directory / "tensorboard")
    cfg.headless, cfg.app.headless, cfg.app.enable_cameras = True, True, False
    cfg.checkpoint_interval = cfg.upload_interval = iters
    cfg.hydra = {"run": {"dir": str(directory)}, "job": {"chdir": True}}
    cfg.profiling = {"enabled": profile, "stages": stages,
                     "warmup_iters": 20, "measure_iters": 30,
                     "trace_iters": 3 if stages else 0, "trace_windows": 2,
                     "trace_gap_iters": 3, "nvtx": False}
    return cfg


def summarize(root):
    rows = []
    for mode in MODES:
        baseline = root / "profile" / mode / "plain/profiling/summary.json"
        detail = root / "profile" / mode / "stages/profiling/summary.json"
        if not baseline.is_file() or not detail.is_file():
            continue
        base, stages = json.loads(baseline.read_text()), json.loads(detail.read_text())
        if not base["complete"] or not stages["complete"]:
            raise RuntimeError(f"Incomplete measurement for {mode}")
        wall = stages["wall_s"]["mean"]
        selected = {}
        for stage in stages["stages"]:
            if stage["path"][-1].startswith("actuator_"):
                mean = stage["inclusive_s_per_iteration"]["mean"]
                selected[stage["path"][-1]] = {
                    "host_ms_per_iteration": mean * 1000,
                    "inclusive_iteration_wall_percent": mean / wall * 100,
                    "exclusive_iteration_wall_percent": stage["exclusive_wall_percent"],
                }
        rows.append({"mode": mode, "plain_wall_ms": base["wall_s"]["median"] * 1000,
                     "plain_main_cpu_ms": base["main_thread_cpu_s"]["median"] * 1000,
                     "instrumented_wall_ms": stages["wall_s"]["median"] * 1000,
                     "stages": selected})
    if rows:
        baseline = rows[0]["plain_wall_ms"]
        for row in rows:
            row["speedup_vs_groups"] = baseline / row["plain_wall_ms"]
        (root / "comparison.json").write_text(json.dumps({
            "rows": rows,
            "semantics": "Use plain whole-iteration times for speed. Inclusive host scopes "
                         "nest and include CUDA waits; GPU times and helper CPU times are "
                         "separate, not percentages to add together. Runs are sequential; "
                         "shared-GPU load and clocks can confound small differences.",
        }, indent=2) + "\n")
        print(json.dumps(rows, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path,
                        help="Existing resolved config, e.g. train/.hydra/config.yaml")
    parser.add_argument("--checkpoint", type=Path, help="Override source checkpoint_path")
    parser.add_argument("--output-dir", type=Path, default=PROJECT / "experiments" /
                        f"{datetime.now():%Y%m%d_%H%M%S}_actuator_submit")
    parser.add_argument("--stage", choices=("cpu", "build", "smoke", "parity", "profile", "all"),
                        default="smoke")
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--min-free-gpu-mb", type=int, default=4096)
    parser.add_argument("--num-envs", type=int, default=4096,
                        help="Capacity/parity/performance environment count; smoke always 16")
    parser.add_argument("--steps", type=int, default=32, help="Parity control steps")
    parser.add_argument("--cpu-ids", nargs=2, type=int, default=[])
    args = parser.parse_args()
    if args.num_envs < 1 or args.steps < 1 or args.min_free_gpu_mb < 1:
        parser.error("Environment count, steps and memory threshold must be positive")
    source = OmegaConf.load(args.config.resolve())
    OmegaConf.set_struct(source, False)
    if source.backend != "mjlab" or not source.task.robot.name.startswith("l0_v5"):
        raise ValueError("Use the actual L0 V5 MJLab training configuration")
    checkpoint = (args.checkpoint or Path(source.checkpoint_path)).resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    source.checkpoint_path = str(checkpoint)
    root = args.output_dir.resolve()
    if not root.is_relative_to((PROJECT / "experiments").resolve()):
        raise ValueError("Output must be under projects/mimic-lite/experiments/")
    root.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.gpu),
               HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
               MIMIC_LITE_LOCAL_ASSETS_ONLY="1", MUJOCO_GL="egl",
               HYDRA_FULL_ERROR="1", AA_PROFILE_SYNC_TIMERS="0",
               ANY4HDMI_CACHE_BUILD_BATCH_SIZE=os.environ.get("ANY4HDMI_CACHE_BUILD_BATCH_SIZE", "256"))
    env["PYTHONPATH"] = os.pathsep.join((str(PROJECT), str(ROOT), env.get("PYTHONPATH", "")))
    env.pop("MIMIC_LITE_TEST_CUDA", None)  # CPU stage must remain CPU-only.
    for name in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT"):
        env.pop(name, None)
    stages = ("cpu", "build", "smoke", "parity", "profile") if args.stage == "all" else (args.stage,)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for stage in stages:
            destination = root / stage
            destination.mkdir()  # Refuse to overwrite an earlier stage/result.
            if stage == "cpu":
                for pattern in ("test_pd_tn_fusion.py", "test_actuator_submit.py",
                                "test_native_submit_loader.py"):
                    run([sys.executable, "-m", "unittest", "discover", "-s", PROJECT / "tests",
                         "-p", pattern, "-v"], destination / f"{pattern}.log", env=env)
                continue
            if stage == "build":
                run([sys.executable, SCRIPTS / "build_actuator_submit.py"],
                    destination / "build.log", env=env)
                continue
            for mode in MODES:
                if stage == "parity":
                    check_gpu(args.gpu, args.min_free_gpu_mb)
                    output = destination / mode
                    config_dir = destination / "configs" / mode
                    config_dir.mkdir(parents=True)
                    config = training_config(source, output, mode, args.num_envs, 2)
                    path = config_dir / "parity.yaml"
                    OmegaConf.save(config, path)
                    command = [sys.executable, SCRIPTS / "validate_pd_tn_fusion.py",
                               "--config", path, "--output-dir", output,
                               "--mode", "fused" if mode == "groups" else mode,
                               "--num-envs", args.num_envs, "--steps", args.steps]
                    if args.cpu_ids and mode == "two_group_dual":
                        command += ["--cpu-ids", *args.cpu_ids]
                    run(command, destination / f"{mode}.log", env=env)
                    continue
                variants = ("plain", "stages") if stage == "profile" else ("smoke",)
                for variant in variants:
                    output = destination / mode / variant
                    num_envs = 16 if stage == "smoke" else args.num_envs
                    iters = 2 if stage == "smoke" else (60 if variant == "stages" else 51)
                    cfg = training_config(source, output, mode, num_envs, iters,
                                          timing=variant == "stages", profile=stage == "profile",
                                          stages=variant == "stages", cpus=args.cpu_ids)
                    config_dir = destination / "configs" / mode / variant
                    config_dir.mkdir(parents=True)
                    OmegaConf.save(cfg, config_dir / "run.yaml")
                    check_gpu(args.gpu, args.min_free_gpu_mb)
                    run([sys.executable, SCRIPTS / "train.py", "--config-path", config_dir,
                         "--config-name", "run"], destination / f"{mode}_{variant}.log", env=env)
                    latest = output / "checkpoint_latest.pt"
                    finite_checkpoint(latest)
                    # W&B disabled mode can put files in /tmp/wandb. Retain
                    # the verified checkpoint inside the experiment directory.
                    checkpoint = latest.resolve(strict=True)
                    if not checkpoint.is_relative_to(output):
                        retained = output / "checkpoint_validated.pt"
                        shutil.copy2(checkpoint, retained)
                        latest.unlink()
                        latest.symlink_to(retained.name)
                    if mode != "groups":
                        submitted = json.loads((output / "actuator_submit.json").read_text())
                        if (submitted["mode"] != mode or submitted["calls"] < 1 or
                                submitted["native"]["host_threads"] !=
                                (2 if mode == "two_group_dual" else 1)):
                            raise RuntimeError(f"Missing expected actuator path: {output}")
                    if stage == "profile":
                        summary = json.loads((output / "profiling/summary.json").read_text())
                        if not summary["complete"]:
                            raise RuntimeError(f"Incomplete profiling window: {output}")
                        if variant == "stages":
                            run([sys.executable, SCRIPTS / "summarize_training_profile.py",
                                 output / "profiling", "--baseline",
                                 destination / mode / "plain/profiling"],
                                destination / f"{mode}_analysis.log", env=env)
        summarize(root)
        (root / f"{args.stage}_complete.json").write_text(json.dumps({
            "stages": stages, "config": str(args.config.resolve()),
            "checkpoint": str(checkpoint), "num_envs": args.num_envs,
            "cpu_ids": args.cpu_ids, "gpu": args.gpu,
        }, indent=2) + "\n")
    print(f"Completed {args.stage}: {root}", flush=True)


if __name__ == "__main__":
    main()
