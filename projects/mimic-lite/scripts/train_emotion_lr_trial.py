#!/usr/bin/env python3
"""Prepare/run a 3e-5 single-motion comparison without changing the old batch.

Copies the source run's frozen motion inputs and configuration, retains its base
initialization, budget and task, changes actor initial/max LR, and evaluates
every 100 updates with six checks of plateau patience.
Optional completed-run comparisons execute before production training.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import sys
import time

from omegaconf import OmegaConf

from train_emotion_batch import PROJECT, SCRIPTS, record_source, sha256, write_json
from train_batch_lower_recovery import check_gpu, finite_checkpoint, run
from mimic_lite_learning.checkpoint_comparison import select_checkpoints


def process_start(pid):
    return (Path("/proc") / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()[19]


def run_after_current(args, plan):
    """Pause only the dispatcher; its already-running child finishes normally."""
    pid = args.batch_pid
    command = (Path("/proc") / str(pid) / "cmdline").read_bytes().decode().split("\0")
    if not any(Path(arg).name == "train_emotion_batch.py" for arg in command):
        raise ValueError("--batch-pid is not an emotion batch dispatcher")
    batch_root = Path(command[command.index("--batch-root") + 1])
    if not batch_root.is_absolute():
        batch_root = (Path("/proc") / str(pid) / "cwd").resolve() / batch_root
    if args.after_experiment.parent.parent != batch_root.resolve():
        raise ValueError("Waiting experiment does not belong to this dispatcher")
    children = (Path("/proc") / str(pid) / "task" / str(pid) / "children").read_text().split()
    if not any((Path("/proc") / child / "cwd").resolve() == args.after_experiment / "train"
               for child in children):
        raise ValueError("Dispatcher is not currently waiting for the requested motion's training process")
    start = process_start(pid)
    record = args.experiment_root / "records/queue_status.json"
    queue = {"dispatcher_pid": pid, "dispatcher_start": start,
             "after_experiment": str(args.after_experiment), "state": "waiting_current_motion"}
    os.kill(pid, signal.SIGSTOP)
    write_json(record, queue)
    print("PAUSED_DISPATCHER", pid, "CURRENT_MOTION_CONTINUES", args.after_experiment, flush=True)
    try:
        while True:
            if process_start(pid) != start:
                raise RuntimeError("Batch dispatcher identity changed")
            status_path = args.after_experiment / "train/training_control/status.json"
            try:
                status = json.loads(status_path.read_text())
            except json.JSONDecodeError:
                time.sleep(20)
                continue
            reason = status.get("reason")
            if reason in ("plateau", "budget_exhausted", "validation_regression"):
                try:
                    check_gpu(args.gpu, args.eval_min_free_gpu_mb)
                except RuntimeError:
                    time.sleep(20)
                    continue
                break
            if reason is not None:
                raise RuntimeError(f"Current motion failed: {reason}")
            time.sleep(20)
        queue["state"] = "running_comparisons_and_trial"
        write_json(record, queue)
        train(args, plan)
        queue["state"] = "complete"
    except BaseException as error:
        queue.update(state="failed", error=str(error))
        raise
    finally:
        # Resume the old dispatcher after our GPU child processes have exited.
        # It records the completed motion and continues its original frozen plan.
        try:
            if process_start(pid) == start:
                os.kill(pid, signal.SIGCONT)
                queue["dispatcher_resumed"] = True
        except ProcessLookupError:
            queue["dispatcher_resumed"] = False
        except FileNotFoundError:
            queue["dispatcher_resumed"] = False
        write_json(record, queue)


def trial_config(source, output):
    if source.checkpoint_load_mode != "transfer":
        raise ValueError("LR comparison requires a source run initialized by transfer")
    overlay = OmegaConf.load(PROJECT / "cfg/recipes/l0_emotion_lr_trial.yaml")
    cfg = OmegaConf.merge(source, overlay)
    cfg.hydra.run.dir = str(output / "train")
    cfg.exp_name = str(source.exp_name) + "_lr3e5"
    cfg.wandb.name, cfg.wandb.id = cfg.exp_name, None
    return cfg


def prepare(args):
    if args.experiment_root.exists():
        raise FileExistsError("Trial directory exists; use --run-prepared or a new directory")
    select_checkpoints(args.source_experiment, 2000)
    source_path = args.source_experiment / "configs/finetune.yaml"
    source = OmegaConf.load(source_path)
    actual = OmegaConf.load(args.source_experiment / "train/cfg.yaml")
    source = OmegaConf.merge(source, actual)
    cfg = trial_config(source, args.experiment_root)
    configs = args.experiment_root / "configs"
    configs.mkdir(parents=True)
    record_source(args.experiment_root / "records")
    files = {}
    for name, motion in cfg.task.command.motion_cfgs.items():
        destination = args.experiment_root / "inputs" / name
        shutil.copytree(motion.path, destination)
        motion.path = str(destination)
        for path in destination.rglob("*"):
            if path.is_file():
                files[str(path.relative_to(args.experiment_root))] = sha256(path)
    OmegaConf.save(cfg, configs / "finetune.yaml")
    files["configs/finetune.yaml"] = sha256(configs / "finetune.yaml")
    plan = {"source_experiment": str(args.source_experiment), "source_config_sha256": sha256(source_path),
            "checkpoint": cfg.checkpoint_path, "checkpoint_sha256": sha256(cfg.checkpoint_path),
            "learning_changes": OmegaConf.to_container(OmegaConf.load(PROJECT / "cfg/recipes/l0_emotion_lr_trial.yaml")),
            "compare_experiments": [str(path.resolve()) for path in args.compare_experiment], "files": files}
    write_json(args.experiment_root / "trial_plan.json", plan)
    print("PREPARED", args.experiment_root, flush=True)
    return plan


def train(args, plan):
    root = args.experiment_root
    if sha256(plan["checkpoint"]) != plan["checkpoint_sha256"]:
        raise ValueError("Base checkpoint changed")
    for relative, expected in plan["files"].items():
        if sha256(root / relative) != expected:
            raise ValueError(f"Prepared trial changed: {relative}")
    with (root / ".trial.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f'This trial is already running: {root}; do not launch a second copy') from error
        if (root / "train").exists():
            raise FileExistsError("Trial training already exists; refusing overwrite/resume")
        record_source(root / "records" / ("launch_" + time.strftime("%Y%m%d_%H%M%S")))
        command = [sys.executable, SCRIPTS / "train.py", "--config-path", root / "configs", "--config-name", "finetune"]
        smoke = root / ("smoke_" + time.strftime("%Y%m%d_%H%M%S"))
        check_gpu(args.gpu, args.eval_min_free_gpu_mb)
        run([*command, "task.num_envs=16", "total_iters=2", "checkpoint_interval=2", "upload_interval=2",
             "training_control.early_stop=false", "training_control.select_best=false", "wandb.mode=disabled",
             f"hydra.run.dir={smoke}"], root / "records/smoke.log")
        finite_checkpoint(smoke / "checkpoint_latest.pt")
        for index, experiment in enumerate(plan["compare_experiments"]):
            report = root / "comparisons" / f"{index}_{Path(experiment).name}.json"
            if report.exists():
                saved = json.loads(report.read_text())
                if saved.get("complete") and saved["experiment"] == experiment:
                    continue
                raise ValueError(f"Incomplete comparison: {report}; choose a new trial directory")
            check_gpu(args.gpu, args.eval_min_free_gpu_mb)
            run([sys.executable, SCRIPTS / "compare_motion_checkpoints.py", "--experiment", experiment,
                 "--output", report, "--gpu", args.gpu,
                 "--min-free-gpu-mb", str(args.eval_min_free_gpu_mb)], report.with_suffix(".log"))
        check_gpu(args.gpu, args.min_free_gpu_mb)
        run(command, root / "records/train.log")
        finite_checkpoint(root / "train/checkpoint_latest.pt")
        status = json.loads((root / "train/training_control/status.json").read_text())
        if status["reason"] not in ("plateau", "budget_exhausted", "validation_regression"):
            raise RuntimeError(f"Training failed: {status}")
        write_json(root / "records/training_outcome.json", status)
        print("TRIAL_COMPLETE", root, status["reason"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-experiment", type=Path, help="Completed baseline motion run; required when preparing")
    parser.add_argument("--experiment-root", type=Path, help="Default: experiments/<timestamp>_<motion>_lr3e5")
    parser.add_argument("--compare-experiment", type=Path, action="append", default=[],
                        help="Completed motion to validate before training; repeatable, frozen during preparation")
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--min-free-gpu-mb", type=int, default=12288,
                        help="Free VRAM required before production training, MiB (default: 12288)")
    parser.add_argument("--eval-min-free-gpu-mb", type=int, default=4096,
                        help="Free VRAM required before smoke/comparison, MiB (default: 4096)")
    parser.add_argument("--after-experiment", type=Path,
                        help="With --run-prepared and --batch-pid: wait for the current motion to finish")
    parser.add_argument("--batch-pid", type=int,
                        help="Pause ONLY this batch dispatcher while its current child finishes; resume after trial")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--prepare-only", action="store_true")
    modes.add_argument("--run-prepared", action="store_true")
    args = parser.parse_args()
    if args.min_free_gpu_mb <= 0 or args.eval_min_free_gpu_mb <= 0:
        parser.error("GPU memory thresholds must be positive")
    if (args.after_experiment is None) != (args.batch_pid is None) or (args.after_experiment and not args.run_prepared):
        parser.error("--after-experiment and --batch-pid must be used together with --run-prepared")
    if args.after_experiment:
        args.after_experiment = args.after_experiment.resolve()
    if args.run_prepared:
        if args.experiment_root is None or args.compare_experiment or args.source_experiment:
            parser.error("--run-prepared requires --experiment-root and uses its frozen source/comparison list")
    elif args.source_experiment is None:
        parser.error("--source-experiment is required when preparing")
    if args.source_experiment:
        args.source_experiment = args.source_experiment.resolve()
    args.experiment_root = (args.experiment_root or PROJECT / "experiments" /
                           (time.strftime("%Y%m%d_%H%M%S") + "_" + args.source_experiment.name + "_lr3e5")).resolve()
    os.environ.update(CUDA_VISIBLE_DEVICES=args.gpu, HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                      MIMIC_LITE_LOCAL_ASSETS_ONLY="1", MUJOCO_GL="egl")
    plan = json.loads((args.experiment_root / "trial_plan.json").read_text()) if args.run_prepared else prepare(args)
    if not args.prepare_only:
        if args.after_experiment:
            run_after_current(args, plan)
        else:
            train(args, plan)


if __name__ == "__main__":
    main()
