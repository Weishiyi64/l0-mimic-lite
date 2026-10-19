#!/usr/bin/env python3
"""Prepare and run independent emotion-motion fine-tunes through train.py.

Use batch_train_emotions_primary.sh / batch_train_emotions_remaining.sh.
Preparation copies validated NPZ inputs; it never changes dataset or runs a GPU.
Every motion starts from the same base PT with fresh optimizer/counters.
Formal training is retried once when it finishes without a valid best
checkpoint. Failed attempts are archived; a second failure is recorded and the
dispatcher continues without exporting a last checkpoint as if it were best.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from prepare_l0_motion_finetune import canonical_joint_names, validate_motion
from train_batch_lower_recovery import check_gpu, finite_checkpoint, run
from export_emotion_batch_onnx import export_one
from mimic_lite_learning.training_control import validate_options

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT.parents[1]
SCRIPTS = PROJECT / "scripts"
MODEL = ROOT / "l0_v5_description/mjcf/l0.xml"
RECIPES = (
    "l0_emotions_primary",
    "l0_emotions_remaining",
    "l0_new_emotions_group_a",
    "l0_new_emotions_group_b",
    "l0_new_emotions_gpu4",
    "l0_new_emotions_gpu5",
    "l0_new_emotions_gpu6",
    "l0_new_emotions_gpu7",
)
CACHE_BUILD_DEVICE = "cpu"
CACHE_BUILD_BATCH_SIZE = "1024"
TERMINAL_REASONS = ("budget_exhausted", "plateau", "validation_regression")
DEFAULT_MAX_TRAINING_ATTEMPTS = 2


def configure_cache_build() -> None:
    """Bound one-time motion-cache memory without changing cached FK values."""
    os.environ.setdefault("ANY4HDMI_CACHE_BUILD_DEVICE", CACHE_BUILD_DEVICE)
    os.environ.setdefault("ANY4HDMI_CACHE_BUILD_BATCH_SIZE", CACHE_BUILD_BATCH_SIZE)


def gpu_preflight(gpu: str, allow_active_gpu: bool) -> None:
    if not allow_active_gpu:
        check_gpu(gpu)
        return
    subprocess.run(["nvidia-smi", "-i", gpu], check=True, stdout=subprocess.DEVNULL)
    print(f"WARNING GPU {gpu}: active compute jobs explicitly allowed by launch option", flush=True)


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def inventory(root, selection, only_motion=None):
    """Select groups minus explicit motion exclusions; report other missing NPZs."""
    if only_motion is not None and not re.fullmatch(
        r"[A-Za-z0-9_-]+/[A-Za-z0-9_-]+", only_motion
    ):
        raise ValueError("--motion must use the exact group/motion name without an extension")
    groups = {p.name for p in root.iterdir() if p.is_dir()}
    included = selection.include_groups
    chosen = groups if included is None else set(included)
    if chosen - groups:
        raise ValueError(f"Missing emotion groups: {sorted(chosen - groups)}")
    chosen -= set(selection.exclude_groups)
    if only_motion is not None:
        requested_group = only_motion.split("/", 1)[0]
        if requested_group not in chosen:
            raise ValueError(f"Requested motion group is outside this recipe: {requested_group}")
        chosen = {requested_group}
    excluded = set(selection.get("exclude_motions", []))
    for key in excluded:
        if not re.fullmatch(r"[A-Za-z0-9_-]+/[A-Za-z0-9_-]+", key):
            raise ValueError(f"exclude_motions must use exact group/motion names without extensions: {key}")
    motions, missing, ids = [], [], set()
    for group in sorted(chosen):
        files = sorted((root / group).rglob("*.npz"))
        for path in files:
            key = f"{group}/{path.stem}"
            if only_motion is not None and key != only_motion:
                continue
            if key in excluded:
                continue
            if not re.fullmatch(r"[A-Za-z0-9_-]+/[A-Za-z0-9_-]+", key):
                raise ValueError(f"Group/motion names must use letters, digits, '_' or '-': {key}")
            task = "tracking-emotion-" + key.replace("/", "-").replace("_", "-").lower() + "-l0"
            if task in ids:
                raise ValueError(f"Duplicate emotion motion ID: {key}")
            ids.add(task)
            motions.append({"key": key, "group": group, "task": task, "source": str(path.resolve())})
        for bvh in sorted((root / group).rglob("*.bvh")):
            key = f"{group}/{bvh.stem}"
            if (only_motion is not None and key != only_motion) or key in excluded:
                continue
            if not bvh.with_suffix(".npz").is_file():
                failure = bvh.parent / "conversion_failure.json"
                reason = (json.loads(failure.read_text()).get("reason", "conversion failed")
                          if failure.is_file() else "NPZ has not been converted")
                missing.append({"source": str(bvh.resolve()), "reason": reason})
        if not files and not list((root / group).rglob("*.bvh")):
            raise ValueError(f"Empty emotion group: {group}")
    if not motions:
        raise ValueError("No emotion NPZ motions found")
    return sorted(chosen), motions, missing


def compose_recipe(recipe, output):
    os.environ.update(L0_REPO_ROOT=str(ROOT), L0_EMOTION_EXP=str(output))
    with initialize_config_dir(config_dir=str(PROJECT / "cfg/recipes"), version_base=None):
        cfg = compose(config_name=recipe, return_hydra_config=True)
    # Keep only the job/run Hydra fields; runtime interpolations cannot resolve
    # outside Hydra. Resolving here produces a standalone config for train.py.
    cfg.hydra = {"job": {"chdir": True}, "run": {"dir": str(output / "train")}}
    return OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))


def record_source(folder):
    folder.mkdir(parents=True, exist_ok=True)
    for command, name in ((["git", "rev-parse", "HEAD"], "source_commit.txt"),
                          (["git", "status", "--short"], "source_status.txt")):
        (folder / name).write_text(subprocess.check_output(command, cwd=ROOT, text=True))
    (folder / "launch_command.txt").write_text(shlex.join([sys.executable, *sys.argv]) + "\n")


def snapshot_motion(row, output, names):
    source = Path(row["source"])
    folder = output / "inputs" / row["key"]
    folder.mkdir(parents=True)
    motion = folder / source.name
    motion.write_bytes(source.read_bytes())
    # V5's MJCF qpos order differs from the policy ABI.  Keep qpos in model
    # order for FK; the dataset loader later selects policy joints by name.
    frames = validate_motion(motion, names, allow_joint_reorder=True)
    with np.load(motion, allow_pickle=False) as data:
        if "joint_names" not in data:
            raise ValueError(f"{source}: emotion NPZ requires explicit joint_names")
        if "qvel" in data and not np.isfinite(data["qvel"]).all():
            raise ValueError(f"{source}: non-finite qvel")
        bvh = source.with_suffix(".bvh")
        if bvh.is_file() and "source_sha256" in data and str(data["source_sha256"].item()) != sha256(bvh):
            raise ValueError(f"{source}: NPZ does not match current BVH; finish conversion first")
        if "model_xml_sha256" in data and str(data["model_xml_sha256"].item()) != sha256(MODEL):
            raise ValueError(f"{source}: NPZ was converted against a different MJCF")
        motion_joint_names = data["joint_names"].tolist()
    manifest = {"format_version": 2, "dataset_name": row["task"], "mjcf": str(MODEL),
                "motions_subdir": ".", "timestep": .02, "qpos_dim": 28, "num_motions": 1,
                "qpos_names": ["root_x", "root_y", "root_z", "root_qw", "root_qx", "root_qy", "root_qz", *motion_joint_names]}
    write_json(folder / "manifest.json", manifest)
    report = source.parent / "reports" / f"{source.stem}.json"
    if report.is_file():
        (folder / "conversion_report.json").write_bytes(report.read_bytes())
    return motion, frames


def motion_configs(template, row, motion, frames, output, checkpoint):
    cfg = OmegaConf.create(OmegaConf.to_container(template, resolve=True))
    cfg.pop("batch")
    cfg.task.name = "L0V5Emotion_" + row["key"].replace("/", "_")
    # Assignment is essential: merging would retain the old ACT0002 motion.
    cfg.task.command.motion_cfgs = {"emotion": {"path": str(motion.parent), "weight": 1.,
                                              "full_motion": True, "filenames": [motion.name]}}
    cfg.checkpoint_path, cfg.checkpoint_load_mode = str(checkpoint), "transfer"
    cfg.exp_name = cfg.wandb.name = row["task"]
    cfg.wandb.id = None
    cfg.hydra.run.dir = str(output / "train")
    # A batch-level TensorBoard root makes every motion a named run, e.g.
    # fearful/L0_AfraidToLeave, so all formal curves can be compared at once.
    batch_root = output.parents[1]
    cfg.tensorboard.log_dir = str(batch_root / "tensorboard" / row["key"])
    cfg.strict_checkpoint_loading = True
    evaluation = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    evaluation.checkpoint_load_mode = "eval"
    evaluation.training_control.early_stop = evaluation.training_control.select_best = False
    evaluation.task.num_envs = cfg.training_control.eval_num_envs
    evaluation.task.command.start_from_zero = True
    evaluation.task.max_episode_length = max(int(cfg.task.max_episode_length), frames + 50)
    evaluation.export_only, evaluation.render_seconds = False, 0
    evaluation.eval_steps = frames + 50
    evaluation.eval_output = str(output / "evaluation/rollout.pt")
    evaluation.eval_summary_output = str(output / "evaluation/summary.json")
    evaluation.hydra.run.dir = str(output / "evaluation/run")
    return cfg, evaluation


def prepare(args):
    if args.batch_root.exists():
        raise FileExistsError("Existing batch directory: use --run-prepared or a new --batch-root")
    template = compose_recipe(args.recipe, args.batch_root)
    if args.num_envs is not None:
        if args.num_envs <= 0:
            raise ValueError("--num-envs must be positive")
        template.task.num_envs = args.num_envs
    groups, motions, missing = inventory(args.dataset_root, template.batch, args.motion)
    validate_options(OmegaConf.to_container(template.training_control, resolve=True))
    finite_checkpoint(args.base_pt)
    state = torch.load(args.base_pt, map_location="cpu", weights_only=False)
    source = OmegaConf.create(state["cfg"])
    if source.algo._target_ != template.algo._target_:
        raise ValueError("Base checkpoint must be the compatible ordinary PPO policy")
    if source.task.robot.name not in ("l0_v2", "l0_v5_wbc_pd"):
        raise ValueError("Base checkpoint must use the original L0 V2 or V5 WBC-PD asset")
    if template.task.robot.name != "l0_v5_wbc_pd":
        raise ValueError("Emotion fine-tune target must use V5 WBC-PD")
    for key in ("observation", "input", "randomization", "l0_action_scaling"):
        if source.task[key] != template.task[key]:
            raise ValueError(f"Base checkpoint contract differs: task.{key}")
    for key in ("actor_hidden_dims", "critic_hidden_dims", "encoder_hidden_dims", "in_keys",
                "actor_in_keys", "encoder_in_keys", "latent_dim", "layer_norm", "vecnorm"):
        if source.algo[key] != template.algo[key]:
            raise ValueError(f"Base checkpoint network differs: algo.{key}")
    del state
    records = args.batch_root / "records"
    record_source(records)
    OmegaConf.save(template, records / "batch_recipe_resolved.yaml")
    plan = {"recipe": args.recipe, "groups": groups, "dataset_root": str(args.dataset_root),
            "selected_motion": args.motion,
            "checkpoint": str(args.base_pt), "checkpoint_sha256": sha256(args.base_pt),
            "cache_build": {"device": os.environ["ANY4HDMI_CACHE_BUILD_DEVICE"],
                            "batch_size": int(os.environ["ANY4HDMI_CACHE_BUILD_BATCH_SIZE"])},
            "excluded_motions": sorted(template.batch.get("exclude_motions", [])),
            "missing": missing, "motions": [], "files": {}}
    names = canonical_joint_names()
    for row in motions:
        motion, frames = snapshot_motion(row, args.batch_root, names)
        exp = args.batch_root / row["key"]
        cfg, evaluation = motion_configs(template, row, motion, frames, exp, args.base_pt)
        configs = exp / "configs"
        configs.mkdir(parents=True)
        OmegaConf.save(cfg, configs / "finetune.yaml")
        OmegaConf.save(evaluation, configs / "evaluation.yaml")
        report = {**row, "checkpoint": str(args.base_pt), "motion": str(motion),
                  "motion_sha256": sha256(motion), "frames": frames, "duration_s": (frames - 1) * .02,
                  "source_algorithm": str(source.algo._target_), "source_command": str(source.task.command._target_),
                  "status": "configuration prepared; training not launched"}
        write_json(configs / "preparation.json", report)
        plan["motions"].append({**report, "experiment": str(exp)})
        for path in (motion, motion.parent / "manifest.json", *configs.iterdir()):
            plan["files"][str(path.relative_to(args.batch_root))] = sha256(path)
    write_json(args.batch_root / "batch_plan.json", plan)
    print(f"PREPARED {len(motions)} motions in {groups}; excluded={len(plan['excluded_motions'])}; "
          f"unconverted={len(missing)}: {args.batch_root}", flush=True)
    for key in plan["excluded_motions"]:
        print(f"EXCLUDED {key} (recipe exclude_motions)", flush=True)
    for row in missing:
        print(f"UNCONVERTED {row['source']}: {row['reason']}", flush=True)
    return plan


def verify_plan(root, plan, recipe):
    if plan["recipe"] != recipe:
        raise ValueError("Prepared batch belongs to a different recipe")
    if sha256(plan["checkpoint"]) != plan["checkpoint_sha256"]:
        raise ValueError("Base checkpoint changed since preparation")
    for relative, expected in plan["files"].items():
        if sha256(root / relative) != expected:
            raise ValueError(f"Prepared input/config changed: {relative}; prepare a new batch")


def read_attempt(exp: Path) -> tuple[dict, Path | None, str | None]:
    """Read a finished attempt and validate any checkpoint selected for export."""
    status_path = exp / "train/training_control/status.json"
    if not status_path.is_file():
        raise FileNotFoundError(f"Training attempt has no terminal status: {status_path}")
    status = json.loads(status_path.read_text())
    if not status.get("reason"):
        raise RuntimeError(f"Training attempt is not finalized; refusing to archive it: {status_path}")
    latest = exp / "train/checkpoint_latest.pt"
    finite_checkpoint(latest)
    best = exp / "train/checkpoint_best.pt"
    if not best.is_file():
        return status, None, None
    try:
        finite_checkpoint(best)
    except Exception as error:
        return status, None, f"invalid checkpoint_best.pt: {error}"
    return status, best, None


def attempt_record(attempt: int, status: dict, best: Path | None, error: str | None) -> dict:
    return {
        "attempt": attempt,
        "reason": status.get("reason"),
        "actual_updates": status.get("actual_updates"),
        "best_iteration": status.get("best_iteration"),
        "best_checkpoint": str(best.resolve()) if best is not None else None,
        "error": error or status.get("error"),
    }


def archive_attempt(exp: Path, attempt: int, record: dict) -> Path:
    """Move one failed train directory aside without deleting its evidence."""
    source = exp / "train"
    destination = exp / "training_attempts" / f"attempt_{attempt}"
    if destination.exists():
        raise FileExistsError(f"Training-attempt archive already exists: {destination}")
    destination.mkdir(parents=True)
    if source.exists():
        source.rename(destination / "train")
    write_json(destination / "attempt.json", record)
    return destination


def write_terminal_outcome(row, status, attempts, export=None, *, success: bool):
    exp = Path(row["experiment"])
    latest = exp / "train/checkpoint_latest.pt"
    outcome = {"motion": row["key"], "success": success, **status, "attempts": attempts,
               "latest_sha256": sha256(latest) if latest.is_file() else None,
               "export": export}
    write_json(exp / "records/training_outcome.json", outcome)
    return outcome


def status_after_process_error(exp: Path, error: Exception) -> dict:
    """Preserve any terminal evidence from a failed training subprocess."""
    status_path = exp / "train/training_control/status.json"
    status = json.loads(status_path.read_text()) if status_path.is_file() else {}
    return {
        **status,
        "reason": status.get("reason") or "training_process_error",
        "error": status.get("error") or str(error),
    }


def train_prepared(args, plan):
    if plan["missing"]:
        raise ValueError("Unconverted BVHs are listed in batch_plan.json. Fix ALL inputs and prepare a new batch; "
                         "no motions will be skipped or trained from this incomplete plan")
    verify_plan(args.batch_root, plan, args.recipe)
    # A second dispatcher must not launch or overwrite the same batch.
    with (args.batch_root / ".batch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        record_source(args.batch_root / "records" / ("launch_" + time.strftime("%Y%m%d_%H%M%S")))
        max_attempts = getattr(args, "max_training_attempts", DEFAULT_MAX_TRAINING_ATTEMPTS)
        outcomes = []
        for row in plan["motions"]:
            exp = Path(row["experiment"])
            marker = exp / "records/training_outcome.json"
            latest = exp / "train/checkpoint_latest.pt"
            if marker.is_file():
                outcome = json.loads(marker.read_text())
                if outcome.get("latest_sha256") is not None and sha256(latest) != outcome["latest_sha256"]:
                    raise ValueError(f"Completed checkpoint changed: {exp}")
                outcomes.append(outcome)
                print(f"SKIP recorded {row['key']} success={outcome.get('success', True)}", flush=True)
                continue
            command = [sys.executable, SCRIPTS / "train.py", "--config-path", exp / "configs",
                       "--config-name", "finetune"]
            pending_status = None
            attempt = 1
            attempts = []
            if (exp / "train").exists():
                # Recover only a cleanly finalized attempt. An absent status can
                # mean a still-running orphan and must never be moved underneath it.
                pending_status, _, _ = read_attempt(exp)
            else:
                gpu_preflight(args.gpu, getattr(args, "allow_active_gpu", False))
                try:
                    run([*command, "task.num_envs=16", "total_iters=2", "checkpoint_interval=2", "upload_interval=2",
                         "training_control.early_stop=false", "training_control.select_best=false", "wandb.mode=disabled",
                         f"tensorboard.log_dir={exp / 'smoke/tensorboard'}",
                         f"hydra.run.dir={exp / 'smoke'}"], exp / "records/smoke.log")
                    finite_checkpoint(exp / "smoke/checkpoint_latest.pt")
                except Exception as error:
                    smoke_status = {"reason": "smoke_failed", "error": str(error)}
                    outcome = write_terminal_outcome(row, smoke_status, [], success=False)
                    outcomes.append(outcome)
                    write_json(args.batch_root / "outcomes.json", outcomes)
                    print(f"FAILED SMOKE {row['key']}: {error}; continuing to next motion",
                          flush=True)
                    continue

            while attempt <= max_attempts:
                process_error = None
                if pending_status is None:
                    gpu_preflight(args.gpu, getattr(args, "allow_active_gpu", False))
                    log_name = "train.log" if attempt == 1 else f"train_retry_{attempt}.log"
                    try:
                        run(command, exp / "records" / log_name)
                    except Exception as error:
                        process_error = error
                if process_error is None:
                    try:
                        status, best, checkpoint_error = read_attempt(exp)
                    except Exception as error:
                        status = status_after_process_error(exp, error)
                        best, checkpoint_error = None, f"invalid or incomplete training result: {error}"
                else:
                    status = status_after_process_error(exp, process_error)
                    best = None
                    checkpoint_error = f"training command failed: {process_error}"
                accepted = process_error is None and status.get("reason") in TERMINAL_REASONS
                error = checkpoint_error
                if not accepted:
                    error = error or f"unsupported terminal reason: {status.get('reason')}"
                record = attempt_record(attempt, status, best if accepted else None, error)
                attempts.append(record)
                if accepted and best is not None:
                    try:
                        export = export_one(row, args.gpu,
                                            allow_active_gpu=getattr(args, "allow_active_gpu", False))
                    except Exception as export_error:
                        failure_status = {**status, "reason": "export_failed",
                                          "training_reason": status.get("reason"),
                                          "error": str(export_error), "training_success": True}
                        outcome = write_terminal_outcome(row, failure_status, attempts, success=False)
                        outcomes.append(outcome)
                        write_json(args.batch_root / "outcomes.json", outcomes)
                        print(f"FAILED EXPORT {row['key']}: {export_error}; continuing to next motion",
                              flush=True)
                        break
                    outcome = write_terminal_outcome(row, status, attempts, export, success=True)
                    outcomes.append(outcome)
                    write_json(args.batch_root / "outcomes.json", outcomes)
                    print(f"DONE {row['key']}: {status['reason']}, updates={status['actual_updates']}, "
                          f"attempt={attempt}", flush=True)
                    break
                if attempt < max_attempts:
                    archive = archive_attempt(exp, attempt, record)
                    print(f"RETRY {row['key']}: no valid best checkpoint after attempt {attempt}; "
                          f"archived={archive}", flush=True)
                    attempt += 1
                    pending_status = None
                    continue
                failure_status = {**status, "reason": "no_valid_best_checkpoint",
                                  "training_reason": status.get("reason"),
                                  "error": error or "training finished without checkpoint_best.pt"}
                outcome = write_terminal_outcome(row, failure_status, attempts, success=False)
                outcomes.append(outcome)
                write_json(args.batch_root / "outcomes.json", outcomes)
                print(f"FAILED {row['key']}: no valid best checkpoint after {attempt} attempts; "
                      "continuing to next motion", flush=True)
                break
        succeeded = sum(outcome.get("success", True) for outcome in outcomes)
        print(f"BATCH_COMPLETE {len(outcomes)} processed; {succeeded} succeeded; "
              f"{len(outcomes) - succeeded} failed; {len(plan['missing'])} unconverted", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", required=True, choices=RECIPES, help="Set by a batch_train wrapper")
    parser.add_argument("--gpu", default="0", help="One physical GPU index or UUID (default: 0)")
    parser.add_argument("--batch-root", type=Path, help="Default: experiments/<timestamp>_<recipe without l0_>")
    parser.add_argument("--dataset-root", type=Path, default=ROOT / "dataset/emotions",
                        help="Root containing emotion group directories (default: dataset/emotions)")
    parser.add_argument("--base-pt", type=Path, default=ROOT / "checkpoints/base_o47xcbco/checkpoint_10000.pt",
                        help="Same compatible base checkpoint for EVERY motion")
    parser.add_argument("--motion",
                        help="Train only one exact group/motion key, for example fearful/L0_AfraidToLeave")
    parser.add_argument("--num-envs", type=int,
                        help="Override the formal training environment count; smoke remains 16 environments")
    parser.add_argument("--max-training-attempts", type=int, default=DEFAULT_MAX_TRAINING_ATTEMPTS,
                        help="Attempts per motion when no valid best checkpoint is produced (default: 2)")
    parser.add_argument("--allow-active-gpu", action="store_true",
                        help="Explicitly allow sharing the selected GPU with an existing compute process")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--prepare-only", action="store_true", help="Snapshot inputs/configs on CPU; no training")
    modes.add_argument("--run-prepared", action="store_true", help="Run frozen --batch-root; skip verified completed motions")
    args = parser.parse_args()
    configure_cache_build()
    if args.run_prepared and args.batch_root is None:
        parser.error("--run-prepared requires --batch-root")
    if args.max_training_attempts < 1:
        parser.error("--max-training-attempts must be positive")
    args.batch_root = (args.batch_root or PROJECT / "experiments" /
                       (time.strftime("%Y%m%d_%H%M%S") + "_" + args.recipe.removeprefix("l0_"))).expanduser().resolve()
    args.dataset_root, args.base_pt = args.dataset_root.expanduser().resolve(), args.base_pt.expanduser().resolve()
    os.environ.update(CUDA_VISIBLE_DEVICES=args.gpu, HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                      MIMIC_LITE_LOCAL_ASSETS_ONLY="1", MUJOCO_GL="egl")
    plan = (json.loads((args.batch_root / "batch_plan.json").read_text()) if args.run_prepared else prepare(args))
    if not args.prepare_only:
        train_prepared(args, plan)


if __name__ == "__main__":
    main()
