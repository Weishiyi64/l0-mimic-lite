#!/usr/bin/env python3
"""Prepare and run independent emotion-motion fine-tunes through train.py.

Use batch_train_emotions_primary_host{1,2,3}.sh for the fixed 2026-10-19
pending/retrain split across all emotions (9 motions per host).
batch_train_emotions_primary.sh / batch_train_emotions_remaining.sh select
whole groups, including completed motions; they are not this pending list.
batch_train_emotions_cloud.sh selects the 38-motion cloud plan; --gpus 0 1 2
dispatches independent motions across three GPUs in the same instance.
batch_train_emotions_gpu_free_platform{1,2,3}.sh selects the 2026-10-20
32-motion pending split (11/11/10) for three separate single-GPU platforms.
batch_train_emotions_gpu_free_3gpu.sh puts the same 32 motions in a shared
queue on one machine, defaulting to physical GPUs 0, 1 and 2.
Preparation copies validated NPZ inputs; it never changes dataset or runs a GPU.
Every motion starts from the same base PT with fresh optimizer/counters.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import threading
import time

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from prepare_l0_motion_finetune import canonical_joint_names, validate_motion
from l0_motion_contract import model_joint_names, joint_permutation, validate_model_hash
from train_batch_lower_recovery import check_gpu, finite_checkpoint, run
from tensorboard_layout import ensure_batch_tensorboard_link
from mimic_lite_learning.training_control import validate_options

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT.parents[1]
SCRIPTS = PROJECT / "scripts"
MODEL = ROOT / "l0_v5_description/mjcf/l0.xml"
RECIPES = ("l0_emotions_primary", "l0_emotions_remaining",
           "l0_emotions_primary_host1", "l0_emotions_primary_host2",
           "l0_emotions_primary_host3", "l0_emotions_cloud",
           "l0_emotions_gpu_free_platform1", "l0_emotions_gpu_free_platform2",
           "l0_emotions_gpu_free_platform3", "l0_emotions_gpu_free_3gpu")


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def inventory(root, selection, only_motion=None):
    """Select exact recipe inputs; fail on absent assigned keys, report missing NPZs."""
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
    excluded = set(selection.get("exclude_motions", []))
    for key in excluded:
        if not re.fullmatch(r"[A-Za-z0-9_-]+/[A-Za-z0-9_-]+", key):
            raise ValueError(f"exclude_motions must use exact group/motion names without extensions: {key}")
    included_motions = selection.get("include_motions")
    requested = None
    if included_motions is not None:
        if not included_motions or len(set(included_motions)) != len(included_motions):
            raise ValueError("include_motions must be non-empty and contain no duplicates")
        requested = set(included_motions)
        for key in requested:
            if not re.fullmatch(r"[A-Za-z0-9_-]+/[A-Za-z0-9_-]+", key):
                raise ValueError(f"include_motions must use exact group/motion names without extensions: {key}")
        if requested & excluded:
            raise ValueError(f"Assigned motions are also excluded: {sorted(requested & excluded)}")
        if {key.split("/", 1)[0] for key in requested} - chosen:
            raise ValueError("Assigned motion groups are outside this recipe")
    if only_motion is not None:
        if only_motion.split("/", 1)[0] not in chosen or (requested is not None and only_motion not in requested):
            raise ValueError(f"Requested motion is outside this recipe: {only_motion}")
        requested = {only_motion}
    if requested is not None:
        chosen = {key.split("/", 1)[0] for key in requested}
    motions, missing, ids, seen = [], [], set(), set()
    for group in sorted(chosen):
        files = sorted((root / group).rglob("*.npz"))
        for path in files:
            key = f"{group}/{path.stem}"
            if requested is not None and key not in requested:
                continue
            if key in excluded:
                continue
            if not re.fullmatch(r"[A-Za-z0-9_-]+/[A-Za-z0-9_-]+", key):
                raise ValueError(f"Group/motion names must use letters, digits, '_' or '-': {key}")
            task = "tracking-emotion-" + key.replace("/", "-").replace("_", "-").lower() + "-l0"
            if task in ids:
                raise ValueError(f"Duplicate emotion motion ID: {key}")
            ids.add(task)
            seen.add(key)
            motions.append({"key": key, "group": group, "task": task, "source": str(path.resolve())})
        for bvh in sorted((root / group).rglob("*.bvh")):
            key = f"{group}/{bvh.stem}"
            if (requested is not None and key not in requested) or key in excluded:
                continue
            seen.add(key)
            if not bvh.with_suffix(".npz").is_file():
                failure = bvh.parent / "conversion_failure.json"
                reason = (json.loads(failure.read_text()).get("reason", "conversion failed")
                          if failure.is_file() else "NPZ has not been converted")
                missing.append({"source": str(bvh.resolve()), "reason": reason})
        if not files and not list((root / group).rglob("*.bvh")):
            raise ValueError(f"Empty emotion group: {group}")
    if requested is not None and requested - seen:
        raise ValueError(f"Assigned motions absent from dataset: {sorted(requested - seen)}")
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
    if (ROOT / ".git").exists():
        for command, name in ((["git", "rev-parse", "HEAD"], "source_commit.txt"),
                              (["git", "status", "--short"], "source_status.txt")):
            (folder / name).write_text(subprocess.check_output(command, cwd=ROOT, text=True))
    else:
        manifest_path = ROOT / "SOURCE_MANIFEST.json"
        if not manifest_path.is_file():
            raise FileNotFoundError("Source archive requires SOURCE_MANIFEST.json; "
                                    "use package_gpu_free_code.py to package the working tree")
        manifest = json.loads(manifest_path.read_text())
        changes = {}
        for relative, entry in manifest["files"].items():
            path = Path(relative)
            if path.is_absolute() or ".." in path.parts:
                raise ValueError(f"Invalid source manifest path: {relative}")
            current = sha256(ROOT / path) if (ROOT / path).is_file() else None
            if current != entry["sha256"]:
                changes[relative] = current
        (folder / "source_commit.txt").write_text(manifest["git_commit"] + "\n")
        status = "Packaged working tree (no .git directory):\n" + manifest["git_status"]
        status += "\nChanges since packaging:\n"
        status += "".join(f"{'M' if digest else 'D'} {path}\n" for path, digest in changes.items()) or "none\n"
        (folder / "source_status.txt").write_text(status)
        (folder / "source_manifest.json").write_bytes(manifest_path.read_bytes())
        write_json(folder / "source_archive.json",
                   {"manifest_sha256": sha256(manifest_path), "changed_files": changes})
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
        compatibility = validate_model_hash(data, MODEL)
        import mujoco
        motion_joint_names = model_joint_names(mujoco.MjModel.from_xml_path(str(MODEL)))
        order = joint_permutation(data["joint_names"].tolist(), motion_joint_names)
        payload = dict(data)
    payload["qpos"] = np.concatenate((payload["qpos"][:, :7], payload["qpos"][:, 7:][:, order]), axis=1)
    for key in ("joint_pos", "joint_vel"):
        if key in payload:
            payload[key] = payload[key][:, order]
    if "qvel" in payload:
        payload["qvel"] = np.concatenate((payload["qvel"][:, :6], payload["qvel"][:, 6:][:, order]), axis=1)
    payload["joint_names"] = np.asarray(motion_joint_names)
    if order != list(range(len(order))):
        np.savez_compressed(motion, **payload)
    manifest = {"format_version": 2, "dataset_name": row["task"], "mjcf": str(MODEL),
                "motions_subdir": ".", "timestep": .02, "qpos_dim": 28, "num_motions": 1,
                "model_compatibility": compatibility,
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
    # Validation and provenance consume the experiment-local formal logs.
    # The batch TensorBoard view contains links to these directories.
    cfg.tensorboard.log_dir = str(output / "train/tensorboard")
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
            "model_sha256": sha256(MODEL),
            "selected_motion": args.motion,
            "included_motions": (sorted(template.batch.include_motions)
                                 if template.batch.get("include_motions") is not None else None),
            "checkpoint": str(args.base_pt), "checkpoint_sha256": sha256(args.base_pt),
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
    if "model_sha256" in plan and sha256(MODEL) != plan["model_sha256"]:
        raise ValueError("MJCF changed since preparation; reconvert motions and prepare a new batch")
    if sha256(plan["checkpoint"]) != plan["checkpoint_sha256"]:
        raise ValueError("Base checkpoint changed since preparation")
    for relative, expected in plan["files"].items():
        if sha256(root / relative) != expected:
            raise ValueError(f"Prepared input/config changed: {relative}; prepare a new batch")


def train_motion(row, gpu, min_free_gpu_mb):
    # Never mutate the dispatcher's environment from a worker thread.
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu,
                       HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                       MIMIC_LITE_LOCAL_ASSETS_ONLY="1", MUJOCO_GL="egl")
    exp = Path(row["experiment"])
    marker = exp / "records/training_outcome.json"
    latest = exp / "train/checkpoint_latest.pt"
    if marker.is_file():
        outcome = json.loads(marker.read_text())
        if sha256(latest) != outcome["latest_sha256"]:
            raise ValueError(f"Completed checkpoint changed: {exp}")
        print(f"SKIP completed {row['key']}", flush=True)
        return outcome
    if (exp / "train").exists():
        raise FileExistsError(f"Incomplete training at {exp}; refusing to overwrite/resume automatically")
    tensorboard_dir = ensure_batch_tensorboard_link(exp)
    command = [sys.executable, SCRIPTS / "train.py", "--config-path", exp / "configs",
               "--config-name", "finetune"]
    check_gpu(gpu, 4096)
    run([*command, "task.num_envs=16", "total_iters=2", "checkpoint_interval=2", "upload_interval=2",
         "training_control.early_stop=false", "training_control.select_best=false", "wandb.mode=disabled",
         f"tensorboard.log_dir={exp / 'smoke/tensorboard'}",
         f"hydra.run.dir={exp / 'smoke'}"], exp / "records/smoke.log", env=environment)
    finite_checkpoint(exp / "smoke/checkpoint_latest.pt")
    check_gpu(gpu, min_free_gpu_mb)
    # Override even frozen legacy --run-prepared configs without editing their
    # hashes; the effective config saved by train.py records the actual path.
    run([*command, f"tensorboard.log_dir={tensorboard_dir}"], exp / "records/train.log", env=environment)
    finite_checkpoint(latest)
    status = json.loads((exp / "train/training_control/status.json").read_text())
    if status["reason"] not in ("budget_exhausted", "plateau", "validation_regression"):
        raise RuntimeError(f"Training failed for {row['key']}: {status}")
    outcome = {"motion": row["key"], "gpu": gpu, **status, "latest_sha256": sha256(latest)}
    write_json(marker, outcome)
    print(f"DONE {row['key']}: {status['reason']}, updates={status['actual_updates']}", flush=True)
    return outcome


def dispatch_motions(rows, gpus, execute, record):
    """One worker per GPU, shared queue, stop assigning after any failure."""
    pending = iter(rows)
    mutex = threading.Lock()
    stopped = threading.Event()

    def worker(gpu):
        while True:
            with mutex:
                if stopped.is_set():
                    return
                row = next(pending, None)
            if row is None:
                return
            try:
                outcome = execute(row, gpu)
                with mutex:
                    record(outcome)
            except BaseException:
                stopped.set()
                raise

    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        futures = [pool.submit(worker, gpu) for gpu in gpus]
        for future in futures:
            future.result()


def resolve_gpus(gpus):
    # Resolve physical indices/UUIDs before CUDA masking. Reject two aliases
    # for the same device; use UUIDs in child environments and GPU locks.
    result = []
    for gpu in gpus:
        uuid = subprocess.check_output(
            ["nvidia-smi", "-i", gpu, "--query-gpu=uuid", "--format=csv,noheader"], text=True
        ).strip()
        if not re.fullmatch(r"GPU-[A-Za-z0-9-]+", uuid):
            raise ValueError(f"Select one physical GPU per entry: {gpu}")
        if uuid in result:
            raise ValueError(f"Duplicate physical GPU: {gpu}")
        result.append(uuid)
    return result


def train_prepared(args, plan):
    if plan["missing"]:
        raise ValueError("Unconverted BVHs are listed in batch_plan.json. Fix ALL inputs and prepare a new batch; "
                         "no motions will be skipped or trained from this incomplete plan")
    verify_plan(args.batch_root, plan, args.recipe)
    with ExitStack() as stack:
        lock = stack.enter_context((args.batch_root / ".batch.lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        gpus = getattr(args, "gpus", None)
        if gpus:
            gpus = resolve_gpus(gpus)
            for gpu in gpus:
                # Shared across batches from this user on this machine.
                lock = stack.enter_context(Path(f"/tmp/mimic-lite-{os.getuid()}-{gpu}.lock").open("a"))
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                check_gpu(gpu, args.min_free_gpu_mb)
        else:
            gpus = [args.gpu]
        launch_records = args.batch_root / "records" / ("launch_" + time.strftime("%Y%m%d_%H%M%S"))
        record_source(launch_records)
        write_json(launch_records / "gpu_dispatch.json",
                   {"gpus": gpus, "max_parallel_motions": len(gpus),
                    "motions": [row["key"] for row in plan["motions"]]})
        outcomes = []

        def record(outcome):
            outcomes.append(outcome)
            write_json(args.batch_root / "outcomes.json", outcomes)

        def execute(row, gpu):
            print(f"DISPATCH {row['key']} -> {gpu}", flush=True)
            return train_motion(row, gpu, args.min_free_gpu_mb)

        if len(gpus) == 1:
            for row in plan["motions"]:
                record(execute(row, gpus[0]))
        else:
            dispatch_motions(plan["motions"], gpus, execute, record)
        print(f"BATCH_COMPLETE {len(outcomes)} trained; {len(plan['missing'])} unconverted", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", required=True, choices=RECIPES, help="Set by the batch_train wrappers")
    devices = parser.add_mutually_exclusive_group()
    devices.add_argument("--gpu", default="0", help="One physical GPU index or UUID (default: 0)")
    devices.add_argument("--gpus", nargs="+", help="Independent motions across GPUs, e.g. --gpus 0 1 2; one job per GPU")
    parser.add_argument("--min-free-gpu-mb", type=int, default=12288,
                        help="Free VRAM required before production training, MiB (default: 12288); smoke requires 4096")
    parser.add_argument("--batch-root", type=Path, help="Default: experiments/<timestamp>_<recipe without l0_>")
    parser.add_argument("--dataset-root", type=Path, default=ROOT / "dataset/emotions",
                        help="Root containing emotion group directories (default: dataset/emotions)")
    parser.add_argument("--base-pt", type=Path, default=ROOT / "checkpoints/base_o47xcbco/checkpoint_10000.pt",
                        help="Same compatible base checkpoint for EVERY motion")
    parser.add_argument("--motion",
                        help="Train only one exact group/motion key, for example fearful/L0_AfraidToLeave")
    parser.add_argument("--num-envs", type=int,
                        help="Override the formal training environment count; smoke remains 16 environments")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--prepare-only", action="store_true", help="Snapshot inputs/configs on CPU; no training")
    modes.add_argument("--run-prepared", action="store_true", help="Run frozen --batch-root; skip verified completed motions")
    args = parser.parse_args()
    if args.min_free_gpu_mb <= 0:
        parser.error("--min-free-gpu-mb must be positive")
    if args.run_prepared and args.batch_root is None:
        parser.error("--run-prepared requires --batch-root")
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
