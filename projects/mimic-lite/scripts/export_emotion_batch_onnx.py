#!/usr/bin/env python3
"""Export every completed emotion best checkpoint with its motion name.

The exporter waits for the sequential batch only when explicitly requested.
Each policy is exported through the canonical play.py path and retains its
same-name YAML deployment metadata next to the ONNX file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import onnx
import yaml
from omegaconf import OmegaConf

from train_batch_lower_recovery import check_gpu, finite_checkpoint


PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT.parents[1]
PLAY = PROJECT / "scripts/play.py"
MOTION_EXPORT = PROJECT / "scripts/deploy/export_motion_to_onnx.py"
SIM2SIM = PROJECT / "scripts/deploy/sim2sim.sh"
V5_MODEL = ROOT / "l0_v5_description/mjcf/l0.xml"


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_plan(batch_root: Path) -> dict:
    plan_path = batch_root / "batch_plan.json"
    if not plan_path.is_file():
        raise FileNotFoundError(f"Missing batch plan: {plan_path}")
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    motions = plan.get("motions")
    if not isinstance(motions, list) or not motions:
        raise ValueError(f"{plan_path}: no planned motions")
    return plan


def completed_motion_names(batch_root: Path) -> set[str]:
    outcomes_path = batch_root / "outcomes.json"
    if not outcomes_path.is_file():
        return set()
    outcomes = json.loads(outcomes_path.read_text(encoding="utf-8"))
    return {row.get("motion") for row in outcomes if isinstance(row.get("motion"), str)}


def completed(batch_root: Path, plan: dict) -> bool:
    completed_names = completed_motion_names(batch_root)
    planned_names = {row["key"] for row in plan["motions"]}
    return completed_names == planned_names


def wait_for_batch(batch_root: Path, plan: dict, poll_seconds: float) -> None:
    planned_names = {row["key"] for row in plan["motions"]}
    last_count = None
    while True:
        completed_names = completed_motion_names(batch_root)
        if completed_names == planned_names:
            return
        if len(completed_names) != last_count:
            print(
                f"WAIT batch progress: {len(completed_names)}/{len(planned_names)} "
                f"motions complete: {batch_root}",
                flush=True,
            )
            last_count = len(completed_names)
        time.sleep(poll_seconds)


def validate_v5_config(config_path: Path) -> None:
    cfg = OmegaConf.load(config_path)
    robot_name = str(cfg.task.robot.name)
    if robot_name != "l0_v5_wbc_pd":
        raise ValueError(
            f"{config_path}: expected task.robot.name=l0_v5_wbc_pd, got {robot_name}"
        )


def validate_export(
    onnx_path: Path,
    yaml_path: Path,
    reference_path: Path,
    motion_name: str,
) -> None:
    policy = onnx.load(str(onnx_path))
    onnx.checker.check_model(policy)
    reference = onnx.load(str(reference_path))
    onnx.checker.check_model(reference)
    metadata = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    names = metadata.get("policy_joint_names", [])
    if len(names) != 21 or len(set(names)) != 21:
        raise ValueError(f"{yaml_path}: expected 21 unique policy joints")
    if onnx_path.stem != motion_name or yaml_path.stem != motion_name:
        raise ValueError("Export artifact name does not match the motion name")
    reference_metadata = {item.key: item.value for item in reference.metadata_props}
    if reference_metadata.get("artifact_type") != "mimic_lite_motion_reference":
        raise ValueError(f"{reference_path}: invalid MimicLite motion reference")


def run_logged(command: list[str], log_path: Path, environment: dict[str, str]) -> None:
    result = subprocess.run(
        command,
        cwd=ROOT,
        env=environment,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(result.stdout, encoding="utf-8")
    if result.returncode:
        raise RuntimeError(f"Command failed with exit {result.returncode}: see {log_path}")


def export_one(row: dict, gpu: str, *, allow_active_gpu: bool = False) -> dict:
    experiment = Path(row["experiment"]).resolve()
    motion_name = row["key"].split("/", 1)[1]
    config_path = experiment / "configs/evaluation.yaml"
    best = experiment / "train/checkpoint_best.pt"
    output_dir = experiment / "train/onnx"
    onnx_path = output_dir / f"{motion_name}.onnx"
    yaml_path = output_dir / f"{motion_name}.yaml"
    reference_path = output_dir / f"{motion_name}_reference_motion.onnx"
    manifest_path = output_dir / f"{motion_name}.export.json"

    validate_v5_config(config_path)
    finite_checkpoint(best)
    best_hash = sha256(best)
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            manifest.get("checkpoint_sha256") == best_hash
            and onnx_path.is_file()
            and yaml_path.is_file()
            and reference_path.is_file()
        ):
            validate_export(onnx_path, yaml_path, reference_path, motion_name)
            print(f"SKIP verified export {row['key']}: {onnx_path}", flush=True)
            return manifest
        raise FileExistsError(
            f"Existing export does not match current best checkpoint: {output_dir}"
        )
    if onnx_path.exists() or yaml_path.exists() or reference_path.exists():
        raise FileExistsError(f"Untracked export artifact already exists: {output_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    if allow_active_gpu:
        subprocess.run(["nvidia-smi", "-i", gpu], check=True, stdout=subprocess.DEVNULL)
    else:
        check_gpu(gpu)
    command = [
        sys.executable,
        str(PLAY),
        "--config-path",
        str(config_path.parent),
        "--config-name",
        config_path.stem,
        f"checkpoint_path={best}",
        "checkpoint_load_mode=eval",
        "task.num_envs=1",
        "headless=true",
        "export_policy=true",
        "export_only=true",
        f"++export_dir={output_dir}",
        f"++export_basename={motion_name}",
    ]
    environment = os.environ.copy()
    environment.update(
        CUDA_VISIBLE_DEVICES=gpu,
        HF_HUB_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        MIMIC_LITE_LOCAL_ASSETS_ONLY="1",
        MUJOCO_GL="egl",
        PYTHONPATH=f"{PROJECT}:{ROOT}",
    )
    log_path = experiment / "records/export_onnx.log"
    run_logged(command, log_path, environment)
    if not onnx_path.is_file() or not yaml_path.is_file():
        raise FileNotFoundError(f"Canonical exporter did not create {onnx_path} and {yaml_path}")

    motion_file = Path(row["motion"]).resolve()
    run_logged(
        [
            sys.executable,
            str(MOTION_EXPORT),
            "--motion-file",
            str(motion_file),
            "--model",
            str(V5_MODEL),
            "--target-fps",
            "50",
            "--policy-config",
            str(yaml_path),
            "--output-path",
            str(reference_path),
        ],
        experiment / "records/export_reference_motion.log",
        environment,
    )
    validate_export(onnx_path, yaml_path, reference_path, motion_name)

    # CPU-only deterministic rehearsal proves that the exported pair, V5 model,
    # joint-name mapping, action scale and timing can be consumed before the next
    # training process is allowed to reserve the GPU.
    rehearsal_env = dict(environment)
    rehearsal_env.update(MIMIC_LITE_PYTHON=sys.executable, MUJOCO_GL="egl")
    run_logged(
        [
            "bash",
            str(SIM2SIM),
            "native",
            "--policy",
            str(onnx_path),
            "--config",
            str(yaml_path),
            "--motion",
            str(reference_path),
            "--model",
            str(V5_MODEL),
            "--provider",
            "cpu",
            "--control-dt",
            "0.02",
            "--physics-dt",
            "0.005",
            "--tn-motor",
            "--duration",
            "0.1",
            "--headless",
            "--no-realtime",
            "--no-randomization",
            "--seed",
            "42",
        ],
        experiment / "records/export_sim2sim_cpu.log",
        rehearsal_env,
    )
    manifest = {
        "motion": row["key"],
        "robot": "l0_v5_wbc_pd",
        "checkpoint": str(best.resolve()),
        "checkpoint_sha256": best_hash,
        "onnx": str(onnx_path),
        "onnx_sha256": sha256(onnx_path),
        "yaml": str(yaml_path),
        "yaml_sha256": sha256(yaml_path),
        "reference_motion": str(reference_path),
        "reference_motion_sha256": sha256(reference_path),
        "sim2sim_cpu_validation": "passed",
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"EXPORTED {row['key']}: {onnx_path}", flush=True)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-root", type=Path, required=True)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--wait", action="store_true")
    parser.add_argument("--poll-seconds", type=float, default=30.0)
    args = parser.parse_args()
    if args.poll_seconds <= 0.0 or args.poll_seconds > 60.0:
        parser.error("--poll-seconds must be in (0, 60]")

    batch_root = args.batch_root.expanduser().resolve()
    plan = load_plan(batch_root)
    if args.wait:
        wait_for_batch(batch_root, plan, args.poll_seconds)
    elif not completed(batch_root, plan):
        raise RuntimeError("Batch is not complete; pass --wait to monitor it")

    exports = [export_one(row, args.gpu) for row in plan["motions"]]
    summary_path = batch_root / "onnx_exports.json"
    summary_path.write_text(
        json.dumps(exports, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"EXPORT_COMPLETE {len(exports)} policies: {summary_path}", flush=True)


if __name__ == "__main__":
    main()
