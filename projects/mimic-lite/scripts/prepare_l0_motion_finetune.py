#!/usr/bin/env python3
"""Prepare checkpoint-compatible configs for a tracking-act-* L0 motion task.

CPU configuration preparation only: does not initialize MJLab, train, evaluate,
export, or modify the checkpoint or motion files. Run train.py afterwards.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

import active_adaptation  # Register project search paths and config resolvers.


PROJECT_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_DIR.parents[1]
COMMAND_FIELDS = (
    "motion_cfgs",
    "use_motion_upper_body",
    "upper_motion_probability",
    "start_from_zero",
    "rewind_prob",
    "reference_contact_key",
    "require_reference_contact_mask",
)
FLIGHT_REWARDS = ("flight_root_z", "flight_root_vz", "flight_common_clearance")


def canonical_joint_names() -> list[str]:
    # Read the asset's literal contract without importing backend task modules.
    tree = ast.parse((PROJECT_DIR / "mimic_lite/assets/l0_v2.py").read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "L0_V2_JOINT_NAMES"
            for target in node.targets
        ):
            return ast.literal_eval(node.value)
    raise ValueError("Asset is missing L0_V2_JOINT_NAMES")


def validate_motion(
    path: Path,
    joint_names: list[str],
    *,
    allow_joint_reorder: bool = False,
) -> int:
    with np.load(path, allow_pickle=False) as motion:
        qpos = np.asarray(motion["qpos"])
        if qpos.ndim != 2 or qpos.shape[1] != 28 or len(qpos) < 2:
            raise ValueError(f"{path}: expected qpos[T,28] with at least two frames")
        if not np.isfinite(qpos).all():
            raise ValueError(f"{path}: non-finite qpos")
        if "fps" not in motion or not np.isclose(
            float(np.asarray(motion["fps"]).reshape(-1)[0]), 50.0
        ):
            raise ValueError(f"{path}: expected explicit fps=50")
        if "joint_names" in motion:
            actual_joint_names = motion["joint_names"].tolist()
            if actual_joint_names != joint_names and not (
                allow_joint_reorder
                and len(actual_joint_names) == len(joint_names)
                and set(actual_joint_names) == set(joint_names)
            ):
                raise ValueError(
                    f"{path}: joint_names differ from the canonical L0 joint set"
                )
        if not np.allclose(np.linalg.norm(qpos[:, 3:7], axis=1), 1.0, atol=1e-3):
            raise ValueError(f"{path}: root quaternions must be normalized wxyz")
        return len(qpos)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, help="tracking-act-0002-l0, etc.")
    parser.add_argument(
        "--checkpoint", type=Path,
        default=REPO_ROOT / "checkpoints/base_o47xcbco/checkpoint_10000.pt",
    )
    parser.add_argument("--dataset-root", type=Path, default=REPO_ROOT / "dataset")
    parser.add_argument("--output-dir", type=Path, required=True, help="Experiment root")
    parser.add_argument("--num-envs", type=int, default=256)
    parser.add_argument("--total-iters", type=int, default=500)
    parser.add_argument("--control-config", type=Path,
                        help="Optional training_control parameter YAML; both switches remain off")
    args = parser.parse_args()
    if (
        not args.task.startswith("tracking-act-")
        or Path(args.task).name != args.task
        or not (PROJECT_DIR / "cfg/task" / f"{args.task}.yaml").is_file()
    ):
        parser.error("--task must name an existing tracking-act-* task YAML")
    if args.num_envs <= 0 or args.total_iters <= 0:
        parser.error("--num-envs and --total-iters must be positive")

    checkpoint = args.checkpoint.expanduser().resolve()
    dataset_root = args.dataset_root.expanduser().resolve()
    output = args.output_dir.expanduser().resolve()
    config_dir = output / "configs"
    paths = [config_dir / f"{name}.yaml" for name in (
        "base_resolved", "task_resolved", "finetune", "evaluation"
    )] + [config_dir / "preparation.json"]
    if any(path.exists() for path in paths):
        raise FileExistsError("Prepared configs already exist; use a new experiment directory")
    if not checkpoint.is_file() or checkpoint.stat().st_size == 0:
        raise FileNotFoundError(checkpoint)
    os.environ["L0_DATASET_ROOT"] = str(dataset_root)

    # Composition loads configuration only; there is no aa.init or environment.
    with initialize_config_dir(config_dir=str(PROJECT_DIR / "cfg"), version_base=None):
        task_config = compose(config_name=None, overrides=[f"+task={args.task}"])
    selected = OmegaConf.create(OmegaConf.to_container(task_config.task, resolve=True))
    if len(selected.command.motion_cfgs) != 1:
        raise ValueError("Single-motion preparation requires exactly one dataset entry")
    motion_config = next(iter(selected.command.motion_cfgs.values()))
    if len(motion_config.filenames) != 1:
        raise ValueError("Single-motion preparation requires exactly one filename")
    dataset = Path(motion_config.path)
    manifest = json.loads((dataset / "manifest.json").read_text())
    names = canonical_joint_names()
    qpos_names = ["root_x", "root_y", "root_z", "root_qw", "root_qx", "root_qy", "root_qz", *names]
    if manifest["qpos_names"] != qpos_names or manifest["qpos_dim"] != 28:
        raise ValueError("Dataset manifest has a noncanonical qpos layout")
    if not np.isclose(manifest["timestep"], 0.02):
        raise ValueError("Dataset manifest must use timestep=0.02")
    model = (dataset / manifest["mjcf"]).resolve()
    if not model.is_file():
        raise FileNotFoundError(model)
    motion = dataset / manifest["motions_subdir"] / motion_config.filenames[0]
    frames = validate_motion(motion, names)

    # Only trusted local PyTorch checkpoints should be loaded with pickle enabled.
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if "cfg" not in state or "policy" not in state:
        raise ValueError("Checkpoint must contain cfg and policy")
    source = OmegaConf.create(OmegaConf.to_container(OmegaConf.create(state["cfg"]), resolve=True))
    if source.algo._target_ != "mimic_lite_learning.ppo.PPOPolicy":
        raise ValueError("Expected ordinary PPO; convert PPO-ROA student through the canonical converter first")
    if source.task.robot.name not in ("l0_v2", "l0_v5_wbc_pd"):
        raise ValueError("Checkpoint robot must be the original L0 V2 or V5 WBC-PD asset")
    if source.task.command._target_ not in (
        "mimic_lite.HybridRandomJointTracking", "mimic_lite.ProgressiveL0Tracking"
    ):
        raise ValueError("Checkpoint uses an unsupported L0 command")

    # Preserve the source network, observation groups/order, critic dimensions,
    # action scaling, randomization and reward groups.  Robot/simulator physics
    # are deliberately replaced with the selected V5 task below.
    cfg = OmegaConf.merge(OmegaConf.load(PROJECT_DIR / "cfg/train.yaml"), source)
    OmegaConf.set_struct(cfg, False)
    cfg.pop("defaults", None)
    if args.control_config is not None:
        options = OmegaConf.load(args.control_config)
        cfg.training_control = OmegaConf.merge(cfg.training_control,
            options.get("training_control", options))
    # Never inherit opt-in switches from an initialization checkpoint/config.
    cfg.training_control.early_stop = False
    cfg.training_control.select_best = False
    cfg.task.name = selected.name
    cfg.task.num_envs = args.num_envs
    # Transfer network state and policy ABI, never the checkpoint's V2 physics.
    # The original action scaling remains unchanged for actor compatibility.
    cfg.task.robot = selected.robot
    cfg.task.sim = selected.sim
    for key in COMMAND_FIELDS:
        cfg.task.command[key] = selected.command[key]
    for key, value in (
        ("motion_role_path", None), ("reference_mirror_augmentation", False),
        ("flight_acquisition_fraction", 0.0),
    ):
        if key in cfg.task.command:
            cfg.task.command[key] = value

    # Disabled reward terms still compute statistics. Remove label-dependent
    # flight helpers rather than merely setting enabled=false without labels.
    for name in FLIGHT_REWARDS:
        cfg.task.reward.loco.pop(name, None)
    if "reward_weight_schedule" in cfg.task:
        cfg.task.reward_weight_schedule = [
            schedule for schedule in cfg.task.reward_weight_schedule
            if not (schedule.group == "loco" and schedule.term in FLIGHT_REWARDS)
        ]
    root_z = cfg.task.termination.get("root_z_error", {})
    if "phase" in str(root_z.get("_target_", "")):
        cfg.task.termination.root_z_error = {
            "_target_": "cum_body_z_error", "body_names": "base_link",
            "min_steps": 10, "threshold": 0.08,
        }
    cfg.algo.pace_enabled = False
    cfg.algo.star_enabled = False
    cfg.algo.freeze_rollout_vecnorm = True
    cfg.algo.load_noise_scale = None
    cfg.backend, cfg.device = "mjlab", "cuda"
    cfg.headless = cfg.app.headless = True
    cfg.app.enable_cameras = cfg.task.enable_cameras = False
    cfg.checkpoint_path, cfg.checkpoint_load_mode = str(checkpoint), "transfer"
    cfg.total_iters = args.total_iters
    cfg.seed = 42
    cfg.checkpoint_interval = cfg.upload_interval = 100
    cfg.eval_interval, cfg.eval_render, cfg.export_policy = -1, False, False
    cfg.exp_name = args.task + "_finetune"
    cfg.wandb.mode, cfg.wandb.id = "offline", None
    cfg.tensorboard = {"enabled": True, "log_dir": None, "flush_secs": 10}
    cfg.hydra = {"job": {"chdir": True}, "run": {"dir": str(output / "train")}}

    evaluation = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    evaluation.checkpoint_load_mode = "eval"
    evaluation.task.command.start_from_zero = True
    evaluation.task.num_envs = 64
    evaluation.task.max_episode_length = max(int(cfg.task.max_episode_length), frames + 50)
    evaluation.export_only, evaluation.render_seconds = False, 0
    evaluation.eval_steps = frames + 50
    evaluation.eval_output = str(output / "evaluation/rollout.pt")
    evaluation.eval_summary_output = str(output / "evaluation/summary.json")
    evaluation.hydra.run.dir = str(output / "evaluation/run")

    config_dir.mkdir(parents=True, exist_ok=True)
    for name, config in (
        ("base_resolved", source), ("task_resolved", selected),
        ("finetune", cfg), ("evaluation", evaluation),
    ):
        OmegaConf.save(config, config_dir / f"{name}.yaml")
    report = {
        "task": args.task, "checkpoint": str(checkpoint), "motion": str(motion),
        "motion_sha256": hashlib.sha256(motion.read_bytes()).hexdigest(),
        "frames": frames, "duration_s": (frames - 1) * 0.02,
        "source_algorithm": str(source.algo._target_),
        "source_command": str(source.task.command._target_),
        "status": "configuration prepared; environment and checkpoint loading not tested",
    }
    (config_dir / "preparation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Prepared configs in {config_dir}; run train.py for the smoke next.")


if __name__ == "__main__":
    main()
