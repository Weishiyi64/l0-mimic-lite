"""Evaluate L0_V2 policies for recovery, motor limits, and overspeed type.

Example:
  CUDA_VISIBLE_DEVICES=0 MUJOCO_GL=egl \
  /home/shibo/anaconda3/envs/unitree_rl_mjlab/bin/python \
    scripts/eval_l0_v2_policy.py \
    --checkpoint-file logs/rsl_rl/l0_v2_tracking/.../model_14000.pt
"""

from __future__ import annotations

import argparse
import json
import os
import re
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import torch


DEFAULT_TASK_ID = "L0_V2-Stage-I-wo_estimation"
DEFAULT_MOTION_FILE = (
  "src/assets/motions/l0_v2/"
  "dance1_subject2_feet_ground_best_mjlab_footlock_smooth.npz"
)
DEFAULT_OUT_ROOT = "logs/l0_v2_policy_eval"
EPS = 1.0e-5


def pct(condition: torch.Tensor) -> float:
  if condition.numel() == 0:
    return 0.0
  return round(100.0 * float(condition.float().mean().item()), 6)


def rounded(value: torch.Tensor | float, digits: int = 6) -> float:
  if isinstance(value, torch.Tensor):
    value = value.item()
  return round(float(value), digits)


def quantile(value: torch.Tensor, q: float) -> float:
  if value.numel() == 0:
    return 0.0
  return rounded(value.flatten().quantile(q), 6)


def masked_max(values: torch.Tensor, mask: torch.Tensor) -> float:
  if not bool(mask.any().item()):
    return 0.0
  return rounded(values[mask].max(), 6)


def masked_mean(values: torch.Tensor, mask: torch.Tensor) -> float:
  if not bool(mask.any().item()):
    return 0.0
  return rounded(values[mask].mean(), 6)


def count(mask: torch.Tensor) -> int:
  return int(mask.sum().item())


def ratio_pct(part: int, whole: int) -> float:
  if whole <= 0:
    return 0.0
  return round(100.0 * float(part) / float(whole), 6)


def update_sequential_handoff_state(
  *,
  height_ratio: torch.Tensor,
  already_tracking: torch.Tensor,
  stable_counts: torch.Tensor,
  threshold: float,
  stable_steps: int,
) -> tuple[torch.Tensor, torch.Tensor]:
  standing = height_ratio >= threshold
  next_counts = torch.where(
    standing,
    stable_counts + 1,
    torch.zeros_like(stable_counts),
  )
  handoff = (next_counts >= max(1, int(stable_steps))) & ~already_tracking
  return next_counts, handoff


def motor_heatmap_extrema(
  force: torch.Tensor,
  joint_vel: torch.Tensor,
  *,
  joint_id: int,
) -> dict[str, float]:
  """Return signed values at the max-absolute torque and speed samples."""
  if force.shape != joint_vel.shape:
    raise ValueError(f"force and joint_vel shape mismatch: {force.shape} vs {joint_vel.shape}")
  if force.ndim != 3:
    raise ValueError(f"force must have shape [steps, envs, joints], got {force.shape}")
  if not 0 <= joint_id < force.shape[-1]:
    raise IndexError(f"joint_id {joint_id} out of range for {force.shape[-1]} joints")

  joint_force = force[..., joint_id].reshape(-1).detach().cpu().double()
  joint_speed = joint_vel[..., joint_id].reshape(-1).detach().cpu().double()
  max_torque_index = int(joint_force.abs().argmax().item())
  max_speed_index = int(joint_speed.abs().argmax().item())
  return {
    "max_abs_torque_nm": rounded(joint_force[max_torque_index]),
    "velocity_at_max_abs_torque_rad_s": rounded(joint_speed[max_torque_index]),
    "max_abs_velocity_rad_s": rounded(joint_speed[max_speed_index]),
    "torque_at_max_abs_velocity_nm": rounded(joint_force[max_speed_index]),
  }


def safe_plot_stem(value: str) -> str:
  return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_") or "joint"


def plot_motor_torque_speed_heatmaps(
  *,
  force: torch.Tensor,
  joint_vel: torch.Tensor,
  force_limit: torch.Tensor,
  velocity_limit: torch.Tensor,
  joint_names: list[str],
  out_dir: Path,
  bins: int,
) -> list[dict[str, Any]]:
  """Write one torque-speed density heatmap per motor."""
  import matplotlib

  matplotlib.use("Agg")
  import matplotlib.pyplot as plt
  from matplotlib.colors import LogNorm
  import numpy as np

  if force.shape != joint_vel.shape:
    raise ValueError(f"force and joint_vel shape mismatch: {force.shape} vs {joint_vel.shape}")
  if force.ndim != 3:
    raise ValueError(f"force must have shape [steps, envs, joints], got {force.shape}")
  if force.shape[-1] != len(joint_names):
    raise ValueError("joint_names must match the joint dimension")

  heatmap_dir = out_dir / "motor_torque_speed_heatmaps"
  heatmap_dir.mkdir(parents=True, exist_ok=True)
  force_cpu = force.detach().cpu().double()
  joint_vel_cpu = joint_vel.detach().cpu().double()
  force_limit_cpu = force_limit.detach().cpu().double().abs()
  velocity_limit_cpu = velocity_limit.detach().cpu().double().abs()
  metadata: list[dict[str, Any]] = []

  for joint_id, joint_name in enumerate(joint_names):
    torque = force_cpu[..., joint_id].reshape(-1).numpy()
    speed = joint_vel_cpu[..., joint_id].reshape(-1).numpy()
    torque_limit = float(force_limit_cpu[joint_id].item())
    speed_limit = float(velocity_limit_cpu[joint_id].item())
    extrema = motor_heatmap_extrema(force_cpu, joint_vel_cpu, joint_id=joint_id)

    torque_span = max(torque_limit, float(np.nanmax(np.abs(torque))), 1.0) * 1.08
    speed_span = max(speed_limit, float(np.nanmax(np.abs(speed))), 1.0) * 1.08

    fig, ax = plt.subplots(figsize=(8.5, 7.2), dpi=160)
    hist = ax.hist2d(
      torque,
      speed,
      bins=max(10, int(bins)),
      range=[[-torque_span, torque_span], [-speed_span, speed_span]],
      cmap="viridis",
      norm=LogNorm(),
    )
    colorbar = fig.colorbar(hist[3], ax=ax)
    colorbar.set_label("sample count")

    ax.axvline(torque_limit, color="#ef4444", linestyle="--", linewidth=1.2)
    ax.axvline(-torque_limit, color="#ef4444", linestyle="--", linewidth=1.2)
    ax.axhline(speed_limit, color="#f97316", linestyle="--", linewidth=1.2)
    ax.axhline(-speed_limit, color="#f97316", linestyle="--", linewidth=1.2)

    max_torque = extrema["max_abs_torque_nm"]
    speed_at_max_torque = extrema["velocity_at_max_abs_torque_rad_s"]
    max_speed = extrema["max_abs_velocity_rad_s"]
    torque_at_max_speed = extrema["torque_at_max_abs_velocity_nm"]
    ax.scatter(
      [max_torque],
      [speed_at_max_torque],
      marker="o",
      s=72,
      color="#ffffff",
      edgecolor="#111827",
      linewidth=1.1,
      label="max |torque| sample",
      zorder=5,
    )
    ax.scatter(
      [torque_at_max_speed],
      [max_speed],
      marker="X",
      s=86,
      color="#facc15",
      edgecolor="#111827",
      linewidth=1.0,
      label="max |speed| sample",
      zorder=5,
    )
    ax.annotate(
      f"max |T|={max_torque:.2f} Nm\\nv={speed_at_max_torque:.2f} rad/s",
      (max_torque, speed_at_max_torque),
      xytext=(8, 8),
      textcoords="offset points",
      fontsize=8,
      color="#111827",
      bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "#d4d4d8", "alpha": 0.88},
    )
    ax.annotate(
      f"max |v|={max_speed:.2f} rad/s\\nT={torque_at_max_speed:.2f} Nm",
      (torque_at_max_speed, max_speed),
      xytext=(8, -34),
      textcoords="offset points",
      fontsize=8,
      color="#111827",
      bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "#d4d4d8", "alpha": 0.88},
    )

    ax.set_title(joint_name)
    ax.set_xlabel("actuator torque (Nm)")
    ax.set_ylabel("actual joint velocity (rad/s)")
    ax.set_xlim(-torque_span, torque_span)
    ax.set_ylim(-speed_span, speed_span)
    ax.grid(True, color="#e4e4e7", linewidth=0.7, alpha=0.75)
    ax.legend(loc="upper right", fontsize=8, framealpha=0.9)
    ax.text(
      0.01,
      0.01,
      f"true limits: torque +/-{torque_limit:.2f} Nm, speed +/-{speed_limit:.2f} rad/s",
      transform=ax.transAxes,
      fontsize=8,
      color="#27272a",
      bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "#d4d4d8", "alpha": 0.82},
    )
    fig.tight_layout()

    out_path = heatmap_dir / f"{joint_id:02d}_{safe_plot_stem(joint_name)}.png"
    fig.savefig(out_path)
    plt.close(fig)
    metadata.append({
      "joint_name": joint_name,
      "path": str(out_path),
      "torque_limit_nm": rounded(torque_limit),
      "velocity_limit_rad_s": rounded(speed_limit),
      **extrema,
    })

  return metadata


def summarize_motor_limits(
  *,
  force: torch.Tensor,
  joint_vel: torch.Tensor,
  target_pos: torch.Tensor | None,
  step_dt: float,
  force_limit: torch.Tensor,
  velocity_limit: torch.Tensor,
  joint_names: list[str],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
  """Summarize torque, target-rate, qvel, power, and overspeed work direction.

  Tensors use shape ``[steps, envs, joints]``. ``active overspeed`` means the
  actual joint speed exceeds the motor speed limit and actuator torque is still
  doing positive mechanical work: ``torque * qvel > 0``.
  """
  if force.shape != joint_vel.shape:
    raise ValueError(f"force and joint_vel shape mismatch: {force.shape} vs {joint_vel.shape}")
  if force.ndim != 3:
    raise ValueError(f"force must have shape [steps, envs, joints], got {force.shape}")
  if force.shape[-1] != len(joint_names):
    raise ValueError("joint_names must match the joint dimension")
  if force_limit.numel() != force.shape[-1]:
    raise ValueError("force_limit must match the joint dimension")
  if velocity_limit.numel() != force.shape[-1]:
    raise ValueError("velocity_limit must match the joint dimension")
  if target_pos is not None and target_pos.shape != force.shape:
    raise ValueError(
      f"target_pos must match force shape when provided: {target_pos.shape} vs {force.shape}"
    )

  force = force.detach().cpu().double()
  joint_vel = joint_vel.detach().cpu().double()
  force_limit = force_limit.detach().cpu().double().abs().clamp_min(1.0e-6)
  velocity_limit = velocity_limit.detach().cpu().double().abs().clamp_min(1.0e-6)
  force_abs = force.abs()
  vel_abs = joint_vel.abs()
  torque_ratio = force_abs / force_limit.view(1, 1, -1)
  vel_ratio = vel_abs / velocity_limit.view(1, 1, -1)
  mech_power = force * joint_vel
  mech_power_abs = mech_power.abs()
  power_limit = force_limit * velocity_limit
  power_abs_ratio = mech_power_abs / power_limit.view(1, 1, -1)
  positive_power_ratio = mech_power.clamp_min(0.0) / power_limit.view(1, 1, -1)

  torque_over = torque_ratio > (1.0 + EPS)
  torque_sat95 = torque_ratio >= 0.95
  qvel_over = vel_ratio > (1.0 + EPS)
  active_overspeed = qvel_over & (mech_power > 0.0)
  passive_overspeed = qvel_over & (mech_power <= 0.0)
  power_abs_over = power_abs_ratio > (1.0 + EPS)

  target_rate: torch.Tensor | None = None
  target_rate_ratio: torch.Tensor | None = None
  target_rate_over: torch.Tensor | None = None
  target_rate_sat95: torch.Tensor | None = None
  if target_pos is not None and target_pos.shape[0] >= 2:
    target_pos = target_pos.detach().cpu().double()
    target_rate = (target_pos[1:] - target_pos[:-1]).abs() / max(float(step_dt), 1.0e-9)
    target_rate_ratio = target_rate / velocity_limit.view(1, 1, -1)
    target_rate_over = target_rate_ratio > (1.0 + EPS)
    target_rate_sat95 = target_rate_ratio >= 0.95

  overspeed_samples = count(qvel_over)
  active_samples = count(active_overspeed)
  passive_samples = count(passive_overspeed)
  summary = {
    "torque_limit_min_nm": rounded(force_limit.min()),
    "torque_limit_max_nm": rounded(force_limit.max()),
    "torque_abs_mean_nm": rounded(force_abs.mean()),
    "torque_abs_p95_nm": quantile(force_abs, 0.95),
    "torque_abs_max_nm": rounded(force_abs.max()),
    "torque_max_limit_ratio": rounded(torque_ratio.max()),
    "torque_over_limit_pct": pct(torque_over),
    "torque_sat95_pct": pct(torque_sat95),
    "any_torque_over_limit_pct": pct(torque_over.any(dim=-1)),
    "actual_joint_vel_max_rad_s": rounded(vel_abs.max()),
    "actual_joint_vel_max_limit_ratio": rounded(vel_ratio.max()),
    "actual_joint_vel_over_limit_pct": pct(qvel_over),
    "actual_joint_vel_sat95_pct": pct(vel_ratio >= 0.95),
    "overspeed_samples": overspeed_samples,
    "active_overspeed_samples": active_samples,
    "passive_overspeed_samples": passive_samples,
    "active_overspeed_pct_all_samples": pct(active_overspeed),
    "passive_overspeed_pct_all_samples": pct(passive_overspeed),
    "active_share_of_overspeed_pct": ratio_pct(active_samples, overspeed_samples),
    "passive_share_of_overspeed_pct": ratio_pct(passive_samples, overspeed_samples),
    "active_overspeed_max_vel_ratio": masked_max(vel_ratio, active_overspeed),
    "passive_overspeed_max_vel_ratio": masked_max(vel_ratio, passive_overspeed),
    "active_overspeed_mean_positive_power_w": masked_mean(mech_power, active_overspeed),
    "active_overspeed_max_positive_power_w": masked_max(mech_power, active_overspeed),
    "active_overspeed_max_positive_power_limit_ratio": masked_max(
      positive_power_ratio, active_overspeed
    ),
    "passive_overspeed_mean_abs_power_w": masked_mean(
      mech_power_abs, passive_overspeed
    ),
    "passive_overspeed_max_abs_power_w": masked_max(mech_power_abs, passive_overspeed),
    "mechanical_power_abs_mean_w": rounded(mech_power_abs.mean()),
    "mechanical_power_abs_p95_w": quantile(mech_power_abs, 0.95),
    "mechanical_power_abs_max_w": rounded(mech_power_abs.max()),
    "mechanical_power_abs_max_limit_ratio": rounded(power_abs_ratio.max()),
    "mechanical_power_abs_over_limit_pct": pct(power_abs_over),
  }

  if target_rate_ratio is None or target_rate_over is None or target_rate_sat95 is None:
    summary.update({
      "target_rate_available": False,
      "target_rate_max_limit_ratio": None,
      "target_rate_over_limit_pct": None,
      "target_rate_sat95_pct": None,
    })
  else:
    summary.update({
      "target_rate_available": True,
      "target_rate_max_rad_s": rounded(target_rate.max()),
      "target_rate_max_limit_ratio": rounded(target_rate_ratio.max()),
      "target_rate_over_limit_pct": pct(target_rate_over),
      "target_rate_sat95_pct": pct(target_rate_sat95),
    })

  by_joint = []
  for joint_id, joint_name in enumerate(joint_names):
    joint_qvel_over = qvel_over[..., joint_id]
    joint_active = active_overspeed[..., joint_id]
    joint_passive = passive_overspeed[..., joint_id]
    joint_over_count = count(joint_qvel_over)
    joint_active_count = count(joint_active)
    joint_passive_count = count(joint_passive)
    row = {
      "joint_name": joint_name,
      "torque_limit_nm": rounded(force_limit[joint_id]),
      "velocity_limit_rad_s": rounded(velocity_limit[joint_id]),
      "velocity_abs_max_rad_s": rounded(vel_abs[..., joint_id].max()),
      "actual_vel_max_ratio": rounded(vel_ratio[..., joint_id].max()),
      "overspeed_samples": joint_over_count,
      "active_overspeed_samples": joint_active_count,
      "passive_overspeed_samples": joint_passive_count,
      "overspeed_pct_all_samples": pct(joint_qvel_over),
      "active_overspeed_pct_all_samples": pct(joint_active),
      "passive_overspeed_pct_all_samples": pct(joint_passive),
      "active_share_of_overspeed_pct": ratio_pct(joint_active_count, joint_over_count),
      "passive_share_of_overspeed_pct": ratio_pct(joint_passive_count, joint_over_count),
      "active_overspeed_max_vel_ratio": masked_max(
        vel_ratio[..., joint_id], joint_active
      ),
      "passive_overspeed_max_vel_ratio": masked_max(
        vel_ratio[..., joint_id], joint_passive
      ),
      "active_overspeed_max_positive_power_w": masked_max(
        mech_power[..., joint_id], joint_active
      ),
      "active_overspeed_max_positive_power_limit_ratio": masked_max(
        positive_power_ratio[..., joint_id], joint_active
      ),
      "passive_overspeed_max_abs_power_w": masked_max(
        mech_power_abs[..., joint_id], joint_passive
      ),
      "torque_abs_max_nm": rounded(force_abs[..., joint_id].max()),
      "torque_max_limit_ratio": rounded(torque_ratio[..., joint_id].max()),
      "torque_over_limit_pct": pct(torque_over[..., joint_id]),
      "torque_sat95_pct": pct(torque_sat95[..., joint_id]),
      "mechanical_power_abs_max_w": rounded(mech_power_abs[..., joint_id].max()),
      "mechanical_power_abs_max_limit_ratio": rounded(
        power_abs_ratio[..., joint_id].max()
      ),
      "mechanical_power_abs_over_limit_pct": pct(power_abs_over[..., joint_id]),
    }
    if target_rate_ratio is None or target_rate_over is None or target_rate_sat95 is None:
      row.update({
        "target_rate_max_rad_s": None,
        "target_rate_max_limit_ratio": None,
        "target_rate_over_limit_pct": None,
        "target_rate_sat95_pct": None,
      })
    else:
      row.update({
        "target_rate_max_rad_s": rounded(target_rate[..., joint_id].max()),
        "target_rate_max_limit_ratio": rounded(target_rate_ratio[..., joint_id].max()),
        "target_rate_over_limit_pct": pct(target_rate_over[..., joint_id]),
        "target_rate_sat95_pct": pct(target_rate_sat95[..., joint_id]),
      })
    by_joint.append(row)

  return summary, by_joint


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(
    description=(
      "Evaluate an L0_V2 policy for get-up success, motor limit compliance, "
      "and active/passive actual-qvel overspeed."
    )
  )
  parser.add_argument("--task-id", default=DEFAULT_TASK_ID)
  parser.add_argument("--checkpoint-file", required=True)
  parser.add_argument("--motion-file", default=DEFAULT_MOTION_FILE)
  parser.add_argument("--out-dir", default=None)
  parser.add_argument("--num-envs", type=int, default=128)
  parser.add_argument("--steps", type=int, default=500)
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--seed", type=int, default=41)
  parser.add_argument(
    "--mode",
    choices=("recovery", "tracking", "mixed", "sequential"),
    default="recovery",
    help=(
      "recovery=(0,1), tracking=(1,0), mixed keeps both at 0.5, "
      "sequential starts recovery then switches successful envs to tracking."
    ),
  )
  parser.add_argument(
    "--standing-height-threshold",
    type=float,
    default=0.8,
    help="Upper-body height ratio threshold used for get-up success.",
  )
  parser.add_argument(
    "--keep-terminations",
    action="store_true",
    help="Keep task termination terms. Default disables terminations for eval.",
  )
  parser.add_argument(
    "--keep-push",
    action="store_true",
    help="Keep push_robot event if configured. Default removes it for clean eval.",
  )
  parser.add_argument(
    "--eval-env-mode",
    choices=("clean", "robust"),
    default="clean",
    help=(
      "clean loads play config; robust loads training config so actuator delay, "
      "PD gain randomization, and other sim2real events remain available."
    ),
  )
  parser.add_argument(
    "--top-k-joints",
    type=int,
    default=8,
    help="Number of joints printed in the terminal summary.",
  )
  parser.add_argument(
    "--motor-heatmaps",
    action="store_true",
    help="Write one actual-velocity vs torque heatmap per controlled motor.",
  )
  parser.add_argument(
    "--heatmap-bins",
    type=int,
    default=120,
    help="Number of bins per axis for --motor-heatmaps.",
  )
  parser.add_argument(
    "--sequential-handoff-stable-steps",
    type=int,
    default=10,
    help=(
      "For --mode sequential, require this many consecutive standing-height "
      "steps before switching an env from recovery to tracking."
    ),
  )
  return parser.parse_args()


def resolve_out_dir(args: argparse.Namespace) -> Path:
  if args.out_dir:
    return Path(args.out_dir)
  stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
  ckpt_stem = Path(args.checkpoint_file).stem
  return Path(DEFAULT_OUT_ROOT) / f"{args.task_id}_{ckpt_stem}_{args.mode}_{stamp}"


def configure_env(args: argparse.Namespace):
  import mjlab.tasks  # noqa: F401
  import src.tasks  # noqa: F401
  from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
  from src.tasks.tracking.mdp import MotionCommandCfg

  env_cfg = load_env_cfg(args.task_id, play=args.eval_env_mode == "clean")
  agent_cfg = load_rl_cfg(args.task_id)
  env_cfg.scene.num_envs = args.num_envs

  if "actor" in env_cfg.observations:
    env_cfg.observations["actor"].enable_corruption = False

  motion_cmd = env_cfg.commands["motion"]
  assert isinstance(motion_cmd, MotionCommandCfg)
  motion_cmd.motion_file = args.motion_file
  if args.mode in ("recovery", "sequential"):
    motion_cmd.tracking_standing_weight = (0.0, 1.0)
  elif args.mode == "tracking":
    motion_cmd.tracking_standing_weight = (1.0, 0.0)
  else:
    motion_cmd.tracking_standing_weight = (0.5, 0.5)
  if hasattr(motion_cmd, "tracking_standing_weight_initial"):
    motion_cmd.tracking_standing_weight_initial = None
  if hasattr(motion_cmd, "tracking_curriculum_weight_step"):
    motion_cmd.tracking_curriculum_weight_step = 0.0
  motion_cmd.sampling_mode = "start"
  motion_cmd.pose_range = {}
  motion_cmd.velocity_range = {}

  if not args.keep_terminations:
    env_cfg.terminations = {}
  if not args.keep_push and hasattr(env_cfg, "events"):
    env_cfg.events.pop("push_robot", None)
  return env_cfg, agent_cfg


def load_policy(task_id: str, wrapped_env, agent_cfg, checkpoint_file: str, device: str):
  import mjlab.tasks  # noqa: F401
  import src.tasks  # noqa: F401
  from mjlab.rl import MjlabOnPolicyRunner
  from mjlab.tasks.registry import load_runner_cls

  runner_cls = load_runner_cls(task_id) or MjlabOnPolicyRunner
  runner = runner_cls(wrapped_env, asdict(agent_cfg), device=device)
  runner.load(
    str(checkpoint_file),
    load_cfg={"actor": True},
    strict=True,
    map_location=device,
  )
  return runner.get_inference_policy(device=device)


def speed_limit_for_joint(joint_name: str) -> float:
  from src.assets.robots import L0_V2_ACTION_VELOCITY_LIMIT

  for pattern, limit in L0_V2_ACTION_VELOCITY_LIMIT.items():
    if re.fullmatch(pattern, joint_name):
      return float(limit)
  raise KeyError(f"No L0_V2 speed limit configured for joint {joint_name}")


def mean_metric(command, name: str, num_envs: int, device: str) -> torch.Tensor:
  value = command.metrics.get(name)
  if value is None:
    value = command.metrics.get(name.removeprefix("tracking/"))
  if value is None:
    return torch.zeros(num_envs, device=device)
  return value


def metric_vector(command, name: str, num_envs: int, device: str) -> torch.Tensor:
  value = command.metrics.get(name)
  if value is None:
    return torch.zeros(num_envs, device=device)
  if value.ndim == 0:
    return value.repeat(num_envs)
  return value


def upper_body_height_ratio(command) -> torch.Tensor | None:
  body_indexes = getattr(command, "upper_body_height_indexes", None)
  if not body_indexes:
    return None
  target_height = command.body_pos_relative_w[:, body_indexes, 2].mean(dim=-1)
  current_height = command.robot_body_pos_w[:, body_indexes, 2].mean(dim=-1)
  return current_height / target_height.clamp_min(1.0e-6)


def mask_pct(mask: torch.Tensor | None) -> float:
  if mask is None or mask.numel() == 0:
    return 0.0
  return pct(mask)


def subset_mean(values: torch.Tensor, mask: torch.Tensor | None) -> float:
  if mask is None or not bool(mask.any().item()):
    return 0.0
  return rounded(values[mask].mean(), 6)


def build_recovery_summary(
  *,
  command,
  height_ratio_t: torch.Tensor,
  roll_success_t: torch.Tensor | None,
  roll_success_event_t: torch.Tensor | None,
  args: argparse.Namespace,
) -> dict[str, Any]:
  recovery_mask = getattr(command, "is_standing_task", None)
  if recovery_mask is None:
    recovery_mask = torch.ones(height_ratio_t.shape[1], dtype=torch.bool)
  recovery_mask = recovery_mask.detach().cpu().bool()

  initial_front_z = getattr(command, "recovery_initial_front_z", None)
  threshold = float(getattr(command.cfg, "recovery_front_up_threshold", 0.5))
  if initial_front_z is None:
    front_up_mask = torch.zeros_like(recovery_mask)
    front_down_mask = torch.zeros_like(recovery_mask)
  else:
    initial_front_z = initial_front_z.detach().cpu()
    front_up_mask = recovery_mask & (initial_front_z > threshold)
    front_down_mask = recovery_mask & (initial_front_z < -threshold)

  standing = height_ratio_t >= args.standing_height_threshold
  final_standing = standing[-1]
  ever_standing = standing.any(dim=0)
  final_height_ratio = height_ratio_t[-1]

  roll_final_success = None
  roll_ever_success = None
  if roll_success_t is not None:
    roll_success_bool = roll_success_t.detach().cpu() > 0.0
    roll_final_success = roll_success_bool[-1]
    roll_ever_success = roll_success_bool.any(dim=0)
  if roll_success_event_t is not None:
    roll_event_ever = (roll_success_event_t.detach().cpu() > 0.0).any(dim=0)
    if roll_ever_success is None:
      roll_ever_success = roll_event_ever
    else:
      roll_ever_success = roll_ever_success | roll_event_ever

  return {
    "recovery_envs": count(recovery_mask),
    "front_down_envs": count(front_down_mask),
    "front_up_envs": count(front_up_mask),
    "final_standing_success_pct": mask_pct(final_standing[recovery_mask]),
    "ever_standing_success_pct": mask_pct(ever_standing[recovery_mask]),
    "front_down_final_standing_success_pct": mask_pct(
      final_standing[front_down_mask]
    ),
    "front_down_ever_standing_success_pct": mask_pct(ever_standing[front_down_mask]),
    "front_up_final_standing_success_pct": mask_pct(final_standing[front_up_mask]),
    "front_up_ever_standing_success_pct": mask_pct(ever_standing[front_up_mask]),
    "final_roll_success_pct": mask_pct(
      roll_final_success[recovery_mask] if roll_final_success is not None else None
    ),
    "ever_roll_success_pct": mask_pct(
      roll_ever_success[recovery_mask] if roll_ever_success is not None else None
    ),
    "front_down_final_roll_success_pct": mask_pct(
      roll_final_success[front_down_mask] if roll_final_success is not None else None
    ),
    "front_down_ever_roll_success_pct": mask_pct(
      roll_ever_success[front_down_mask] if roll_ever_success is not None else None
    ),
    "final_height_ratio_mean": subset_mean(final_height_ratio, recovery_mask),
    "front_down_final_height_ratio_mean": subset_mean(
      final_height_ratio, front_down_mask
    ),
    "front_up_final_height_ratio_mean": subset_mean(final_height_ratio, front_up_mask),
    "standing_height_threshold": float(args.standing_height_threshold),
  }


def collect_controlled_joint_metadata(robot, device: str):
  actuator_name_to_idx = {
    name: index for index, name in enumerate(robot.actuator_names)
  }
  joint_actuator_pairs = [
    (joint_name, joint_index, actuator_name_to_idx[joint_name])
    for joint_index, joint_name in enumerate(robot.joint_names)
    if joint_name in actuator_name_to_idx
  ]
  joint_names = [pair[0] for pair in joint_actuator_pairs]
  joint_ids = torch.tensor(
    [pair[1] for pair in joint_actuator_pairs],
    device=device,
    dtype=torch.long,
  )
  actuator_ids = torch.tensor(
    [pair[2] for pair in joint_actuator_pairs],
    device=device,
    dtype=torch.long,
  )
  velocity_limit = torch.tensor(
    [speed_limit_for_joint(name) for name in joint_names],
    dtype=torch.float64,
  )
  return joint_names, joint_ids, actuator_ids, velocity_limit


def action_term_target(action_term) -> torch.Tensor | None:
  processed = getattr(action_term, "_processed_actions", None)
  if processed is not None:
    return processed.detach().cpu()
  return None


def run_eval(args: argparse.Namespace) -> dict[str, Any]:
  os.environ.setdefault("MUJOCO_GL", "egl")
  import mjlab.tasks  # noqa: F401
  import src.tasks  # noqa: F401
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import RslRlVecEnvWrapper
  from mjlab.utils.torch import configure_torch_backends

  configure_torch_backends()
  torch.manual_seed(args.seed)

  env_cfg, agent_cfg = configure_env(args)
  env = ManagerBasedRlEnv(cfg=env_cfg, device=args.device, render_mode=None)
  wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
  policy = load_policy(args.task_id, wrapped, agent_cfg, args.checkpoint_file, args.device)

  robot = wrapped.unwrapped.scene["robot"]
  command = wrapped.unwrapped.command_manager.get_term("motion")
  action_term = wrapped.unwrapped.action_manager.get_term("joint_pos")
  joint_names, joint_ids, actuator_ids, velocity_limit = collect_controlled_joint_metadata(
    robot, args.device
  )
  action_target_names = list(getattr(action_term, "target_names", []))
  if action_target_names:
    action_name_to_index = {name: index for index, name in enumerate(action_target_names)}
    missing_target_names = [
      name for name in joint_names if name not in action_name_to_index
    ]
    if missing_target_names:
      raise ValueError(
        "joint_pos action target order cannot be aligned to actuator joints. "
        f"Missing targets: {missing_target_names}"
      )
    target_order = [action_name_to_index[name] for name in joint_names]
  else:
    target_order = None

  obs = wrapped.get_observations()
  rewards = []
  dones = []
  action_abs = []
  action_rate = []
  actuator_force = []
  actuator_joint_vel = []
  target_pos = []
  height_ratio = []
  roll_success = []
  roll_success_event = []
  tracking_metrics: dict[str, list[torch.Tensor]] = {
    "anchor_pos_err": [],
    "anchor_rot_err": [],
    "body_pos_err": [],
    "body_rot_err": [],
    "joint_pos_err": [],
    "joint_vel_err": [],
    "upper_body_height_err": [],
  }
  sequential_tracking_metrics: dict[str, list[torch.Tensor]] = {
    "anchor_pos_err": [],
    "anchor_rot_err": [],
    "body_pos_err": [],
    "body_rot_err": [],
    "joint_pos_err": [],
    "joint_vel_err": [],
    "upper_body_height_err": [],
  }
  sequential_tracking_env_counts: list[int] = []
  sequential = args.mode == "sequential"
  sequential_stable_counts = torch.zeros(
    wrapped.num_envs,
    dtype=torch.long,
    device=args.device,
  )
  sequential_already_tracking = torch.zeros(
    wrapped.num_envs,
    dtype=torch.bool,
    device=args.device,
  )
  sequential_handoff_step = torch.full(
    (wrapped.num_envs,),
    -1,
    dtype=torch.long,
    device=args.device,
  )
  prev_action = None

  with torch.inference_mode():
    for step_index in range(args.steps):
      action = policy(obs)
      if prev_action is None:
        action_rate.append(torch.zeros(wrapped.num_envs, device=args.device).cpu())
      else:
        action_rate.append(torch.square(action - prev_action).mean(dim=1).cpu())
      action_abs.append(action.abs().mean(dim=1).detach().cpu())
      prev_action = action.detach()

      obs, reward, done, _extras = wrapped.step(action)
      rewards.append(reward.detach().cpu())
      dones.append(done.detach().cpu())
      actuator_force.append(robot.data.actuator_force[:, actuator_ids].detach().cpu())
      actuator_joint_vel.append(robot.data.joint_vel[:, joint_ids].detach().cpu())
      current_target = action_term_target(action_term)
      if current_target is not None:
        if target_order is not None:
          current_target = current_target[:, target_order]
        target_pos.append(current_target)

      current_height_ratio = upper_body_height_ratio(command)
      if current_height_ratio is not None:
        height_ratio.append(current_height_ratio.detach().cpu())
      roll_success.append(
        metric_vector(command, "recovery/roll_success", wrapped.num_envs, args.device)
        .detach()
        .cpu()
      )
      roll_success_event.append(
        metric_vector(
          command,
          "recovery/roll_success_event",
          wrapped.num_envs,
          args.device,
        )
        .detach()
        .cpu()
      )

      tracking_metrics["anchor_pos_err"].append(
        mean_metric(command, "tracking/error_anchor_pos", wrapped.num_envs, args.device)
        .detach()
        .cpu()
      )
      tracking_metrics["anchor_rot_err"].append(
        mean_metric(command, "tracking/error_anchor_rot", wrapped.num_envs, args.device)
        .detach()
        .cpu()
      )
      tracking_metrics["body_pos_err"].append(
        mean_metric(command, "tracking/error_body_pos", wrapped.num_envs, args.device)
        .detach()
        .cpu()
      )
      tracking_metrics["body_rot_err"].append(
        mean_metric(command, "tracking/error_body_rot", wrapped.num_envs, args.device)
        .detach()
        .cpu()
      )
      tracking_metrics["joint_pos_err"].append(
        mean_metric(command, "tracking/error_joint_pos", wrapped.num_envs, args.device)
        .detach()
        .cpu()
      )
      tracking_metrics["joint_vel_err"].append(
        mean_metric(command, "tracking/error_joint_vel", wrapped.num_envs, args.device)
        .detach()
        .cpu()
      )
      tracking_metrics["upper_body_height_err"].append(
        mean_metric(
          command,
          "recovery/error_upper_body_height",
          wrapped.num_envs,
          args.device,
        )
        .detach()
        .cpu()
      )

      if sequential:
        tracking_eval_mask = sequential_already_tracking.clone()
        if bool(tracking_eval_mask.any().item()):
          sequential_tracking_env_counts.append(count(tracking_eval_mask))
          raw_metric_names = {
            "anchor_pos_err": "error_anchor_pos",
            "anchor_rot_err": "error_anchor_rot",
            "body_pos_err": "error_body_pos",
            "body_rot_err": "error_body_rot",
            "joint_pos_err": "error_joint_pos",
            "joint_vel_err": "error_joint_vel",
          }
          for out_name, metric_name in raw_metric_names.items():
            sequential_tracking_metrics[out_name].append(
              command.metrics[metric_name][tracking_eval_mask].mean().detach().cpu()
            )
          if current_height_ratio is not None:
            upper_body_error = torch.abs(
              command.body_pos_relative_w[:, command.upper_body_height_indexes, 2]
              - command.robot_body_pos_w[:, command.upper_body_height_indexes, 2]
            ).mean(dim=-1)
            sequential_tracking_metrics["upper_body_height_err"].append(
              upper_body_error[tracking_eval_mask].mean().detach().cpu()
            )

        if current_height_ratio is not None:
          sequential_stable_counts, handoff_mask = update_sequential_handoff_state(
            height_ratio=current_height_ratio,
            already_tracking=sequential_already_tracking,
            stable_counts=sequential_stable_counts,
            threshold=args.standing_height_threshold,
            stable_steps=args.sequential_handoff_stable_steps,
          )
          if bool(handoff_mask.any().item()):
            command.is_standing_task[handoff_mask] = False
            command.time_steps[handoff_mask] = 0
            sequential_already_tracking |= handoff_mask
            sequential_handoff_step[handoff_mask] = step_index + 1
            obs = wrapped.get_observations()

  force_t = torch.stack(actuator_force).double()
  joint_vel_t = torch.stack(actuator_joint_vel).double()
  target_pos_t = torch.stack(target_pos).double() if target_pos else None
  force_range = (
    wrapped.unwrapped.sim.model.actuator_forcerange[0, actuator_ids]
    .detach()
    .cpu()
    .double()
  )
  force_limit = force_range.abs().max(dim=-1).values
  motor_summary, by_joint = summarize_motor_limits(
    force=force_t,
    joint_vel=joint_vel_t,
    target_pos=target_pos_t,
    step_dt=float(wrapped.unwrapped.step_dt),
    force_limit=force_limit,
    velocity_limit=velocity_limit,
    joint_names=joint_names,
  )
  by_joint_sorted = sorted(
    by_joint,
    key=lambda row: (
      row["overspeed_samples"],
      row["active_overspeed_samples"],
      row["actual_vel_max_ratio"],
    ),
    reverse=True,
  )

  rewards_t = torch.stack(rewards)
  dones_t = torch.stack(dones)
  action_abs_t = torch.stack(action_abs)
  action_rate_t = torch.stack(action_rate)
  last = slice(-min(50, args.steps), None)

  summary: dict[str, Any] = {
    "task_id": args.task_id,
    "checkpoint": str(Path(args.checkpoint_file).resolve()),
    "motion_file": str(Path(args.motion_file).resolve()),
    "mode": args.mode,
    "num_envs": wrapped.num_envs,
    "steps": args.steps,
    "sim_seconds": rounded(args.steps * float(wrapped.unwrapped.step_dt), 6),
    "env_step_dt": rounded(float(wrapped.unwrapped.step_dt), 6),
    "seed": args.seed,
    "reward_mean": rounded(rewards_t.mean()),
    "reward_last_50_mean": rounded(rewards_t[last].mean()),
    "done_pct_over_steps_envs": pct(dones_t),
    "episodes_done_count": int(dones_t.sum().item()),
    "action_abs_mean": rounded(action_abs_t.mean()),
    "action_abs_last_50_mean": rounded(action_abs_t[last].mean()),
    "action_rate_mean": rounded(action_rate_t.mean()),
    "action_rate_last_50_mean": rounded(action_rate_t[last].mean()),
    **motor_summary,
  }

  for key, values in tracking_metrics.items():
    tensor = torch.stack(values)
    summary[f"{key}_mean"] = rounded(tensor.mean())
    summary[f"{key}_last_50_mean"] = rounded(tensor[last].mean())
    summary[f"{key}_last_50_p90"] = quantile(tensor[last], 0.90)

  if height_ratio and not sequential:
    summary.update(
      build_recovery_summary(
        command=command,
        height_ratio_t=torch.stack(height_ratio),
        roll_success_t=torch.stack(roll_success) if roll_success else None,
        roll_success_event_t=(
          torch.stack(roll_success_event) if roll_success_event else None
        ),
        args=args,
      )
    )

  if sequential:
    handoff_cpu = sequential_handoff_step.detach().cpu()
    handoff_mask_cpu = handoff_cpu >= 0
    handoff_count = count(handoff_mask_cpu)
    summary.update({
      "sequential_handoff_stable_steps": int(args.sequential_handoff_stable_steps),
      "sequential_handoff_envs": handoff_count,
      "sequential_handoff_pct": ratio_pct(handoff_count, wrapped.num_envs),
      "sequential_not_handed_off_envs": wrapped.num_envs - handoff_count,
      "sequential_post_handoff_metric_steps": len(sequential_tracking_env_counts),
    })
    if handoff_count > 0:
      handoff_steps = handoff_cpu[handoff_mask_cpu].double()
      summary.update({
        "sequential_handoff_step_mean": rounded(handoff_steps.mean()),
        "sequential_handoff_step_p50": quantile(handoff_steps, 0.50),
        "sequential_handoff_step_max": rounded(handoff_steps.max()),
        "sequential_handoff_time_mean_s": rounded(
          handoff_steps.mean() * float(wrapped.unwrapped.step_dt)
        ),
        "sequential_handoff_time_max_s": rounded(
          handoff_steps.max() * float(wrapped.unwrapped.step_dt)
        ),
      })
    if height_ratio:
      height_ratio_t = torch.stack(height_ratio)
      standing = height_ratio_t >= args.standing_height_threshold
      summary.update({
        "sequential_final_standing_success_pct": pct(standing[-1]),
        "sequential_ever_standing_success_pct": pct(standing.any(dim=0)),
      })
    if sequential_tracking_env_counts:
      count_t = torch.tensor(sequential_tracking_env_counts, dtype=torch.float64)
      summary["sequential_post_handoff_env_count_mean"] = rounded(count_t.mean())
      summary["sequential_post_handoff_env_count_max"] = rounded(count_t.max())
    for key, values in sequential_tracking_metrics.items():
      if not values:
        continue
      tensor = torch.stack(values).double()
      last_post = slice(-min(50, tensor.shape[0]), None)
      summary[f"sequential_post_handoff_{key}_mean"] = rounded(tensor.mean())
      summary[f"sequential_post_handoff_{key}_last_50_mean"] = rounded(
        tensor[last_post].mean()
      )
      summary[f"sequential_post_handoff_{key}_p90"] = quantile(tensor, 0.90)

  out_dir = resolve_out_dir(args)
  out_dir.mkdir(parents=True, exist_ok=True)
  heatmap_metadata: list[dict[str, Any]] = []
  if args.motor_heatmaps:
    heatmap_metadata = plot_motor_torque_speed_heatmaps(
      force=force_t,
      joint_vel=joint_vel_t,
      force_limit=force_limit,
      velocity_limit=velocity_limit,
      joint_names=joint_names,
      out_dir=out_dir,
      bins=args.heatmap_bins,
    )
    summary["motor_heatmap_dir"] = str(out_dir / "motor_torque_speed_heatmaps")
    summary["motor_heatmap_count"] = len(heatmap_metadata)

  summary_path = out_dir / "summary.json"
  by_joint_path = out_dir / "by_joint.json"
  trace_path = out_dir / "env_trace.json"
  heatmap_metadata_path = out_dir / "motor_torque_speed_heatmaps.json"
  summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
  by_joint_path.write_text(json.dumps(by_joint_sorted, indent=2), encoding="utf-8")
  if heatmap_metadata:
    heatmap_metadata_path.write_text(
      json.dumps(heatmap_metadata, indent=2),
      encoding="utf-8",
    )
  trace_path.write_text(
    json.dumps(
      {
        "joint_names": joint_names,
        "top_overspeed_joints": by_joint_sorted[: args.top_k_joints],
        "motor_torque_speed_heatmaps": heatmap_metadata,
      },
      indent=2,
    ),
    encoding="utf-8",
  )

  wrapped.close()
  return {
    "summary": summary,
    "by_joint": by_joint_sorted,
    "summary_path": str(summary_path),
    "by_joint_path": str(by_joint_path),
    "trace_path": str(trace_path),
    "motor_heatmap_metadata_path": (
      str(heatmap_metadata_path) if heatmap_metadata else None
    ),
  }


def print_result(result: dict[str, Any], top_k: int) -> None:
  summary = result["summary"]
  print("SUMMARY=" + result["summary_path"])
  print("BY_JOINT=" + result["by_joint_path"])
  print("TRACE=" + result["trace_path"])
  print(json.dumps(summary, indent=2))
  print("TOP_OVERSPEED_JOINTS=")
  for row in result["by_joint"][:top_k]:
    print(json.dumps(row, ensure_ascii=False))


def main() -> None:
  args = parse_args()
  result = run_eval(args)
  print_result(result, args.top_k_joints)


if __name__ == "__main__":
  main()
