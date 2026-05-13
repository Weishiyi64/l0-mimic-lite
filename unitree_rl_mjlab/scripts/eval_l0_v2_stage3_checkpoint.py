"""Evaluate L0_V2 Stage-III tracking or robustness for one checkpoint."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

import mjlab.tasks  # noqa: F401
import src.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.torch import configure_torch_backends
from src.tasks.tracking.mdp import MotionCommandCfg


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(
    description="Evaluate one L0_V2 Stage-III checkpoint."
  )
  parser.add_argument("--task-id", default="L0_V2-Stage-III-NoAnchorPosLinVelActor")
  parser.add_argument("--motion-file", required=True)
  parser.add_argument("--checkpoint-file", required=True)
  parser.add_argument("--out-dir", required=True)
  parser.add_argument("--mode", choices=("clean", "robust"), default="clean")
  parser.add_argument("--num-envs", type=int, default=64)
  parser.add_argument("--steps", type=int, default=500)
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument(
    "--power-limit-w",
    type=float,
    default=None,
    help=(
      "Override per-joint mechanical power limit for reporting. "
      "By default L0_V2 uses torque_limit * motor_speed_limit per joint."
    ),
  )
  return parser.parse_args()


L0_V2_MOTOR_SPEED_LIMITS_RAD_S = {
  "DM4340P": 3.768,
  "RS00": 32.777,
  "RS05": 51.313,
  "4310P": 25.12,
  "EC2806": 21.666,
  "RS06": 53.407,
}

L0_V2_JOINT_MOTOR_TYPES = {
  "hip_pitch": "RS06",
  "knee": "RS06",
  "hip_roll": "DM4340P",
  "hip_yaw": "4310P",
  "ankle_pitch": "RS00",
  "ankle_roll": "EC2806",
  "shoulder_pitch": "RS05",
  "shoulder_roll": "RS05",
  "elbow_roll": "RS05",
  "neck_yaw": "EC2806",
  "neck_pitch": "EC2806",
  "neck_roll": "EC2806",
}

L0_V2_JOINT_TORQUE_LIMITS_NM = {
  "hip_pitch": 36.0,
  "hip_roll": 27.0,
  "hip_yaw": 12.5,
  "knee": 36.0,
  "ankle_pitch": 14.0,
  "ankle_roll": 12.0,
  "shoulder_pitch": 5.5,
  "shoulder_roll": 5.5,
  "elbow_roll": 5.5,
  "neck_yaw": 12.0,
  "neck_pitch": 12.0,
  "neck_roll": 12.0,
}


def load_policy(task_id: str, env, agent_cfg, checkpoint_file: str, device: str):
  runner_cls = load_runner_cls(task_id) or MjlabOnPolicyRunner
  runner = runner_cls(env, asdict(agent_cfg), device=device)
  runner.load(
    checkpoint_file,
    load_cfg={"actor": True},
    strict=True,
    map_location=device,
  )
  return runner.get_inference_policy(device=device)


def configure_env(args: argparse.Namespace):
  env_cfg = load_env_cfg(args.task_id, play=args.mode == "clean")
  agent_cfg = load_rl_cfg(args.task_id)
  env_cfg.scene.num_envs = args.num_envs

  if "actor" in env_cfg.observations:
    env_cfg.observations["actor"].enable_corruption = False

  motion_cmd = env_cfg.commands["motion"]
  assert isinstance(motion_cmd, MotionCommandCfg)
  motion_cmd.motion_file = args.motion_file
  motion_cmd.tracking_standing_weight = (1.0, 0.0)
  if hasattr(motion_cmd, "tracking_standing_weight_initial"):
    motion_cmd.tracking_standing_weight_initial = None
  if hasattr(motion_cmd, "tracking_curriculum_weight_step"):
    motion_cmd.tracking_curriculum_weight_step = 0.0
  motion_cmd.sampling_mode = "start"
  motion_cmd.pose_range = {}
  motion_cmd.velocity_range = {}

  if args.mode == "clean":
    for event_name in ("terrain", "reset_base", "reset_robot_joints", "push_robot"):
      env_cfg.events.pop(event_name, None)
    env_cfg.terminations = {}

  return env_cfg, agent_cfg


def mean_metric(command, name: str, num_envs: int, device: str) -> torch.Tensor:
  value = command.metrics.get(name)
  if value is None:
    value = command.metrics.get(name.removeprefix("tracking/"))
  if value is None:
    return torch.zeros(num_envs, device=device)
  return value


def quantile(value: torch.Tensor, q: float) -> float:
  return round(float(value.quantile(q)), 5)


def pct(condition: torch.Tensor) -> float:
  if condition.numel() == 0:
    return 0.0
  return round(100.0 * float(condition.float().mean()), 2)


def rounded(value: torch.Tensor | float, digits: int = 5) -> float:
  if isinstance(value, torch.Tensor):
    value = float(value.item())
  return round(float(value), digits)


def l0_v2_motor_type_for_joint(joint_name: str) -> str:
  for key, motor_type in L0_V2_JOINT_MOTOR_TYPES.items():
    if key in joint_name:
      return motor_type
  raise ValueError(f"Unknown L0_V2 joint motor type for {joint_name}")


def l0_v2_speed_limits_for_joints(
  joint_names: list[str],
  *,
  device: str | torch.device = "cpu",
) -> torch.Tensor:
  speed_limits = [
    L0_V2_MOTOR_SPEED_LIMITS_RAD_S[l0_v2_motor_type_for_joint(name)]
    for name in joint_names
  ]
  return torch.tensor(speed_limits, device=device, dtype=torch.float64)


def l0_v2_torque_limit_for_joint(joint_name: str) -> float:
  for key, torque_limit in L0_V2_JOINT_TORQUE_LIMITS_NM.items():
    if key in joint_name:
      return torque_limit
  raise ValueError(f"Unknown L0_V2 joint torque limit for {joint_name}")


def l0_v2_power_limits_for_joints(
  joint_names: list[str],
  *,
  device: str | torch.device = "cpu",
) -> torch.Tensor:
  power_limits = [
    l0_v2_torque_limit_for_joint(name)
    * L0_V2_MOTOR_SPEED_LIMITS_RAD_S[l0_v2_motor_type_for_joint(name)]
    for name in joint_names
  ]
  return torch.tensor(power_limits, device=device, dtype=torch.float64)


def summarize_actuator_limits(
  *,
  force: torch.Tensor,
  joint_vel: torch.Tensor,
  force_limit: torch.Tensor,
  joint_names: list[str],
  power_limit_w: torch.Tensor | float,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
  """Summarize torque and mechanical power against per-joint limits.

  Args:
    force: Actuator torque tensor with shape [steps, envs, joints].
    joint_vel: Joint velocity tensor with shape [steps, envs, joints].
    force_limit: Per-joint absolute torque limits with shape [joints].
    joint_names: Joint names matching the last dimension.
    power_limit_w: Per-joint mechanical power limits for reporting, or a scalar
      override applied to every joint.
  """
  if force.shape != joint_vel.shape:
    raise ValueError(
      f"force and joint_vel must have the same shape, got {force.shape} and {joint_vel.shape}"
    )
  if force.ndim != 3:
    raise ValueError(f"force must have shape [steps, envs, joints], got {force.shape}")
  if force.shape[-1] != force_limit.numel() or force.shape[-1] != len(joint_names):
    raise ValueError(
      "joint dimension must match force_limit and joint_names: "
      f"{force.shape[-1]} vs {force_limit.numel()} vs {len(joint_names)}"
    )

  eps = 1.0e-6
  safe_force_limit = force_limit.abs().clamp_min(eps)
  if isinstance(power_limit_w, torch.Tensor):
    safe_power_limit = power_limit_w.detach().cpu().abs().to(force.dtype)
  else:
    safe_power_limit = torch.full(
      (force.shape[-1],),
      float(power_limit_w),
      dtype=force.dtype,
    )
  if safe_power_limit.numel() != force.shape[-1]:
    raise ValueError(
      f"power_limit_w must be scalar or have {force.shape[-1]} values, "
      f"got {safe_power_limit.numel()}"
    )
  safe_power_limit = safe_power_limit.clamp_min(eps)
  force_abs = force.abs()
  torque_ratio = force_abs / safe_force_limit.view(1, 1, -1)
  mechanical_power = force * joint_vel
  mechanical_power_abs = mechanical_power.abs()
  mechanical_power_motoring = mechanical_power.clamp_min(0.0)
  power_abs_ratio = mechanical_power_abs / safe_power_limit.view(1, 1, -1)

  torque_over = torque_ratio > 1.0 + 1.0e-5
  torque_sat95 = torque_ratio >= 0.95
  power_abs_over = power_abs_ratio > 1.0 + 1.0e-5

  summary = {
    "torque_limit_min_nm": rounded(safe_force_limit.min()),
    "torque_limit_max_nm": rounded(safe_force_limit.max()),
    "torque_abs_mean_nm": rounded(force_abs.mean()),
    "torque_abs_p95_nm": quantile(force_abs.flatten(), 0.95),
    "torque_abs_max_nm": rounded(force_abs.max()),
    "max_torque_limit_ratio": rounded(torque_ratio.max()),
    "torque_over_limit_pct": pct(torque_over),
    "torque_sat95_pct": pct(torque_sat95),
    "any_torque_over_limit_pct": pct(torque_over.any(dim=-1)),
    "any_torque_sat95_pct": pct(torque_sat95.any(dim=-1)),
    "mechanical_power_limit_min_w": rounded(safe_power_limit.min()),
    "mechanical_power_limit_max_w": rounded(safe_power_limit.max()),
    "mechanical_power_abs_mean_w": rounded(mechanical_power_abs.mean()),
    "mechanical_power_abs_p95_w": quantile(mechanical_power_abs.flatten(), 0.95),
    "mechanical_power_abs_max_w": rounded(mechanical_power_abs.max()),
    "max_mechanical_power_abs_limit_ratio": rounded(power_abs_ratio.max()),
    "mechanical_power_abs_over_limit_pct": pct(power_abs_over),
    "any_mechanical_power_abs_over_limit_pct": pct(power_abs_over.any(dim=-1)),
    "mechanical_power_motoring_mean_w": rounded(mechanical_power_motoring.mean()),
    "mechanical_power_motoring_p95_w": quantile(
      mechanical_power_motoring.flatten(), 0.95
    ),
    "mechanical_power_motoring_max_w": rounded(mechanical_power_motoring.max()),
  }

  by_joint = []
  for joint_id, joint_name in enumerate(joint_names):
    joint_force_abs = force_abs[..., joint_id]
    joint_torque_ratio = torque_ratio[..., joint_id]
    joint_power_abs = mechanical_power_abs[..., joint_id]
    joint_power_motoring = mechanical_power_motoring[..., joint_id]
    joint_power_abs_ratio = power_abs_ratio[..., joint_id]
    by_joint.append(
      {
        "joint_name": joint_name,
        "torque_limit_nm": rounded(safe_force_limit[joint_id]),
        "motor_speed_limit_rad_s": rounded(
          safe_power_limit[joint_id] / safe_force_limit[joint_id]
        ),
        "mechanical_power_limit_w": rounded(safe_power_limit[joint_id]),
        "torque_abs_mean_nm": rounded(joint_force_abs.mean()),
        "torque_abs_p95_nm": quantile(joint_force_abs.flatten(), 0.95),
        "torque_abs_max_nm": rounded(joint_force_abs.max()),
        "max_torque_limit_ratio": rounded(joint_torque_ratio.max()),
        "torque_over_limit_pct": pct(joint_torque_ratio > 1.0 + 1.0e-5),
        "torque_sat95_pct": pct(joint_torque_ratio >= 0.95),
        "mechanical_power_abs_mean_w": rounded(joint_power_abs.mean()),
        "mechanical_power_abs_p95_w": quantile(joint_power_abs.flatten(), 0.95),
        "mechanical_power_abs_max_w": rounded(joint_power_abs.max()),
        "max_mechanical_power_abs_limit_ratio": rounded(joint_power_abs_ratio.max()),
        "mechanical_power_abs_over_limit_pct": pct(
          joint_power_abs_ratio > 1.0 + 1.0e-5
        ),
        "mechanical_power_motoring_mean_w": rounded(joint_power_motoring.mean()),
        "mechanical_power_motoring_p95_w": quantile(
          joint_power_motoring.flatten(), 0.95
        ),
        "mechanical_power_motoring_max_w": rounded(joint_power_motoring.max()),
      }
    )

  return summary, by_joint


def run_eval(args: argparse.Namespace) -> dict:
  configure_torch_backends()
  torch.manual_seed(41)

  env_cfg, agent_cfg = configure_env(args)
  env = ManagerBasedRlEnv(cfg=env_cfg, device=args.device, render_mode=None)
  wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
  policy = load_policy(args.task_id, wrapped, agent_cfg, args.checkpoint_file, args.device)

  robot = wrapped.unwrapped.scene["robot"]
  command = wrapped.unwrapped.command_manager.get_term("motion")
  actuator_name_to_idx = {
    name: index for index, name in enumerate(robot.actuator_names)
  }
  joint_actuator_pairs = [
    (joint_name, joint_index, actuator_name_to_idx[joint_name])
    for joint_index, joint_name in enumerate(robot.joint_names)
    if joint_name in actuator_name_to_idx
  ]
  actuator_joint_names = [pair[0] for pair in joint_actuator_pairs]
  actuator_joint_ids = torch.tensor(
    [pair[1] for pair in joint_actuator_pairs],
    device=args.device,
    dtype=torch.long,
  )
  actuator_ids = torch.tensor(
    [pair[2] for pair in joint_actuator_pairs],
    device=args.device,
    dtype=torch.long,
  )
  obs = wrapped.get_observations()
  prev_action = None

  rewards = []
  dones = []
  anchor_pos_err = []
  anchor_rot_err = []
  body_pos_err = []
  body_rot_err = []
  joint_pos_err = []
  joint_vel_err = []
  action_rate = []
  action_abs = []
  actuator_force = []
  actuator_joint_vel = []

  with torch.inference_mode():
    for _ in range(args.steps):
      action = policy(obs)
      if prev_action is None:
        action_rate.append(torch.zeros(wrapped.num_envs, device=args.device).cpu())
      else:
        action_rate.append(torch.square(action - prev_action).mean(dim=1).cpu())
      action_abs.append(action.abs().mean(dim=1).cpu())
      prev_action = action.detach()

      obs, reward, done, _extras = wrapped.step(action)
      rewards.append(reward.detach().cpu())
      dones.append(done.detach().cpu())
      anchor_pos_err.append(
        mean_metric(command, "tracking/error_anchor_pos", wrapped.num_envs, args.device)
        .detach()
        .cpu()
      )
      anchor_rot_err.append(
        mean_metric(command, "tracking/error_anchor_rot", wrapped.num_envs, args.device)
        .detach()
        .cpu()
      )
      body_pos_err.append(
        mean_metric(command, "tracking/error_body_pos", wrapped.num_envs, args.device)
        .detach()
        .cpu()
      )
      body_rot_err.append(
        mean_metric(command, "tracking/error_body_rot", wrapped.num_envs, args.device)
        .detach()
        .cpu()
      )
      joint_pos_err.append(
        mean_metric(command, "tracking/error_joint_pos", wrapped.num_envs, args.device)
        .detach()
        .cpu()
      )
      joint_vel_err.append(
        mean_metric(command, "tracking/error_joint_vel", wrapped.num_envs, args.device)
        .detach()
        .cpu()
      )
      actuator_force.append(
        robot.data.actuator_force[:, actuator_ids].detach().cpu()
      )
      actuator_joint_vel.append(
        robot.data.joint_vel[:, actuator_joint_ids].detach().cpu()
      )

  rewards_t = torch.stack(rewards)
  dones_t = torch.stack(dones)
  anchor_pos_t = torch.stack(anchor_pos_err)
  anchor_rot_t = torch.stack(anchor_rot_err)
  body_pos_t = torch.stack(body_pos_err)
  body_rot_t = torch.stack(body_rot_err)
  joint_pos_t = torch.stack(joint_pos_err)
  joint_vel_t = torch.stack(joint_vel_err)
  action_rate_t = torch.stack(action_rate)
  action_abs_t = torch.stack(action_abs)
  actuator_force_t = torch.stack(actuator_force)
  actuator_joint_vel_t = torch.stack(actuator_joint_vel)
  force_range = (
    wrapped.unwrapped.sim.model.actuator_forcerange[0, actuator_ids]
    .detach()
    .cpu()
  )
  force_limit = force_range.abs().max(dim=-1).values
  if args.power_limit_w is None:
    speed_limit = l0_v2_speed_limits_for_joints(actuator_joint_names)
    power_limit_w = force_limit.to(speed_limit.dtype) * speed_limit
  else:
    power_limit_w = float(args.power_limit_w)
  actuator_summary, actuator_by_joint = summarize_actuator_limits(
    force=actuator_force_t,
    joint_vel=actuator_joint_vel_t,
    force_limit=force_limit,
    joint_names=actuator_joint_names,
    power_limit_w=power_limit_w,
  )
  last = slice(-min(50, args.steps), None)

  summary = {
    "mode": args.mode,
    "task_id": args.task_id,
    "checkpoint": str(Path(args.checkpoint_file).resolve()),
    "num_envs": wrapped.num_envs,
    "steps": args.steps,
    "reward_mean": round(float(rewards_t.mean()), 5),
    "reward_last_50_mean": round(float(rewards_t[last].mean()), 5),
    "done_pct_over_steps_envs": round(100.0 * float(dones_t.float().mean()), 3),
    "episodes_done_count": int(dones_t.sum().item()),
    "anchor_pos_err_mean": round(float(anchor_pos_t.mean()), 5),
    "anchor_pos_err_last_50_mean": round(float(anchor_pos_t[last].mean()), 5),
    "anchor_pos_err_last_50_p90": quantile(anchor_pos_t[last].flatten(), 0.90),
    "anchor_rot_err_mean": round(float(anchor_rot_t.mean()), 5),
    "anchor_rot_err_last_50_mean": round(float(anchor_rot_t[last].mean()), 5),
    "body_pos_err_mean": round(float(body_pos_t.mean()), 5),
    "body_pos_err_last_50_mean": round(float(body_pos_t[last].mean()), 5),
    "body_pos_err_last_50_p90": quantile(body_pos_t[last].flatten(), 0.90),
    "body_pos_err_lt_3cm_success_pct": pct(body_pos_t[last] <= 0.03),
    "body_pos_err_lt_5cm_success_pct": pct(body_pos_t[last] <= 0.05),
    "body_pos_err_lt_10cm_success_pct": pct(body_pos_t[last] <= 0.10),
    "body_rot_err_mean": round(float(body_rot_t.mean()), 5),
    "body_rot_err_last_50_mean": round(float(body_rot_t[last].mean()), 5),
    "joint_pos_err_mean": round(float(joint_pos_t.mean()), 5),
    "joint_pos_err_last_50_mean": round(float(joint_pos_t[last].mean()), 5),
    "joint_vel_err_mean": round(float(joint_vel_t.mean()), 5),
    "joint_vel_err_last_50_mean": round(float(joint_vel_t[last].mean()), 5),
    "action_rate_mean": round(float(action_rate_t.mean()), 5),
    "action_rate_last_50_mean": round(float(action_rate_t[last].mean()), 5),
    "action_abs_mean": round(float(action_abs_t.mean()), 5),
    "action_abs_last_50_mean": round(float(action_abs_t[last].mean()), 5),
    **actuator_summary,
  }

  out_dir = Path(args.out_dir)
  out_dir.mkdir(parents=True, exist_ok=True)
  summary_path = out_dir / f"{args.mode}_tracking_summary.json"
  by_joint_path = out_dir / f"{args.mode}_actuator_limits_by_joint.json"
  summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
  by_joint_path.write_text(json.dumps(actuator_by_joint, indent=2), encoding="utf-8")
  wrapped.close()
  return {
    "summary": summary,
    "summary_path": str(summary_path),
    "by_joint_path": str(by_joint_path),
  }


def main() -> None:
  result = run_eval(parse_args())
  print("SUMMARY=" + result["summary_path"])
  print("ACTUATOR_BY_JOINT=" + result["by_joint_path"])
  print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
  main()
