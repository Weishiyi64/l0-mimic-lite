#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON_BIN="${PYTHON_BIN:-/home/shibo/anaconda3/envs/unitree_rl_mjlab/bin/python}"
TASK_ID="${TASK_ID:-L0_V2-Stage-I}"
MOTION_FILE="${MOTION_FILE:-src/assets/motions/l0_v2/dance1_subject2_mjlab_aligned_zdown_3cm.npz}"
LOG_ROOT="${LOG_ROOT:-logs/rsl_rl/l0_v2_tracking}"
RUN_DIR="${RUN_DIR:-}"
CHECKPOINT_FILE="${CHECKPOINT_FILE:-}"
NUM_ENVS="${NUM_ENVS:-64}"
STEPS="${STEPS:-500}"
DEVICE="${DEVICE:-cuda:0}"
OUT_ROOT="${OUT_ROOT:-logs/l0_v2_recovery_checks}"
VIDEO="${VIDEO:-1}"
VIDEO_STEPS="${VIDEO_STEPS:-500}"
VIDEO_WIDTH="${VIDEO_WIDTH:-1280}"
VIDEO_HEIGHT="${VIDEO_HEIGHT:-720}"

if [ ! -f "$MOTION_FILE" ]; then
  echo "Motion file not found: $MOTION_FILE" >&2
  exit 1
fi

if [ -z "$CHECKPOINT_FILE" ]; then
  if [ -n "$RUN_DIR" ]; then
    SEARCH_ROOT="$RUN_DIR"
  else
    SEARCH_ROOT="$LOG_ROOT"
  fi
  CHECKPOINT_FILE="$(
    find "$SEARCH_ROOT" -maxdepth 2 -name 'model_*.pt' -printf '%T@ %p\n' \
      | awk 'BEGIN { best = -1; path = "" } { time = $1; sub(/^[^ ]+ /, ""); if (time > best) { best = time; path = $0 } } END { print path }'
  )"
fi

if [ -z "$CHECKPOINT_FILE" ] || [ ! -f "$CHECKPOINT_FILE" ]; then
  echo "Checkpoint file not found. Set CHECKPOINT_FILE=/path/to/model.pt" >&2
  exit 1
fi

mkdir -p /tmp/unitree_rl_mjlab_mplconfig
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/unitree_rl_mjlab_mplconfig}"
export TASK_ID MOTION_FILE CHECKPOINT_FILE NUM_ENVS STEPS DEVICE OUT_ROOT VIDEO VIDEO_STEPS VIDEO_WIDTH VIDEO_HEIGHT

printf 'Verifying checkpoint: %s\n' "$CHECKPOINT_FILE"

"$PYTHON_BIN" - <<'PY'
from __future__ import annotations

import json
import os
from dataclasses import asdict
from pathlib import Path

import torch

import mjlab.tasks  # noqa: F401
import src.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.torch import configure_torch_backends
from mjlab.utils.wrappers import VideoRecorder
from scripts.eval_l0_v2_stage3_checkpoint import (
  l0_v2_speed_limits_for_joints,
  summarize_actuator_limits,
)
from scripts.recovery_eval_metrics import select_recovery_verdict
from src.tasks.tracking.mdp.commands import RECOVERY_PHASE_GETUP, RECOVERY_PHASE_ROLL


def configure_recovery_only_env(task_id: str, motion_file: str, num_envs: int, *, render: bool) -> tuple[object, object]:
  env_cfg = load_env_cfg(task_id, play=True)
  agent_cfg = load_rl_cfg(task_id)
  env_cfg.scene.num_envs = num_envs
  if render:
    env_cfg.viewer.width = int(os.environ["VIDEO_WIDTH"])
    env_cfg.viewer.height = int(os.environ["VIDEO_HEIGHT"])

  motion_cmd = env_cfg.commands["motion"]
  motion_cmd.motion_file = motion_file
  motion_cmd.sampling_mode = "start"
  motion_cmd.tracking_standing_weight = (0.0, 1.0)
  motion_cmd.tracking_standing_weight_initial = None
  motion_cmd.tracking_curriculum_weight_step = 0.0
  motion_cmd.pose_range = {}
  motion_cmd.velocity_range = {}
  if hasattr(motion_cmd, "upper_body_height_body_names"):
    motion_cmd.upper_body_height_body_names = (
      "neck_roll_link",
      "left_shoulder_roll_link",
      "right_shoulder_roll_link",
    )
  motion_cmd.viz.mode = "ghost"
  return env_cfg, agent_cfg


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


def root_front_z_from_quat_wxyz(quat: torch.Tensor) -> torch.Tensor:
  quat = quat / quat.norm(dim=-1, keepdim=True).clamp_min(1.0e-8)
  w, x, y, z = quat.unbind(dim=-1)
  return 2.0 * (x * z - w * y)


def masked_pct(condition: torch.Tensor, mask: torch.Tensor) -> float:
  if not torch.any(mask):
    return 0.0
  return 100.0 * float(condition[mask].float().mean())


def masked_mean(value: torch.Tensor, mask: torch.Tensor) -> float:
  if not torch.any(mask):
    return 0.0
  return float(value[mask].mean())


def run_recovery_summary(
  task_id: str,
  motion_file: str,
  checkpoint_file: str,
  out_dir: Path,
  num_envs: int,
  steps: int,
  device: str,
) -> dict:
  env_cfg, agent_cfg = configure_recovery_only_env(task_id, motion_file, num_envs, render=False)
  env = ManagerBasedRlEnv(cfg=env_cfg, device=device, render_mode=None)
  wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
  policy = load_policy(task_id, wrapped, agent_cfg, checkpoint_file, device)

  robot = wrapped.unwrapped.scene["robot"]
  command = wrapped.unwrapped.command_manager.get_term("motion")
  leg_names = [
    name
    for name in robot.joint_names
    if name.startswith(("left_", "right_"))
    and any(token in name for token in ["hip_", "knee", "ankle_"])
  ]
  leg_joint_ids = torch.tensor(
    [robot.joint_names.index(name) for name in leg_names],
    device=device,
  )
  hip_joint_names = [
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
  ]
  hip_joint_ids = torch.tensor(
    [robot.joint_names.index(name) for name in hip_joint_names],
    device=device,
  )
  actuator_name_to_idx = {name: index for index, name in enumerate(robot.actuator_names)}
  leg_act_ids = torch.tensor([actuator_name_to_idx[name] for name in leg_names], device=device)
  joint_actuator_pairs = [
    (joint_name, joint_index, actuator_name_to_idx[joint_name])
    for joint_index, joint_name in enumerate(robot.joint_names)
    if joint_name in actuator_name_to_idx
  ]
  actuator_joint_names = [pair[0] for pair in joint_actuator_pairs]
  actuator_joint_ids = torch.tensor(
    [pair[1] for pair in joint_actuator_pairs],
    device=device,
    dtype=torch.long,
  )
  actuator_ids = torch.tensor(
    [pair[2] for pair in joint_actuator_pairs],
    device=device,
    dtype=torch.long,
  )

  root_h = []
  root_front_z = []
  desired_root_h = []
  upper_h = []
  desired_upper_h = []
  upper_err = []
  anchor_err = []
  body_err = []
  body_err_per_env = []
  joint_err = []
  roll_alignment = []
  roll_success_event = []
  recovery_phase = []
  dones = []
  force = []
  actuator_force = []
  actuator_joint_vel = []
  q = []
  action_rate = []
  action_abs = []
  hip_abs = []
  hip_spread = []

  obs = wrapped.get_observations()
  recovery_phase.append(command.recovery_phase.detach().cpu())
  initial_front_z = root_front_z_from_quat_wxyz(
    robot.data.root_link_quat_w.detach().cpu()
  )
  front_up_mask = initial_front_z > 0.5
  front_down_mask = initial_front_z < -0.5
  front_ambiguous_mask = ~(front_up_mask | front_down_mask)
  prev_action = None
  with torch.inference_mode():
    for _ in range(steps):
      action = policy(obs)
      if prev_action is None:
        action_rate.append(torch.zeros(wrapped.num_envs, device=device).detach().cpu())
      else:
        action_rate.append(
          torch.square(action - prev_action).mean(dim=1).detach().cpu()
        )
      action_abs.append(action.abs().mean(dim=1).detach().cpu())
      prev_action = action.detach()

      obs, _rew, done, _extras = wrapped.step(action)
      root_h.append(robot.data.root_link_pos_w[:, 2].detach().cpu())
      root_front_z.append(
        root_front_z_from_quat_wxyz(robot.data.root_link_quat_w.detach().cpu())
      )
      desired_root_h.append(command.body_pos_w[:, 0, 2].detach().cpu())
      current_upper_z = command.robot_body_pos_w[
        :, command.upper_body_height_indexes, 2
      ]
      desired_upper_z = command.body_pos_relative_w[
        :, command.upper_body_height_indexes, 2
      ]
      upper_h.append(current_upper_z.mean(dim=-1).detach().cpu())
      desired_upper_h.append(desired_upper_z.mean(dim=-1).detach().cpu())
      upper_err.append(
        torch.abs(desired_upper_z - current_upper_z).mean(dim=-1).detach().cpu()
      )
      anchor_err.append(
        command.metrics.get(
          "recovery/error_anchor_pos",
          torch.zeros(wrapped.num_envs, device=device),
        )
        .detach()
        .cpu()
      )
      body_err.append(
        command.metrics.get(
          "recovery/error_body_pos",
          torch.zeros(wrapped.num_envs, device=device),
        )
        .detach()
        .cpu()
      )
      body_err_per_env.append(
        torch.norm(command.body_pos_relative_w - command.robot_body_pos_w, dim=-1)
        .mean(dim=-1)
        .detach()
        .cpu()
      )
      joint_err.append(
        command.metrics.get(
          "recovery/error_joint_pos",
          torch.zeros(wrapped.num_envs, device=device),
        )
        .detach()
        .cpu()
      )
      roll_alignment.append(command.recovery_roll_alignment.detach().cpu())
      roll_success_event.append(command.recovery_roll_success_event.detach().cpu())
      recovery_phase.append(command.recovery_phase.detach().cpu())
      dones.append(done.detach().cpu())
      force.append(robot.data.actuator_force[:, leg_act_ids].detach().cpu())
      actuator_force.append(robot.data.actuator_force[:, actuator_ids].detach().cpu())
      actuator_joint_vel.append(robot.data.joint_vel[:, actuator_joint_ids].detach().cpu())
      q.append(robot.data.joint_pos[:, leg_joint_ids].detach().cpu())
      hip_q = robot.data.joint_pos[:, hip_joint_ids]
      hip_abs.append(hip_q.abs().mean(dim=1).detach().cpu())
      hip_spread.append(
        (
          0.5
          * (
            torch.abs(hip_q[:, 0] - hip_q[:, 2])
            + torch.abs(hip_q[:, 1] - hip_q[:, 3])
          )
        )
        .detach()
        .cpu()
      )

  root_h = torch.stack(root_h)
  root_front_z = torch.stack(root_front_z)
  desired_root_h = torch.stack(desired_root_h)
  upper_h = torch.stack(upper_h)
  desired_upper_h = torch.stack(desired_upper_h)
  upper_err = torch.stack(upper_err)
  anchor_err = torch.stack(anchor_err)
  body_err = torch.stack(body_err)
  body_err_per_env = torch.stack(body_err_per_env)
  joint_err = torch.stack(joint_err)
  roll_alignment = torch.stack(roll_alignment)
  roll_success_event = torch.stack(roll_success_event)
  recovery_phase = torch.stack(recovery_phase)
  dones = torch.stack(dones)
  force = torch.stack(force)
  actuator_force = torch.stack(actuator_force)
  actuator_joint_vel = torch.stack(actuator_joint_vel)
  q = torch.stack(q)
  action_rate = torch.stack(action_rate)
  action_abs = torch.stack(action_abs)
  hip_abs = torch.stack(hip_abs)
  hip_spread = torch.stack(hip_spread)

  last = slice(-50, None)
  last_5s = slice(-min(250, steps), None)
  root_last = root_h[last].mean(dim=0)
  desired_root_last = desired_root_h[last].mean(dim=0)
  root_err_last = torch.abs(root_last - desired_root_last)
  upper_last = upper_h[last].mean(dim=0)
  desired_upper_last = desired_upper_h[last].mean(dim=0)
  upper_err_last = upper_err[last].mean(dim=0)
  body_err_last = body_err_per_env[last].mean(dim=0)
  upper_ratio = upper_last / desired_upper_last.clamp_min(1.0e-6)
  max_front_z = root_front_z.max(dim=0).values
  max_roll_alignment = roll_alignment.max(dim=0).values
  ever_roll_success_event = roll_success_event.max(dim=0).values > 0.0
  ever_phase_to_getup = (
    (recovery_phase[:-1] == RECOVERY_PHASE_ROLL)
    & (recovery_phase[1:] == RECOVERY_PHASE_GETUP)
  ).any(dim=0)
  final_front_z = root_front_z_from_quat_wxyz(
    robot.data.root_link_quat_w.detach().cpu()
  )

  force_range = wrapped.unwrapped.sim.model.actuator_forcerange[0, leg_act_ids].detach().cpu()
  force_limit = force_range.abs().max(dim=-1).values
  actuator_force_range = wrapped.unwrapped.sim.model.actuator_forcerange[0, actuator_ids].detach().cpu()
  actuator_force_limit = actuator_force_range.abs().max(dim=-1).values
  actuator_speed_limit = l0_v2_speed_limits_for_joints(actuator_joint_names)
  actuator_power_limit = actuator_force_limit.to(actuator_speed_limit.dtype) * actuator_speed_limit
  actuator_summary, actuator_by_joint = summarize_actuator_limits(
    force=actuator_force,
    joint_vel=actuator_joint_vel,
    force_limit=actuator_force_limit,
    joint_names=actuator_joint_names,
    power_limit_w=actuator_power_limit,
  )
  sat95 = force.abs() >= (0.95 * force_limit.view(1, 1, -1))
  limits = robot.data.joint_pos_limits[0, leg_joint_ids].detach().cpu()
  joint_range = (limits[:, 1] - limits[:, 0]).clamp_min(1.0e-6)
  near_margin = torch.maximum(0.05 * joint_range, torch.full_like(joint_range, 0.03))
  near_limit = (
    q <= (limits[:, 0].view(1, 1, -1) + near_margin.view(1, 1, -1))
  ) | (
    q >= (limits[:, 1].view(1, 1, -1) - near_margin.view(1, 1, -1))
  )

  summary = {
    "checkpoint": checkpoint_file,
    "num_envs": wrapped.num_envs,
    "steps": steps,
    "front_up_init_count": int(front_up_mask.sum().item()),
    "front_down_init_count": int(front_down_mask.sum().item()),
    "front_ambiguous_init_count": int(front_ambiguous_mask.sum().item()),
    "done_pct_over_steps_envs": round(100 * float(dones.float().mean()), 3),
    "episodes_done_count": int(dones.sum().item()),
    "root_height_mean_first_50": round(float(root_h[:50].mean()), 3),
    "root_height_mean_last_50": round(float(root_h[last].mean()), 3),
    "front_up_root_height_mean_last_50": round(
      masked_mean(root_last, front_up_mask), 3
    ),
    "front_down_root_height_mean_last_50": round(
      masked_mean(root_last, front_down_mask), 3
    ),
    "root_height_p10_last_50": round(float(root_h[last].quantile(0.10)), 3),
    "root_height_p90_last_50": round(float(root_h[last].quantile(0.90)), 3),
    "desired_root_height_mean_last_50": round(float(desired_root_h[last].mean()), 3),
    "root_near_target_5cm_success_pct": round(
      100 * float((root_err_last <= 0.05).float().mean()), 2
    ),
    "front_up_root_near_target_5cm_success_pct": round(
      masked_pct(root_err_last <= 0.05, front_up_mask), 2
    ),
    "front_down_root_near_target_5cm_success_pct": round(
      masked_pct(root_err_last <= 0.05, front_down_mask), 2
    ),
    "root_near_target_3cm_success_pct": round(
      100 * float((root_err_last <= 0.03).float().mean()), 2
    ),
    "upper_height_mean_last_50": round(float(upper_h[last].mean()), 3),
    "front_up_upper_height_mean_last_50": round(
      masked_mean(upper_last, front_up_mask), 3
    ),
    "front_down_upper_height_mean_last_50": round(
      masked_mean(upper_last, front_down_mask), 3
    ),
    "desired_upper_height_mean_last_50": round(float(desired_upper_h[last].mean()), 3),
    "upper_ratio_mean_last_50": round(float(upper_ratio.mean()), 3),
    "front_up_upper_ratio_mean_last_50": round(
      masked_mean(upper_ratio, front_up_mask), 3
    ),
    "front_down_upper_ratio_mean_last_50": round(
      masked_mean(upper_ratio, front_down_mask), 3
    ),
    "root_gt_0p25_success_pct": round(100 * float((root_last > 0.25).float().mean()), 2),
    "front_up_root_gt_0p25_success_pct": round(
      masked_pct(root_last > 0.25, front_up_mask), 2
    ),
    "front_down_root_gt_0p25_success_pct": round(
      masked_pct(root_last > 0.25, front_down_mask), 2
    ),
    "root_gt_0p30_success_pct": round(100 * float((root_last > 0.30).float().mean()), 2),
    "front_up_root_gt_0p30_success_pct": round(
      masked_pct(root_last > 0.30, front_up_mask), 2
    ),
    "front_down_root_gt_0p30_success_pct": round(
      masked_pct(root_last > 0.30, front_down_mask), 2
    ),
    "upper_gt_80pct_target_success_pct": round(100 * float((upper_ratio > 0.80).float().mean()), 2),
    "front_up_upper_gt_80pct_target_success_pct": round(
      masked_pct(upper_ratio > 0.80, front_up_mask), 2
    ),
    "front_down_upper_gt_80pct_target_success_pct": round(
      masked_pct(upper_ratio > 0.80, front_down_mask), 2
    ),
    "upper_gt_90pct_target_success_pct": round(100 * float((upper_ratio > 0.90).float().mean()), 2),
    "front_up_upper_gt_90pct_target_success_pct": round(
      masked_pct(upper_ratio > 0.90, front_up_mask), 2
    ),
    "front_down_upper_gt_90pct_target_success_pct": round(
      masked_pct(upper_ratio > 0.90, front_down_mask), 2
    ),
    "front_down_roll_success_pct": round(masked_pct(max_front_z > 0.5, front_down_mask), 2),
    "front_down_roll_alignment_success_pct": round(
      masked_pct(max_roll_alignment > 0.5, front_down_mask), 2
    ),
    "front_down_roll_success_event_pct": round(
      masked_pct(ever_roll_success_event, front_down_mask), 2
    ),
    "front_down_roll_phase_to_getup_pct": round(
      masked_pct(ever_phase_to_getup, front_down_mask), 2
    ),
    "front_up_kept_front_up_pct": round(
      masked_pct(max_front_z > 0.5, front_up_mask), 2
    ),
    "front_up_max_front_z_mean": round(masked_mean(max_front_z, front_up_mask), 3),
    "front_down_max_front_z_mean": round(masked_mean(max_front_z, front_down_mask), 3),
    "front_up_final_front_z_mean": round(masked_mean(final_front_z, front_up_mask), 3),
    "front_down_final_front_z_mean": round(masked_mean(final_front_z, front_down_mask), 3),
    "upper_err_lt_5cm_success_pct": round(
      100 * float((upper_err_last <= 0.05).float().mean()), 2
    ),
    "front_up_upper_err_lt_5cm_success_pct": round(
      masked_pct(upper_err_last <= 0.05, front_up_mask), 2
    ),
    "front_down_upper_err_lt_5cm_success_pct": round(
      masked_pct(upper_err_last <= 0.05, front_down_mask), 2
    ),
    "upper_err_lt_3cm_success_pct": round(
      100 * float((upper_err_last <= 0.03).float().mean()), 2
    ),
    "body_err_lt_5cm_success_pct": round(
      100 * float((body_err_last <= 0.05).float().mean()), 2
    ),
    "recovery_upper_body_err_mean_last_50": round(float(upper_err[last].mean()), 3),
    "recovery_anchor_err_mean_last_50": round(float(anchor_err[last].mean()), 3),
    "recovery_body_err_mean_last_50": round(float(body_err[last].mean()), 3),
    "recovery_joint_err_mean_last_50": round(float(joint_err[last].mean()), 3),
    "action_rate_mean": round(float(action_rate.mean()), 5),
    "action_abs_mean": round(float(action_abs.mean()), 5),
    "hip_abs_mean": round(float(hip_abs.mean()), 5),
    "hip_spread_mean": round(float(hip_spread.mean()), 5),
    "last_5s_action_rate_mean": round(float(action_rate[last_5s].mean()), 5),
    "last_5s_action_abs_mean": round(float(action_abs[last_5s].mean()), 5),
    "last_5s_hip_abs_mean": round(float(hip_abs[last_5s].mean()), 5),
    "last_5s_hip_spread_mean": round(float(hip_spread[last_5s].mean()), 5),
    "any_leg_sat95_pct": round(100 * float(sat95.any(dim=-1).float().mean()), 2),
    "any_joint_near_limit_pct": round(100 * float(near_limit.any(dim=-1).float().mean()), 2),
    **actuator_summary,
  }

  summary["verdict"] = select_recovery_verdict(summary)

  windows = []
  for start, end in [(0, 50), (50, 150), (150, 300), (300, steps)]:
    if start >= steps:
      continue
    end = min(end, steps)
    windows.append({
      "window_steps": f"{start}-{end}",
      "root_h_mean": round(float(root_h[start:end].mean()), 3),
      "upper_h_mean": round(float(upper_h[start:end].mean()), 3),
      "upper_ratio_mean": round(
        float(
          (
            upper_h[start:end].mean(dim=0)
            / desired_upper_h[start:end].mean(dim=0).clamp_min(1.0e-6)
          ).mean()
        ),
        3,
      ),
      "upper_err_mean": round(float(upper_err[start:end].mean()), 3),
    })

  result = {"summary": summary, "windows": windows}
  summary_path = out_dir / "recovery_summary.json"
  actuator_by_joint_path = out_dir / "actuator_limits_by_joint.json"
  summary_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
  actuator_by_joint_path.write_text(json.dumps(actuator_by_joint, indent=2), encoding="utf-8")
  wrapped.close()
  return {
    "summary": summary,
    "windows": windows,
    "summary_path": str(summary_path),
    "actuator_by_joint_path": str(actuator_by_joint_path),
  }


def record_video(
  task_id: str,
  motion_file: str,
  checkpoint_file: str,
  out_dir: Path,
  steps: int,
  device: str,
) -> str:
  env_cfg, agent_cfg = configure_recovery_only_env(task_id, motion_file, 1, render=True)
  env = ManagerBasedRlEnv(cfg=env_cfg, device=device, render_mode="rgb_array")
  env = VideoRecorder(
    env,
    video_folder=out_dir / "videos",
    step_trigger=lambda step: step == 0,
    video_length=steps,
    name_prefix="l0-v2-recovery-play-" + Path(checkpoint_file).stem,
    disable_logger=False,
  )
  wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
  policy = load_policy(task_id, wrapped, agent_cfg, checkpoint_file, device)
  obs = wrapped.get_observations()
  with torch.inference_mode():
    for _ in range(steps):
      action = policy(obs)
      obs, _rew, _done, _extras = wrapped.step(action)
  wrapped.close()
  videos = sorted((out_dir / "videos").glob("*.mp4"), key=lambda p: p.stat().st_mtime)
  return str(videos[-1]) if videos else ""


def main() -> None:
  configure_torch_backends()
  torch.manual_seed(41)

  task_id = os.environ["TASK_ID"]
  motion_file = str(Path(os.environ["MOTION_FILE"]).resolve())
  checkpoint_file = str(Path(os.environ["CHECKPOINT_FILE"]).resolve())
  num_envs = int(os.environ["NUM_ENVS"])
  steps = int(os.environ["STEPS"])
  device = os.environ["DEVICE"]
  video_enabled = os.environ["VIDEO"] == "1"
  video_steps = int(os.environ["VIDEO_STEPS"])

  iter_id = Path(checkpoint_file).stem.split("_")[-1]
  out_dir = Path(os.environ["OUT_ROOT"]) / f"recovery_model_{iter_id}"
  out_dir.mkdir(parents=True, exist_ok=True)

  result = run_recovery_summary(
    task_id=task_id,
    motion_file=motion_file,
    checkpoint_file=checkpoint_file,
    out_dir=out_dir,
    num_envs=num_envs,
    steps=steps,
    device=device,
  )

  video_path = ""
  if video_enabled:
    video_path = record_video(
      task_id=task_id,
      motion_file=motion_file,
      checkpoint_file=checkpoint_file,
      out_dir=out_dir,
      steps=video_steps,
      device=device,
    )

  print("SUMMARY=" + result["summary_path"])
  print("ACTUATOR_BY_JOINT=" + result["actuator_by_joint_path"])
  if video_path:
    print("VIDEO=" + video_path)
  print("VERDICT=" + result["summary"]["verdict"])
  print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
  main()
PY
