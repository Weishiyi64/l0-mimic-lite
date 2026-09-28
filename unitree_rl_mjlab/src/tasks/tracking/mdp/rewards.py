from __future__ import annotations

import re
from typing import TYPE_CHECKING, cast

import torch

from mjlab.sensor import ContactSensor
from mjlab.utils.lab_api.math import quat_error_magnitude

from .commands import MotionCommand, RECOVERY_PHASE_GETUP, RECOVERY_PHASE_ROLL

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def _get_body_indexes(
  command: MotionCommand, body_names: tuple[str, ...] | None
) -> list[int]:
  return [
    i
    for i, name in enumerate(command.cfg.body_names)
    if (body_names is None) or (name in body_names)
  ]


def motion_global_anchor_position_error_exp(
  env: ManagerBasedRlEnv, command_name: str, std: float
) -> torch.Tensor:
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  error = torch.sum(
    torch.square(command.anchor_pos_w - command.robot_anchor_pos_w), dim=-1
  )
  return torch.exp(-error / std**2)


def motion_global_anchor_orientation_error_exp(
  env: ManagerBasedRlEnv, command_name: str, std: float
) -> torch.Tensor:
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  error = quat_error_magnitude(command.anchor_quat_w, command.robot_anchor_quat_w) ** 2
  return torch.exp(-error / std**2)


def motion_relative_body_position_error_exp(
  env: ManagerBasedRlEnv,
  command_name: str,
  std: float,
  body_names: tuple[str, ...] | None = None,
) -> torch.Tensor:
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  body_indexes = _get_body_indexes(command, body_names)
  error = torch.sum(
    torch.square(
      command.body_pos_relative_w[:, body_indexes]
      - command.robot_body_pos_w[:, body_indexes]
    ),
    dim=-1,
  )
  return torch.exp(-error.mean(-1) / std**2)


def motion_relative_body_orientation_error_exp(
  env: ManagerBasedRlEnv,
  command_name: str,
  std: float,
  body_names: tuple[str, ...] | None = None,
) -> torch.Tensor:
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  body_indexes = _get_body_indexes(command, body_names)
  error = (
    quat_error_magnitude(
      command.body_quat_relative_w[:, body_indexes],
      command.robot_body_quat_w[:, body_indexes],
    )
    ** 2
  )
  return torch.exp(-error.mean(-1) / std**2)


def motion_global_body_linear_velocity_error_exp(
  env: ManagerBasedRlEnv,
  command_name: str,
  std: float,
  body_names: tuple[str, ...] | None = None,
) -> torch.Tensor:
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  body_indexes = _get_body_indexes(command, body_names)
  error = torch.sum(
    torch.square(
      command.body_lin_vel_w[:, body_indexes]
      - command.robot_body_lin_vel_w[:, body_indexes]
    ),
    dim=-1,
  )
  return torch.exp(-error.mean(-1) / std**2)


def motion_global_body_angular_velocity_error_exp(
  env: ManagerBasedRlEnv,
  command_name: str,
  std: float,
  body_names: tuple[str, ...] | None = None,
) -> torch.Tensor:
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  body_indexes = _get_body_indexes(command, body_names)
  error = torch.sum(
    torch.square(
      command.body_ang_vel_w[:, body_indexes]
      - command.robot_body_ang_vel_w[:, body_indexes]
    ),
    dim=-1,
  )
  return torch.exp(-error.mean(-1) / std**2)


def self_collision_cost(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  force_threshold: float = 10.0,
) -> torch.Tensor:
  """Penalize self-collisions.

  When the sensor provides force history (from ``history_length > 0``),
  counts substeps where any contact force exceeds *force_threshold*.
  Falls back to the instantaneous ``found`` count otherwise.
  """
  sensor: ContactSensor = env.scene[sensor_name]
  data = sensor.data
  if data.force_history is not None:
    # force_history: [B, N, H, 3]
    force_mag = torch.norm(data.force_history, dim=-1)  # [B, N, H]
    hit = (force_mag > force_threshold).any(dim=1)  # [B, H]
    return hit.sum(dim=-1).float()  # [B]
  assert data.found is not None
  return data.found.squeeze(-1)


def right_swing_foot_contact_cost(
  env: ManagerBasedRlEnv,
  command_name: str,
  sensor_name: str,
  force_deadband: float = 2.0,
  force_scale: float = 30.0,
  max_cost: float = 1.0,
) -> torch.Tensor:
  """Penalize right-foot ground load only during labeled right-foot swing.

  The reference gate is active when the left foot is labeled in contact and
  the right foot is labeled out of contact.  This excludes the final lie-down
  phase, where both feet are labeled out of contact.  A force-based bounded
  cost provides a gradual unloading signal instead of reacting to tiny mesh
  contact jitter as a full binary penalty.
  """
  if force_deadband < 0.0:
    raise ValueError("force_deadband must be non-negative")
  if force_scale <= 0.0:
    raise ValueError("force_scale must be positive")
  if max_cost <= 0.0:
    raise ValueError("max_cost must be positive")

  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  sensor: ContactSensor = env.scene[sensor_name]
  force = (
    sensor.data.force_history
    if sensor.data.force_history is not None
    else sensor.data.force
  )
  assert force is not None

  force_magnitude = torch.norm(force, dim=-1)
  peak_force = force_magnitude.reshape(force_magnitude.shape[0], -1).amax(dim=1)
  swing_gate = command.right_swing_gate.float()
  cost = torch.clamp(
    (peak_force - float(force_deadband)) / float(force_scale),
    min=0.0,
    max=float(max_cost),
  )
  gated_cost = cost * swing_gate

  active_count = swing_gate.sum().clamp_min(1.0)
  mean_active_force = (peak_force * swing_gate).sum() / active_count
  active_contact_rate = (
    (peak_force > float(force_deadband)).float() * swing_gate
  ).sum() / active_count
  mean_active_cost = gated_cost.sum() / active_count
  try:
    foot_index = command.cfg.body_names.index("right_ankle_roll_link")
  except ValueError as exc:
    raise ValueError(
      "right_ankle_roll_link is required for right-swing phase sampling"
    ) from exc
  lateral_error = torch.abs(
    command.body_pos_relative_w[:, foot_index, 1]
    - command.robot_body_pos_w[:, foot_index, 1]
  )
  mean_active_lateral_error = (
    lateral_error * swing_gate
  ).sum() / active_count
  command.update_right_swing_sampling_performance(
    contact_rate=active_contact_rate,
    lateral_error=mean_active_lateral_error,
    has_active_samples=swing_gate.sum() > 0,
  )
  log = env.extras.setdefault("log", {})
  log["Metrics/right_swing/contact_force_mean"] = mean_active_force
  log["Metrics/right_swing/contact_rate"] = active_contact_rate
  log["Metrics/right_swing/contact_cost_mean"] = mean_active_cost
  log["Metrics/right_swing/lateral_error_mean"] = mean_active_lateral_error
  return gated_cost


def right_swing_foot_height_reward(
  env: ManagerBasedRlEnv,
  command_name: str,
  foot_body_name: str,
  sigma: float = 0.025,
  tolerance: float = 0.003,
  linear_scale: float = 0.06,
) -> torch.Tensor:
  """Reward matching the reference right-foot height during labeled swing.

  The one-sided shortfall only asks the robot to lift at least as high as the
  reference.  The semantic contact gate confines this shaping to the early
  right step, so it cannot reactivate while the robot lies down.
  """
  if sigma <= 0.0:
    raise ValueError("sigma must be positive")
  if tolerance < 0.0:
    raise ValueError("tolerance must be non-negative")
  if linear_scale <= 0.0:
    raise ValueError("linear_scale must be positive")

  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  try:
    foot_index = command.cfg.body_names.index(foot_body_name)
  except ValueError as exc:
    raise ValueError(
      f"Foot body {foot_body_name!r} is not in the motion command body names"
    ) from exc

  reference_height = command.body_pos_relative_w[:, foot_index, 2]
  robot_height = command.robot_body_pos_w[:, foot_index, 2]
  height_shortfall = torch.relu(
    reference_height - robot_height - float(tolerance)
  )
  exponential_reward = torch.exp(
    -torch.square(height_shortfall) / float(sigma) ** 2
  )
  linear_reward = 1.0 - torch.clamp(
    height_shortfall / float(linear_scale), min=0.0, max=1.0
  )
  height_reward = 0.5 * (exponential_reward + linear_reward)
  swing_gate = command.right_swing_gate.float()
  gated_reward = height_reward * swing_gate

  active_count = swing_gate.sum().clamp_min(1.0)
  log = env.extras.setdefault("log", {})
  log["Metrics/right_swing/reference_foot_height_mean"] = (
    reference_height * swing_gate
  ).sum() / active_count
  log["Metrics/right_swing/robot_foot_height_mean"] = (
    robot_height * swing_gate
  ).sum() / active_count
  log["Metrics/right_swing/height_shortfall_mean"] = (
    height_shortfall * swing_gate
  ).sum() / active_count
  log["Metrics/right_swing/height_reward_mean"] = (
    gated_reward.sum() / active_count
  )
  return gated_reward


def squat_base_height_reward(
  env: ManagerBasedRlEnv,
  command_name: str,
  linear_scale: float = 0.12,
) -> torch.Tensor:
  """Reward a manually scheduled low base height during the squat phase.

  The target comes from the explicit ``squat_target_z`` annotation rather
  than the reference body's position.  Its smooth gate is zero before the
  squat and after the transition into the lie-down phase.
  """
  if linear_scale <= 0.0:
    raise ValueError("linear_scale must be positive")

  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  robot_base_z = command.robot_anchor_pos_w[:, 2] - env.scene.env_origins[:, 2]
  target_base_z = command.squat_target_z
  squat_weight = command.squat_weight

  height_error = robot_base_z - target_base_z
  # One-sided shaping: being above the scheduled target is penalized, while
  # reaching or passing below it gives the maximum reward.  Consequently this
  # auxiliary term can never pull the base back upward during the fall.
  height_excess = torch.relu(height_error)
  reward = 1.0 - torch.clamp(
    height_excess / float(linear_scale), min=0.0, max=1.0
  )
  gated_reward = reward * squat_weight

  active_count = squat_weight.sum().clamp_min(1.0)
  log = env.extras.setdefault("log", {})
  log["Metrics/squat/base_height_mean"] = (
    robot_base_z * squat_weight
  ).sum() / active_count
  log["Metrics/squat/target_height_mean"] = (
    target_base_z * squat_weight
  ).sum() / active_count
  log["Metrics/squat/height_error_mean"] = (
    torch.abs(height_error) * squat_weight
  ).sum() / active_count
  log["Metrics/squat/height_excess_mean"] = (
    height_excess * squat_weight
  ).sum() / active_count
  log["Metrics/squat/reward_mean"] = gated_reward.sum() / active_count
  return gated_reward


from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.entity import Entity
_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")
def feet_slip(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  command_name: str,
  command_threshold: float = 0.01,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize foot sliding (xy velocity while in contact)."""
  asset: Entity = env.scene[asset_cfg.name]
  contact_sensor: ContactSensor = env.scene[sensor_name]
  command = env.command_manager.get_command(command_name)
  assert command is not None
  linear_norm = torch.norm(command[:, :2], dim=1)
  angular_norm = torch.abs(command[:, 2])
  total_command = linear_norm + angular_norm
  active = (total_command > command_threshold).float()
  assert contact_sensor.data.found is not None
  in_contact = (contact_sensor.data.found > 0).float()  # [B, N]
  foot_vel_xy = asset.data.site_lin_vel_w[:, asset_cfg.site_ids, :2]  # [B, N, 2]
  vel_xy_norm = torch.norm(foot_vel_xy, dim=-1)  # [B, N]
  vel_xy_norm_sq = torch.square(vel_xy_norm)  # [B, N]
  cost = torch.sum(vel_xy_norm_sq * in_contact, dim=1) * active
  num_in_contact = torch.sum(in_contact)
  mean_slip_vel = torch.sum(vel_xy_norm * in_contact) / torch.clamp(
    num_in_contact, min=1
  )
  env.extras["log"]["Metrics/slip_velocity_mean"] = mean_slip_vel
  return cost

def penalty_relative_shoulder_high(
  env: ManagerBasedRlEnv,
  command_name: str,
) -> torch.Tensor:
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  return torch.sum(torch.square(command.body_pos_relative_w[:, command.shoulders_indexes, 2] - command.robot_body_pos_w[:, command.shoulders_indexes, 2]), dim=-1)

def _recovery_mask(command: MotionCommand) -> torch.Tensor:
  is_standing_task = getattr(command, "is_standing_task", None)
  if is_standing_task is None:
    return torch.ones(command.robot_joint_pos.shape[0], device=command.robot_joint_pos.device)
  return is_standing_task.to(dtype=torch.float32)

def _recovery_getup_mask(command: MotionCommand) -> torch.Tensor:
  recovery_mask = _recovery_mask(command)
  recovery_phase = getattr(command, "recovery_phase", None)
  if recovery_phase is None:
    return recovery_mask
  return recovery_mask * (recovery_phase == RECOVERY_PHASE_GETUP).to(dtype=torch.float32)

def _recovery_roll_mask(command: MotionCommand) -> torch.Tensor:
  recovery_mask = _recovery_mask(command)
  recovery_phase = getattr(command, "recovery_phase", None)
  if recovery_phase is None:
    return torch.zeros_like(recovery_mask)
  return recovery_mask * (recovery_phase == RECOVERY_PHASE_ROLL).to(dtype=torch.float32)

def _upper_body_height_error(
  command: MotionCommand,
  body_names: tuple[str, ...],
) -> torch.Tensor:
  body_indexes = _get_body_indexes(command, body_names)
  return torch.abs(
    command.body_pos_relative_w[:, body_indexes, 2]
    - command.robot_body_pos_w[:, body_indexes, 2]
  ).mean(dim=-1)

def _upper_body_height_ratio(
  command: MotionCommand,
  body_names: tuple[str, ...],
) -> torch.Tensor:
  body_indexes = _get_body_indexes(command, body_names)
  target_height = command.body_pos_relative_w[:, body_indexes, 2].mean(dim=-1)
  current_height = command.robot_body_pos_w[:, body_indexes, 2].mean(dim=-1)
  return current_height / target_height.clamp_min(1.0e-6)

def reward_recovery_upper_body_height(
  env: ManagerBasedRlEnv,
  command_name: str,
  std: float,
  body_names: tuple[str, ...],
) -> torch.Tensor:
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  error = _upper_body_height_error(command, body_names)
  return torch.exp(-torch.square(error) / std**2) * _recovery_getup_mask(command)

def penalty_recovery_upper_body_height_error(
  env: ManagerBasedRlEnv,
  command_name: str,
  std: float,
  body_names: tuple[str, ...],
) -> torch.Tensor:
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  error = _upper_body_height_error(command, body_names)
  return (1.0 - torch.exp(-torch.square(error) / std**2)) * _recovery_getup_mask(command)

def reward_recovery_upper_body_height_progress(
  env: ManagerBasedRlEnv,
  command_name: str,
  body_names: tuple[str, ...],
  margin: float = 0.005,
  scale: float = 0.08,
) -> torch.Tensor:
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  if hasattr(command, "upper_body_height") and hasattr(command, "prev_upper_body_height"):
    current_height = command.upper_body_height
    prev_height = command.prev_upper_body_height
  else:
    body_indexes = _get_body_indexes(command, body_names)
    current_height = command.robot_body_pos_w[:, body_indexes, 2].mean(dim=-1)
    prev_height = current_height
  progress = torch.relu(current_height - prev_height - margin)
  return torch.clamp(progress / scale, max=1.0) * _recovery_getup_mask(command)

def reward_recovery_standing_success(
  env: ManagerBasedRlEnv,
  command_name: str,
  body_names: tuple[str, ...],
  height_ratio_threshold: float = 0.8,
) -> torch.Tensor:
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  height_ratio = _upper_body_height_ratio(command, body_names)
  return (height_ratio >= height_ratio_threshold).to(dtype=torch.float32) * _recovery_getup_mask(command)

def reward_recovery_reference_start_pose(
  env: ManagerBasedRlEnv,
  command_name: str,
  num_frames: int = 10,
  std: float = 0.35,
  body_names: tuple[str, ...] | None = None,
  height_ratio_threshold: float = 0.75,
) -> torch.Tensor:
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  frame_count = max(1, min(int(num_frames), command.motion.joint_pos.shape[0]))
  target_joint_pos = command.motion.joint_pos[:frame_count].mean(dim=0)
  joint_error = torch.square(command.robot_joint_pos - target_joint_pos).mean(dim=-1)
  reward = torch.exp(-joint_error / std**2)
  if body_names is not None:
    height_ratio = _upper_body_height_ratio(command, body_names)
    reward = reward * (height_ratio >= height_ratio_threshold).to(dtype=reward.dtype)
  return reward * _recovery_getup_mask(command)

def penalty_recovery_low_upper_body_height(
  env: ManagerBasedRlEnv,
  command_name: str,
  body_names: tuple[str, ...],
  height_ratio_threshold: float = 0.8,
) -> torch.Tensor:
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  height_ratio = _upper_body_height_ratio(command, body_names)
  penalty = torch.relu(height_ratio_threshold - height_ratio)
  return penalty * _recovery_getup_mask(command)

def penalty_recovery_post_standing_fall(
  env: ManagerBasedRlEnv,
  command_name: str,
  body_names: tuple[str, ...],
  standing_height_ratio_threshold: float = 0.8,
  fall_height_ratio_threshold: float = 0.65,
  state_name: str = "_recovery_post_standing_has_stood",
) -> torch.Tensor:
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  height_ratio = _upper_body_height_ratio(command, body_names)
  getup_mask = _recovery_getup_mask(command).bool()
  has_stood = getattr(env, state_name, None)
  if has_stood is None or has_stood.shape != height_ratio.shape:
    has_stood = torch.zeros_like(height_ratio, dtype=torch.bool)

  time_steps = getattr(command, "time_steps", None)
  if time_steps is not None:
    has_stood = torch.where(time_steps <= 1, torch.zeros_like(has_stood), has_stood)

  standing_now = getup_mask & (height_ratio >= standing_height_ratio_threshold)
  has_stood = has_stood | standing_now
  falling_after_standing = (
    has_stood
    & getup_mask
    & (height_ratio < fall_height_ratio_threshold)
  )
  setattr(env, state_name, has_stood.detach())

  penalty = torch.relu(fall_height_ratio_threshold - height_ratio)
  fall_rate = falling_after_standing.to(dtype=height_ratio.dtype).mean()
  log = getattr(env, "extras", {}).get("log")
  if log is not None:
    log["Metrics/recovery/post_standing_fall_rate"] = fall_rate.detach()
  return penalty * falling_after_standing.to(dtype=penalty.dtype)

def reward_recovery_roll_to_front_up(
  env: ManagerBasedRlEnv,
  command_name: str,
  front_up_threshold: float = 0.5,
) -> torch.Tensor:
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  front_z = getattr(command, "recovery_front_z", None)
  if front_z is None:
    return torch.zeros(command.robot_joint_pos.shape[0], device=command.robot_joint_pos.device)
  reward = (front_z + 1.0) / (front_up_threshold + 1.0)
  return reward.clamp(min=0.0, max=1.0) * _recovery_roll_mask(command)

def _quat_local_x_world_z(quat: torch.Tensor) -> torch.Tensor:
  quat = quat / quat.norm(dim=-1, keepdim=True).clamp_min(1.0e-8)
  w, x, y, z = quat.unbind(dim=-1)
  return 2.0 * (x * z - w * y)

def reward_recovery_roll_gravity_alignment(
  env: ManagerBasedRlEnv,
  command_name: str,
  body_names: tuple[str, ...],
) -> torch.Tensor:
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  alignment = getattr(command, "recovery_roll_alignment", None)
  if alignment is None:
    body_indexes = _get_body_indexes(command, body_names)
    body_front_z = _quat_local_x_world_z(command.robot_body_quat_w[:, body_indexes])
    alignment = body_front_z.mean(dim=-1)
  reward = ((alignment + 1.0) * 0.5).clamp(min=0.0, max=1.0)
  return reward * _recovery_roll_mask(command)

def penalty_recovery_roll_gravity_error(
  env: ManagerBasedRlEnv,
  command_name: str,
  body_names: tuple[str, ...],
) -> torch.Tensor:
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  body_indexes = _get_body_indexes(command, body_names)
  body_front_z = _quat_local_x_world_z(command.robot_body_quat_w[:, body_indexes])
  gravity_error = 1.0 - body_front_z.mean(dim=-1)
  return gravity_error.clamp(min=0.0, max=2.0) * _recovery_roll_mask(command)

def reward_recovery_roll_success(
  env: ManagerBasedRlEnv,
  command_name: str,
  front_up_threshold: float = 0.5,
) -> torch.Tensor:
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  success_event = getattr(command, "recovery_roll_success_event", None)
  if success_event is not None:
    return success_event

  front_z = getattr(command, "recovery_front_z", None)
  if front_z is None:
    return torch.zeros(command.robot_joint_pos.shape[0], device=command.robot_joint_pos.device)
  alignment = getattr(command, "recovery_roll_alignment", front_z)
  return (
    (alignment >= front_up_threshold).to(dtype=torch.float32)
    * _recovery_roll_mask(command)
  )

def reward_recovery_roll_front_z_progress(
  env: ManagerBasedRlEnv,
  command_name: str,
  margin: float = 0.0,
  scale: float = 0.05,
) -> torch.Tensor:
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  front_z = getattr(command, "recovery_front_z", None)
  prev_front_z = getattr(command, "recovery_prev_front_z", None)
  if front_z is None or prev_front_z is None:
    return torch.zeros(command.robot_joint_pos.shape[0], device=command.robot_joint_pos.device)
  progress = torch.relu(front_z - prev_front_z - margin)
  return torch.clamp(progress / scale, max=1.0) * _recovery_roll_mask(command)

def penalty_recovery_roll_stall(
  env: ManagerBasedRlEnv,
  command_name: str,
  front_z_threshold: float = 0.0,
) -> torch.Tensor:
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  front_z = getattr(command, "recovery_front_z", None)
  if front_z is None:
    return torch.zeros(command.robot_joint_pos.shape[0], device=command.robot_joint_pos.device)
  return torch.relu(front_z_threshold - front_z) * _recovery_roll_mask(command)

def action_rate_l2_with_recovery_scale(
  env: ManagerBasedRlEnv,
  command_name: str,
  recovery_scale: float = 0.25,
) -> torch.Tensor:
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  error = torch.sum(
    torch.square(env.action_manager.action - env.action_manager.prev_action), dim=1
  )
  scale = torch.where(
    _recovery_mask(command).bool(),
    torch.full_like(error, recovery_scale),
    torch.ones_like(error),
  )
  return error * scale
  
def penalty_relative_root_orientation(
  env: ManagerBasedRlEnv,
  command_name: str,
) -> torch.Tensor:
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  error = quat_error_magnitude(command.body_quat_relative_w[:,command.root_index], command.robot_body_quat_w[:,command.root_index]) ** 2
  return error.squeeze(-1)

def penalty_xy_rate_before_stand(
  env: ManagerBasedRlEnv,
  command_name: str,
  stand_threshold: float
) -> torch.Tensor:
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  error = torch.norm(command.prev_anchor_pos[...,:2] - command.robot_anchor_pos_w[...,:2], dim=1)
  diff = torch.norm((command.body_pos_relative_w[:, command.shoulders_indexes, 2] - command.robot_body_pos_w[:, command.shoulders_indexes, 2]), dim=-1)
  return torch.where(diff > stand_threshold, error, torch.tensor(0.0, device=error.device, dtype=error.dtype))

def penalty_root_vertical_velocity(
  env: ManagerBasedRlEnv,
  command_name: str,
  velocity_margin: float = 0.0,
) -> torch.Tensor:
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  z_vel = command.robot_anchor_lin_vel_w[:, 2].abs()
  return torch.square(torch.relu(z_vel - float(velocity_margin)))

def penalty_root_roll_pitch_ang_vel(
  env: ManagerBasedRlEnv,
  command_name: str,
  angular_velocity_margin: float = 0.0,
) -> torch.Tensor:
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  roll_pitch_ang_vel = torch.norm(command.robot_anchor_ang_vel_w[:, :2], dim=-1)
  return torch.square(
    torch.relu(roll_pitch_ang_vel - float(angular_velocity_margin))
  )
  
def penalty_action_rate_before_stand(
  env: ManagerBasedRlEnv,
  command_name: str,
  stand_threshold: float
) -> torch.Tensor:
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  error = torch.sum(torch.square(env.action_manager.action - env.action_manager.prev_action), dim=1)
  diff = torch.norm((command.body_pos_relative_w[:, command.shoulders_indexes, 2] - command.robot_body_pos_w[:, command.shoulders_indexes, 2]), dim=-1)
  return torch.where(diff > stand_threshold, error, torch.tensor(0.0, device=error.device, dtype=error.dtype))

def knee_ground_contact_cost_before_stand(
  env: ManagerBasedRlEnv,
  command_name: str,
  stand_threshold: float,
  sensor_name: str
) -> torch.Tensor:
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  diff = torch.norm((command.body_pos_relative_w[:, command.shoulders_indexes, 2] - command.robot_body_pos_w[:, command.shoulders_indexes, 2]), dim=-1)
  sensor: ContactSensor = env.scene[sensor_name]
  force = torch.norm(sensor.data.force, dim=-1)
  error = torch.sum(force, dim=1)
  return torch.where(diff > stand_threshold, error, torch.tensor(0.0, device=error.device, dtype=error.dtype))

def head_ground_contact_force_cost(
  env: ManagerBasedRlEnv,
  command_name: str,
  sensor_name: str,
  force_deadband: float = 5.0,
  force_scale: float = 50.0,
  max_scaled_cost: float = 10.0,
  cost_mode: str = "linear_clipped",
  force_aggregation: str = "sum",
) -> torch.Tensor:
  """Penalize heavy head-terrain contact during recovery.

  The deadband lets light grazing contact pass, while the scaled force makes
  head impacts expensive enough to discourage using the head as support.
  """
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  sensor: ContactSensor = env.scene[sensor_name]
  force = sensor.data.force_history if sensor.data.force_history is not None else sensor.data.force
  assert force is not None
  force_mag = torch.norm(force, dim=-1)
  excess_force = torch.relu(force_mag - float(force_deadband))
  if cost_mode == "linear_clipped":
    scaled = excess_force / float(force_scale)
  elif cost_mode == "bounded_exponential":
    scaled = 1.0 - torch.exp(-excess_force / float(force_scale))
  else:
    raise ValueError(f"Unsupported head contact cost mode: {cost_mode}")

  reduce_dims = tuple(range(1, scaled.ndim))
  if not reduce_dims:
    cost = scaled
  elif force_aggregation == "sum":
    cost = scaled.sum(dim=reduce_dims)
  elif force_aggregation == "max":
    cost = scaled.amax(dim=reduce_dims)
  else:
    raise ValueError(f"Unsupported head contact force aggregation: {force_aggregation}")
  cost = torch.clamp(cost, max=float(max_scaled_cost))
  return cost * _recovery_mask(command)

def penalty_hip_roll_yaw_before_stand(
  env: ManagerBasedRlEnv,
  command_name: str,
  stand_threshold: float
) -> torch.Tensor:
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  diff = torch.norm((command.body_pos_relative_w[:, command.shoulders_indexes, 2] - command.robot_body_pos_w[:, command.shoulders_indexes, 2]), dim=-1)

  joint_pos = command.robot_joint_pos[:, [0,1,6,7]]
  # limits (rad)
  lower = torch.tensor([-2.0944, -0.0873, -2.0944, -1.5708], device=joint_pos.device)
  upper = torch.tensor([0.0, 1.5708, 0.0, 0.0873], device=joint_pos.device)

  lower_violation = torch.relu(lower - joint_pos)
  upper_violation = torch.relu(joint_pos - upper)

  error = torch.sum(lower_violation + upper_violation, dim=1)
  return torch.where(diff > stand_threshold, error, torch.tensor(0.0, device=error.device, dtype=error.dtype))

def penalty_electrical_power_cost(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
  """Penalize electrical power consumption of actuators."""

  asset: Entity = env.scene[asset_cfg.name]

  joint_ids, _ = asset.find_joints(asset_cfg.joint_names)
  actuator_ids, _ = asset.find_actuators(asset_cfg.joint_names)

  tau = asset.data.actuator_force[:, actuator_ids]
  qd = asset.data.joint_vel[:, joint_ids]

  mech = - tau * qd - 150
  mech_pos = torch.clamp(mech, min=0.0)  # ignore regenerative power

  cost = torch.sum((mech_pos / 500)**2, dim=1)

  return cost

def penalty_electrical_power_cost_with_recovery_scale(
  env: ManagerBasedRlEnv,
  command_name: str,
  asset_cfg: SceneEntityCfg,
  recovery_scale: float = 0.25,
) -> torch.Tensor:
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  cost = penalty_electrical_power_cost(env, asset_cfg)
  scale = torch.where(
    _recovery_mask(command).bool(),
    torch.full_like(cost, recovery_scale),
    torch.ones_like(cost),
  )
  return cost * scale

def _resolve_joint_limit_tensor(
  values: float | dict[str, float],
  joint_names: list[str],
  device: torch.device | str,
  dtype: torch.dtype,
) -> torch.Tensor:
  if isinstance(values, (float, int)):
    return torch.full((len(joint_names),), float(values), device=device, dtype=dtype)
  if not isinstance(values, dict):
    raise TypeError(f"Expected float or dict joint limit values, got {type(values)}")

  resolved_values = []
  missing = []
  ambiguous = []
  for joint_name in joint_names:
    matches = [
      value for pattern, value in values.items() if re.fullmatch(pattern, joint_name)
    ]
    if not matches:
      missing.append(joint_name)
      continue
    if len(matches) > 1:
      ambiguous.append(joint_name)
      continue
    resolved_values.append(float(matches[0]))
  if missing:
    raise ValueError(f"Missing joint limit values for joints: {missing}")
  if ambiguous:
    raise ValueError(f"Ambiguous joint limit values for joints: {ambiguous}")
  resolved = torch.tensor(resolved_values, device=device, dtype=dtype)
  return resolved

def active_motor_overspeed_cost(
  torque: torch.Tensor,
  joint_vel: torch.Tensor,
  velocity_limit: torch.Tensor,
  effort_limit: torch.Tensor,
  velocity_margin: float = 1.0,
  power_deadband_w: float = 0.0,
) -> torch.Tensor:
  """Penalize only active overspeed: over-limit speed with positive motor work."""
  safe_velocity_limit = velocity_limit.abs().clamp_min(1.0e-6)
  safe_effort_limit = effort_limit.abs().clamp_min(1.0e-6)
  speed_ratio = joint_vel.abs() / safe_velocity_limit.view(1, -1)
  speed_excess = torch.relu(speed_ratio - velocity_margin)
  positive_power = torch.relu(torque * joint_vel - power_deadband_w)
  power_limit = safe_effort_limit * safe_velocity_limit
  positive_power_ratio = positive_power / power_limit.view(1, -1).clamp_min(1.0e-6)
  return torch.sum(torch.square(speed_excess) * positive_power_ratio, dim=1)

def joint_velocity_overspeed_cost(
  joint_vel: torch.Tensor,
  velocity_limit: torch.Tensor,
  velocity_margin: float = 1.0,
  excess_cap: float | None = None,
  aggregation: str = "mean",
  top_k: int = 1,
) -> torch.Tensor:
  safe_velocity_limit = velocity_limit.abs().clamp_min(1.0e-6)
  speed_ratio = joint_vel.abs() / safe_velocity_limit.view(1, -1)
  speed_excess = torch.relu(speed_ratio - velocity_margin)
  if excess_cap is not None:
    speed_excess = speed_excess.clamp(max=float(excess_cap))
  squared = torch.square(speed_excess)
  if aggregation == "mean":
    return torch.mean(squared, dim=1)
  if aggregation == "max":
    return torch.max(squared, dim=1).values
  if aggregation == "topk_mean":
    k = min(max(int(top_k), 1), squared.shape[1])
    return torch.topk(squared, k=k, dim=1).values.mean(dim=1)
  raise ValueError(f"Unsupported overspeed aggregation: {aggregation!r}")

def action_target_rate_overspeed_cost(
  current_target: torch.Tensor,
  previous_target: torch.Tensor,
  velocity_limit: torch.Tensor,
  step_dt: float,
  velocity_margin: float = 1.0,
  excess_cap: float | None = None,
  joint_ids: torch.Tensor | None = None,
) -> torch.Tensor:
  if joint_ids is not None:
    current_target = current_target[:, joint_ids]
    previous_target = previous_target[:, joint_ids]
    velocity_limit = velocity_limit[joint_ids]
  safe_velocity_limit = velocity_limit.abs().clamp_min(1.0e-6)
  target_rate = (current_target - previous_target).abs() / max(float(step_dt), 1.0e-9)
  target_rate_ratio = target_rate / safe_velocity_limit.view(1, -1)
  speed_excess = torch.relu(target_rate_ratio - velocity_margin)
  if excess_cap is not None:
    speed_excess = speed_excess.clamp(max=float(excess_cap))
  return torch.mean(torch.square(speed_excess), dim=1)

def target_jerk_overspeed_cost(
  current_target: torch.Tensor,
  previous_target: torch.Tensor,
  previous_previous_target: torch.Tensor,
  velocity_limit: torch.Tensor,
  step_dt: float,
  jerk_margin: float = 1.0,
  excess_cap: float | None = None,
  joint_ids: torch.Tensor | None = None,
  aggregation: str = "mean",
  top_k: int = 1,
) -> torch.Tensor:
  if joint_ids is not None:
    current_target = current_target[:, joint_ids]
    previous_target = previous_target[:, joint_ids]
    previous_previous_target = previous_previous_target[:, joint_ids]
    velocity_limit = velocity_limit[joint_ids]
  safe_velocity_limit = velocity_limit.abs().clamp_min(1.0e-6)
  target_rate_delta = (
    current_target - 2.0 * previous_target + previous_previous_target
  ).abs() / max(float(step_dt), 1.0e-9)
  jerk_ratio = target_rate_delta / safe_velocity_limit.view(1, -1)
  jerk_excess = torch.relu(jerk_ratio - jerk_margin)
  if excess_cap is not None:
    jerk_excess = jerk_excess.clamp(max=float(excess_cap))
  squared = torch.square(jerk_excess)
  if aggregation == "mean":
    return torch.mean(squared, dim=1)
  if aggregation == "max":
    return torch.max(squared, dim=1).values
  if aggregation == "topk_mean":
    k = min(max(int(top_k), 1), squared.shape[1])
    return torch.topk(squared, k=k, dim=1).values.mean(dim=1)
  raise ValueError(f"Unsupported target jerk aggregation: {aggregation!r}")

def penalty_active_motor_overspeed(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
  velocity_limit: float | dict[str, float],
  effort_limit: float | dict[str, float],
  velocity_margin: float = 1.0,
  power_deadband_w: float = 0.0,
) -> torch.Tensor:
  """Penalize motors doing positive work while above their speed envelope."""
  asset: Entity = env.scene[asset_cfg.name]
  joint_ids, joint_names = asset.find_joints(asset_cfg.joint_names)
  actuator_ids, _ = asset.find_actuators(joint_names)

  torque = asset.data.actuator_force[:, actuator_ids]
  joint_vel = asset.data.joint_vel[:, joint_ids]
  resolved_velocity_limit = _resolve_joint_limit_tensor(
    velocity_limit,
    joint_names,
    device=torque.device,
    dtype=torque.dtype,
  )
  resolved_effort_limit = _resolve_joint_limit_tensor(
    effort_limit,
    joint_names,
    device=torque.device,
    dtype=torque.dtype,
  )
  return active_motor_overspeed_cost(
    torque,
    joint_vel,
    velocity_limit=resolved_velocity_limit,
    effort_limit=resolved_effort_limit,
    velocity_margin=velocity_margin,
    power_deadband_w=power_deadband_w,
  )

def penalty_joint_velocity_overspeed(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
  velocity_limit: float | dict[str, float],
  velocity_margin: float = 1.0,
  excess_cap: float | None = None,
  aggregation: str = "mean",
  top_k: int = 1,
) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  joint_ids, joint_names = asset.find_joints(asset_cfg.joint_names)
  joint_vel = asset.data.joint_vel[:, joint_ids]
  resolved_velocity_limit = _resolve_joint_limit_tensor(
    velocity_limit,
    joint_names,
    device=joint_vel.device,
    dtype=joint_vel.dtype,
  )
  return joint_velocity_overspeed_cost(
    joint_vel,
    velocity_limit=resolved_velocity_limit,
    velocity_margin=velocity_margin,
    excess_cap=excess_cap,
    aggregation=aggregation,
    top_k=top_k,
  )

def _success_curriculum_scale(
  env: ManagerBasedRlEnv,
  ema: torch.Tensor,
  start_scale: float,
  end_scale: float,
  warmup_steps: int = 0,
  curriculum_start_step_name: str = "_soft_speed_curriculum_start_step",
  log_prefix: str = "soft_speed",
) -> torch.Tensor:
  """Map success EMA to a penalty scale, capped by stage-local warmup progress."""
  scale = float(start_scale) + (
    float(end_scale) - float(start_scale)
  ) * ema.clamp(0.0, 1.0)
  if warmup_steps <= 0:
    return scale

  current_step = int(getattr(env, "common_step_counter", 0))
  start_step = getattr(env, curriculum_start_step_name, None)
  if start_step is None:
    start_step = current_step
    setattr(env, curriculum_start_step_name, start_step)

  elapsed_steps = max(current_step - int(start_step), 0)
  warmup_fraction = min(float(elapsed_steps) / float(warmup_steps), 1.0)
  warmup_cap_value = float(start_scale) + (
    float(end_scale) - float(start_scale)
  ) * warmup_fraction
  warmup_cap = torch.full_like(scale, warmup_cap_value)
  scale = torch.minimum(scale, warmup_cap)

  log = getattr(env, "extras", {}).get("log")
  if log is not None:
    log[f"Metrics/{log_prefix}_warmup_elapsed_steps"] = elapsed_steps
    log[f"Metrics/{log_prefix}_warmup_cap"] = warmup_cap.detach()
  return scale

def penalty_joint_velocity_overspeed_with_success_curriculum(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
  velocity_limit: float | dict[str, float],
  command_name: str,
  body_names: tuple[str, ...],
  velocity_margin: float = 1.0,
  excess_cap: float | None = None,
  aggregation: str = "mean",
  top_k: int = 1,
  start_scale: float = 0.0,
  end_scale: float = 1.0,
  success_threshold: float = 0.8,
  ema_alpha: float = 0.02,
  warmup_steps: int = 0,
  curriculum_state_name: str = "_soft_joint_velocity_success_ema",
  curriculum_start_step_name: str = "_soft_speed_curriculum_start_step",
  log_prefix: str = "joint_velocity_overspeed",
  recovery_only: bool = False,
) -> torch.Tensor:
  cost = penalty_joint_velocity_overspeed(
    env,
    asset_cfg=asset_cfg,
    velocity_limit=velocity_limit,
    velocity_margin=velocity_margin,
    excess_cap=excess_cap,
    aggregation=aggregation,
    top_k=top_k,
  )
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  getup_mask = _recovery_getup_mask(command).bool()
  if torch.any(getup_mask):
    height_ratio = _upper_body_height_ratio(command, body_names)
    success_rate = (height_ratio[getup_mask] >= success_threshold).to(
      dtype=torch.float32
    ).mean()
    ema = getattr(env, curriculum_state_name, None)
    if ema is None:
      ema = torch.zeros((), device=cost.device, dtype=cost.dtype)
    ema = (1.0 - ema_alpha) * ema + ema_alpha * success_rate.to(dtype=cost.dtype)
    setattr(env, curriculum_state_name, ema.detach())
  else:
    ema = getattr(
      env,
      curriculum_state_name,
      torch.zeros((), device=cost.device, dtype=cost.dtype),
    )

  scale = _success_curriculum_scale(
    env,
    ema=ema,
    start_scale=start_scale,
    end_scale=end_scale,
    warmup_steps=warmup_steps,
    curriculum_start_step_name=curriculum_start_step_name,
    log_prefix=log_prefix,
  )
  if recovery_only:
    cost = cost * _recovery_mask(command).to(dtype=cost.dtype)

  log = getattr(env, "extras", {}).get("log")
  if log is not None:
    log[f"Metrics/{log_prefix}"] = cost.mean().detach()
    log[f"Metrics/{log_prefix}_success_ema"] = ema.detach()
    log[f"Metrics/{log_prefix}_penalty_scale"] = scale.detach()
  return cost * scale

def penalty_active_motor_overspeed_with_success_curriculum(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
  velocity_limit: float | dict[str, float],
  effort_limit: float | dict[str, float],
  command_name: str,
  body_names: tuple[str, ...],
  velocity_margin: float = 1.0,
  power_deadband_w: float = 0.0,
  start_scale: float = 0.0,
  end_scale: float = 1.0,
  success_threshold: float = 0.8,
  ema_alpha: float = 0.02,
  warmup_steps: int = 0,
  curriculum_state_name: str = "_soft_speed_success_ema",
  curriculum_start_step_name: str = "_soft_speed_curriculum_start_step",
  log_prefix: str = "soft_speed",
  recovery_only: bool = False,
) -> torch.Tensor:
  """Increase active overspeed cost as recovery standing succeeds."""
  cost = penalty_active_motor_overspeed(
    env,
    asset_cfg=asset_cfg,
    velocity_limit=velocity_limit,
    effort_limit=effort_limit,
    velocity_margin=velocity_margin,
    power_deadband_w=power_deadband_w,
  )
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  getup_mask = _recovery_getup_mask(command).bool()
  if torch.any(getup_mask):
    height_ratio = _upper_body_height_ratio(command, body_names)
    success_rate = (height_ratio[getup_mask] >= success_threshold).to(
      dtype=torch.float32
    ).mean()
    ema = getattr(env, curriculum_state_name, None)
    if ema is None:
      ema = torch.zeros((), device=cost.device, dtype=cost.dtype)
    ema = (1.0 - ema_alpha) * ema + ema_alpha * success_rate.to(dtype=cost.dtype)
    setattr(env, curriculum_state_name, ema.detach())
  else:
    ema = getattr(
      env,
      curriculum_state_name,
      torch.zeros((), device=cost.device, dtype=cost.dtype),
    )

  scale = _success_curriculum_scale(
    env,
    ema=ema,
    start_scale=start_scale,
    end_scale=end_scale,
    warmup_steps=warmup_steps,
    curriculum_start_step_name=curriculum_start_step_name,
    log_prefix=log_prefix,
  )
  if recovery_only:
    cost = cost * _recovery_mask(command).to(dtype=cost.dtype)

  log = getattr(env, "extras", {}).get("log")
  if log is not None:
    log[f"Metrics/{log_prefix}_success_ema"] = ema.detach()
    log[f"Metrics/{log_prefix}_penalty_scale"] = scale.detach()
  return cost * scale

def _matching_joint_ids(
  patterns: tuple[str, ...],
  joint_names: list[str] | tuple[str, ...],
  device: torch.device | str,
) -> torch.Tensor:
  matches = [
    index
    for index, joint_name in enumerate(joint_names)
    if any(re.fullmatch(pattern, joint_name) for pattern in patterns)
  ]
  if not matches:
    raise ValueError(
      f"Joint patterns {patterns!r} did not match any action target names: "
      f"{tuple(joint_names)!r}"
    )
  return torch.tensor(matches, device=device, dtype=torch.long)

def penalty_action_target_rate_overspeed(
  env: ManagerBasedRlEnv,
  action_name: str,
  velocity_limit: float | dict[str, float],
  joint_names: tuple[str, ...] = (".*",),
  command_name: str | None = None,
  body_names: tuple[str, ...] = (),
  velocity_margin: float = 1.0,
  excess_cap: float | None = None,
  recovery_only: bool = False,
  start_scale: float = 1.0,
  end_scale: float = 1.0,
  success_threshold: float = 0.8,
  ema_alpha: float = 0.02,
  warmup_steps: int = 0,
  curriculum_state_name: str = "_soft_target_rate_success_ema",
  curriculum_start_step_name: str = "_soft_speed_curriculum_start_step",
  log_prefix: str = "action_target_rate_overspeed",
) -> torch.Tensor:
  """Penalize position target rates above motor speed limits without hard clipping."""
  action_term = env.action_manager.get_term(action_name)
  current_target = getattr(action_term, "_processed_actions", None)
  target_names = getattr(action_term, "_target_names", None)
  if current_target is None or target_names is None:
    return torch.zeros(env.num_envs, device=env.device)

  previous_attr = f"_prev_{log_prefix}_processed_target"
  previous_target = getattr(env, previous_attr, None)
  if previous_target is None or previous_target.shape != current_target.shape:
    setattr(env, previous_attr, current_target.detach().clone())
    return torch.zeros(current_target.shape[0], device=current_target.device)

  resolved_velocity_limit = _resolve_joint_limit_tensor(
    velocity_limit,
    list(target_names),
    device=current_target.device,
    dtype=current_target.dtype,
  )
  joint_ids = _matching_joint_ids(joint_names, target_names, current_target.device)
  cost = action_target_rate_overspeed_cost(
    current_target,
    previous_target,
    velocity_limit=resolved_velocity_limit,
    step_dt=env.step_dt,
    velocity_margin=velocity_margin,
    excess_cap=excess_cap,
    joint_ids=joint_ids,
  )
  scale = torch.ones((), device=current_target.device, dtype=current_target.dtype)
  if command_name is not None:
    command = cast(MotionCommand, env.command_manager.get_term(command_name))
    if recovery_only:
      cost = cost * _recovery_mask(command).to(dtype=cost.dtype)
    if body_names:
      getup_mask = _recovery_getup_mask(command).bool()
      if torch.any(getup_mask):
        height_ratio = _upper_body_height_ratio(command, body_names)
        success_rate = (height_ratio[getup_mask] >= success_threshold).to(
          dtype=torch.float32
        ).mean()
        ema = getattr(env, curriculum_state_name, None)
        if ema is None:
          ema = torch.zeros((), device=current_target.device, dtype=current_target.dtype)
        ema = (1.0 - ema_alpha) * ema + ema_alpha * success_rate.to(
          dtype=current_target.dtype
        )
        setattr(env, curriculum_state_name, ema.detach())
      else:
        ema = getattr(
          env,
          curriculum_state_name,
          torch.zeros((), device=current_target.device, dtype=current_target.dtype),
        )
      scale = _success_curriculum_scale(
        env,
        ema=ema,
        start_scale=start_scale,
        end_scale=end_scale,
        warmup_steps=warmup_steps,
        curriculum_start_step_name=curriculum_start_step_name,
        log_prefix=log_prefix,
      )

  setattr(env, previous_attr, current_target.detach().clone())
  log = getattr(env, "extras", {}).get("log")
  if log is not None:
    log[f"Metrics/{log_prefix}"] = cost.mean().detach()
    log[f"Metrics/{log_prefix}_penalty_scale"] = scale.detach()
  return cost * scale

def penalty_action_target_jerk_overspeed(
  env: ManagerBasedRlEnv,
  action_name: str,
  velocity_limit: float | dict[str, float],
  joint_names: tuple[str, ...] = (".*",),
  command_name: str | None = None,
  body_names: tuple[str, ...] = (),
  jerk_margin: float = 1.0,
  excess_cap: float | None = None,
  recovery_only: bool = False,
  aggregation: str = "mean",
  top_k: int = 1,
  start_scale: float = 1.0,
  end_scale: float = 1.0,
  recovery_scale: float = 1.0,
  success_threshold: float = 0.8,
  ema_alpha: float = 0.02,
  warmup_steps: int = 0,
  curriculum_state_name: str = "_soft_target_jerk_success_ema",
  curriculum_start_step_name: str = "_soft_speed_curriculum_start_step",
  log_prefix: str = "action_target_jerk_overspeed",
) -> torch.Tensor:
  action_term = env.action_manager.get_term(action_name)
  current_target = getattr(action_term, "_processed_actions", None)
  target_names = getattr(action_term, "_target_names", None)
  if current_target is None or target_names is None:
    return torch.zeros(env.num_envs, device=env.device)

  previous_attr = f"_prev_{log_prefix}_processed_target"
  previous_previous_attr = f"_prev_prev_{log_prefix}_processed_target"
  previous_target = getattr(env, previous_attr, None)
  previous_previous_target = getattr(env, previous_previous_attr, None)
  if (
    previous_target is None
    or previous_previous_target is None
    or previous_target.shape != current_target.shape
    or previous_previous_target.shape != current_target.shape
  ):
    setattr(env, previous_previous_attr, current_target.detach().clone())
    setattr(env, previous_attr, current_target.detach().clone())
    return torch.zeros(current_target.shape[0], device=current_target.device)

  resolved_velocity_limit = _resolve_joint_limit_tensor(
    velocity_limit,
    list(target_names),
    device=current_target.device,
    dtype=current_target.dtype,
  )
  joint_ids = _matching_joint_ids(joint_names, target_names, current_target.device)
  cost = target_jerk_overspeed_cost(
    current_target,
    previous_target,
    previous_previous_target,
    velocity_limit=resolved_velocity_limit,
    step_dt=env.step_dt,
    jerk_margin=jerk_margin,
    excess_cap=excess_cap,
    joint_ids=joint_ids,
    aggregation=aggregation,
    top_k=top_k,
  )
  scale = torch.ones((), device=current_target.device, dtype=current_target.dtype)
  if command_name is not None:
    command = cast(MotionCommand, env.command_manager.get_term(command_name))
    if recovery_only:
      cost = cost * _recovery_mask(command).to(dtype=cost.dtype)
    if recovery_scale != 1.0:
      recovery_mask = _recovery_mask(command).bool()
      cost = torch.where(
        recovery_mask,
        cost * recovery_scale,
        cost,
      )
    if body_names:
      getup_mask = _recovery_getup_mask(command).bool()
      if torch.any(getup_mask):
        height_ratio = _upper_body_height_ratio(command, body_names)
        success_rate = (height_ratio[getup_mask] >= success_threshold).to(
          dtype=torch.float32
        ).mean()
        ema = getattr(env, curriculum_state_name, None)
        if ema is None:
          ema = torch.zeros((), device=current_target.device, dtype=current_target.dtype)
        ema = (1.0 - ema_alpha) * ema + ema_alpha * success_rate.to(
          dtype=current_target.dtype
        )
        setattr(env, curriculum_state_name, ema.detach())
      else:
        ema = getattr(
          env,
          curriculum_state_name,
          torch.zeros((), device=current_target.device, dtype=current_target.dtype),
        )
      scale = _success_curriculum_scale(
        env,
        ema=ema,
        start_scale=start_scale,
        end_scale=end_scale,
        warmup_steps=warmup_steps,
        curriculum_start_step_name=curriculum_start_step_name,
        log_prefix=log_prefix,
      )

  setattr(env, previous_previous_attr, previous_target.detach().clone())
  setattr(env, previous_attr, current_target.detach().clone())
  log = getattr(env, "extras", {}).get("log")
  if log is not None:
    log[f"Metrics/{log_prefix}"] = cost.mean().detach()
    log[f"Metrics/{log_prefix}_penalty_scale"] = scale.detach()
  return cost * scale

def reward_center_of_mass(
  env: ManagerBasedRlEnv,
  command_name: str,
  sigma_com: float,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:

  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  asset: Entity = env.scene[asset_cfg.name]

  com_xy = asset.data.root_com_pos_w[:, :2]

  z_l = command.robot_body_pos_w[:, command.feet_indexes[0], 2]
  z_r = command.robot_body_pos_w[:, command.feet_indexes[1], 2]

  single_support = torch.abs(z_l - z_r) > 0.05

  foot_l_xy = command.robot_body_pos_w[:, command.feet_indexes[0], :2]
  foot_r_xy = command.robot_body_pos_w[:, command.feet_indexes[1], :2]

  cond = z_l > z_r
  lower_foot_xy = torch.where(cond.unsqueeze(-1), foot_r_xy, foot_l_xy)

  error_sq = torch.sum((com_xy - lower_foot_xy) ** 2, dim=-1)

  reward = torch.exp(-error_sq / (sigma_com ** 2))

  return reward * single_support

def penalty_com_to_foot_center_line_distance(
  env: ManagerBasedRlEnv,
  command_name: str,
  asset_cfg: SceneEntityCfg,
  deadband: float = 0.0,
  max_distance: float | None = None,
  squared: bool = False,
) -> torch.Tensor:
  """Penalize horizontal COM distance to the line segment between foot centers."""
  del command_name
  asset: Entity = env.scene[asset_cfg.name]

  if asset_cfg.geom_names is None:
    candidate_geom_ids = range(len(asset.geom_names))
  else:
    geom_patterns = (
      (asset_cfg.geom_names,)
      if isinstance(asset_cfg.geom_names, str)
      else tuple(asset_cfg.geom_names)
    )
    candidate_geom_ids = [
      i for i, name in enumerate(asset.geom_names)
      if any(re.fullmatch(pattern, name) for pattern in geom_patterns)
    ]

  left_local_ids = [
    i for i in candidate_geom_ids
    if asset.geom_names[i].startswith("left_")
  ]
  right_local_ids = [
    i for i in candidate_geom_ids
    if asset.geom_names[i].startswith("right_")
  ]
  if not left_local_ids or not right_local_ids:
    log = getattr(env, "extras", {}).get("log")
    if log is not None:
      log["Metrics/com_to_foot_center_line_distance"] = torch.zeros(
        (), device=env.device
      )
      log["Metrics/com_to_foot_center_line_left_geom_count"] = torch.tensor(
        len(left_local_ids), device=env.device
      )
      log["Metrics/com_to_foot_center_line_right_geom_count"] = torch.tensor(
        len(right_local_ids), device=env.device
      )
    return torch.zeros(env.num_envs, device=env.device)

  geom_pos_xy = asset.data.geom_pos_w[:, :, :2]
  left_center = geom_pos_xy[:, left_local_ids].mean(dim=1)
  right_center = geom_pos_xy[:, right_local_ids].mean(dim=1)
  com_xy = asset.data.root_com_pos_w[:, :2]

  foot_line = right_center - left_center
  com_from_left = com_xy - left_center
  line_len_sq = torch.sum(torch.square(foot_line), dim=-1).clamp_min(1.0e-8)
  projection = (
    torch.sum(com_from_left * foot_line, dim=-1) / line_len_sq
  ).clamp(0.0, 1.0)
  closest = left_center + projection.unsqueeze(-1) * foot_line
  distance = torch.norm(com_xy - closest, dim=-1)
  cost = torch.relu(distance - float(deadband))
  if max_distance is not None:
    cost = torch.clamp(cost, max=float(max_distance))
  if squared:
    cost = torch.square(cost)

  log = getattr(env, "extras", {}).get("log")
  if log is not None:
    log["Metrics/com_to_foot_center_line_distance"] = distance.mean().detach()
    log["Metrics/com_to_foot_center_line_left_geom_count"] = torch.tensor(
      len(left_local_ids), device=env.device
    )
    log["Metrics/com_to_foot_center_line_right_geom_count"] = torch.tensor(
      len(right_local_ids), device=env.device
    )
  return cost
