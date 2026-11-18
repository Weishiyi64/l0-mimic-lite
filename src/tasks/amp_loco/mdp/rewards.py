from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor
from mjlab.utils.lab_api.math import quat_apply_inverse, yaw_quat

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


# ---------------------------------------------------------------------------
# LeggedLab-parity locomotion rewards (mjlab-native implementations).
# ---------------------------------------------------------------------------


def track_lin_vel_xy_yaw_frame_exp(
  env: ManagerBasedRlEnv,
  command_name: str,
  std: float,
  std_slow: float | None = None,
  slow_threshold: float | None = None,
  x_weight: float = 1.0,
  y_weight: float = 1.0,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Track xy linear velocity command in the yaw-aligned base frame."""
  asset: Entity = env.scene[asset_cfg.name]
  vel_yaw = quat_apply_inverse(
    yaw_quat(asset.data.root_link_quat_w), asset.data.root_link_lin_vel_w[:, :3]
  )
  command = env.command_manager.get_command(command_name)
  vel_error_sq = torch.square(command[:, :2] - vel_yaw[:, :2])
  lin_vel_error = x_weight * vel_error_sq[:, 0] + y_weight * vel_error_sq[:, 1]
  if std_slow is None or slow_threshold is None:
    sigma_sq = torch.full_like(lin_vel_error, std**2)
  else:
    command_norm = torch.norm(command[:, :2], dim=1)
    sigma_sq = torch.where(
      command_norm < slow_threshold,
      torch.full_like(lin_vel_error, std_slow**2),
      torch.full_like(lin_vel_error, std**2),
    )
  return torch.exp(-lin_vel_error / sigma_sq)


def track_ang_vel_z_world_exp(
  env: ManagerBasedRlEnv,
  command_name: str,
  std: float,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Track yaw-rate command against world-frame root angular velocity z."""
  asset: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_command(command_name)
  ang_vel_error = torch.square(command[:, 2] - asset.data.root_link_ang_vel_w[:, 2])
  return torch.exp(-ang_vel_error / std**2)


def yaw_rate_opposite_direction_l2(
  env: ManagerBasedRlEnv,
  command_name: str,
  command_threshold: float = 0.05,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Fixed penalty for under-speed or opposite-direction yaw rate."""
  asset: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_command(command_name)
  cmd_yaw = command[:, 2]
  yaw_rate = asset.data.root_link_ang_vel_w[:, 2]
  active = torch.abs(cmd_yaw) > command_threshold
  opposite = active & ((cmd_yaw * yaw_rate) < 0.0)
  half_command = 0.5 * torch.abs(cmd_yaw)
  below_half_command = active & ~opposite & (torch.abs(yaw_rate) < half_command)
  return torch.where(
    opposite,
    torch.full_like(yaw_rate, 2.0),
    torch.where(below_half_command, torch.ones_like(yaw_rate), torch.zeros_like(yaw_rate)),
  )


def lin_vel_below_command_l2(
  env: ManagerBasedRlEnv,
  command_name: str,
  command_threshold: float = 0.2,
  min_command_ratio: float = 0.5,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Fixed penalty for under-speed or opposite-direction linear velocity."""
  asset: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_command(command_name)
  cmd_xy = command[:, :2]
  cmd_norm = torch.norm(cmd_xy, dim=1)
  active = cmd_norm > command_threshold

  vel_yaw = quat_apply_inverse(
    yaw_quat(asset.data.root_link_quat_w), asset.data.root_link_lin_vel_w[:, :3]
  )
  command_dir = cmd_xy / cmd_norm.clamp_min(1.0e-6).unsqueeze(1)
  vel_along_command = torch.sum(vel_yaw[:, :2] * command_dir, dim=1)
  min_expected_speed = min_command_ratio * cmd_norm
  opposite = active & (vel_along_command < 0.0)
  below_min = active & ~opposite & (vel_along_command < min_expected_speed)
  return torch.where(
    opposite,
    torch.full_like(vel_along_command, 2.0),
    torch.where(below_min, torch.ones_like(vel_along_command), torch.zeros_like(vel_along_command)),
  )


def ang_vel_xy_l2(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  return torch.sum(torch.square(asset.data.root_link_ang_vel_b[:, :2]), dim=1)


def flat_orientation_y_l2(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  command_name: str | None = None,
  disable_command_threshold: float | None = None,
) -> torch.Tensor:
  """Penalize projected-gravity y, smoothly fading out for large yaw commands."""
  asset: Entity = env.scene[asset_cfg.name]
  penalty = asset.data.projected_gravity_b[:, 1] ** 2
  if command_name is None or disable_command_threshold is None:
    return penalty
  command = env.command_manager.get_command(command_name)
  threshold = max(float(disable_command_threshold), 1.0e-6)
  t = torch.clamp(torch.abs(command[:, 2]) / threshold, 0.0, 1.0)
  smooth = t * t * (3.0 - 2.0 * t)
  return penalty * (1.0 - smooth)


def torque_l2(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
  """L2 on applied generalized joint torque, indexed in joint order.

  MuJoCo actuator order is grouped by motor type (L/R pairs), whereas L0
  joints are side-major. Indexing actuator_force with joint_ids penalizes
  different physical joints on the two legs. qfrc_actuator is in DoF order
  and also accounts for transmission gears or multiple actuators per joint.
  """
  asset: Entity = env.scene[asset_cfg.name]
  dof_ids = asset.data.indexing.joint_v_adr[asset_cfg.joint_ids]
  torque = asset.data.data.qfrc_actuator[:, dof_ids]
  return torch.sum(torch.square(torque), dim=1)


def joint_pos_limits(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
  """Penalize joint positions outside the asset's soft position limits."""
  asset: Entity = env.scene[asset_cfg.name]
  joint_pos = asset.data.joint_pos[:, asset_cfg.joint_ids]
  limits = asset.data.soft_joint_pos_limits
  if limits.dim() == 3:
    limits = limits[:, asset_cfg.joint_ids, :]
  else:
    limits = limits[asset_cfg.joint_ids, :]
  lower = limits[..., 0]
  upper = limits[..., 1]
  below = torch.clamp(lower - joint_pos, min=0.0)
  above = torch.clamp(joint_pos - upper, min=0.0)
  return torch.sum(below + above, dim=1)


def action_rate_joint_l2(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
  """Action rate (|aₜ - aₜ₋₁|²) over a joint subset (action order == joint order)."""
  delta = env.action_manager.action - env.action_manager.prev_action
  if asset_cfg.joint_ids != slice(None):
    delta = delta[:, asset_cfg.joint_ids]
  return torch.sum(torch.square(delta), dim=1)


def action_smoothness_l2(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
  """Second difference of actions (aₜ + aₜ₋₂ - 2 aₜ₋₁)²."""
  delta = (
    env.action_manager.action
    + env.action_manager.prev_prev_action
    - 2 * env.action_manager.prev_action
  )
  if asset_cfg.joint_ids != slice(None):
    delta = delta[:, asset_cfg.joint_ids]
  return torch.sum(torch.square(delta), dim=1)


def feet_slide(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=()),
) -> torch.Tensor:
  """Penalize foot horizontal speed while in contact (not command-gated)."""
  asset: Entity = env.scene[asset_cfg.name]
  contact_sensor: ContactSensor = env.scene[sensor_name]
  assert contact_sensor.data.found is not None
  in_contact = (contact_sensor.data.found > 0).float()  # [B, N]
  body_vel_xy = asset.data.body_link_lin_vel_w[:, asset_cfg.body_ids, :2]  # [B, N, 2]
  return torch.sum(body_vel_xy.norm(dim=-1) * in_contact, dim=1)


def feet_air_time_excess(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    max_air_time: float = 0.275,
) -> torch.Tensor:
    """Penalize each foot while its current airborne time exceeds a limit.

    The penalty is the sum of ``relu(current_air_time - max_air_time)`` over
    both feet.  Thus normal swing time up to the threshold is free, while a
    foot that remains airborne keeps accumulating a larger penalty until it
    lands.  The contact sensor must have ``track_air_time=True``.
    """
    sensor: ContactSensor = env.scene[sensor_name]
    current_air_time = sensor.data.current_air_time
    if current_air_time is None:
        raise RuntimeError(f"Sensor '{sensor_name}' must track air time")
    return torch.sum(torch.relu(current_air_time - max_air_time), dim=1)


def feet_clearance(
    env: ManagerBasedRlEnv,
    command_name: str,
    command_vx_range: tuple[float, float],
    target_height: float,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Penalize moving feet for deviating from a target swing clearance."""
    asset: Entity = env.scene[asset_cfg.name]
    foot_z = asset.data.site_pos_w[:, asset_cfg.site_ids, 2]
    foot_vel_xy = asset.data.site_lin_vel_w[:, asset_cfg.site_ids, :2]
    command_vx = env.command_manager.get_command(command_name)[:, 0]
    active = (command_vx > command_vx_range[0]) & (command_vx < command_vx_range[1])
    error = torch.abs(foot_z - target_height)
    cost = torch.sum(error * torch.linalg.vector_norm(foot_vel_xy, dim=-1), dim=1)
    return cost * active.float()


def feet_swing_vel_z(
    env: ManagerBasedRlEnv,
    command_name: str,
    command_vx_range: tuple[float, float],
    sensor_name: str,
    asset_cfg: SceneEntityCfg,
    max_vel: float = 0.5,
) -> torch.Tensor:
    """Reward upward foot velocity while airborne in the selected speed range."""
    asset: Entity = env.scene[asset_cfg.name]
    sensor: ContactSensor = env.scene[sensor_name]
    current_air_time = sensor.data.current_air_time
    if current_air_time is None:
        raise RuntimeError(f"Sensor '{sensor_name}' must track air time")
    command_vx = env.command_manager.get_command(command_name)[:, 0]
    active = (command_vx > command_vx_range[0]) & (command_vx < command_vx_range[1])
    in_air = current_air_time > 0.0
    upward_vel = asset.data.body_link_lin_vel_w[:, asset_cfg.body_ids, 2].clamp(min=0.0, max=max_vel)
    reward = torch.sum(upward_vel * in_air.float(), dim=1)
    return reward * active.float()


def contact_collision_cost(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  force_threshold: float = 1.0,
) -> torch.Tensor:
  """Count contact hits whose force exceeds a threshold."""
  contact_sensor: ContactSensor = env.scene[sensor_name]
  data = contact_sensor.data
  if data.force_history is not None:
    force_mag = torch.norm(data.force_history, dim=-1)  # [B, N, H]
    hit = (force_mag > force_threshold).any(dim=-1)  # [B, N]
    return hit.sum(dim=-1).float()
  if data.force is not None:
    force_mag = torch.norm(data.force, dim=-1)  # [B, N]
    return (force_mag > force_threshold).sum(dim=1).float()
  assert data.found is not None
  return (data.found > 0).sum(dim=1).float()


def foot_distance(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
  threshold: float = 0.16,
) -> torch.Tensor:
  """Penalize base-frame y distance between two foot bodies below threshold."""
  assert len(asset_cfg.body_ids) == 2
  asset: Entity = env.scene[asset_cfg.name]
  foot_pos_w = asset.data.body_link_pos_w[:, asset_cfg.body_ids, :]
  foot_delta_b = quat_apply_inverse(
    asset.data.root_link_quat_w,
    foot_pos_w[:, 0] - foot_pos_w[:, 1],
  )
  y_distance = torch.abs(foot_delta_b[:, 1])
  return (threshold - y_distance).clamp(min=0.0)


def ankle_roll_link_world_roll(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=()),
  sensor_name: str | None = None,
  threshold: float = 1.0,
  only_in_contact: bool = False,
  contact_scale: float = 1.0,
  air_scale: float = 1.0,
) -> torch.Tensor:
  """Penalize ankle-link world roll with contact/air scales (LeggedLab parity)."""
  asset: Entity = env.scene[asset_cfg.name]
  quat = asset.data.body_link_quat_w[:, asset_cfg.body_ids, :]  # WXYZ
  w, x, y, z = quat[..., 0], quat[..., 1], quat[..., 2], quat[..., 3]
  roll = torch.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
  return _contact_weighted_ankle_angle(
    env, roll, sensor_name, threshold, only_in_contact, contact_scale, air_scale,
  )


def ankle_roll_link_world_pitch(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=()),
  sensor_name: str | None = None,
  threshold: float = 1.0,
  only_in_contact: bool = False,
  contact_scale: float = 1.0,
  air_scale: float = 1.0,
  command_name: str = "twist",
  max_lin_speed: float = 0.1,
  min_yaw_rate: float = 0.3,
) -> torch.Tensor:
  """Penalize ankle-link world pitch only under in-place turning commands."""
  asset: Entity = env.scene[asset_cfg.name]
  quat = asset.data.body_link_quat_w[:, asset_cfg.body_ids, :]  # WXYZ
  w, x, y, z = quat[..., 0], quat[..., 1], quat[..., 2], quat[..., 3]
  pitch = torch.asin((2 * (w * y - z * x)).clamp(-1.0, 1.0))
  cost = _contact_weighted_ankle_angle(
    env, pitch, sensor_name, threshold, only_in_contact, contact_scale, air_scale,
  )

  command = env.command_manager.get_command(command_name)
  turning = (command[:, :2].norm(dim=1) < max_lin_speed) & (
    command[:, 2].abs() > min_yaw_rate
  )
  return cost * turning


def _contact_weighted_ankle_angle(
  env, angle, sensor_name, threshold, only_in_contact, contact_scale, air_scale,
) -> torch.Tensor:
  if only_in_contact or contact_scale != air_scale:
    if sensor_name is None:
      raise ValueError("Contact-weighted ankle orientation requires a contact sensor")
    contact_sensor: ContactSensor = env.scene[sensor_name]
    data = contact_sensor.data
    if data.force_history is not None:
      is_contact = torch.norm(data.force_history, dim=-1).amax(dim=2) > threshold
    elif data.force is not None:
      is_contact = torch.norm(data.force, dim=-1) > threshold
    else:
      raise ValueError("Contact-weighted ankle orientation requires contact force data")
    effective_air_scale = 0.0 if only_in_contact else air_scale
    scale = torch.where(is_contact, contact_scale, effective_air_scale)
    return torch.sum(torch.abs(angle) * scale, dim=1)
  return torch.sum(torch.abs(angle), dim=1)
