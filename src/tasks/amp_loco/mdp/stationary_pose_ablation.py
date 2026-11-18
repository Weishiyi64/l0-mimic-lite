"""Three controlled additions to the turn-stop standing reward recipe."""
from typing import Literal

import torch
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply_inverse, yaw_quat

from .refinement import _stationary_command_mask


StationaryPoseExperiment = Literal["baseline", "hip-yaw-zero", "body-center", "both"]
HIP_YAW_ZERO_WEIGHT = -1.0
BODY_CENTER_WEIGHT = -1000.0


def stationary_hip_yaw_zero_l2(
  env,
  asset_cfg: SceneEntityCfg,
  command_name: str = "twist",
  command_threshold: float = 0.05,
) -> torch.Tensor:
  """Penalize physical left/right hip yaw relative to zero at a stop command."""
  robot = env.scene[asset_cfg.name]
  angles = robot.data.joint_pos[:, asset_cfg.joint_ids]
  return angles.square().sum(dim=1) * _stationary_command_mask(
    env, command_name, command_threshold,
  )


def stationary_body_lateral_center_l2(
  env,
  asset_cfg: SceneEntityCfg,
  sensor_name: str = "feet_ground_contact",
  command_name: str = "twist",
  command_threshold: float = 0.05,
  min_contact_time_s: float = 0.1,
) -> torch.Tensor:
  """Center the base laterally over the ankle midpoint during settled double support.

  Uses the base-yaw frame, so translating or turning the complete robot/world
  cannot change the cost. No world-position or fore-aft target is imposed.
  """
  robot = env.scene[asset_cfg.name]
  feet = robot.data.body_link_pos_w[:, asset_cfg.body_ids]
  if feet.shape[1] != 2:
    raise ValueError("Body centering requires exactly two ankle links")
  relative = robot.data.root_link_pos_w - feet.mean(dim=1)
  relative_yaw = quat_apply_inverse(yaw_quat(robot.data.root_link_quat_w), relative)
  contact_time = env.scene[sensor_name].data.current_contact_time
  if contact_time is None or contact_time.shape[1] != 2:
    raise ValueError("Body centering requires a two-foot contact sensor with air-time tracking")
  double_support = (contact_time >= min_contact_time_s).all(dim=1)
  return relative_yaw[:, 1].square() * double_support * _stationary_command_mask(
    env, command_name, command_threshold,
  )


def configure_stationary_pose_experiment(cfg, experiment: StationaryPoseExperiment) -> None:
  """Keep the turn-stop baseline intact and add only the requested reward terms."""
  if experiment == "baseline":
    return
  if experiment not in ("hip-yaw-zero", "body-center", "both"):
    raise ValueError(f"Unknown stationary pose experiment: {experiment}")
  if cfg.commands["twist"].turn_stop_fraction != 0.1:
    raise ValueError("Stationary pose ablations require the turn-stop10 baseline")
  if experiment in ("hip-yaw-zero", "both"):
    cfg.rewards["stationary_hip_yaw_zero"] = RewardTermCfg(
      func=stationary_hip_yaw_zero_l2, weight=HIP_YAW_ZERO_WEIGHT,
      params={
        "asset_cfg": SceneEntityCfg(
          "robot", joint_names=("left_hip_yaw_joint", "right_hip_yaw_joint"), preserve_order=True,
        ),
        "command_name": "twist", "command_threshold": 0.05,
      },
    )
  if experiment in ("body-center", "both"):
    cfg.rewards["stationary_body_lateral_center"] = RewardTermCfg(
      func=stationary_body_lateral_center_l2, weight=BODY_CENTER_WEIGHT,
      params={
        "asset_cfg": SceneEntityCfg(
          "robot", body_names=("left_ankle_roll_link", "right_ankle_roll_link"), preserve_order=True,
        ),
        "sensor_name": "feet_ground_contact", "command_name": "twist",
        "command_threshold": 0.05, "min_contact_time_s": 0.1,
      },
    )


def turning_foot_relative_yaw_l2(env, asset_cfg, command_name="twist", max_lin_speed=0.1, min_yaw_rate=0.3):
  """Keep each foot near the base heading during commanded in-place turns."""
  robot = env.scene[asset_cfg.name]
  feet = yaw_quat(robot.data.body_link_quat_w[:, asset_cfg.body_ids])
  base = yaw_quat(robot.data.root_link_quat_w)
  foot_yaw = 2.0 * torch.atan2(feet[..., 3], feet[..., 0])
  base_yaw = 2.0 * torch.atan2(base[:, 3], base[:, 0])
  error = foot_yaw - base_yaw[:, None]
  error = torch.atan2(torch.sin(error), torch.cos(error))
  command = env.command_manager.get_command(command_name)
  mask = (torch.linalg.vector_norm(command[:, :2], dim=1) <= max_lin_speed) & (command[:, 2].abs() >= min_yaw_rate)
  return error.square().sum(dim=1) * mask


def stationary_reference_pose_l2(env, asset_cfg, reference_joint_pos, reference_projected_gravity,
                                 reference_base_height, command_name="twist", command_threshold=0.05,
                                 activation_delay_s=1.0, orientation_weight=1.0, height_weight=1.0):
  """Track the archived symmetric physical stance, tilt and height."""
  from .refinement import _stationary_pose_mask
  robot = env.scene[asset_cfg.name]
  joints = robot.data.joint_pos[:, asset_cfg.joint_ids]
  target = torch.as_tensor(reference_joint_pos, device=joints.device, dtype=joints.dtype)
  gravity = torch.as_tensor(reference_projected_gravity, device=joints.device, dtype=joints.dtype)
  joint_error = (joints - target).square().sum(dim=1)
  tilt_error = (robot.data.projected_gravity_b - gravity).square().sum(dim=1)
  height = robot.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
  cost = joint_error + orientation_weight * tilt_error + height_weight * (height - reference_base_height).square()
  return cost * _stationary_pose_mask(env, command_name, command_threshold, activation_delay_s)


def configure_turn_stop_experiment(cfg, experiment):
  """Three turn-stop experiments sharing the hip-yaw-zero training baseline."""
  configure_stationary_pose_experiment(cfg, "hip-yaw-zero")
  cfg.rewards["stationary_foot_yaw_alignment"].weight = -5.0
  if experiment == "delay05":
    for name in ("stationary_joint_velocity", "stationary_base_velocity"):
      cfg.rewards[name].params["activation_delay_s"] = 0.5
  elif experiment == "turn-foot-yaw":
    cfg.rewards["turning_foot_relative_yaw"] = RewardTermCfg(
      func=turning_foot_relative_yaw_l2, weight=-1.0,
      params={"asset_cfg": SceneEntityCfg("robot", body_names=("left_ankle_roll_link", "right_ankle_roll_link"), preserve_order=True),
              "command_name": "twist", "max_lin_speed": 0.1, "min_yaw_rate": 0.3})
  elif experiment == "reference-pose":
    for name in ("stationary_joint_velocity", "stationary_base_velocity", "stationary_foot_fore_aft_distance"):
      del cfg.rewards[name]
    add_stationary_reference_pose(cfg)
  else:
    raise ValueError(f"Unknown turn-stop experiment: {experiment}")


def add_stationary_reference_pose(cfg, activation_delay_s=1.0):
  """Add the archived reference-pose reward without removing existing costs."""
  if activation_delay_s < 0.0:
    raise ValueError("Reference-pose activation delay must be nonnegative")
  import json
  from pathlib import Path
  path = Path(__file__).resolve().parents[3] / "assets/robots/luvbotic_l0/standing_reference.json"
  ref = json.loads(path.read_text())
  cfg.rewards["stationary_reference_pose"] = RewardTermCfg(
    func=stationary_reference_pose_l2, weight=-10.0,
    params={"asset_cfg": SceneEntityCfg("robot", joint_names=tuple(ref["joint_names"]), preserve_order=True),
            "reference_joint_pos": tuple(ref["reference_joint_pos"]),
            "reference_projected_gravity": tuple(ref["reference_projected_gravity"]),
            "reference_base_height": ref["reference_base_height"], "command_name": "twist",
            "command_threshold": 0.05, "activation_delay_s": activation_delay_s,
            "orientation_weight": 1.0, "height_weight": 1.0})
