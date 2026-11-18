"""Original stationary costs from the archived model_6200 experiment."""
from copy import deepcopy

import torch
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.utils.lab_api.math import quat_apply_inverse, yaw_quat
from .refinement import _stationary_command_mask, _stationary_pose_mask as _stationary_velocity_mask


def stationary_joint_velocity_l2(
  env,
  command_name: str = "twist",
  command_threshold: float = 0.05,
  activation_delay_s: float = 0.0,
) -> torch.Tensor:
  """Penalize leg-joint motion only while all planar velocity commands are zero."""
  joint_vel = env.scene["robot"].data.joint_vel
  penalty = torch.sum(torch.square(joint_vel), dim=1)
  return penalty * _stationary_velocity_mask(
    env, command_name, command_threshold, activation_delay_s
  )


def stationary_base_velocity_l2(
  env,
  command_name: str = "twist",
  command_threshold: float = 0.05,
  activation_delay_s: float = 0.0,
) -> torch.Tensor:
  """Penalize base linear and angular motion only at a zero velocity command."""
  robot = env.scene["robot"]
  lin_vel = robot.data.root_link_lin_vel_b
  ang_vel = robot.data.root_link_ang_vel_b
  penalty = torch.sum(torch.square(lin_vel), dim=1) + torch.sum(torch.square(ang_vel), dim=1)
  return penalty * _stationary_velocity_mask(
    env, command_name, command_threshold, activation_delay_s
  )


def stationary_foot_fore_aft_distance_l2(
  env,
  asset_cfg: SceneEntityCfg,
  command_name: str = "twist",
  command_threshold: float = 0.05,
  deadzone_m: float = 0.0,
) -> torch.Tensor:
  """Penalize squared left-right foot fore-aft offset at a zero command."""
  robot = env.scene[asset_cfg.name]
  feet_w = robot.data.body_link_pos_w[:, asset_cfg.body_ids]
  foot_delta_w = feet_w[:, 1] - feet_w[:, 0]
  foot_delta_yaw = quat_apply_inverse(yaw_quat(robot.data.root_link_quat_w), foot_delta_w)
  error = (foot_delta_yaw[:, 0].abs() - deadzone_m).clamp_min(0.0)
  penalty = torch.square(error)
  return penalty * _stationary_command_mask(env, command_name, command_threshold)


def stationary_foot_fore_aft_contact_gated_l2(
  env,
  asset_cfg: SceneEntityCfg,
  command_name: str = "twist",
  command_threshold: float = 0.05,
  deadzone_m: float = 0.008,
  sensor_name: str = "sole_capsule_ground_contact",
  min_contacts: int = 6,
) -> torch.Tensor:
  """Keep an aligned stance after landing without chasing an exact zero offset."""
  penalty = stationary_foot_fore_aft_distance_l2(
    env, asset_cfg, command_name, command_threshold, deadzone_m,
  )
  return penalty * _sole_capsule_contact_mask(env, sensor_name, min_contacts)


def stationary_foot_yaw_alignment_l2(
  env,
  asset_cfg: SceneEntityCfg,
  command_name: str = "twist",
  command_threshold: float = 0.05,
) -> torch.Tensor:
  """Penalize the shortest left-right ankle-roll-link yaw difference at rest."""
  robot = env.scene[asset_cfg.name]
  feet = yaw_quat(robot.data.body_link_quat_w[:, asset_cfg.body_ids])
  foot_yaw = 2.0 * torch.atan2(feet[..., 3], feet[..., 0])
  if foot_yaw.shape[1] != 2:
    raise ValueError("Foot yaw alignment requires exactly two feet")
  delta = foot_yaw[:, 0] - foot_yaw[:, 1]
  delta = torch.atan2(torch.sin(delta), torch.cos(delta))
  return delta.square() * _stationary_command_mask(
    env, command_name, command_threshold
  )


def stationary_feet_to_base_yaw_alignment_l2(
  env,
  asset_cfg: SceneEntityCfg,
  command_name: str = "twist",
  command_threshold: float = 0.05,
) -> torch.Tensor:
  """Penalize each foot's shortest yaw difference from the base at rest."""
  robot = env.scene[asset_cfg.name]
  feet = yaw_quat(robot.data.body_link_quat_w[:, asset_cfg.body_ids])
  base = yaw_quat(robot.data.root_link_quat_w)
  foot_yaw = 2.0 * torch.atan2(feet[..., 3], feet[..., 0])
  base_yaw = 2.0 * torch.atan2(base[..., 3], base[..., 0])
  delta = foot_yaw - base_yaw.unsqueeze(1)
  delta = torch.atan2(torch.sin(delta), torch.cos(delta))
  penalty = torch.sum(delta.square(), dim=1)
  return penalty * _stationary_command_mask(env, command_name, command_threshold)


def _sole_capsule_contact_mask(
  env, sensor_name: str, min_contacts: int,
) -> torch.Tensor:
  """Return environments with at least ``min_contacts`` sole capsules grounded."""
  found = env.scene[sensor_name].data.found
  if found.ndim != 2:
    raise ValueError(f"{sensor_name}.found must be [env, capsule], got {found.shape}")
  return (found > 0).sum(dim=1) >= min_contacts


def stationary_joint_velocity_contact_gated_l2(
  env,
  command_name: str = "twist",
  command_threshold: float = 0.05,
  sensor_name: str = "sole_capsule_ground_contact",
  min_contacts: int = 6,
) -> torch.Tensor:
  """Penalize joint motion at zero command after enough sole capsules contact."""
  penalty = torch.sum(torch.square(env.scene["robot"].data.joint_vel), dim=1)
  mask = _stationary_command_mask(env, command_name, command_threshold)
  return penalty * mask * _sole_capsule_contact_mask(env, sensor_name, min_contacts)


def stationary_base_velocity_contact_gated_l2(
  env,
  command_name: str = "twist",
  command_threshold: float = 0.05,
  sensor_name: str = "sole_capsule_ground_contact",
  min_contacts: int = 6,
) -> torch.Tensor:
  """Penalize base motion at zero command after enough sole capsules contact."""
  robot = env.scene["robot"]
  penalty = torch.sum(torch.square(robot.data.root_link_lin_vel_b), dim=1)
  penalty += torch.sum(torch.square(robot.data.root_link_ang_vel_b), dim=1)
  mask = _stationary_command_mask(env, command_name, command_threshold)
  return penalty * mask * _sole_capsule_contact_mask(env, sensor_name, min_contacts)


def stationary_feet_to_base_yaw_contact_gated_l2(
  env,
  asset_cfg: SceneEntityCfg,
  command_name: str = "twist",
  command_threshold: float = 0.05,
  sensor_name: str = "sole_capsule_ground_contact",
  min_contacts: int = 6,
) -> torch.Tensor:
  """Penalize feet-to-base yaw only at zero command and sufficient support."""
  penalty = stationary_feet_to_base_yaw_alignment_l2(
    env, asset_cfg, command_name, command_threshold,
  )
  return penalty * _sole_capsule_contact_mask(env, sensor_name, min_contacts)


def configure_legacy_stationary_rewards(cfg) -> None:
  """Restore the four stationary rewards archived with the 2026-11-02 run."""
  cfg.rewards.pop("stationary_reference_pose", None)
  velocity_params = {
    "command_name": "twist",
    "command_threshold": 0.05,
    "activation_delay_s": 1.0,
  }
  cfg.rewards["stationary_joint_velocity"] = RewardTermCfg(
    func=stationary_joint_velocity_l2,
    weight=-0.05,
    params=deepcopy(velocity_params),
  )
  cfg.rewards["stationary_base_velocity"] = RewardTermCfg(
    func=stationary_base_velocity_l2,
    weight=-1.0,
    params=deepcopy(velocity_params),
  )
  foot_params = {
    "asset_cfg": SceneEntityCfg(
      "robot",
      body_names=("left_ankle_roll_link", "right_ankle_roll_link"),
      preserve_order=True,
    ),
    "command_name": "twist",
    "command_threshold": 0.05,
  }
  cfg.rewards["stationary_foot_fore_aft_distance"] = RewardTermCfg(
    func=stationary_foot_fore_aft_distance_l2,
    weight=-10.0,
    params=deepcopy(foot_params),
  )
  cfg.rewards["stationary_foot_yaw_alignment"] = RewardTermCfg(
    func=stationary_foot_yaw_alignment_l2,
    weight=-10.0,
    params=deepcopy(foot_params),
  )


_STATIONARY_REWARD_NAMES = (
  "stationary_joint_velocity",
  "stationary_base_velocity",
  "stationary_foot_fore_aft_distance",
  "stationary_foot_yaw_alignment",
)


def remove_legacy_stationary_rewards(cfg) -> None:
  """Remove the archived four stationary costs without changing other rewards."""
  cfg.rewards.pop("stationary_reference_pose", None)
  for name in _STATIONARY_REWARD_NAMES:
    cfg.rewards.pop(name, None)


def configure_contact_gated_stationary_rewards(
  cfg,
  *,
  joint_velocity_weight: float = -1.0,
  fore_aft_weight: float = -10.0,
  yaw_alignment_weight: float = -10.0,
) -> None:
  """Use base-relative foot yaw and gate velocity costs on >=6 sole contacts."""
  remove_legacy_stationary_rewards(cfg)
  sensor_name = "sole_capsule_ground_contact"
  if not any(sensor.name == sensor_name for sensor in (cfg.scene.sensors or ())):
    cfg.scene.sensors = (cfg.scene.sensors or ()) + (
      ContactSensorCfg(
        name=sensor_name,
        primary=ContactMatch(
          mode="geom",
          pattern=r"^(left|right)_foot[1-4]_collision$",
          entity="robot",
        ),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found",),
        reduce="maxforce",
        num_slots=1,
      ),
    )
  velocity_params = {
    "command_name": "twist",
    "command_threshold": 0.05,
    "sensor_name": sensor_name,
    "min_contacts": 6,
  }
  cfg.rewards["stationary_joint_velocity"] = RewardTermCfg(
    func=stationary_joint_velocity_contact_gated_l2,
    weight=joint_velocity_weight,
    params=deepcopy(velocity_params),
  )
  cfg.rewards["stationary_base_velocity"] = RewardTermCfg(
    func=stationary_base_velocity_contact_gated_l2,
    weight=-1.0,
    params=deepcopy(velocity_params),
  )
  foot_params = {
    "asset_cfg": SceneEntityCfg(
      "robot",
      body_names=("left_ankle_roll_link", "right_ankle_roll_link"),
      preserve_order=True,
    ),
    "command_name": "twist",
    "command_threshold": 0.05,
  }
  cfg.rewards["stationary_foot_fore_aft_distance"] = RewardTermCfg(
    func=stationary_foot_fore_aft_distance_l2,
    weight=fore_aft_weight,
    params=deepcopy(foot_params),
  )
  cfg.rewards["stationary_foot_yaw_alignment"] = RewardTermCfg(
    func=stationary_feet_to_base_yaw_alignment_l2,
    weight=yaw_alignment_weight,
    params=deepcopy(foot_params),
  )


def configure_contact_gated_body_yaw_only_reward(
  cfg, *, yaw_alignment_weight: float,
) -> None:
  """Remove the archived four terms and add only contact-gated body/feet yaw."""
  # Reuse the sensor construction and canonical foot entity selection above,
  # then discard the three terms that do not belong to this ablation.
  configure_contact_gated_stationary_rewards(
    cfg, yaw_alignment_weight=yaw_alignment_weight,
  )
  for name in (
    "stationary_joint_velocity",
    "stationary_base_velocity",
    "stationary_foot_fore_aft_distance",
  ):
    cfg.rewards.pop(name, None)
  reward = cfg.rewards["stationary_foot_yaw_alignment"]
  reward.func = stationary_feet_to_base_yaw_contact_gated_l2
  reward.params.update({
    "sensor_name": "sole_capsule_ground_contact",
    "min_contacts": 6,
  })


def configure_contact_gated_yaw_fore_aft_only_rewards(
  cfg, *, alignment_weight: float = -10.0, fore_aft_deadzone_m: float = 0.008,
) -> None:
  """Keep only yaw and fore/aft alignment with identical zero/contact gates."""
  configure_contact_gated_stationary_rewards(
    cfg,
    fore_aft_weight=alignment_weight,
    yaw_alignment_weight=alignment_weight,
  )
  cfg.rewards.pop("stationary_joint_velocity", None)
  cfg.rewards.pop("stationary_base_velocity", None)

  shared_gate = {
    "sensor_name": "sole_capsule_ground_contact",
    "min_contacts": 6,
  }
  fore_aft = cfg.rewards["stationary_foot_fore_aft_distance"]
  fore_aft.func = stationary_foot_fore_aft_contact_gated_l2
  fore_aft.params.update(shared_gate, deadzone_m=fore_aft_deadzone_m)
  yaw = cfg.rewards["stationary_foot_yaw_alignment"]
  yaw.func = stationary_feet_to_base_yaw_contact_gated_l2
  yaw.params.update(shared_gate)


def configure_contact_gated_stop_alignment_rewards(
  cfg,
  *,
  yaw_alignment_weight: float = -10.0,
  fore_aft_weight: float = -10.0,
  joint_velocity_weight: float = -0.2,
  base_velocity_weight: float = -1.0,
) -> None:
  """Add the missing stop-alignment terms without changing moving rewards.

  This is the minimal continuation of the body-yaw-only recipe: its yaw term
  and six-capsule contact gate are preserved exactly.  Fore/aft alignment is
  active as soon as the command becomes zero, so an airborne foot can choose
  an aligned first touchdown.  The two velocity costs wait for sufficient
  sole contact, damping a completed stop without resisting the landing.
  """
  configure_contact_gated_stationary_rewards(
    cfg,
    joint_velocity_weight=joint_velocity_weight,
    fore_aft_weight=fore_aft_weight,
    yaw_alignment_weight=yaw_alignment_weight,
  )
  cfg.rewards["stationary_base_velocity"].weight = base_velocity_weight
  yaw_reward = cfg.rewards["stationary_foot_yaw_alignment"]
  yaw_reward.func = stationary_feet_to_base_yaw_contact_gated_l2
  yaw_reward.params.update({
    "sensor_name": "sole_capsule_ground_contact",
    "min_contacts": 6,
  })
