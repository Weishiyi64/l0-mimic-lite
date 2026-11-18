"""Stationary velocity latch and command-time reward schedules."""
from copy import deepcopy

import torch
from mjlab.managers.manager_base import ManagerTermBase
from mjlab.managers.reward_manager import RewardTermCfg

from .legacy_stationary import (
  configure_contact_gated_stationary_rewards,
  stationary_feet_to_base_yaw_contact_gated_l2,
  stationary_foot_fore_aft_contact_gated_l2,
  stationary_feet_to_base_yaw_alignment_l2,
)
from .refinement import _stationary_command_mask


class LatchedStationaryVelocityPenalty(ManagerTermBase):
  """Once support or timeout triggers, remain enabled until movement/reset."""

  def __init__(self, cfg, env):
    super().__init__(env)
    self.elapsed = torch.zeros(env.num_envs, device=env.device)
    self.contact_elapsed = torch.zeros_like(self.elapsed)
    self.active = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)

  def reset(self, env_ids=None):
    ids = slice(None) if env_ids is None else env_ids
    self.elapsed[ids] = 0
    self.contact_elapsed[ids] = 0
    self.active[ids] = False

  def __call__(
    self, env, kind: str, sensor_name: str = "sole_capsule_ground_contact",
    command_name: str = "twist", command_threshold: float = 0.05,
    min_contacts: int = 6, min_contacts_per_foot: int = 3,
    contact_hold_s: float = 0.08, timeout_s: float = 1.0,
    ramp_start_scale: float = 1.0, ramp_duration_s: float = 1.0,
  ):
    stationary = _stationary_command_mask(env, command_name, command_threshold)
    self.elapsed = torch.where(stationary, self.elapsed + env.step_dt, 0.0)
    sensor = env.scene[sensor_name]
    found = sensor.data.found > 0
    names = [slot.primary_name for slot in sensor._slots if slot.field_name == "found"]
    # Resolve sides by actual sensor primary names, never tensor ordering.
    left = [i for i, name in enumerate(names) if "left_foot" in name]
    right = [i for i, name in enumerate(names) if "right_foot" in name]
    if len(left) != 4 or len(right) != 4:
      raise ValueError(f"Expected four sole capsules per foot, got {names}")
    supported = (
      (found.sum(dim=1) >= min_contacts)
      & (found[:, left].sum(dim=1) >= min_contacts_per_foot)
      & (found[:, right].sum(dim=1) >= min_contacts_per_foot)
    )
    self.contact_elapsed = torch.where(
      stationary & supported, self.contact_elapsed + env.step_dt, 0.0,
    )
    self.active = stationary & (
      self.active | (self.contact_elapsed >= contact_hold_s)
      | (self.elapsed >= timeout_s - 1.0e-6)
    )
    robot = env.scene["robot"].data
    if kind == "joint":
      penalty = robot.joint_vel.square().sum(dim=1)
    elif kind == "base":
      penalty = robot.root_link_lin_vel_b.square().sum(dim=1)
      penalty = penalty + robot.root_link_ang_vel_b.square().sum(dim=1)
    else:
      raise ValueError(f"Unknown stationary velocity kind: {kind}")
    progress = (self.elapsed / ramp_duration_s).clamp(0, 1)
    scale = ramp_start_scale + (1.0 - ramp_start_scale) * progress
    return penalty * self.active * scale


def scheduled_stationary_body_yaw(
  env, asset_cfg, command_name="twist", command_threshold=0.05,
  activation_delay_s=0.0, ramp_start_scale=1.0, ramp_duration_s=1.0,
):
  elapsed = env.command_manager.get_term(command_name).stationary_time
  penalty = stationary_feet_to_base_yaw_alignment_l2(
    env, asset_cfg, command_name, command_threshold,
  )
  progress = (elapsed / ramp_duration_s).clamp(0, 1)
  scale = ramp_start_scale + (1.0 - ramp_start_scale) * progress
  return penalty * (elapsed >= activation_delay_s - 1.0e-6) * scale


def configure_stop_latch_experiment(cfg, recipe):
  recipes = ("latch-w1", "latch-w005", "latch-w005-yaw-delay1", "latch-linear")
  if recipe not in recipes:
    raise ValueError(f"Unknown latch recipe: {recipe}")
  configure_contact_gated_stationary_rewards(cfg)
  for name, kind in (("stationary_joint_velocity", "joint"),
                     ("stationary_base_velocity", "base")):
    params = {
      "kind": kind, "sensor_name": "sole_capsule_ground_contact",
      "command_name": "twist", "command_threshold": 0.05,
      "min_contacts": 6, "min_contacts_per_foot": 3,
      "contact_hold_s": 0.08, "timeout_s": 1.0,
      "ramp_start_scale": 0.05 if recipe == "latch-linear" and kind == "joint" else 1.0,
      "ramp_duration_s": 1.0,
    }
    weight = -1.0
    if kind == "joint" and recipe in ("latch-w005", "latch-w005-yaw-delay1"):
      weight = -0.05
    cfg.rewards[name] = RewardTermCfg(
      func=LatchedStationaryVelocityPenalty, weight=weight, params=params,
    )
  yaw = cfg.rewards["stationary_foot_yaw_alignment"]
  yaw.func = scheduled_stationary_body_yaw
  yaw.params = deepcopy(yaw.params)
  yaw.params.update(
    activation_delay_s=1.0 if recipe == "latch-w005-yaw-delay1" else 0.0,
    ramp_start_scale=0.5 if recipe == "latch-linear" else 1.0,
    ramp_duration_s=1.0,
  )


def configure_universal_stop_alignment_rewards(cfg) -> None:
  """Align foot yaw and fore/aft placement at every stop, without velocity damping."""
  configure_contact_gated_stationary_rewards(
    cfg, joint_velocity_weight=-0.05, fore_aft_weight=-10.0,
    yaw_alignment_weight=-10.0,
  )
  # The canonical contact-gated recipe creates velocity damping terms as well.
  # This universal alignment variant intentionally keeps only foot placement
  # and yaw alignment so stop damping cannot reshape the moving policy.
  cfg.rewards.pop("stationary_joint_velocity", None)
  cfg.rewards.pop("stationary_base_velocity", None)

  fore_aft = cfg.rewards["stationary_foot_fore_aft_distance"]
  fore_aft.func = stationary_foot_fore_aft_contact_gated_l2
  fore_aft.params.update({
    "deadzone_m": 0.008,
    "sensor_name": "sole_capsule_ground_contact",
    "min_contacts": 6,
  })

  yaw = cfg.rewards["stationary_foot_yaw_alignment"]
  yaw.func = stationary_feet_to_base_yaw_contact_gated_l2
  yaw.params.update({
    "sensor_name": "sole_capsule_ground_contact",
    "min_contacts": 6,
  })
