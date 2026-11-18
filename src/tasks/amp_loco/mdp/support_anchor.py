"""Latch a turn-stop support foot and shape the stop around its fixed pose.

This is a reward experiment, not a kinematic constraint or a deployment heading
controller. The policy interface stays unchanged; the latched world target is
training state and is not explicitly observed by the feed-forward actor.
"""
from copy import deepcopy
from dataclasses import dataclass, fields
from typing import Literal

import torch

from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from .refinement import RefinementVelocityCommand, RefinementVelocityCommandCfg
from .stationary_pose_ablation import add_stationary_reference_pose, configure_stationary_pose_experiment


def wrap_angle(angle):
  return torch.atan2(torch.sin(angle), torch.cos(angle))


def heading(quaternion):
  """Yaw of the local x axis projected onto the ground (WXYZ quaternion)."""
  w, x, y, z = quaternion.unbind(dim=-1)
  return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y.square() + z.square()))


def quintic_progress(elapsed, duration):
  """Zero first/second derivatives at both ends; peak normalized speed 1.875."""
  u = (elapsed / duration.clamp_min(1.0e-6)).clamp(0, 1)
  return u.pow(3) * (10 - 15 * u + 6 * u.square())


def alignment_heading_targets(term):
  anchor = term.anchor
  if not getattr(term.cfg, "anchor_smooth_heading", False):
    return anchor.yaw, anchor.yaw
  progress = quintic_progress(anchor.elapsed, anchor.alignment_duration)
  body = anchor.body_start_yaw + wrap_angle(anchor.yaw - anchor.body_start_yaw) * progress
  other = anchor.other_start_yaw + wrap_angle(anchor.yaw - anchor.other_start_yaw) * progress
  return body, other


def alignment_hip_heading_targets(term):
  """Quintic world-yaw targets for both hip-yaw links."""
  anchor = term.anchor
  progress = quintic_progress(anchor.elapsed, anchor.alignment_duration).unsqueeze(1)
  return anchor.hip_start_yaw + wrap_angle(
    anchor.yaw.unsqueeze(1) - anchor.hip_start_yaw
  ) * progress


def alignment_landing_deadline(term, baseline_deadline):
  if getattr(term.cfg, "anchor_smooth_heading", False):
    return term.anchor.alignment_duration + term.cfg.anchor_landing_margin_s
  return baseline_deadline


class StopSupportAnchor:
  """Select once at turn->zero; never change feet during that zero dwell."""

  def __init__(self, num_envs, device):
    self.active = torch.zeros(num_envs, dtype=torch.bool, device=device)
    self.pending = torch.zeros_like(self.active)
    self.foot = torch.zeros(num_envs, dtype=torch.long, device=device)
    self.turn_direction = torch.zeros(num_envs, device=device)
    self.position = torch.zeros(num_envs, 3, device=device)
    self.yaw = torch.zeros(num_envs, device=device)
    self.elapsed = torch.zeros(num_envs, device=device)
    self.touchdown_done = torch.zeros_like(self.active)
    self.touchdown_armed = torch.zeros_like(self.active)
    self.body_start_yaw = torch.zeros_like(self.yaw)
    self.other_start_yaw = torch.zeros_like(self.yaw)
    self.hip_start_yaw = torch.zeros(num_envs, 2, device=device)
    self.other_start_fore_aft = torch.zeros_like(self.yaw)
    self.alignment_duration = torch.zeros_like(self.elapsed)
    self.other_airtime_at_start = torch.zeros_like(self.elapsed)

  def reset(self, env_ids=None):
    ids = slice(None) if env_ids is None else env_ids
    self.active[ids] = False
    self.pending[ids] = False
    self.foot[ids] = 0
    self.turn_direction[ids] = 0
    self.position[ids] = 0
    self.yaw[ids] = 0
    self.elapsed[ids] = 0
    self.touchdown_done[ids] = False
    self.touchdown_armed[ids] = False
    self.body_start_yaw[ids] = 0
    self.other_start_yaw[ids] = 0
    self.hip_start_yaw[ids] = 0
    self.other_start_fore_aft[ids] = 0
    self.alignment_duration[ids] = 0
    self.other_airtime_at_start[ids] = 0

  def update(self, previous, command, foot_positions, foot_yaws, foot_contacts, dt,
             command_threshold=0.05, max_turn_lin_speed=0.1,
             min_turn_yaw_rate=0.3, *, body_yaw=None, hip_yaws=None, current_air_time=None,
             smooth_heading=False, heading_speed_limit=3.0,
             minimum_alignment_duration=0.25, smooth_hip_heading=False):
    stationary = (command[:, :2].norm(dim=1) <= command_threshold) & (
      command[:, 2].abs() <= command_threshold
    )
    was_turning = (previous[:, :2].norm(dim=1) <= max_turn_lin_speed) & (
      previous[:, 2].abs() >= min_turn_yaw_rate
    )
    # Positive commanded yaw is left/CCW, negative is right/CW. Select by the
    # pre-stop command, never by load. If that foot is airborne, wait for its
    # landing before capturing the target and enabling any anchored costs.
    self.active &= stationary
    self.pending &= stationary
    transition = stationary & was_turning & ~self.active & ~self.pending
    self.turn_direction[transition] = previous[transition, 2].sign()
    selected = (self.turn_direction < 0).long()  # left=0, right=1
    ids = transition.nonzero().flatten()
    self.foot[ids] = selected[ids]
    self.pending |= transition
    self.touchdown_done[ids] = False
    self.touchdown_armed[ids] = False
    rows = torch.arange(len(self.active), device=self.active.device)
    acquire = self.pending & foot_contacts[rows, self.foot]
    ids = acquire.nonzero().flatten()
    self.position[ids] = foot_positions[ids, self.foot[ids]]
    self.yaw[ids] = foot_yaws[ids, self.foot[ids]]
    self.body_start_yaw[ids] = self.yaw[ids] if body_yaw is None else body_yaw[ids]
    self.other_start_yaw[ids] = foot_yaws[ids, 1 - self.foot[ids]]
    if hip_yaws is not None:
      self.hip_start_yaw[ids] = hip_yaws[ids]
    other_delta = foot_positions[ids, 1 - self.foot[ids]] - self.position[ids]
    self.other_start_fore_aft[ids] = (
      other_delta[:, 0] * self.yaw[ids].cos() + other_delta[:, 1] * self.yaw[ids].sin()
    )
    self.other_airtime_at_start[ids] = (
      0 if current_air_time is None else current_air_time[ids, 1 - self.foot[ids]]
    )
    if smooth_heading:
      if body_yaw is None or current_air_time is None:
        raise ValueError("Smooth turn-stop trajectories require base heading and foot air times")
      if heading_speed_limit <= 0 or minimum_alignment_duration <= 0:
        raise ValueError("Smooth trajectory speed and minimum duration must be positive")
      angle = torch.maximum(
        wrap_angle(self.yaw[ids] - self.body_start_yaw[ids]).abs(),
        wrap_angle(self.yaw[ids] - self.other_start_yaw[ids]).abs(),
      )
      if smooth_hip_heading:
        if hip_yaws is None:
          raise ValueError("Smooth hip headings require hip-yaw link headings")
        hip_angle = wrap_angle(self.yaw[ids, None] - self.hip_start_yaw[ids]).abs().amax(dim=1)
        angle = torch.maximum(angle, hip_angle)
      self.alignment_duration[ids] = (1.875 * angle / heading_speed_limit).clamp_min(
        minimum_alignment_duration
      )
    else:
      self.alignment_duration[ids] = 0
    self.elapsed = torch.where(self.active, self.elapsed + dt, torch.zeros_like(self.elapsed))
    self.elapsed[ids] = 0
    self.touchdown_done[ids] = False
    # A foot already grounded at activation has no new touchdown to judge.
    # Arm the first-contact check only if it is airborne or subsequently lifts.
    self.touchdown_armed[ids] = ~foot_contacts[ids, 1 - self.foot[ids]]
    self.active |= acquire
    self.pending &= ~acquire


class SupportAnchoredVelocityCommand(RefinementVelocityCommand):
  """Capture at zero-command delivery if grounded, otherwise on that foot's landing."""

  def __init__(self, cfg, env):
    super().__init__(cfg, env)
    self.anchor = StopSupportAnchor(self.num_envs, self.device)
    self.foot_body_ids, _ = self.robot.find_bodies(cfg.foot_body_names, preserve_order=True)
    self.hip_body_ids = []
    if cfg.anchor_smooth_hip_heading:
      self.hip_body_ids, _ = self.robot.find_bodies(cfg.hip_body_names, preserve_order=True)
      if len(self.hip_body_ids) != 2:
        raise ValueError("Smooth hip headings require exactly two hip-yaw links")
    sensor = env.scene[cfg.anchor_sensor_name]
    if sensor.cfg.reduce != "netforce" or sensor.cfg.num_slots != 1:
      raise ValueError("Support anchoring requires one net-force slot per foot")
    _, sensor_bodies = self.robot.find_bodies(sensor.cfg.primary.pattern)
    if len(self.foot_body_ids) != 2 or set(sensor_bodies) != set(cfg.foot_body_names):
      raise ValueError("Support anchoring requires exactly the two ankle bodies")
    self.foot_sensor_ids = [sensor_bodies.index(name) for name in cfg.foot_body_names]

  def reset(self, env_ids):
    self.anchor.reset(env_ids)
    return super().reset(env_ids)

  def compute(self, dt):
    previous = self.command.clone()
    super().compute(dt)
    force = self._env.scene[self.cfg.anchor_sensor_name].data.force
    if force is None:
      raise ValueError("Support anchoring requires foot contact force measurements")
    air_time = getattr(self._env.scene[self.cfg.anchor_sensor_name].data, "current_air_time", None)
    if air_time is not None:
      air_time = air_time[:, self.foot_sensor_ids]
    self.anchor.update(
      previous, self.command, self.robot.data.body_link_pos_w[:, self.foot_body_ids],
      heading(self.robot.data.body_link_quat_w[:, self.foot_body_ids]),
      force[:, self.foot_sensor_ids, 2].abs() > self.cfg.anchor_touchdown_load,
      dt,
      self.cfg.anchor_command_threshold, self.cfg.anchor_max_turn_lin_speed,
      self.cfg.anchor_min_turn_yaw_rate,
      body_yaw=heading(self.robot.data.root_link_quat_w),
      hip_yaws=(
        heading(self.robot.data.body_link_quat_w[:, self.hip_body_ids])
        if self.cfg.anchor_smooth_hip_heading else None
      ),
      current_air_time=air_time,
      smooth_heading=self.cfg.anchor_smooth_heading,
      heading_speed_limit=self.cfg.anchor_heading_speed_limit,
      minimum_alignment_duration=self.cfg.anchor_min_alignment_duration,
      smooth_hip_heading=self.cfg.anchor_smooth_hip_heading,
    )


@dataclass(kw_only=True)
class SupportAnchoredVelocityCommandCfg(RefinementVelocityCommandCfg):
  foot_body_names: tuple[str, str] = ("left_ankle_roll_link", "right_ankle_roll_link")
  hip_body_names: tuple[str, str] = ("left_hip_yaw_link", "right_hip_yaw_link")
  anchor_sensor_name: str = "feet_ground_contact"
  anchor_command_threshold: float = 0.05
  anchor_max_turn_lin_speed: float = 0.1
  anchor_min_turn_yaw_rate: float = 0.3
  anchor_min_contact_load: float = 5.0
  anchor_touchdown_load: float = 1.0
  anchor_smooth_heading: bool = False
  anchor_smooth_fore_aft: bool = False
  anchor_smooth_hip_heading: bool = False
  anchor_heading_speed_limit: float = 3.0
  anchor_min_alignment_duration: float = 0.25
  anchor_landing_margin_s: float = 0.15

  def build(self, env):
    return SupportAnchoredVelocityCommand(self, env)


def unanchored_stationary_cost(env, original_func, command_name="twist", **params):
  """Keep old pose costs outside turn-stops; let a pending foot land freely."""
  anchor = env.command_manager.get_term(command_name).anchor
  return original_func(env, command_name=command_name, **params) * ~(anchor.active | anchor.pending)


def support_ready_stationary_velocity_cost(env, original_func, command_name="twist",
                                          activation_delay_s=1.0, **params):
  """Allow the designated foot to land, then start the original velocity grace."""
  term = env.command_manager.get_term(command_name)
  anchor = term.anchor
  time = torch.where(anchor.active, anchor.elapsed, term.stationary_time)
  if getattr(term.cfg, "anchor_smooth_heading", False):
    # Do not freeze the joints/base before the planned alignment can finish.
    delay = torch.where(
      anchor.active,
      alignment_landing_deadline(term, activation_delay_s).clamp_min(activation_delay_s),
      torch.full_like(time, activation_delay_s),
    )
  else:
    delay = activation_delay_s
  ready = ~anchor.pending & (time >= delay)
  return original_func(env, command_name=command_name, activation_delay_s=0.0, **params) * ready


def support_anchor_cost(env, component, command_name="twist", alignment_ramp_s=0.0,
                        foot_yaw_speed_limit=3.0, alignment_tolerance=0.05235987756,
                        pre_touchdown_height=0.04, landing_deadline_s=0.35,
                        reference_gravity_x=0.0, pitch_deadzone_rad=0.0):
  """Independent logged costs, all zero outside an anchored turn-stop.

  Speeds and pose drift stay penalized even when the chosen foot loses contact;
  gating by current contact would let the policy evade the fixed-foot target.
  Alignment defaults to immediate activation to use the remaining swing time.
  """
  term = env.command_manager.get_term(command_name)
  anchor = term.anchor
  robot = env.scene[term.cfg.entity_name]
  data = robot.data
  feet = data.body_link_pos_w[:, term.foot_body_ids]
  yaws = heading(data.body_link_quat_w[:, term.foot_body_ids])
  ids = torch.arange(env.num_envs, device=env.device)
  selected = anchor.foot
  body_target, other_target = alignment_heading_targets(term)
  ramp = (anchor.elapsed / alignment_ramp_s).clamp(0, 1) if alignment_ramp_s > 0 else 1.0
  if component == "position":
    cost = (feet[ids, selected] - anchor.position).square().sum(dim=1)
  elif component == "yaw":
    cost = wrap_angle(yaws[ids, selected] - anchor.yaw).square()
  elif component == "velocity":
    linear = data.body_link_lin_vel_w[:, term.foot_body_ids][ids, selected]
    angular = data.body_link_ang_vel_w[:, term.foot_body_ids][ids, selected]
    cost = linear.square().sum(dim=1) + 0.02 * angular.square().sum(dim=1)
  elif component == "contact":
    force = env.scene[term.cfg.anchor_sensor_name].data.force
    load = force[:, term.foot_sensor_ids, 2].abs()[ids, selected]
    cost = (load <= term.cfg.anchor_min_contact_load).float()
  elif component == "body_heading":
    cost = wrap_angle(heading(data.root_link_quat_w) - body_target).square() * ramp
  elif component == "other_heading":
    cost = wrap_angle(yaws[ids, 1 - selected] - other_target).square() * ramp
  elif component == "hip_heading":
    if not term.cfg.anchor_smooth_hip_heading or len(term.hip_body_ids) != 2:
      raise ValueError("Hip-heading cost requires smooth hip-heading targets")
    hip_yaw = heading(data.body_link_quat_w[:, term.hip_body_ids])
    cost = wrap_angle(hip_yaw - alignment_hip_heading_targets(term)).square().sum(dim=1)
  elif component == "pitch":
    if pitch_deadzone_rad > 0.0:
      pitch = torch.asin(data.projected_gravity_b[:, 0].clamp(-1.0, 1.0))
      reference_pitch = torch.asin(torch.as_tensor(
        reference_gravity_x, device=pitch.device, dtype=pitch.dtype
      ).clamp(-1.0, 1.0))
      cost = (torch.abs(pitch - reference_pitch) - pitch_deadzone_rad).clamp_min(0).square()
    else:
      # Preserve the original pitch-only experiment exactly when no dead zone is requested.
      cost = (data.projected_gravity_b[:, 0] - reference_gravity_x).square()
  elif component == "fore_aft":
    delta = feet[ids, 1 - selected] - anchor.position
    forward_error = delta[:, 0] * anchor.yaw.cos() + delta[:, 1] * anchor.yaw.sin()
    if getattr(term.cfg, "anchor_smooth_fore_aft", False):
      progress = quintic_progress(anchor.elapsed, anchor.alignment_duration)
      target = anchor.other_start_fore_aft * (1.0 - progress)
      cost = (forward_error - target).square()
    else:
      cost = forward_error.square() * ramp
  elif component == "yaw_speed":
    yaw_speed = data.body_link_ang_vel_w[:, term.foot_body_ids, 2]
    cost = (yaw_speed.abs() - foot_yaw_speed_limit).clamp_min(0).square().sum(dim=1)
  elif component in ("pre_touchdown", "landing_overdue"):
    force = env.scene[term.cfg.anchor_sensor_name].data.force
    other_load = force[:, term.foot_sensor_ids, 2].abs()[ids, 1 - selected]
    airborne = other_load <= term.cfg.anchor_touchdown_load
    if component == "landing_overdue":
      # Discourage hovering indefinitely to avoid the one-shot landing cost.
      deadline = alignment_landing_deadline(term, landing_deadline_s)
      cost = (anchor.elapsed - deadline).clamp_min(0) * airborne * ~anchor.touchdown_done
    else:
      errors = torch.stack((
        wrap_angle(yaws[ids, selected] - anchor.yaw),
        wrap_angle(heading(data.root_link_quat_w) - body_target),
        wrap_angle(yaws[ids, 1 - selected] - other_target),
      ), dim=1)
      excess = (errors.abs() - alignment_tolerance).clamp_min(0).square().sum(dim=1)
      relative_height = feet[ids, 1 - selected, 2] - anchor.position[:, 2]
      descending = (-data.body_link_lin_vel_w[:, term.foot_body_ids][ids, 1 - selected, 2]).clamp_min(0)
      # Additional shaping before contact, strongest during low-foot descent.
      cost = excess * (1 + 5 * descending) * airborne * (relative_height <= pre_touchdown_height) * ~anchor.touchdown_done
  else:
    raise ValueError(f"Unknown support-anchor cost: {component}")
  return cost * anchor.active


def support_anchor_touchdown_cost(env, command_name="twist", alignment_tolerance=0.05235987756):
  """Charge first detected other-foot contact once; later alignment cannot erase it.

  Called once per control-step reward computation, before command.compute().
  Contact already present at anchor activation is not a future touchdown: only
  check a foot airborne at activation or subsequently observed to lift off.
  Physics contact shorter than a control interval can be missed; this is a
  sampled soft objective, not a contact constraint.
  """
  term = env.command_manager.get_term(command_name)
  anchor = term.anchor
  data = env.scene[term.cfg.entity_name].data
  ids = torch.arange(env.num_envs, device=env.device)
  foot_yaw = heading(data.body_link_quat_w[:, term.foot_body_ids])
  loads = env.scene[term.cfg.anchor_sensor_name].data.force[:, term.foot_sensor_ids, 2].abs()
  contact = loads[ids, 1 - anchor.foot] > term.cfg.anchor_touchdown_load
  anchor.touchdown_armed |= anchor.active & ~contact
  event = anchor.active & anchor.touchdown_armed & ~anchor.touchdown_done & contact
  errors = torch.stack((
    wrap_angle(foot_yaw[ids, anchor.foot] - anchor.yaw),
    wrap_angle(heading(data.root_link_quat_w) - anchor.yaw),
    wrap_angle(foot_yaw[ids, 1 - anchor.foot] - anchor.yaw),
  ), dim=1)
  excess = (errors.abs() - alignment_tolerance).clamp_min(0)
  # Binary violation plus smooth angle excess; tolerance applies to all three.
  cost = (excess > 0).any(dim=1).float() + excess.square().sum(dim=1)
  anchor.touchdown_done |= event
  return cost * event


def continuous_stop_yaw_cost(env, asset_cfg, component, command_name="twist"):
  """Yaw posture costs active for the complete pending/anchored stop.

  Unlike the one-shot touchdown cost, these terms also cover a stop that starts
  in double support and therefore never produces another touchdown event.
  """
  term = env.command_manager.get_term(command_name)
  mask = term.anchor.pending | term.anchor.active
  robot = env.scene[asset_cfg.name]
  if component == "hip_yaw":
    cost = robot.data.joint_pos[:, asset_cfg.joint_ids].square().sum(dim=1)
  elif component == "foot_yaw_alignment":
    foot_yaw = heading(robot.data.body_link_quat_w[:, asset_cfg.body_ids])
    cost = wrap_angle(foot_yaw[:, 0] - foot_yaw[:, 1]).square()
  else:
    raise ValueError(f"Unknown continuous stop yaw cost: {component}")
  return cost * mask


SupportAnchorRefinement = Literal[
  "baseline", "pitch", "pitch-pos10-deadzone10", "smooth", "both", "both-reference",
  "pitch-pos10-deadzone10-smooth-no-turn-push",
  "pitch-pos10-deadzone10-smooth-no-turn-push-refpose-immediate",
  "pitch-pos10-deadzone10-smooth-no-turn-push-refpose-immediate-continuous-yaw",
  "pitch-pos10-deadzone10-smooth-no-turn-push-hip-yaw-smooth",
]


def configure_support_anchor_training(cfg, refinement: SupportAnchorRefinement = "baseline"):
  """Start from the user's turnstop10/hip-yaw-zero baseline, not yaw5 trials."""
  full_recipe = "pitch-pos10-deadzone10-smooth-no-turn-push"
  immediate_recipe = full_recipe + "-refpose-immediate"
  continuous_yaw_recipe = immediate_recipe + "-continuous-yaw"
  hip_yaw_smooth_recipe = full_recipe + "-hip-yaw-smooth"
  if refinement in (full_recipe, immediate_recipe, continuous_yaw_recipe, hip_yaw_smooth_recipe):
    configure_support_anchor_training(cfg, "pitch-pos10-deadzone10")
    cfg.commands["twist"].anchor_smooth_heading = True
    cfg.commands["twist"].anchor_smooth_fore_aft = True
    cfg.rewards["feet_air_time_excess"].params["stop_alignment_air_time"] = True
    cfg.events["push_robot"].params["exclude_turn_env"] = True
    cfg.rewards["stop_anchor_fore_aft"].weight = -20.0
    # The archived recipe waits one second. The two new ablations differ only
    # in immediate reference activation and the optional continuous yaw terms.
    add_stationary_reference_pose(
      cfg, activation_delay_s=(0.0 if refinement in (immediate_recipe, continuous_yaw_recipe) else 1.0),
    )
    if refinement == hip_yaw_smooth_recipe:
      cfg.commands["twist"].anchor_smooth_hip_heading = True
      cfg.rewards["stop_anchor_hip_heading"] = RewardTermCfg(
        func=support_anchor_cost, weight=-5.0,
        params={"component": "hip_heading", "command_name": "twist"},
      )
    if refinement == continuous_yaw_recipe:
      cfg.rewards["stop_continuous_hip_yaw_zero"] = RewardTermCfg(
        func=continuous_stop_yaw_cost, weight=-1.0,
        params={
          "asset_cfg": SceneEntityCfg(
            "robot", joint_names=("left_hip_yaw_joint", "right_hip_yaw_joint"),
            preserve_order=True,
          ),
          "component": "hip_yaw", "command_name": "twist",
        },
      )
      cfg.rewards["stop_continuous_foot_yaw_alignment"] = RewardTermCfg(
        func=continuous_stop_yaw_cost, weight=-5.0,
        params={
          "asset_cfg": SceneEntityCfg(
            "robot", body_names=("left_ankle_roll_link", "right_ankle_roll_link"),
            preserve_order=True,
          ),
          "component": "foot_yaw_alignment", "command_name": "twist",
        },
      )
    return
  if refinement not in (
    "baseline", "pitch", "pitch-pos10-deadzone10", "smooth", "both", "both-reference"
  ):
    raise ValueError(f"Unknown support-anchor refinement: {refinement}")
  configure_stationary_pose_experiment(cfg, "hip-yaw-zero")
  original = cfg.commands["twist"]
  if type(original) is not RefinementVelocityCommandCfg:
    raise ValueError("Support anchoring requires the original refinement command config")
  cfg.commands["twist"] = SupportAnchoredVelocityCommandCfg(
    **{field.name: deepcopy(getattr(original, field.name)) for field in fields(original)}
  )
  # Existing targets are symmetric or use the changing base frame. Replace
  # those only during anchored stops; preserve them for all other standing.
  for name in ("stationary_foot_yaw_alignment", "stationary_hip_yaw_zero",
               "stationary_foot_fore_aft_distance"):
    reward = cfg.rewards[name]
    reward.params["original_func"] = reward.func
    reward.func = unanchored_stationary_cost
  for name in ("stationary_joint_velocity", "stationary_base_velocity"):
    reward = cfg.rewards[name]
    reward.params["original_func"] = reward.func
    reward.func = support_ready_stationary_velocity_cost
  weights = {
    "position": -2000.0, "yaw": -20.0, "velocity": -2.0, "contact": -2.0,
    "body_heading": -10.0, "other_heading": -5.0, "fore_aft": -10.0,
    "yaw_speed": -0.1, "pre_touchdown": -10.0, "landing_overdue": -10.0,
  }
  if refinement == "pitch-pos10-deadzone10":
    weights["position"] = -10.0
  for component, weight in weights.items():
    cfg.rewards[f"stop_anchor_{component}"] = RewardTermCfg(
      func=support_anchor_cost, weight=weight,
      params={"component": component, "command_name": "twist",
              "alignment_ramp_s": 0.0, "foot_yaw_speed_limit": 3.0,
              "alignment_tolerance": 0.05235987756,
              "pre_touchdown_height": 0.04, "landing_deadline_s": 0.35},
    )
  cfg.rewards["stop_anchor_touchdown"] = RewardTermCfg(
    func=support_anchor_touchdown_cost, weight=-20.0,
    params={"command_name": "twist", "alignment_tolerance": 0.05235987756},
  )
  if refinement in ("pitch", "pitch-pos10-deadzone10", "both", "both-reference"):
    import json
    from pathlib import Path
    reference = json.loads((Path(__file__).resolve().parents[3] /
                            "assets/robots/luvbotic_l0/standing_reference.json").read_text())
    cfg.rewards["stop_anchor_pitch"] = RewardTermCfg(
      func=support_anchor_cost, weight=-10.0,
      params={"component": "pitch", "command_name": "twist",
              "reference_gravity_x": reference["reference_projected_gravity"][0],
              "pitch_deadzone_rad": (
                0.17453292519943295 if refinement == "pitch-pos10-deadzone10" else 0.0
              )},
    )
  if refinement in ("smooth", "both", "both-reference"):
    cfg.commands["twist"].anchor_smooth_heading = True
    cfg.rewards["feet_air_time_excess"].params["stop_alignment_air_time"] = True
  if refinement == "both-reference":
    add_stationary_reference_pose(cfg)
