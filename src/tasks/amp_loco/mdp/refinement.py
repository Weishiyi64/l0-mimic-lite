"""Focused turning and stop/go training for L0 flat locomotion."""
from dataclasses import dataclass
import json
from pathlib import Path

import torch

from mjlab.envs.mdp import push_by_setting_velocity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.manager_base import ManagerTermBase
from .commands import IndependentUniformVelocityCommand, IndependentUniformVelocityCommandCfg
from .events import reset_robot_mixed


STATIONARY_POSE_DELAY_S = 0.5


class RefinementVelocityCommand(IndependentUniformVelocityCommand):
  """Fixed, disjoint environment groups; stop/go commands change as hard steps."""

  def __init__(self, cfg, env):
    if cfg.heading_command or cfg.init_velocity_prob != 0.0:
      raise ValueError("Refinement requires direct yaw commands and no velocity injection")
    fractions = (cfg.turn_fraction, cfg.transition_fraction, cfg.turn_stop_fraction)
    if min(fractions) < 0 or sum(fractions) > 1:
      raise ValueError("Specialist fractions must be nonnegative and sum to at most one")
    super().__init__(cfg, env)
    ids = torch.arange(self.num_envs, device=self.device)
    n_turn = round(self.num_envs * cfg.turn_fraction)
    n_transition = round(self.num_envs * cfg.transition_fraction)
    n_turn_stop = round(self.num_envs * cfg.turn_stop_fraction)
    self.turn_env = ids < n_turn
    self.transition_env = (ids >= n_turn) & (ids < n_turn + n_transition)
    self.turn_stop_env = (
      (ids >= n_turn + n_transition)
      & (ids < n_turn + n_transition + n_turn_stop)
    )
    self.moving_phase = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
    self.stationary_time = torch.zeros(self.num_envs, device=self.device)

  def reset(self, env_ids):
    # Every transition episode starts with a genuine stationary dwell.
    self.moving_phase[env_ids] = True
    self.stationary_time[env_ids] = 0.0
    return super().reset(env_ids)

  def compute(self, dt: float) -> None:
    super().compute(dt)
    # Only a genuine zero-command dwell advances the one-second pose grace period.
    stationary = (self.vel_command_b[:, :2].norm(dim=1) <= 1.0e-6) & (
      self.vel_command_b[:, 2].abs() <= 1.0e-6
    )
    self.stationary_time = torch.where(
      stationary, self.stationary_time + dt, torch.zeros_like(self.stationary_time)
    )

  def _resample_linear(self, env_ids):
    regular = env_ids[~(
      self.turn_env[env_ids] | self.transition_env[env_ids] | self.turn_stop_env[env_ids]
    )]
    super()._resample_linear(regular)
    turn = env_ids[self.turn_env[env_ids]]
    self.vel_command_b[turn, :2] = 0.0
    self.is_standing_env[turn] = False
    self.linear_time_left[turn] = self.cfg.resampling_time_range[1]
    turn_stop = env_ids[self.turn_stop_env[env_ids]]
    self.vel_command_b[turn_stop, :2] = 0.0
    self.linear_time_left[turn_stop] = self.cfg.resampling_time_range[1]

    ids = env_ids[self.transition_env[env_ids]]
    self.moving_phase[ids] = ~self.moving_phase[ids]
    moving = self.moving_phase[ids]
    r = torch.rand(len(ids), device=self.device)
    forward = torch.rand(len(ids), device=self.device) < 0.5
    speed = torch.where(
      forward,
      self.cfg.forward_speed_range[0] + r * (self.cfg.forward_speed_range[1] - self.cfg.forward_speed_range[0]),
      -(self.cfg.backward_speed_range[0] + r * (self.cfg.backward_speed_range[1] - self.cfg.backward_speed_range[0])),
    )
    self.vel_command_b[ids, :] = 0.0
    self.vel_command_b[ids, 0] = speed * moving
    self.is_standing_env[ids] = ~moving
    self.linear_time_left[ids] = torch.empty(len(ids), device=self.device).uniform_(*self.cfg.transition_dwell_range)

  def _resample_angular(self, env_ids):
    regular = env_ids[~(
      self.turn_env[env_ids] | self.transition_env[env_ids] | self.turn_stop_env[env_ids]
    )]
    super()._resample_angular(regular)
    turn = env_ids[self.turn_env[env_ids]]
    magnitude = torch.empty(len(turn), device=self.device).uniform_(*self.cfg.turn_rate_range)
    sign = torch.where(torch.rand(len(turn), device=self.device) < 0.5, -1.0, 1.0)
    self.vel_command_b[turn, 2] = magnitude * sign
    self.angular_time_left[turn] = torch.empty(len(turn), device=self.device).uniform_(*self.cfg.resampling_time_range)
    ids = env_ids[self.transition_env[env_ids]]
    self.vel_command_b[ids, 2] = 0.0
    self.angular_time_left[ids] = self.cfg.resampling_time_range[1]
    ids = env_ids[self.turn_stop_env[env_ids]]
    self.moving_phase[ids] = ~self.moving_phase[ids]
    moving = self.moving_phase[ids]
    magnitude = torch.empty(len(ids), device=self.device).uniform_(*self.cfg.turn_stop_rate_range)
    sign = torch.where(torch.rand(len(ids), device=self.device) < 0.5, -1.0, 1.0)
    self.vel_command_b[ids, :2] = 0.0
    self.vel_command_b[ids, 2] = magnitude * sign * moving
    self.is_standing_env[ids] = ~moving
    self.angular_time_left[ids] = torch.empty(len(ids), device=self.device).uniform_(
      *self.cfg.turn_stop_dwell_range
    )


@dataclass(kw_only=True)
class RefinementVelocityCommandCfg(IndependentUniformVelocityCommandCfg):
  turn_fraction: float = 0.1
  transition_fraction: float = 0.1
  turn_stop_fraction: float = 0.0
  turn_rate_range: tuple[float, float] = (0.6, 3.14)
  turn_stop_rate_range: tuple[float, float] = (0.4, 3.14)
  turn_stop_dwell_range: tuple[float, float] = (0.2, 5.0)
  transition_dwell_range: tuple[float, float] = (1.5, 3.0)
  forward_speed_range: tuple[float, float] = (0.6, 1.6)
  backward_speed_range: tuple[float, float] = (0.6, 1.0)

  def build(self, env):
    return RefinementVelocityCommand(self, env)


class PhaseBalancedTurnStopVelocityCommand(RefinementVelocityCommand):
  """Oversample fast turn-stops and deliver zero at balanced contact phases.

  The stop request is delayed until one of three uniformly sampled phases is
  observed: double support, left support/right swing, or right support/left
  swing. A short timeout prevents a pathological gait from turning forever.
  This is command sampling only; it does not latch a foot or create a target.
  """

  cfg: "PhaseBalancedTurnStopVelocityCommandCfg"

  def __init__(self, cfg, env):
    super().__init__(cfg, env)
    self.stop_pending = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
    self.stop_phase = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
    self.stop_wait = torch.zeros(self.num_envs, device=self.device)
    self.just_stopped = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
    self.stop_airborne = torch.zeros(
      self.num_envs, 2, dtype=torch.bool, device=self.device
    )
    # Keep the turn-specialist event above for archived recipes.  These two
    # tensors cover every nonzero-command -> zero-command edge, including
    # forward/backward transition environments and ordinary sampled commands.
    self.motion_just_stopped = torch.zeros_like(self.just_stopped)
    self.motion_stop_airborne = torch.zeros_like(self.stop_airborne)
    self.feet_sensor = env.scene[cfg.phase_sensor_name]
    data = self.feet_sensor.data
    if data.current_contact_time is None or data.current_air_time is None:
      raise ValueError(
        f"Phase-balanced turn-stop sensor '{cfg.phase_sensor_name}' must track air time"
      )
    if data.current_contact_time.shape[1] != 2:
      raise ValueError("Phase-balanced turn-stop training requires exactly two feet")

  def reset(self, env_ids):
    self.stop_pending[env_ids] = False
    self.stop_phase[env_ids] = 0
    self.stop_wait[env_ids] = 0.0
    self.just_stopped[env_ids] = False
    self.stop_airborne[env_ids] = False
    self.motion_just_stopped[env_ids] = False
    self.motion_stop_airborne[env_ids] = False
    return super().reset(env_ids)

  def compute(self, dt: float) -> None:
    previous_command = self.vel_command_b.clone()
    self.just_stopped[:] = False
    self.motion_just_stopped[:] = False
    super().compute(dt)
    threshold = 0.05
    previous_moving = torch.linalg.vector_norm(previous_command, dim=1) > threshold
    stationary = torch.linalg.vector_norm(self.vel_command_b, dim=1) <= threshold
    event = previous_moving & stationary
    self.motion_just_stopped[event] = True
    self.motion_stop_airborne[event] = (
      self.feet_sensor.data.current_air_time[event] > 0.0
    )

  def _sample_turn_rate(self, env_ids):
    high = torch.rand(len(env_ids), device=self.device) < self.cfg.high_risk_fraction
    magnitude = torch.empty(len(env_ids), device=self.device)
    if high.any():
      magnitude[high] = magnitude[high].uniform_(*self.cfg.high_risk_rate_range)
    if (~high).any():
      magnitude[~high] = magnitude[~high].uniform_(*self.cfg.low_risk_rate_range)
    sign = torch.where(torch.rand(len(env_ids), device=self.device) < 0.5, -1.0, 1.0)
    return magnitude * sign

  def _phase_ready(self, env_ids):
    contact = self.feet_sensor.data.current_contact_time[env_ids] > 0.0
    target = self.stop_phase[env_ids]
    return (
      ((target == 0) & contact[:, 0] & contact[:, 1])
      | ((target == 1) & contact[:, 0] & ~contact[:, 1])
      | ((target == 2) & ~contact[:, 0] & contact[:, 1])
    )

  def _deliver_stop(self, env_ids, *, mark_event=True):
    if len(env_ids) == 0:
      return
    self.moving_phase[env_ids] = False
    self.stop_pending[env_ids] = False
    self.stop_wait[env_ids] = 0.0
    self.vel_command_b[env_ids, :2] = 0.0
    self.vel_command_b[env_ids, 2] = 0.0
    self.is_standing_env[env_ids] = True
    self.angular_time_left[env_ids] = torch.empty(
      len(env_ids), device=self.device
    ).uniform_(*self.cfg.turn_stop_dwell_range)
    self.stop_airborne[env_ids] = (
      self.feet_sensor.data.current_air_time[env_ids] > 0.0
    )
    self.just_stopped[env_ids] = mark_event

  def _resample_angular(self, env_ids):
    targeted = env_ids[self.turn_stop_env[env_ids]]
    regular = env_ids[~self.turn_stop_env[env_ids]]
    if len(regular):
      super()._resample_angular(regular)
    if len(targeted) == 0:
      return

    # A reset starts the specialist group in a genuine stationary dwell.
    initial = targeted[self.command_counter[targeted] == 0]
    self._deliver_stop(initial, mark_event=False)
    targeted = targeted[self.command_counter[targeted] != 0]
    if len(targeted) == 0:
      return

    stationary = targeted[~self.moving_phase[targeted]]
    if len(stationary):
      self.moving_phase[stationary] = True
      self.stop_pending[stationary] = False
      self.vel_command_b[stationary, :2] = 0.0
      self.vel_command_b[stationary, 2] = self._sample_turn_rate(stationary)
      self.is_standing_env[stationary] = False
      self.angular_time_left[stationary] = torch.empty(
        len(stationary), device=self.device
      ).uniform_(*self.cfg.turn_stop_dwell_range)

    moving = targeted[self.moving_phase[targeted]]
    moving = moving[~torch.isin(moving, stationary)] if len(stationary) else moving
    if len(moving) == 0:
      return
    new_request = moving[~self.stop_pending[moving]]
    if len(new_request):
      self.stop_pending[new_request] = True
      self.stop_phase[new_request] = torch.randint(
        0, 3, (len(new_request),), device=self.device
      )
      self.stop_wait[new_request] = 0.0
    pending = moving[self.stop_pending[moving]]
    self.stop_wait[pending] += self._env.step_dt
    ready = self._phase_ready(pending) | (
      self.stop_wait[pending] >= self.cfg.phase_wait_timeout_s
    )
    self._deliver_stop(pending[ready])
    waiting = pending[~ready]
    self.angular_time_left[waiting] = self._env.step_dt


@dataclass(kw_only=True)
class PhaseBalancedTurnStopVelocityCommandCfg(RefinementVelocityCommandCfg):
  """Configuration for high-risk, phase-balanced hard turn-stops."""

  high_risk_fraction: float = 0.75
  high_risk_rate_range: tuple[float, float] = (2.0, 3.14)
  low_risk_rate_range: tuple[float, float] = (0.4, 2.0)
  phase_sensor_name: str = "feet_ground_contact"
  phase_wait_timeout_s: float = 0.5

  def build(self, env):
    if not 0.0 <= self.high_risk_fraction <= 1.0:
      raise ValueError("high_risk_fraction must be in [0, 1]")
    if self.phase_wait_timeout_s <= 0.0:
      raise ValueError("phase_wait_timeout_s must be positive")
    return PhaseBalancedTurnStopVelocityCommand(self, env)


def reset_refinement_robot(env, env_ids, **kwargs):
  """Keep mixed resets for ordinary tasks; start stop/go episodes at rest."""
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  term = env.command_manager.get_term("twist")
  transition_mask = term.transition_env | term.turn_stop_env
  regular = env_ids[~transition_mask[env_ids]]
  transition = env_ids[transition_mask[env_ids]]
  reset_robot_mixed(env, regular, **kwargs)
  reset_robot_mixed(env, transition, **{**kwargs, "default_ratio": 1.0})


def push_refinement_robot(env, env_ids, **kwargs):
  """Reserve stop/go environments for unassisted command transitions."""
  term = env.command_manager.get_term("twist")
  ids = env_ids[~(term.transition_env[env_ids] | term.turn_stop_env[env_ids])]
  if len(ids):
    push_by_setting_velocity(env, ids, **kwargs)


def _stationary_command_mask(env, command_name: str, command_threshold: float) -> torch.Tensor:
  """Select environments whose linear and yaw-rate commands are both zero-like."""
  command = env.command_manager.get_command(command_name)
  return (torch.linalg.vector_norm(command[:, :2], dim=1) <= command_threshold) & (
    command[:, 2].abs() <= command_threshold
  )


def _stationary_pose_mask(
  env, command_name: str, command_threshold: float, activation_delay_s: float,
) -> torch.Tensor:
  stationary = _stationary_command_mask(env, command_name, command_threshold)
  if activation_delay_s <= 0.0:
    return stationary
  command_term = env.command_manager.get_term(command_name)
  return stationary & (command_term.stationary_time >= activation_delay_s)


class StationaryReferencePosePenalty(ManagerTermBase):
  """Squared deviation from measured physical stance, independent of world yaw/xy.

  Targets are cached on the simulation device once; values also live in the
  reward config so each training run records its complete reference pose.
  """

  def __init__(self, cfg, env):
    super().__init__(env)
    self.joint_target = torch.tensor(cfg.params["reference_joint_pos"], device=env.device)
    self.joint_weights = torch.tensor(cfg.params["joint_weights"], device=env.device)
    if self.joint_weights.shape != self.joint_target.shape or not (self.joint_weights > 0).all():
      raise ValueError("Joint weights must be positive and match the reference pose")
    self.gravity_target = torch.tensor(cfg.params["reference_projected_gravity"], device=env.device)

  def __call__(
    self, env, asset_cfg: SceneEntityCfg,
    reference_joint_pos: tuple[float, ...],
    reference_projected_gravity: tuple[float, ...],
    reference_base_height: float,
    joint_weights: tuple[float, ...],
    command_name: str = "twist",
    command_threshold: float = 0.05,
    activation_delay_s: float = STATIONARY_POSE_DELAY_S,
    orientation_weight: float = 1.0,
    height_weight: float = 1.0,
  ) -> torch.Tensor:
    robot = env.scene[asset_cfg.name]
    # Use physical angles, not the randomized encoder observations.
    joints = robot.data.joint_pos[:, asset_cfg.joint_ids]
    joint_error = ((joints - self.joint_target).square() * self.joint_weights).sum(dim=1)
    tilt_error = (robot.data.projected_gravity_b - self.gravity_target).square().sum(dim=1)
    height = robot.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
    penalty = joint_error + orientation_weight * tilt_error + height_weight * (
      height - reference_base_height
    ).square()
    return penalty * _stationary_pose_mask(
      env, command_name, command_threshold, activation_delay_s
    )


def speed_scaled_feet_air_time_excess(
  env,
  sensor_name: str,
  command_name: str = "twist",
  speed_range: tuple[float, float] = (0.8, 1.6),
  max_air_time: float = 0.22,
  fast_max_air_time: float = 0.18,
) -> torch.Tensor:
  """Penalize excess air time with a threshold that tightens at forward speed."""
  speed_low, speed_high = speed_range
  if speed_high <= speed_low:
    raise ValueError("speed_range upper bound must exceed its lower bound")
  command_vx = env.command_manager.get_command(command_name)[:, 0]
  alpha = torch.clamp((command_vx - speed_low) / (speed_high - speed_low), 0.0, 1.0)
  threshold = max_air_time + alpha * (fast_max_air_time - max_air_time)
  current_air_time = env.scene[sensor_name].data.current_air_time
  if current_air_time is None:
    raise RuntimeError(f"Sensor '{sensor_name}' must track air time")
  return torch.sum(torch.relu(current_air_time - threshold.unsqueeze(1)), dim=1)


def _heading_wxyz(quaternion):
  w, x, y, z = quaternion.unbind(dim=-1)
  return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y.square() + z.square()))


class TurnStopLandingEventPenalty:
  """Shape the first post-stop landing and penalize corrective stomps.

  This term has no latched pose or support-foot target. It evaluates each
  actual touchdown against the current base heading. The number of feet that
  were airborne when zero was delivered defines how many landings are
  unavoidable; further touchdown events within the window are corrective
  stomps and receive an additional event cost.
  """

  def __init__(self, cfg, env):
    del cfg
    self.num_envs = env.num_envs
    self.device = env.device
    robot = env.scene["robot"]
    self.foot_body_ids, names = robot.find_bodies(
      ("left_ankle_roll_link", "right_ankle_roll_link"), preserve_order=True,
    )
    if names != ["left_ankle_roll_link", "right_ankle_roll_link"]:
      raise ValueError("Turn-stop landing reward requires ordered left/right ankle bodies")
    self.active = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
    self.elapsed = torch.zeros(self.num_envs, device=self.device)
    self.allowed_landings = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
    self.landing_count = torch.zeros_like(self.allowed_landings)

  def reset(self, env_ids=None):
    ids = slice(None) if env_ids is None else env_ids
    self.active[ids] = False
    self.elapsed[ids] = 0.0
    self.allowed_landings[ids] = 0
    self.landing_count[ids] = 0

  def __call__(
    self,
    env,
    command_name="twist",
    sensor_name="feet_ground_contact",
    event_window_s=0.6,
    pre_touchdown_window_s=0.35,
    yaw_tolerance_rad=0.0872664626,
    touchdown_yaw_weight=10.0,
    pre_touchdown_yaw_weight=2.0,
    touchdown_yaw_speed_weight=0.1,
    touchdown_vertical_speed_weight=0.5,
    extra_touchdown_weight=2.0,
    stop_event_attr="just_stopped",
    stop_airborne_attr="stop_airborne",
    fore_aft_tolerance_m=0.0,
    touchdown_fore_aft_weight=0.0,
    pre_touchdown_fore_aft_weight=0.0,
    allow_double_support_correction=False,
  ):
    term = env.command_manager.get_term(command_name)
    sensor = env.scene[sensor_name]
    data = sensor.data
    if data.current_air_time is None:
      raise RuntimeError(f"Sensor '{sensor_name}' must track air time")
    new_stop = getattr(term, stop_event_attr)
    self.active[new_stop] = True
    self.elapsed[new_stop] = 0.0

    command = env.command_manager.get_command(command_name)
    stationary = torch.linalg.vector_norm(command, dim=1) <= 0.05
    active = self.active & stationary & (self.elapsed <= event_window_s)
    first_contact = sensor.compute_first_contact(env.step_dt) & active.unsqueeze(1)

    robot = env.scene["robot"]
    foot_yaw = _heading_wxyz(robot.data.body_link_quat_w[:, self.foot_body_ids])
    base_yaw = _heading_wxyz(robot.data.root_link_quat_w)
    yaw_error = torch.atan2(
      torch.sin(foot_yaw - base_yaw.unsqueeze(1)),
      torch.cos(foot_yaw - base_yaw.unsqueeze(1)),
    )
    yaw_excess = (yaw_error.abs() - yaw_tolerance_rad).clamp_min(0.0)

    fore_aft_enabled = (
      touchdown_fore_aft_weight != 0.0
      or pre_touchdown_fore_aft_weight != 0.0
      or allow_double_support_correction
    )
    if fore_aft_enabled:
      foot_delta_w = (
        robot.data.body_link_pos_w[:, self.foot_body_ids[1]]
        - robot.data.body_link_pos_w[:, self.foot_body_ids[0]]
      )
      base_forward_w = torch.stack((torch.cos(base_yaw), torch.sin(base_yaw)), dim=1)
      fore_aft_error = torch.sum(foot_delta_w[:, :2] * base_forward_w, dim=1).abs()
      fore_aft_excess = (fore_aft_error - fore_aft_tolerance_m).clamp_min(0.0)
    else:
      fore_aft_excess = torch.zeros_like(base_yaw)

    if new_stop.any():
      stop_airborne = getattr(term, stop_airborne_attr)[new_stop]
      allowed = stop_airborne.sum(dim=1)
      if allow_double_support_correction:
        needs_correction = (allowed == 0) & (fore_aft_excess[new_stop] > 0.0)
        allowed = allowed + needs_correction.long()
      self.allowed_landings[new_stop] = allowed
      self.landing_count[new_stop] = 0

    event = first_contact.float()
    cost = touchdown_yaw_weight * (yaw_excess.square() * event).sum(dim=1)
    airborne = (data.current_air_time > 0.0) & active.unsqueeze(1) & (
      self.elapsed.unsqueeze(1) <= pre_touchdown_window_s
    )
    cost += pre_touchdown_yaw_weight * (yaw_excess.square() * airborne).sum(dim=1)
    cost += touchdown_fore_aft_weight * (
      fore_aft_excess.square().unsqueeze(1) * event
    ).sum(dim=1)
    cost += pre_touchdown_fore_aft_weight * (
      fore_aft_excess.square().unsqueeze(1) * airborne
    ).sum(dim=1)

    angular_z = robot.data.body_link_ang_vel_w[:, self.foot_body_ids, 2]
    vertical_speed = robot.data.body_link_lin_vel_w[:, self.foot_body_ids, 2]
    cost += touchdown_yaw_speed_weight * (angular_z.square() * event).sum(dim=1)
    cost += touchdown_vertical_speed_weight * (
      (-vertical_speed).clamp_min(0.0).square() * event
    ).sum(dim=1)

    old_count = self.landing_count.clone()
    self.landing_count += first_contact.sum(dim=1)
    old_extra = (old_count - self.allowed_landings).clamp_min(0)
    new_extra = (self.landing_count - self.allowed_landings).clamp_min(0)
    cost += extra_touchdown_weight * (new_extra - old_extra).float()

    self.elapsed[active] += env.step_dt
    self.active &= stationary & (self.elapsed <= event_window_s)
    return cost


def configure_high_risk_phase_touchdown_training(
  cfg, *, extra_touchdown_weight: float = 2.0,
) -> None:
  """Add targeted turn-stop sampling and landing-event shaping, without anchors."""
  from copy import deepcopy
  from dataclasses import fields
  from mjlab.managers.reward_manager import RewardTermCfg

  if not 0.0 <= extra_touchdown_weight < float("inf"):
    raise ValueError("Extra touchdown weight must be finite and nonnegative")

  original = cfg.commands["twist"]
  if type(original) is not RefinementVelocityCommandCfg:
    raise ValueError("Targeted turn-stop training requires the baseline refinement command")
  overrides = {"turn_fraction", "transition_fraction", "turn_stop_fraction"}
  cfg.commands["twist"] = PhaseBalancedTurnStopVelocityCommandCfg(
    **{
      field.name: deepcopy(getattr(original, field.name))
      for field in fields(original) if field.name not in overrides
    },
    turn_fraction=0.1,
    transition_fraction=0.1,
    turn_stop_fraction=0.3,
    high_risk_fraction=0.75,
    high_risk_rate_range=(2.0, 3.14),
    low_risk_rate_range=(0.4, 2.0),
    phase_wait_timeout_s=0.5,
  )
  cfg.rewards["turn_stop_landing_event"] = RewardTermCfg(
    func=TurnStopLandingEventPenalty,
    weight=-1.0,
    params={
      "command_name": "twist",
      "sensor_name": "feet_ground_contact",
      "event_window_s": 0.6,
      "pre_touchdown_window_s": 0.35,
      "yaw_tolerance_rad": 0.0872664626,
      "touchdown_yaw_weight": 10.0,
      "pre_touchdown_yaw_weight": 2.0,
      "touchdown_yaw_speed_weight": 0.1,
      "touchdown_vertical_speed_weight": 0.5,
      "extra_touchdown_weight": float(extra_touchdown_weight),
    },
  )


def configure_universal_stop_touchdown_training(
  cfg, *, extra_touchdown_weight: float = 2.0,
) -> None:
  """Apply the archived turn-stop recipe and add fore/aft shaping to every stop."""
  configure_high_risk_phase_touchdown_training(
    cfg, extra_touchdown_weight=extra_touchdown_weight,
  )
  reward = cfg.rewards["turn_stop_landing_event"]
  reward.params.update({
    "stop_event_attr": "motion_just_stopped",
    "stop_airborne_attr": "motion_stop_airborne",
    "fore_aft_tolerance_m": 0.008,
    "touchdown_fore_aft_weight": 10.0,
    "pre_touchdown_fore_aft_weight": 2.0,
    "allow_double_support_correction": True,
  })


def configure_specialist_training(cfg, play=False):
  """Add specialist groups and contact-weighted foot pitch to the flat task."""
  from copy import deepcopy
  from dataclasses import fields
  from mjlab.managers.reward_manager import RewardTermCfg
  from .rewards import ankle_roll_link_world_pitch

  original = cfg.commands["twist"]
  cfg.commands["twist"] = RefinementVelocityCommandCfg(
    **{f.name: deepcopy(getattr(original, f.name)) for f in fields(original)},
    turn_fraction=0.0 if play else 0.1,
    transition_fraction=0.0 if play else 0.1,
    turn_stop_fraction=0.0 if play else 0.1,
  )
  cfg.events["reset_robot_mixed"].func = reset_refinement_robot
  if "push_robot" in cfg.events:
    cfg.events["push_robot"].func = push_refinement_robot
  # Match the world-roll term's weight, bodies, force history and contact/air
  # scales. Apply pitch only to in-place turning commands.
  pitch = deepcopy(cfg.rewards["ankle_roll_link_world_roll"])
  pitch.func = ankle_roll_link_world_pitch
  pitch.params.update(command_name="twist", max_lin_speed=0.1, min_yaw_rate=0.3)
  cfg.rewards["ankle_roll_link_world_pitch"] = pitch
  reference_path = Path(__file__).resolve().parents[3] / "assets/robots/luvbotic_l0/standing_reference.json"
  reference = json.loads(reference_path.read_text())
  cfg.rewards["stationary_reference_pose"] = RewardTermCfg(
    func=StationaryReferencePosePenalty,
    weight=-10.0,
    params={
      "asset_cfg": SceneEntityCfg(
        "robot", joint_names=tuple(reference["joint_names"]), preserve_order=True,
      ),
      "reference_joint_pos": tuple(reference["reference_joint_pos"]),
      # Strengthen only hip yaw; all other joints retain their original weights.
      "joint_weights": tuple(
        5.0 if "yaw" in name else 1.0
        for name in reference["joint_names"]
      ),
      "reference_projected_gravity": tuple(reference["reference_projected_gravity"]),
      "reference_base_height": reference["reference_base_height"],
      "command_name": "twist",
      "command_threshold": 0.05,
      "activation_delay_s": STATIONARY_POSE_DELAY_S,
      "orientation_weight": 1.0,
      "height_weight": 1.0,
    },
  )
  cfg.rewards["feet_air_time_excess"].weight = -2.0
  cfg.rewards["feet_air_time_excess"].func = speed_scaled_feet_air_time_excess
  cfg.rewards["feet_air_time_excess"].params = {
    "sensor_name": "feet_ground_contact",
    "command_name": "twist",
    "speed_range": (0.8, 1.6),
    "max_air_time": 0.22,
    "fast_max_air_time": 0.18,
  }
