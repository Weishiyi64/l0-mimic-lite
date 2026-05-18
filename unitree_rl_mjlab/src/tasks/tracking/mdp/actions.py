"""Task-local action terms."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from mjlab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg
from mjlab.utils.lab_api.string import resolve_matching_names_values


def rate_limit_position_targets(
  desired: torch.Tensor,
  previous: torch.Tensor,
  velocity_limit: torch.Tensor,
  step_dt: float,
) -> torch.Tensor:
  """Clip desired position targets to a per-joint velocity envelope."""
  max_delta = velocity_limit * step_dt
  return previous + torch.clamp(desired - previous, -max_delta, max_delta)


def velocity_limit_multiplier_from_success(
  success_rate: float | torch.Tensor,
  *,
  start: float,
  end: float,
) -> float | torch.Tensor:
  """Linearly contract a velocity-limit multiplier as success approaches 1."""
  if isinstance(success_rate, torch.Tensor):
    clamped = success_rate.clamp(0.0, 1.0)
    return float(start) + (float(end) - float(start)) * clamped
  clamped = min(1.0, max(0.0, float(success_rate)))
  return float(start) + (float(end) - float(start)) * clamped


@dataclass(kw_only=True)
class RateLimitedJointPositionActionCfg(JointPositionActionCfg):
  """Joint position action with per-joint target velocity limits."""

  velocity_limit: float | dict[str, float] | None = None
  """Maximum target position rate in rad/s. Float or dict by joint name regex."""

  velocity_limit_curriculum_start_multiplier: float | None = None
  """Initial multiplier applied to ``velocity_limit`` for success curriculum."""

  velocity_limit_curriculum_end_multiplier: float | None = None
  """Final multiplier applied to ``velocity_limit`` for success curriculum."""

  velocity_limit_curriculum_success_threshold: float = 0.8
  """Upper-body height ratio counted as standing success."""

  velocity_limit_curriculum_ema_alpha: float = 0.02
  """EMA update rate for standing success before contracting the multiplier."""

  velocity_limit_curriculum_command_name: str = "motion"
  """Command term used to estimate standing success."""

  def build(self, env):
    return RateLimitedJointPositionAction(self, env)


class RateLimitedJointPositionAction(JointPositionAction):
  cfg: RateLimitedJointPositionActionCfg

  def __init__(self, cfg: RateLimitedJointPositionActionCfg, env):
    super().__init__(cfg=cfg, env=env)

    self._base_velocity_limit: torch.Tensor | None
    if cfg.velocity_limit is None:
      self._base_velocity_limit = None
    elif isinstance(cfg.velocity_limit, (float, int)):
      self._base_velocity_limit = torch.full_like(
        self._processed_actions,
        float(cfg.velocity_limit),
      )
    elif isinstance(cfg.velocity_limit, dict):
      self._base_velocity_limit = torch.empty_like(self._processed_actions)
      index_list, _, value_list = resolve_matching_names_values(
        cfg.velocity_limit,
        self._target_names,
      )
      if len(index_list) != self.action_dim:
        missing = [
          name for index, name in enumerate(self._target_names) if index not in index_list
        ]
        raise ValueError(
          "Velocity limits must resolve every controlled joint. "
          f"Missing limits for: {missing}"
        )
      self._base_velocity_limit[:, index_list] = torch.tensor(
        value_list,
        dtype=self._processed_actions.dtype,
        device=self.device,
      )
    else:
      raise ValueError(
        f"Unsupported velocity_limit type: {type(cfg.velocity_limit)}. "
        "Supported types are float, dict, and None."
      )

    self._success_ema = torch.zeros((), device=self.device)
    self._velocity_limit_multiplier = torch.ones((), device=self.device)
    self._limited_position_target = self._entity.data.joint_pos[
      :, self._target_ids
    ].clone()

  def _uses_velocity_limit_curriculum(self) -> bool:
    return (
      self.cfg.velocity_limit_curriculum_start_multiplier is not None
      and self.cfg.velocity_limit_curriculum_end_multiplier is not None
    )

  def _standing_success_rate(self) -> torch.Tensor | None:
    command_manager = getattr(self._env, "command_manager", None)
    if command_manager is None:
      return None
    command = command_manager.get_term(self.cfg.velocity_limit_curriculum_command_name)
    if command is None:
      return None

    recovery_mask = getattr(command, "is_standing_task", None)
    if recovery_mask is None:
      return None
    recovery_mask = recovery_mask.bool()

    recovery_phase = getattr(command, "recovery_phase", None)
    if recovery_phase is not None:
      recovery_mask = recovery_mask & (recovery_phase == 1)
    if not torch.any(recovery_mask):
      return None

    indexes: Any = getattr(command, "upper_body_height_indexes", None)
    if not indexes:
      return None
    target_height = command.body_pos_relative_w[:, indexes, 2].mean(dim=-1)
    current_height = command.robot_body_pos_w[:, indexes, 2].mean(dim=-1)
    height_ratio = current_height / target_height.clamp_min(1.0e-6)
    success = height_ratio >= self.cfg.velocity_limit_curriculum_success_threshold
    return success[recovery_mask].to(dtype=torch.float32).mean()

  def _current_velocity_limit(self) -> torch.Tensor | None:
    if self._base_velocity_limit is None:
      return None
    if not self._uses_velocity_limit_curriculum():
      return self._base_velocity_limit

    success_rate = self._standing_success_rate()
    if success_rate is not None:
      alpha = float(self.cfg.velocity_limit_curriculum_ema_alpha)
      self._success_ema = (1.0 - alpha) * self._success_ema + alpha * success_rate

    multiplier = velocity_limit_multiplier_from_success(
      self._success_ema,
      start=float(self.cfg.velocity_limit_curriculum_start_multiplier),
      end=float(self.cfg.velocity_limit_curriculum_end_multiplier),
    )
    assert isinstance(multiplier, torch.Tensor)
    self._velocity_limit_multiplier = multiplier
    log = getattr(self._env, "extras", {}).get("log")
    if log is not None:
      log["Metrics/action_velocity_limit_multiplier"] = multiplier.detach()
      log["Metrics/action_velocity_limit_success_ema"] = self._success_ema.detach()
    return self._base_velocity_limit * multiplier

  def process_actions(self, actions: torch.Tensor):
    super().process_actions(actions)
    velocity_limit = self._current_velocity_limit()
    if velocity_limit is None:
      self._limited_position_target[:] = self._processed_actions
      return
    self._limited_position_target = rate_limit_position_targets(
      self._processed_actions,
      self._limited_position_target,
      velocity_limit,
      self._env.step_dt,
    )
    self._processed_actions = self._limited_position_target

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    super().reset(env_ids=env_ids)
    if env_ids is None:
      env_ids = slice(None)
    self._limited_position_target[env_ids] = self._entity.data.joint_pos[
      env_ids
    ][:, self._target_ids]
