"""Task-local action terms."""

from __future__ import annotations

from dataclasses import dataclass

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


@dataclass(kw_only=True)
class RateLimitedJointPositionActionCfg(JointPositionActionCfg):
  """Joint position action with per-joint target velocity limits."""

  velocity_limit: float | dict[str, float] | None = None
  """Maximum target position rate in rad/s. Float or dict by joint name regex."""

  def build(self, env):
    return RateLimitedJointPositionAction(self, env)


class RateLimitedJointPositionAction(JointPositionAction):
  cfg: RateLimitedJointPositionActionCfg

  def __init__(self, cfg: RateLimitedJointPositionActionCfg, env):
    super().__init__(cfg=cfg, env=env)

    self._velocity_limit: torch.Tensor | None
    if cfg.velocity_limit is None:
      self._velocity_limit = None
    elif isinstance(cfg.velocity_limit, (float, int)):
      self._velocity_limit = torch.full_like(
        self._processed_actions,
        float(cfg.velocity_limit),
      )
    elif isinstance(cfg.velocity_limit, dict):
      self._velocity_limit = torch.empty_like(self._processed_actions)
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
      self._velocity_limit[:, index_list] = torch.tensor(
        value_list,
        dtype=self._processed_actions.dtype,
        device=self.device,
      )
    else:
      raise ValueError(
        f"Unsupported velocity_limit type: {type(cfg.velocity_limit)}. "
        "Supported types are float, dict, and None."
      )

    self._limited_position_target = self._entity.data.joint_pos[
      :, self._target_ids
    ].clone()

  def process_actions(self, actions: torch.Tensor):
    super().process_actions(actions)
    if self._velocity_limit is None:
      self._limited_position_target[:] = self._processed_actions
      return
    self._limited_position_target = rate_limit_position_targets(
      self._processed_actions,
      self._limited_position_target,
      self._velocity_limit,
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
