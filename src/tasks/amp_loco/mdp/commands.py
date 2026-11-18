from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.tasks.velocity.mdp import UniformVelocityCommand, UniformVelocityCommandCfg
from mjlab.utils.lab_api.math import quat_apply

if TYPE_CHECKING:
  from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv


class IndependentUniformVelocityCommand(UniformVelocityCommand):
  """Uniform velocity command with independent linear and angular resampling timers."""

  cfg: IndependentUniformVelocityCommandCfg

  def __init__(self, cfg: IndependentUniformVelocityCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self.linear_time_left = torch.zeros(self.num_envs, device=self.device)
    self.angular_time_left = torch.zeros(self.num_envs, device=self.device)

  def reset(self, env_ids: torch.Tensor | slice | None) -> dict[str, float]:
    assert isinstance(env_ids, torch.Tensor)
    extras = {}
    for metric_name, metric_value in self.metrics.items():
      extras[metric_name] = torch.mean(metric_value[env_ids]).item()
      metric_value[env_ids] = 0.0
    self.command_counter[env_ids] = 0
    self._resample_linear(env_ids)
    self._resample_angular(env_ids)
    self.command_counter[env_ids] += 1
    self._update_command()
    return extras

  def compute(self, dt: float) -> None:
    self._update_metrics()
    self.linear_time_left -= dt
    self.angular_time_left -= dt

    linear_env_ids = (self.linear_time_left <= 0.0).nonzero().flatten()
    angular_env_ids = (self.angular_time_left <= 0.0).nonzero().flatten()
    if len(linear_env_ids) > 0:
      self._resample_linear(linear_env_ids)
      self.command_counter[linear_env_ids] += 1
    if len(angular_env_ids) > 0:
      self._resample_angular(angular_env_ids)
      self.command_counter[angular_env_ids] += 1
    self._update_command()

    if self._joystick_enabled is not None and self._joystick_enabled.value:
      assert self._joystick_get_env_idx is not None
      idx = self._joystick_get_env_idx()
      for i, slider in enumerate(self._joystick_sliders):
        self.vel_command_b[idx, i] = slider.value

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    self._resample_linear(env_ids)
    self._resample_angular(env_ids)

  def _resample_linear(self, env_ids: torch.Tensor) -> None:
    self.linear_time_left[env_ids] = self.linear_time_left[env_ids].uniform_(
      *self.cfg.resampling_time_range
    )
    r = torch.empty(len(env_ids), device=self.device)
    self.vel_command_b[env_ids, 0] = r.uniform_(*self.cfg.ranges.lin_vel_x)
    self.vel_command_b[env_ids, 1] = r.uniform_(*self.cfg.ranges.lin_vel_y)
    self.is_standing_env[env_ids] = r.uniform_(0.0, 1.0) <= self.cfg.rel_standing_envs
    self._apply_initial_velocity(env_ids, linear=True, angular=False)

  def _resample_angular(self, env_ids: torch.Tensor) -> None:
    self.angular_time_left[env_ids] = self.angular_time_left[env_ids].uniform_(
      *self.cfg.resampling_time_range
    )
    r = torch.empty(len(env_ids), device=self.device)
    self.vel_command_b[env_ids, 2] = r.uniform_(*self.cfg.ranges.ang_vel_z)
    if self.cfg.heading_command:
      assert self.cfg.ranges.heading is not None
      self.heading_target[env_ids] = r.uniform_(*self.cfg.ranges.heading)
      self.is_heading_env[env_ids] = r.uniform_(0.0, 1.0) <= self.cfg.rel_heading_envs
    self._apply_initial_velocity(env_ids, linear=False, angular=True)

  def _apply_initial_velocity(
    self, env_ids: torch.Tensor, *, linear: bool, angular: bool
  ) -> None:
    if self.cfg.init_velocity_prob <= 0.0:
      return
    r = torch.empty(len(env_ids), device=self.device)
    init_vel_env_ids = env_ids[r.uniform_(0.0, 1.0) < self.cfg.init_velocity_prob]
    if len(init_vel_env_ids) == 0:
      return

    root_pos = self.robot.data.root_link_pos_w[init_vel_env_ids]
    root_quat = self.robot.data.root_link_quat_w[init_vel_env_ids]
    lin_vel_b = self.robot.data.root_link_lin_vel_b[init_vel_env_ids].clone()
    root_ang_vel_b = self.robot.data.root_link_ang_vel_b[init_vel_env_ids].clone()
    if linear:
      lin_vel_b[:, :2] = self.vel_command_b[init_vel_env_ids, :2]
    if angular:
      root_ang_vel_b[:, 2] = self.vel_command_b[init_vel_env_ids, 2]
    root_lin_vel_w = quat_apply(root_quat, lin_vel_b)
    root_ang_vel_w = quat_apply(root_quat, root_ang_vel_b)
    root_state = torch.cat(
      [root_pos, root_quat, root_lin_vel_w, root_ang_vel_w], dim=-1
    )
    self.robot.write_root_state_to_sim(root_state, init_vel_env_ids)


@dataclass(kw_only=True)
class IndependentUniformVelocityCommandCfg(UniformVelocityCommandCfg):
  """Velocity command cfg whose linear and angular parts resample independently."""

  def build(self, env: ManagerBasedRlEnv) -> IndependentUniformVelocityCommand:
    return IndependentUniformVelocityCommand(self, env)
