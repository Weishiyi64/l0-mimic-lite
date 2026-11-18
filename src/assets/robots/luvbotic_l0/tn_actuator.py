"""Explicit TN-curve motor actuator for Luvbotic L0."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING, Generic, TypeVar

import mujoco
import mujoco_warp as mjwarp
import torch

from mjlab.actuator import ActuatorCmd, IdealPdActuator, IdealPdActuatorCfg
from .v5_motor_tn import interpolate_tn_limit, validate_tn_curve

if TYPE_CHECKING:
  from mjlab.entity import Entity


@dataclass(frozen=True)
class TnMotorTable:
  speed: tuple[float, ...]
  torque: tuple[float, ...]
  max_speed: float

  def __post_init__(self) -> None:
    validate_tn_curve(self.speed, self.torque)
    if not math.isfinite(self.max_speed) or self.max_speed < self.speed[-1]:
      raise ValueError("Rated motor speed must be finite and cover the TN curve cutoff")


def interpolate_tn_torque(speed: torch.Tensor, table: TnMotorTable) -> torch.Tensor:
  return interpolate_tn_limit(
    speed, speed.new_tensor(table.speed), speed.new_tensor(table.torque)
  )


def clip_effort_by_tn_table(
  effort: torch.Tensor,
  joint_vel: torch.Tensor,
  table: TnMotorTable,
  joint_torque_limit: torch.Tensor,
  tn_torque_scale: torch.Tensor | float = 1.0,
  tn_speed_scale: torch.Tensor | float = 1.0,
) -> torch.Tensor:
  # A lower supply voltage compresses the speed axis without changing the
  # current-limited torque axis: T_V(w) = T_nominal(w / (V / V_nominal)).
  tn_limit = interpolate_tn_torque(joint_vel / tn_speed_scale, table) * tn_torque_scale
  limit = torch.minimum(tn_limit, joint_torque_limit.abs())
  return torch.clamp(effort, min=-limit, max=limit)


L0TnMotorCfgT = TypeVar("L0TnMotorCfgT", bound="L0TnMotorActuatorCfg")


@dataclass(kw_only=True)
class L0TnMotorActuatorCfg(IdealPdActuatorCfg):
  motor_type: str
  tn_table: TnMotorTable
  tn_torque_scale_range: tuple[float, float] | None = None
  motor_strength_range: tuple[float, float] | None = None

  def __post_init__(self) -> None:
    super().__post_init__()
    if self.tn_torque_scale_range is not None:
      low, high = self.tn_torque_scale_range
      if high < low:
        raise ValueError("tn_torque_scale_range upper bound must be >= lower bound")
    if self.motor_strength_range is not None:
      low, high = self.motor_strength_range
      if high < low:
        raise ValueError("motor_strength_range upper bound must be >= lower bound")

  def build(
    self, entity: Entity, target_ids: list[int], target_names: list[str]
  ) -> L0TnMotorActuator:
    return L0TnMotorActuator(self, entity, target_ids, target_names)


class L0TnMotorActuator(
  IdealPdActuator[L0TnMotorCfgT], Generic[L0TnMotorCfgT]
):
  def __init__(
    self,
    cfg: L0TnMotorCfgT,
    entity: Entity,
    target_ids: list[int],
    target_names: list[str],
  ) -> None:
    super().__init__(cfg, entity, target_ids, target_names)
    self._joint_vel: torch.Tensor | None = None
    self._tn_torque_scale: torch.Tensor | None = None
    self._tn_speed_scale: torch.Tensor | None = None
    self._motor_strength: torch.Tensor | None = None
    self._tn_speed: torch.Tensor | None = None
    self._tn_torque: torch.Tensor | None = None

  def initialize(
    self,
    mj_model: mujoco.MjModel,
    model: mjwarp.Model,
    data: mjwarp.Data,
    device: str,
  ) -> None:
    super().initialize(mj_model, model, data, device)
    self._tn_speed = torch.tensor(self.cfg.tn_table.speed, device=device, dtype=torch.float)
    self._tn_torque = torch.tensor(self.cfg.tn_table.torque, device=device, dtype=torch.float)
    self._joint_vel = torch.zeros(
      (data.nworld, len(self._target_names)),
      dtype=torch.float,
      device=device,
    )
    self._tn_torque_scale = torch.ones(
      (data.nworld, len(self._target_names)),
      dtype=torch.float,
      device=device,
    )
    self._tn_speed_scale = torch.ones(
      (data.nworld, len(self._target_names)),
      dtype=torch.float,
      device=device,
    )
    self._motor_strength = torch.ones(
      (data.nworld, len(self._target_names)),
      dtype=torch.float,
      device=device,
    )

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    super().reset(env_ids)
    assert self._tn_torque_scale is not None
    assert self._tn_speed_scale is not None
    assert self._motor_strength is not None
    if env_ids is None:
      env_ids = slice(None)

    # Supply-voltage randomization is synchronized across all actuators by the
    # reset event. Restore the nominal curve first so direct actuator use stays
    # deterministic when that event is not configured.
    self._tn_speed_scale[env_ids] = 1.0

    if self.cfg.tn_torque_scale_range is None:
      self._tn_torque_scale[env_ids] = 1.0
    else:
      low, high = self.cfg.tn_torque_scale_range
      samples = torch.empty_like(self._tn_torque_scale[env_ids]).uniform_(low, high)
      self._tn_torque_scale[env_ids] = samples

    if self.cfg.motor_strength_range is None:
      self._motor_strength[env_ids] = 1.0
    else:
      low, high = self.cfg.motor_strength_range
      samples = torch.empty_like(self._motor_strength[env_ids]).uniform_(low, high)
      self._motor_strength[env_ids] = samples

  def set_tn_speed_scale(
    self,
    env_ids: torch.Tensor,
    speed_scale: torch.Tensor,
  ) -> None:
    """Set per-world TN speed-axis scales, broadcasting over target joints."""
    assert self._tn_speed_scale is not None
    if speed_scale.ndim == 1:
      speed_scale = speed_scale[:, None]
    if speed_scale.shape != (len(env_ids), 1):
      raise ValueError(
        "speed_scale must contain one shared value per environment; "
        f"got {tuple(speed_scale.shape)}"
      )
    if not torch.all(torch.isfinite(speed_scale) & (speed_scale > 0)):
      raise ValueError("TN speed scale must be finite and positive")
    self._tn_speed_scale[env_ids] = speed_scale

  def compute(self, cmd: ActuatorCmd) -> torch.Tensor:
    assert self._joint_vel is not None
    self._joint_vel[:] = cmd.vel
    return super().compute(cmd)

  def _clip_effort(self, effort: torch.Tensor) -> torch.Tensor:
    assert self.force_limit is not None
    assert self._joint_vel is not None
    assert self._motor_strength is not None
    assert self._tn_speed is not None and self._tn_torque is not None
    assert self._tn_torque_scale is not None
    assert self._tn_speed_scale is not None
    limit = torch.minimum(
      interpolate_tn_limit(
        self._joint_vel / self._tn_speed_scale,
        self._tn_speed,
        self._tn_torque,
      )
      * self._tn_torque_scale,
      self.force_limit.abs(),
    )
    return torch.clamp(effort * self._motor_strength, min=-limit, max=limit)
