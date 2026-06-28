"""Explicit L0_V2 TN-curve motor actuator."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Generic, TypeVar

import mujoco
import mujoco_warp as mjwarp
import torch

from mjlab.actuator import ActuatorCmd, IdealPdActuator, IdealPdActuatorCfg

if TYPE_CHECKING:
  from mjlab.entity import Entity


@dataclass(frozen=True)
class TnMotorTable:
  speed: tuple[float, ...]
  torque: tuple[float, ...]
  max_speed: float

  def __post_init__(self) -> None:
    if len(self.speed) != len(self.torque):
      raise ValueError("TN speed and torque samples must have the same length")
    if len(self.speed) < 2:
      raise ValueError("TN table must contain at least two samples")
    if self.speed[0] != 0.0:
      raise ValueError("TN table speed samples must start at 0.0")
    previous = self.speed[0]
    for value in self.speed[1:]:
      if value <= previous:
        raise ValueError("TN table speed samples must be strictly increasing")
      previous = value
    if self.max_speed != self.speed[-1]:
      raise ValueError("TN table max_speed must match the final speed sample")


def interpolate_tn_torque(speed: torch.Tensor, table: TnMotorTable) -> torch.Tensor:
  speed_abs = speed.abs()
  result = torch.zeros_like(speed_abs)

  for i in range(len(table.speed) - 1):
    left_speed = float(table.speed[i])
    right_speed = float(table.speed[i + 1])
    left_torque = float(table.torque[i])
    right_torque = float(table.torque[i + 1])

    if i == len(table.speed) - 2:
      mask = (speed_abs >= left_speed) & (speed_abs <= right_speed)
    else:
      mask = (speed_abs >= left_speed) & (speed_abs < right_speed)
    if not torch.any(mask):
      continue
    ratio = (speed_abs - left_speed) / max(right_speed - left_speed, 1.0e-9)
    segment_torque = left_torque + ratio * (right_torque - left_torque)
    result = torch.where(mask, segment_torque, result)

  return result.clamp_min(0.0)


def clip_effort_by_tn_table(
  effort: torch.Tensor,
  joint_vel: torch.Tensor,
  table: TnMotorTable,
  joint_torque_limit: torch.Tensor,
  tn_torque_scale: torch.Tensor | float = 1.0,
  tn_speed_scale: torch.Tensor | float = 1.0,
) -> torch.Tensor:
  """四象限分别限幅:
  - 驱动(τ 与 ω 同号):沿 TN 曲线随转速下垂(电压/反电势受限)。
  - 制动(τ 与 ω 反号):平顶在峰值/电流上限,不随转速衰减。

  设 ``TN_CLIP_MODE=symmetric`` 可回退到旧的对称限幅(改 TN 曲线之前的行为),
  便于前后对比;默认 ``quadrant`` 使用四象限限幅。
  """
  scaled_joint_vel = joint_vel / torch.as_tensor(
    tn_speed_scale,
    dtype=joint_vel.dtype,
    device=joint_vel.device,
  ).clamp_min(1.0e-6)

  if os.environ.get("TN_CLIP_MODE", "quadrant").lower() == "symmetric":
    # 旧行为:正负方向都按 TN 下垂值对称限幅。
    tn_limit = interpolate_tn_torque(scaled_joint_vel, table) * tn_torque_scale
    limit = torch.minimum(tn_limit, joint_torque_limit.abs())
    return torch.clamp(effort, min=-limit, max=limit)
  # 峰值(电流限)力矩幅值,制动方向用。
  peak = joint_torque_limit.abs() * tn_torque_scale
  # 驱动方向:TN 下垂,且不超过峰值。
  drive = torch.minimum(
    interpolate_tn_torque(scaled_joint_vel, table) * tn_torque_scale, peak
  )
  moving_pos = joint_vel >= 0.0
  pos_lim = torch.where(moving_pos, drive, peak)  # +τ 上限
  neg_lim = torch.where(moving_pos, peak, drive)  # -τ 上限
  return torch.clamp(effort, min=-neg_lim, max=pos_lim)


L0V2TnMotorCfgT = TypeVar("L0V2TnMotorCfgT", bound="L0V2TnMotorActuatorCfg")


@dataclass(kw_only=True)
class L0V2TnMotorActuatorCfg(IdealPdActuatorCfg):
  motor_type: str
  tn_table: TnMotorTable
  tn_torque_scale_range: tuple[float, float] | None = None
  tn_speed_scale_range: tuple[float, float] | None = None

  def build(
    self, entity: Entity, target_ids: list[int], target_names: list[str]
  ) -> L0V2TnMotorActuator:
    return L0V2TnMotorActuator(self, entity, target_ids, target_names)


class L0V2TnMotorActuator(
  IdealPdActuator[L0V2TnMotorCfgT], Generic[L0V2TnMotorCfgT]
):
  def __init__(
    self,
    cfg: L0V2TnMotorCfgT,
    entity: Entity,
    target_ids: list[int],
    target_names: list[str],
  ) -> None:
    super().__init__(cfg, entity, target_ids, target_names)
    self._joint_vel: torch.Tensor | None = None
    self._tn_torque_scale: torch.Tensor | None = None
    self._tn_speed_scale: torch.Tensor | None = None

  def initialize(
    self,
    mj_model: mujoco.MjModel,
    model: mjwarp.Model,
    data: mjwarp.Data,
    device: str,
  ) -> None:
    super().initialize(mj_model, model, data, device)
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

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    super().reset(env_ids)
    assert self._tn_torque_scale is not None
    assert self._tn_speed_scale is not None
    if env_ids is None:
      env_ids = slice(None)

    if self.cfg.tn_torque_scale_range is None:
      self._tn_torque_scale[env_ids] = 1.0
    else:
      low, high = self.cfg.tn_torque_scale_range
      samples = torch.empty_like(self._tn_torque_scale[env_ids]).uniform_(low, high)
      self._tn_torque_scale[env_ids] = samples

    if self.cfg.tn_speed_scale_range is None:
      self._tn_speed_scale[env_ids] = 1.0
    else:
      low, high = self.cfg.tn_speed_scale_range
      samples = torch.empty_like(self._tn_speed_scale[env_ids]).uniform_(low, high)
      self._tn_speed_scale[env_ids] = samples

  def compute(self, cmd: ActuatorCmd) -> torch.Tensor:
    assert self._joint_vel is not None
    self._joint_vel[:] = cmd.vel
    return super().compute(cmd)

  def _clip_effort(self, effort: torch.Tensor) -> torch.Tensor:
    assert self.force_limit is not None
    assert self._joint_vel is not None
    assert self._tn_speed_scale is not None
    return clip_effort_by_tn_table(
      effort,
      self._joint_vel,
      self.cfg.tn_table,
      self.force_limit,
      self._tn_torque_scale,
      self._tn_speed_scale,
    )
