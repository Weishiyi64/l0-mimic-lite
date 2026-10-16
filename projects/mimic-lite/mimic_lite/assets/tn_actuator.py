"""MJLab actuator with a torque-speed (TN) envelope."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Generic, Protocol, TYPE_CHECKING, TypeVar

import mujoco
import mujoco_warp as mjwarp
import torch
from mjlab.actuator import ActuatorCmd, IdealPdActuator, IdealPdActuatorCfg

if TYPE_CHECKING:
    from mjlab.entity import Entity


class TnTable(Protocol):
    speed: tuple[float, ...]
    torque: tuple[float, ...]
    max_speed: float


def interpolate_tn_torque(speed: torch.Tensor, table: TnTable) -> torch.Tensor:
    """Linearly interpolate available drive torque at absolute joint speed."""
    speed_abs = speed.abs()
    result = torch.zeros_like(speed_abs)
    for index in range(len(table.speed) - 1):
        left_speed = float(table.speed[index])
        right_speed = float(table.speed[index + 1])
        left_torque = float(table.torque[index])
        right_torque = float(table.torque[index + 1])
        upper = speed_abs <= right_speed if index == len(table.speed) - 2 else speed_abs < right_speed
        mask = (speed_abs >= left_speed) & upper
        ratio = (speed_abs - left_speed) / max(right_speed - left_speed, 1.0e-9)
        segment = left_torque + ratio * (right_torque - left_torque)
        result = torch.where(mask, segment, result)
    # A repeated terminal speed represents an instantaneous drop to zero.
    result = torch.where(speed_abs >= float(table.max_speed), 0.0, result)
    return result.clamp_min(0.0)


def clip_effort_by_tn_table(
    effort: torch.Tensor,
    joint_vel: torch.Tensor,
    table: TnTable,
    joint_torque_limit: torch.Tensor,
    tn_torque_scale: torch.Tensor | float = 1.0,
) -> torch.Tensor:
    """Mirror the first-quadrant TN envelope into all four quadrants."""
    peak = joint_torque_limit.abs() * tn_torque_scale
    limit = torch.minimum(
        interpolate_tn_torque(joint_vel, table) * tn_torque_scale, peak
    )
    return torch.clamp(effort, min=-limit, max=limit)


TnMotorCfgT = TypeVar("TnMotorCfgT", bound="TnMotorActuatorCfg")


@dataclass(kw_only=True)
class TnMotorActuatorCfg(IdealPdActuatorCfg):
    motor_type: str
    tn_table: TnTable
    tn_torque_scale_range: tuple[float, float] | None = None

    def build(
        self,
        entity: Entity,
        target_ids: list[int],
        target_names: list[str],
    ) -> TnMotorActuator:
        return TnMotorActuator(self, entity, target_ids, target_names)


class TnMotorActuator(IdealPdActuator[TnMotorCfgT], Generic[TnMotorCfgT]):
    def __init__(
        self,
        cfg: TnMotorCfgT,
        entity: Entity,
        target_ids: list[int],
        target_names: list[str],
    ) -> None:
        super().__init__(cfg, entity, target_ids, target_names)
        self._joint_vel: torch.Tensor | None = None
        self._tn_torque_scale: torch.Tensor | None = None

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

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        super().reset(env_ids)
        assert self._tn_torque_scale is not None
        if env_ids is None:
            env_ids = slice(None)

        if self.cfg.tn_torque_scale_range is None:
            self._tn_torque_scale[env_ids] = 1.0
            return

        low, high = self.cfg.tn_torque_scale_range
        samples = torch.empty_like(self._tn_torque_scale[env_ids]).uniform_(low, high)
        self._tn_torque_scale[env_ids] = samples

    def compute(self, cmd: ActuatorCmd) -> torch.Tensor:
        assert self._joint_vel is not None
        self._joint_vel[:] = cmd.vel
        return super().compute(cmd)

    def _clip_effort(self, effort: torch.Tensor) -> torch.Tensor:
        assert self.force_limit is not None
        assert self._joint_vel is not None
        assert self._tn_torque_scale is not None
        return clip_effort_by_tn_table(
            effort,
            self._joint_vel,
            self.cfg.tn_table,
            self.force_limit,
            self._tn_torque_scale,
        )
