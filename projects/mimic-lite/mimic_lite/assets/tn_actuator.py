"""MJLab actuator with a torque-speed (TN) envelope."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Generic, NamedTuple, Protocol, TYPE_CHECKING, TypeVar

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


class TnGraphData(NamedTuple):
    segments: torch.Tensor
    max_speed: torch.Tensor


def tn_graph_data(table: TnTable, device: str | torch.device) -> TnGraphData:
    """Pack coefficients once; padding lets different motors share one graph."""
    rows = []
    for index in range(len(table.speed) - 1):
        left, right = float(table.speed[index]), float(table.speed[index + 1])
        torque_left, torque_right = float(table.torque[index]), float(table.torque[index + 1])
        rows.append((left, right, torque_left, torque_right - torque_left,
                     max(right - left, 1.0e-9), float(index == len(table.speed) - 2)))
    # All current L0 tables fit 32 segments. Larger tables use the next block;
    # padding has an empty interval for every nonnegative absolute speed.
    padded_count = max(32, ((len(rows) + 31) // 32) * 32)
    rows.extend([(-1.0, -1.0, 0.0, 0.0, 1.0, 0.0)] * (padded_count - len(rows)))
    return TnGraphData(
        torch.tensor(rows, dtype=torch.float32, device=device),
        torch.tensor(table.max_speed, dtype=torch.float32, device=device),
    )


def pd_tn_effort(
    position_target: torch.Tensor,
    velocity_target: torch.Tensor,
    effort_target: torch.Tensor,
    joint_pos: torch.Tensor,
    joint_vel: torch.Tensor,
    stiffness: torch.Tensor,
    damping: torch.Tensor,
    force_limit: torch.Tensor,
    tn_torque_scale: torch.Tensor,
    table: TnGraphData,
) -> torch.Tensor:
    """Pure PD + TN graph; gains and limits remain live per-environment inputs."""
    # Keep IdealPdActuator's operation order, including feedforward effort.
    effort = stiffness * (position_target - joint_pos)
    effort += damping * (velocity_target - joint_vel)
    effort += effort_target
    speed_abs = joint_vel.abs()
    torque = torch.zeros_like(speed_abs)
    for index in range(table.segments.shape[0]):
        # Also accept [segments, joints, 6] for heterogeneous motor batches.
        left, right, torque_left, torque_delta, width, inclusive = table.segments[index].unbind(-1)
        upper = torch.where(inclusive.bool(), speed_abs <= right, speed_abs < right)
        mask = (speed_abs >= left) & upper
        segment = torque_left + ((speed_abs - left) / width) * torque_delta
        torque = torch.where(mask, segment, torque)
    torque = torch.where(speed_abs >= table.max_speed, 0.0, torque).clamp_min(0.0)
    limit = torch.minimum(torque * tn_torque_scale, force_limit.abs() * tn_torque_scale)
    return torch.clamp(effort, min=-limit, max=limit)


@lru_cache(maxsize=1)
def compiled_pd_tn_effort():
    """Lazily compile only the actuator graph, without capturing the simulator."""
    return torch.compile(
        pd_tn_effort,
        fullgraph=True,
        # Share kernels across environment counts and actuator-group widths.
        dynamic=True,
        options={
            # Preserve eager rounding rather than introducing fused multiply-add.
            "emulate_precision_casts": True,
            "emulate_divison_rounding": True,
        },
    )


TnMotorCfgT = TypeVar("TnMotorCfgT", bound="TnMotorActuatorCfg")


@dataclass(kw_only=True)
class TnMotorActuatorCfg(IdealPdActuatorCfg):
    motor_type: str
    tn_table: TnTable
    tn_torque_scale_range: tuple[float, float] | None = None
    fuse_pd_tn: bool = False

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
        self._compute_pd_tn = None
        self._tn_graph_data: TnGraphData | None = None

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
        if self.cfg.fuse_pd_tn:
            if not self._joint_vel.is_cuda:
                raise ValueError("PD/TN graph fusion requires a CUDA device")
            self._tn_graph_data = tn_graph_data(self.cfg.tn_table, device)
            self._compute_pd_tn = compiled_pd_tn_effort()
            print(
                f"[PD/TN] fullgraph fusion enabled: motor={self.cfg.motor_type}"
                f" joints={len(self._target_names)}"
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
        if self._compute_pd_tn is not None:
            assert self.stiffness is not None
            assert self.damping is not None
            assert self.force_limit is not None
            assert self._tn_torque_scale is not None
            assert self._tn_graph_data is not None
            return self._compute_pd_tn(
                cmd.position_target,
                cmd.velocity_target,
                cmd.effort_target,
                cmd.pos,
                cmd.vel,
                self.stiffness,
                self.damping,
                self.force_limit,
                self._tn_torque_scale,
                self._tn_graph_data,
            )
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
