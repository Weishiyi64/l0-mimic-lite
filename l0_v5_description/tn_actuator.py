"""L0 explicit PD actuator with GPU-only delay and torque-speed curves."""

from __future__ import annotations

from collections.abc import Sequence
import os

import torch

from isaaclab.actuators import IdealPDActuator, IdealPDActuatorCfg
from isaaclab.utils import configclass
from isaaclab.utils.types import ArticulationActions

from legged_lab.l0_command_delay import L0CommandDelayBuffer
from .motor_tn import interpolate_tn_limit, validate_tn_curve


class L0TnMotorActuator(IdealPDActuator):
    """Delayed explicit PD actuator clipped by a piecewise-linear TN table."""

    def __init__(self, cfg, *args, **kwargs):
        super().__init__(cfg, *args, **kwargs)
        validate_tn_curve(cfg.tn_speed, cfg.tn_torque)
        self._tn_speed = torch.tensor(cfg.tn_speed, device=self._device)
        self._tn_torque = torch.tensor(cfg.tn_torque, device=self._device)
        self._joint_vel = torch.zeros_like(self.computed_effort)
        self._tn_torque_scale = torch.ones_like(self.computed_effort)
        self._motor_strength = torch.ones_like(self.computed_effort)
        self._command_delay = L0CommandDelayBuffer(
            self.computed_effort, cfg.max_delay
        )
        # Submit unchanged CUDA operations as one graph per delay-ring slot.
        # Captured tensors must retain their storage (reset updates them in-place).
        # L0_MOTOR_CUDA_GRAPH=0 retains the reference eager path for comparison.
        self._tn_graph = None
        self._motor_graphs = None
        if os.environ.get('L0_MOTOR_CUDA_GRAPH', '1') == '1' and self.computed_effort.is_cuda:
            self._capture_motor_graphs()
        if self._motor_graphs is None and os.environ.get("L0_TN_CUDA_GRAPH") == "1" and self.computed_effort.is_cuda:
            self._graph_effort = torch.zeros_like(self.computed_effort)
            warm = torch.cuda.Stream(device=self._device)
            warm.wait_stream(torch.cuda.current_stream(self._device))
            with torch.cuda.stream(warm):
                for _ in range(3):
                    self._clip_effort_eager(self._graph_effort)
            torch.cuda.current_stream(self._device).wait_stream(warm)
            self._tn_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._tn_graph):
                self._graph_result = self._clip_effort_eager(self._graph_effort)

    def _capture_motor_graphs(self):
        """Capture unchanged delay/PD/TN operations for each ring-buffer slot.

        No random sampling or simulator operations are captured. Reset and
        domain randomization continue updating the original tensors in place.
        """
        self._motor_inputs = tuple(torch.zeros_like(self.computed_effort) for _ in range(5))
        delay = self._command_delay
        for history in (delay.position_history, delay.velocity_history, delay.effort_history):
            history.zero_()
        def evaluate(slot):
            delay.write_index = slot - 1
            pos, vel, effort, joint_pos, joint_vel = self._motor_inputs
            action = ArticulationActions(joint_positions=pos, joint_velocities=vel, joint_efforts=effort)
            self._compute_eager(action, joint_pos, joint_vel)
            return self.computed_effort, self.applied_effort
        stream = torch.cuda.Stream(device=self._device)
        stream.wait_stream(torch.cuda.current_stream(self._device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                evaluate(0)
        torch.cuda.current_stream(self._device).wait_stream(stream)
        graphs = []
        for slot in range(delay.history_length):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                computed, applied = evaluate(slot)
            graphs.append((graph, computed, applied))
        delay.num_pushes.zero_()
        delay.write_index = -1
        self._motor_graphs = graphs

    def reset(self, env_ids: Sequence[int] | slice | None = None):
        super().reset(env_ids)
        if env_ids is None:
            env_ids = slice(None)
        if isinstance(env_ids, slice):
            selected_ids = self._command_delay.env_indices[env_ids]
            count = selected_ids.numel()
        elif isinstance(env_ids, torch.Tensor):
            count = env_ids.numel()
        else:
            count = len(env_ids)
        time_lags = torch.randint(
            low=self.cfg.min_delay,
            high=self.cfg.max_delay + 1,
            size=(count,),
            dtype=torch.long,
            device=self._device,
        )
        self._command_delay.reset(time_lags, env_ids)
        tn_low, tn_high = self.cfg.tn_torque_scale_range
        motor_low, motor_high = self.cfg.motor_strength_range
        self._tn_torque_scale[env_ids] = torch.empty_like(
            self._tn_torque_scale[env_ids]
        ).uniform_(tn_low, tn_high)
        self._motor_strength[env_ids] = torch.empty_like(
            self._motor_strength[env_ids]
        ).uniform_(motor_low, motor_high)

    def compute(
        self,
        control_action: ArticulationActions,
        joint_pos: torch.Tensor,
        joint_vel: torch.Tensor,
    ) -> ArticulationActions:
        if self._motor_graphs is not None:
            values = (control_action.joint_positions, control_action.joint_velocities,
                      control_action.joint_efforts, joint_pos, joint_vel)
            for buffer, value in zip(self._motor_inputs, values):
                buffer.copy_(value)
            delay = self._command_delay
            delay.write_index = (delay.write_index + 1) % delay.history_length
            graph, self.computed_effort, self.applied_effort = self._motor_graphs[delay.write_index]
            graph.replay()
            control_action.joint_positions = None
            control_action.joint_velocities = None
            control_action.joint_efforts = self.applied_effort
            return control_action
        return self._compute_eager(control_action, joint_pos, joint_vel)

    def _compute_eager(self, control_action, joint_pos, joint_vel):
        (
            control_action.joint_positions,
            control_action.joint_velocities,
            control_action.joint_efforts,
        ) = self._command_delay.compute(
            control_action.joint_positions,
            control_action.joint_velocities,
            control_action.joint_efforts,
        )
        self._joint_vel[:] = joint_vel
        return super().compute(control_action, joint_pos, joint_vel)

    def _clip_effort(self, effort: torch.Tensor) -> torch.Tensor:
        if self._tn_graph is not None:
            self._graph_effort.copy_(effort)
            self._tn_graph.replay()
            return self._graph_result
        return self._clip_effort_eager(effort)

    def _clip_effort_eager(self, effort: torch.Tensor) -> torch.Tensor:
        speed = self._joint_vel.abs()
        tn_limit = interpolate_tn_limit(speed, self._tn_speed, self._tn_torque)
        limit = torch.minimum(
            tn_limit * self._tn_torque_scale,
            self.effort_limit.abs(),
        )
        scaled_effort = effort * self._motor_strength
        return torch.clamp(scaled_effort, min=-limit, max=limit)


@configclass
class L0TnMotorActuatorCfg(IdealPDActuatorCfg):
    """Configuration for :class:`L0TnMotorActuator`."""

    class_type: type = L0TnMotorActuator
    min_delay: int = 0
    max_delay: int = 0
    tn_speed: tuple[float, ...] = ()
    tn_torque: tuple[float, ...] = ()
    tn_torque_scale_range: tuple[float, float] = (0.8, 1.1)
    motor_strength_range: tuple[float, float] = (0.8, 1.2)
