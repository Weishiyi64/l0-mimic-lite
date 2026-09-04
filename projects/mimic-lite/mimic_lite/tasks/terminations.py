from mimic_lite.tasks.command import RobotTracking
from active_adaptation.envs.mdp.terminations.base import Termination as BaseTermination

import torch
from typing import List
try:
    from isaaclab.utils.string import resolve_matching_names
except ModuleNotFoundError:
    from mjlab.utils.lab_api.string import resolve_matching_names


class _cum_error_mixin:
    def __init__(self, env, min_steps: int = 1, threshold: float = 0.25, **kwargs):
        super().__init__(env, **kwargs)
        self.min_steps = min_steps
        self.threshold = threshold

        with torch.device(self.device):
            self.error = torch.zeros(self.num_envs)
            self.__exceeded = torch.zeros(self.num_envs, dtype=torch.bool)
            self.__cum_steps = torch.zeros(self.num_envs, dtype=torch.int32)

    def update(self):
        self.__exceeded = self.error >= self.threshold
        self.__cum_steps[self.__exceeded] += 1
        self.__cum_steps[~self.__exceeded] = 0

    def reset(self, env_ids):
        self.__cum_steps[env_ids] = 0

    def compute(self, termination: torch.Tensor):
        return (self.__cum_steps >= self.min_steps).unsqueeze(-1)


RobotTrackTermination = BaseTermination[RobotTracking]


def _phase_aware_root_z_gate(
    error: torch.Tensor,
    reference_foot_contact: torch.Tensor,
    was_reference_flight: torch.Tensor,
    landing_grace_remaining: torch.Tensor,
    *,
    support_threshold: float,
    flight_threshold: float,
    support_min_steps: int,
    flight_min_steps: int,
    landing_grace_steps: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return root-Z exceedance and phase state for one control step.

    A reference frame is in flight only when both labeled feet are non-contact.
    The stricter support threshold remains active at all other times.  A short
    grace window after reference touchdown resets accumulated errors so a
    legitimate flight-height lag does not become an immediate landing failure.
    """
    if reference_foot_contact.ndim != 2 or reference_foot_contact.shape[1] != 2:
        raise ValueError(
            "reference_foot_contact must have shape [num_envs, 2], got "
            f"{tuple(reference_foot_contact.shape)}"
        )

    reference_flight = ~reference_foot_contact.bool().any(dim=1)
    touchdown = was_reference_flight & ~reference_flight
    grace = torch.where(
        touchdown,
        torch.full_like(landing_grace_remaining, landing_grace_steps),
        landing_grace_remaining,
    )
    in_landing_grace = grace > 0
    next_grace = (grace - 1).clamp_min(0)

    threshold = torch.where(
        reference_flight,
        torch.full_like(error, flight_threshold),
        torch.full_like(error, support_threshold),
    )
    min_steps = torch.where(
        reference_flight,
        torch.full_like(landing_grace_remaining, flight_min_steps),
        torch.full_like(landing_grace_remaining, support_min_steps),
    )
    exceeded = error.ge(threshold) & ~in_landing_grace
    return exceeded, min_steps, reference_flight, next_grace


class motion_timeout(RobotTrackTermination):
    """
    Terminates when the motion clip is consumed (or always true in replay mode).
    """

    def __init__(self, env, is_timeout: bool = True, **kwargs):
        super().__init__(env, is_timeout=is_timeout, **kwargs)

    def compute(self, termination: torch.Tensor):
        timeout = (self.command_manager.t >= self.command_manager.motion_len)
        return timeout.to(self.device).unsqueeze(1)


class cum_body_pos_error(_cum_error_mixin, RobotTrackTermination):
    def __init__(self, env, body_names: str | List[str] = ".*", **kwargs):
        super().__init__(env, **kwargs)
        self.body_names = resolve_matching_names(
            body_names, self.command_manager.tracking_body_names
        )[1]
        self.body_indices_tracking = [
            self.command_manager.tracking_body_names.index(name)
            for name in self.body_names
        ]

    def update(self):
        body_pos_error = self.command_manager.body_pos_error[:, self.body_indices_tracking]
        self.error[:] = body_pos_error.max(dim=1).values
        super().update()


class cum_body_z_error(_cum_error_mixin, RobotTrackTermination):
    def __init__(self, env, body_names: str | List[str] = ".*", **kwargs):
        super().__init__(env, **kwargs)
        self.body_names = resolve_matching_names(
            body_names, self.command_manager.tracking_body_names
        )[1]
        self.body_indices_tracking = [
            self.command_manager.tracking_body_names.index(name)
            for name in self.body_names
        ]

    def update(self):
        body_pos_error = (
            self.command_manager.ref_body_pos_w
            - self.command_manager.robot_body_link_pos_w
        )[:, self.body_indices_tracking, 2].abs()
        self.error[:] = body_pos_error.max(dim=1).values
        super().update()


class phase_aware_cum_body_z_error(RobotTrackTermination):
    """Terminate sustained root-height errors without censoring reference flight.

    Support frames retain the validated ``threshold`` and ``min_steps`` gate.
    During labeled two-foot reference flight a separate, slightly looser gate
    is used, followed by a short post-touchdown grace period.  This term requires
    the motion-provided two-foot contact mask; it never infers flight from the
    policy's own contacts and therefore cannot reward an accidental jump.
    """

    def __init__(
        self,
        env,
        body_names: str | List[str] = ".*",
        min_steps: int = 10,
        threshold: float = 0.08,
        flight_min_steps: int = 15,
        flight_threshold: float = 0.12,
        landing_grace_steps: int = 5,
        **kwargs,
    ):
        super().__init__(env, **kwargs)
        if min_steps < 1 or flight_min_steps < 1:
            raise ValueError("root-Z min_steps values must be positive")
        if threshold <= 0.0 or flight_threshold < threshold:
            raise ValueError(
                "flight_threshold must be at least the positive support threshold"
            )
        if landing_grace_steps < 0:
            raise ValueError("landing_grace_steps must be non-negative")

        self.body_names = resolve_matching_names(
            body_names, self.command_manager.tracking_body_names
        )[1]
        self.body_indices_tracking = [
            self.command_manager.tracking_body_names.index(name)
            for name in self.body_names
        ]
        self.support_min_steps = int(min_steps)
        self.support_threshold = float(threshold)
        self.flight_min_steps = int(flight_min_steps)
        self.flight_threshold = float(flight_threshold)
        self.landing_grace_steps = int(landing_grace_steps)

        with torch.device(self.device):
            self.error = torch.zeros(self.num_envs)
            self._cum_steps = torch.zeros(self.num_envs, dtype=torch.int32)
            self._current_min_steps = torch.full(
                (self.num_envs,), self.support_min_steps, dtype=torch.int32
            )
            self._was_reference_flight = torch.zeros(
                self.num_envs, dtype=torch.bool
            )
            self._landing_grace_remaining = torch.zeros(
                self.num_envs, dtype=torch.int32
            )

    def update(self):
        reference_contact = getattr(
            self.command_manager, "ref_foot_contact", None
        )
        if reference_contact is None:
            raise RuntimeError(
                "phase_aware_cum_body_z_error requires reference foot-contact labels"
            )

        body_z_error = (
            self.command_manager.ref_body_pos_w
            - self.command_manager.robot_body_link_pos_w
        )[:, self.body_indices_tracking, 2].abs()
        self.error[:] = body_z_error.max(dim=1).values

        (
            exceeded,
            self._current_min_steps,
            reference_flight,
            self._landing_grace_remaining,
        ) = _phase_aware_root_z_gate(
            self.error,
            reference_contact,
            self._was_reference_flight,
            self._landing_grace_remaining,
            support_threshold=self.support_threshold,
            flight_threshold=self.flight_threshold,
            support_min_steps=self.support_min_steps,
            flight_min_steps=self.flight_min_steps,
            landing_grace_steps=self.landing_grace_steps,
        )
        self._cum_steps[exceeded] += 1
        self._cum_steps[~exceeded] = 0
        self._was_reference_flight.copy_(reference_flight)

    def reset(self, env_ids):
        self._cum_steps[env_ids] = 0
        self._current_min_steps[env_ids] = self.support_min_steps
        self._was_reference_flight[env_ids] = False
        self._landing_grace_remaining[env_ids] = 0

    def compute(self, termination: torch.Tensor):
        return (self._cum_steps >= self._current_min_steps).unsqueeze(-1)


class cum_body_ori_error(_cum_error_mixin, RobotTrackTermination):
    def __init__(self, env, body_names: str | List[str] = ".*", **kwargs):
        super().__init__(env, **kwargs)
        self.body_names = resolve_matching_names(
            body_names, self.command_manager.tracking_body_names
        )[1]
        self.body_indices_tracking = [
            self.command_manager.tracking_body_names.index(name)
            for name in self.body_names
        ]

    def update(self):
        body_ori_error = self.command_manager.body_ori_error[:, self.body_indices_tracking]
        self.error[:] = body_ori_error.max(dim=1).values
        super().update()


class cum_body_lin_vel_error(_cum_error_mixin, RobotTrackTermination):
    def __init__(self, env, body_names: str | List[str] = ".*", **kwargs):
        super().__init__(env, **kwargs)
        self.body_names = resolve_matching_names(
            body_names, self.command_manager.tracking_body_names
        )[1]
        self.body_indices_tracking = [
            self.command_manager.tracking_body_names.index(name)
            for name in self.body_names
        ]

    def update(self):
        body_lin_vel_error = self.command_manager.body_lin_vel_error[
            :, self.body_indices_tracking
        ]
        self.error[:] = body_lin_vel_error.max(dim=1).values
        super().update()


class cum_body_ang_vel_error(_cum_error_mixin, RobotTrackTermination):
    def __init__(self, env, body_names: str | List[str] = ".*", **kwargs):
        super().__init__(env, **kwargs)
        self.body_names = resolve_matching_names(
            body_names, self.command_manager.tracking_body_names
        )[1]
        self.body_indices_tracking = [
            self.command_manager.tracking_body_names.index(name)
            for name in self.body_names
        ]

    def update(self):
        body_ang_vel_error = self.command_manager.body_ang_vel_error[
            :, self.body_indices_tracking
        ]
        self.error[:] = body_ang_vel_error.max(dim=1).values
        super().update()


class cum_body_pos_error_local(_cum_error_mixin, RobotTrackTermination):
    def __init__(self, env, body_names: str | List[str] = ".*", **kwargs):
        super().__init__(env, **kwargs)
        self.body_names = resolve_matching_names(
            body_names, self.command_manager.tracking_body_names
        )[1]
        self.body_indices_tracking = [
            self.command_manager.tracking_body_names.index(name)
            for name in self.body_names
        ]

    def update(self):
        body_pos_error = self.command_manager.body_pos_error_local[:, self.body_indices_tracking]
        self.error[:] = body_pos_error.max(dim=1).values
        super().update()

class cum_body_ori_error_local(_cum_error_mixin, RobotTrackTermination):
    def __init__(self, env, body_names: str | List[str] = ".*", **kwargs):
        super().__init__(env, **kwargs)
        self.body_names = resolve_matching_names(
            body_names, self.command_manager.tracking_body_names
        )[1]
        self.body_indices_tracking = [
            self.command_manager.tracking_body_names.index(name)
            for name in self.body_names
        ]

    def update(self):
        body_ori_error = self.command_manager.body_ori_error_local[:, self.body_indices_tracking]
        self.error[:] = body_ori_error.max(dim=1).values
        super().update()
        # print("body ori error local, value:", self.error)
        # print("body ori error local,  step:", self._cum_error_mixin__cum_steps)
        # print("body ori error local, max indices:", [self.body_names[i.item()] for i in body_ori_error.argmax(dim=1)])


class cum_joint_pos_error(_cum_error_mixin, RobotTrackTermination):
    def __init__(self, env, joint_names: str | List[str] = ".*", **kwargs):
        super().__init__(env, **kwargs)
        self.joint_names = resolve_matching_names(
            joint_names, self.command_manager.tracking_joint_names
        )[1]
        self.joint_indices_tracking = [
            self.command_manager.tracking_joint_names.index(name)
            for name in self.joint_names
        ]

    def update(self):
        joint_pos_error = self.command_manager.joint_pos_error[:, self.joint_indices_tracking]
        self.error[:] = joint_pos_error.max(dim=1).values
        super().update()
