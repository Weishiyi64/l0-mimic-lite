"""Feet-related reward aliases for mimic-lite tasks."""

import active_adaptation as aa
from mimic_lite.tasks.command import RobotTracking
from active_adaptation.envs.mdp.rewards.base import Reward as BaseReward
from active_adaptation.envs.utils import find_bodies, find_sensor_bodies
from mimic_lite.tasks.rewards.foot_endpoints import (
    L0_FOOT_CAPSULE_RADIUS,
    foot_capsule_surface_heights_w,
    foot_sole_points_w,
    l0_foot_capsule_segments,
    l0_foot_support_polygon_offsets,
    point_to_convex_polygon_distance_2d,
    reference_foot_contact_mask,
)
from typing import TYPE_CHECKING, cast
import torch

if aa.get_backend() == "isaaclab":
    from isaaclab.sensors import ContactSensor as IsaacContactSensor
elif aa.get_backend() == "mjlab":
    from mjlab.sensor import ContactSensor as MJLabContactSensor

if TYPE_CHECKING:
    from mjlab.viewer.viser import ViserMujocoScene

TrackReward = BaseReward[RobotTracking]


def _select_tracking_body_names(
    command_manager: RobotTracking,
    body_names: str | list[str],
) -> tuple[list[int], list[str]]:
    available_body_names = list(command_manager.tracking_body_names)
    _, matched_body_names = find_bodies(command_manager.asset, body_names)
    matched_name_set = set(matched_body_names)
    selected_body_names = [
        body_name for body_name in available_body_names if body_name in matched_name_set
    ]
    if not selected_body_names:
        raise RuntimeError("No matched feet in tracking bodies.")
    selected_body_indices = [
        available_body_names.index(body_name) for body_name in selected_body_names
    ]
    return selected_body_indices, selected_body_names


def _foot_clearance_heights(
    command_manager: RobotTracking,
    body_indices: list[int],
    ground_height: torch.Tensor,
    *,
    use_sole_endpoints: bool,
    capsule_segments: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference and robot heights above ground at the lowest capsule surface."""
    indices = body_indices
    ref_pos = command_manager.ref_body_pos_w[:, indices]
    robot_pos = command_manager.robot_body_link_pos_w[:, indices]
    if use_sole_endpoints:
        if capsule_segments is None:
            raise ValueError(
                "capsule_segments required when use_sole_endpoints is true"
            )
        _, ref_height = foot_capsule_surface_heights_w(
            ref_pos,
            command_manager.ref_body_quat_w[:, indices],
            capsule_segments,
            L0_FOOT_CAPSULE_RADIUS,
        )
        _, robot_height = foot_capsule_surface_heights_w(
            robot_pos,
            command_manager.robot_body_link_quat_w[:, indices],
            capsule_segments,
            L0_FOOT_CAPSULE_RADIUS,
        )
        return ref_height - ground_height, robot_height - ground_height
    return ref_pos[..., 2] - ground_height, robot_pos[..., 2] - ground_height


def _reference_foot_contact_mask(
    command_manager: RobotTracking,
    body_names: list[str],
    ref_foot_height: torch.Tensor,
    ref_foot_lin_vel_w: torch.Tensor,
    height_threshold: float,
    speed_threshold: float,
) -> torch.Tensor:
    """Use motion contact labels when available, otherwise infer from kinematics."""
    labeled_contact = getattr(command_manager, "ref_foot_contact", None)
    if labeled_contact is not None:
        source_names = list(command_manager.reference_contact_body_names)
        try:
            source_indices = [source_names.index(name) for name in body_names]
        except ValueError as error:
            raise RuntimeError(
                "reward foot names are not covered by reference_contact_body_names"
            ) from error
        return labeled_contact[:, source_indices].bool()
    if getattr(command_manager, "require_reference_contact_mask", False):
        raise RuntimeError("required motion reference contact mask is unavailable")
    return reference_foot_contact_mask(
        ref_foot_height,
        ref_foot_lin_vel_w,
        height_threshold,
        speed_threshold,
    )


def _reference_airborne_foot_mask(
    ref_contact: torch.Tensor,
    ref_foot_height: torch.Tensor,
    min_reference_height: float,
) -> torch.Tensor:
    """Select each reference non-contact foot that is clearly above ground."""
    return ~ref_contact.bool() & ref_foot_height.ge(min_reference_height)


def _reference_flight_phase_masks(
    ref_contact_future: torch.Tensor,
    reward_step_index: int,
    lookahead_steps: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return labeled flight and high-confidence pre-flight masks.

    Pre-flight is recognized only when every available look-ahead frame is a
    two-foot non-contact frame.  This makes a short isolated ``[0, 0]`` label
    unable to activate take-off shaping.
    """
    if ref_contact_future.ndim != 3 or ref_contact_future.shape[-1] != 2:
        raise ValueError(
            "ref_contact_future must have shape [num_envs, future_steps, 2]"
        )
    if lookahead_steps <= 0:
        raise ValueError("lookahead_steps must be positive")
    if not 0 <= reward_step_index < ref_contact_future.shape[1]:
        raise ValueError("reward_step_index is outside ref_contact_future")

    current_flight = ~ref_contact_future[:, reward_step_index].bool().any(dim=1)
    lookahead_end = min(
        ref_contact_future.shape[1], reward_step_index + lookahead_steps + 1
    )
    future_contact = ref_contact_future[:, reward_step_index + 1 : lookahead_end]
    if future_contact.shape[1] < lookahead_steps:
        raise ValueError(
            "reference buffer does not contain the requested flight look-ahead"
        )
    sustained_future_flight = (~future_contact.bool().any(dim=-1)).all(dim=1)
    return current_flight, ~current_flight & sustained_future_flight


def _flight_tracking_reward(
    error: torch.Tensor,
    sigma: float,
) -> torch.Tensor:
    """Exponential scalar tracking reward used by flight-only terms."""
    return torch.exp(-error.square() / sigma**2).unsqueeze(1)


def _normalized_airborne_contact_penalty(
    active_foot: torch.Tensor,
    robot_contact: torch.Tensor,
) -> torch.Tensor:
    """Return a non-negative [0, 1] wrong-contact rate over active feet."""
    wrong_contact = active_foot & robot_contact.bool()
    active_count = active_foot.sum(dim=1, keepdim=True)
    return wrong_contact.float().sum(
        dim=1,
        keepdim=True,
    ) / active_count.clamp_min(1)


def _current_in_contact(contact_sensor, body_ids: torch.Tensor) -> torch.Tensor:
    """Return [N, B] in-contact mask using the configured history window."""
    if aa.get_backend() == "isaaclab":
        contact_sensor = cast(IsaacContactSensor, contact_sensor)
    elif aa.get_backend() == "mjlab":
        contact_sensor = cast(MJLabContactSensor, contact_sensor)

    data = contact_sensor.data

    # mjlab ContactSensor: [N, B, H, 3]
    force_history = getattr(data, "force_history", None)
    if force_history is not None:
        force_mag = force_history[:, body_ids].norm(dim=-1)  # [N, B, H]
        return force_mag.gt(0.0).any(dim=-1)

    # isaac ContactSensor: commonly [N, H, B, 3], but keep robust to [N, B, H, 3].
    current_contact_time = getattr(data, "current_contact_time", None)
    if current_contact_time is not None:
        return current_contact_time[:, body_ids] > 1e-6

    raise RuntimeError("Contact sensor does not expose usable contact fields.")


class feet_slip(TrackReward, namespace="mimic_lite"):
    def __init__(
        self,
        env,
        body_names: str,
        weight: float,
        tolerance: float = 0.0,
        **kwargs,
    ):
        super().__init__(env, weight=weight, **kwargs)
        self.asset = self.env.scene.articulations["robot"]
        self.contact_sensor = self.env.scene.sensors["contact_forces"]
        articulation_body_ids, self.body_names = find_bodies(self.asset, body_names)
        self.articulation_body_ids = torch.as_tensor(
            articulation_body_ids,
            device=self.device,
        )
        sensor_ids, sensor_names = find_sensor_bodies(
            self.asset,
            self.contact_sensor,
            self.body_names,
        )
        if set(sensor_names) != set(self.body_names):
            missing = sorted(set(self.body_names) - set(sensor_names))
            raise RuntimeError(
                f"feet_slip: missing feet in contact sensor: {missing}"
            )
        self.sensor_body_ids = torch.as_tensor(sensor_ids, device=self.device)
        self.tolerance = tolerance

    def _compute(self):
        in_contact_step = _current_in_contact(self.contact_sensor, self.sensor_body_ids)
        feet_vel = self.asset.data.body_com_lin_vel_w[:, self.articulation_body_ids, :2]
        feet_vel = (feet_vel.norm(dim=-1) - self.tolerance).clamp(min=0.0, max=1.0)
        slip = (in_contact_step * feet_vel).sum(dim=1, keepdim=True)
        return -slip


class swing_foot_height_exp(TrackReward, namespace="mimic_lite"):
    """Reward missing height for each reference foot that should be airborne.

    Reference contact and exact capsule-surface clearance jointly gate each foot. This covers both
    single-support swing and two-foot flight while filtering near-ground
    non-contact label noise. The one-sided error does not penalize a slightly
    higher-than-reference foot, and averaging over active feet keeps the output
    in [0, 1] for both one- and two-foot activation.

    On L0 the ankle-roll body origin sits above four foot capsules, so
    ``use_sole_endpoints=True`` transforms all eight capsule segment endpoints,
    subtracts the capsule radius, and gates on the lowest collision surface.
    """

    def __init__(
        self,
        env,
        body_names: str | list[str],
        weight: float,
        sigma: float = 0.03,
        min_reference_height: float = 0.10,
        reference_contact_height: float = 0.07,
        reference_contact_speed: float = 0.25,
        tolerance: float = 0.005,
        clearance_margin: float = 0.0,
        use_sole_endpoints: bool = False,
        **kwargs,
    ):
        super().__init__(env, weight=weight, **kwargs)
        if sigma <= 0.0:
            raise ValueError("swing_foot_height_exp sigma must be positive")
        if clearance_margin < 0.0:
            raise ValueError("swing_foot_height_exp clearance_margin must be non-negative")
        if min_reference_height <= reference_contact_height:
            raise ValueError(
                "min_reference_height must exceed reference_contact_height"
            )
        self.body_indices_tracking, self.body_names = (
            _select_tracking_body_names(self.command_manager, body_names)
        )
        if len(self.body_indices_tracking) != 2:
            raise ValueError(
                "swing_foot_height_exp requires exactly two foot bodies"
            )
        self.sigma = float(sigma)
        self.min_reference_height = float(min_reference_height)
        self.reference_contact_height = float(reference_contact_height)
        self.reference_contact_speed = float(reference_contact_speed)
        self.tolerance = float(tolerance)
        self.clearance_margin = float(clearance_margin)
        self.use_sole_endpoints = bool(use_sole_endpoints)
        self.capsule_segments = (
            l0_foot_capsule_segments(self.device, torch.float32)
            if self.use_sole_endpoints
            else None
        )

    def _compute(self):
        indices = self.body_indices_tracking
        ground_height = self.env.scene.env_origins[:, None, 2]
        ref_height, robot_height = _foot_clearance_heights(
            self.command_manager,
            indices,
            ground_height,
            use_sole_endpoints=self.use_sole_endpoints,
            capsule_segments=self.capsule_segments,
        )
        ref_vel = self.command_manager.ref_body_lin_vel_w[:, indices]
        ref_contact = _reference_foot_contact_mask(
            self.command_manager,
            self.body_names,
            ref_height,
            ref_vel,
            self.reference_contact_height,
            self.reference_contact_speed,
        )
        active_foot = _reference_airborne_foot_mask(
            ref_contact,
            ref_height,
            self.min_reference_height,
        )
        shortfall = (
            ref_height
            + self.clearance_margin
            - robot_height
            - self.tolerance
        ).clamp_min(0.0)
        per_foot_reward = torch.exp(-shortfall.square() / self.sigma**2)
        # Dense lift shaping: standing with an 8 cm shortfall used to yield
        # ~0 under sigma=0.03, so the policy never left the planted local
        # optimum. Mix a linear clearance term so partial lifts get credit.
        linear = (1.0 - (shortfall / 0.12).clamp(0.0, 1.0))
        per_foot_reward = 0.5 * per_foot_reward + 0.5 * linear
        active_count = active_foot.sum(dim=1, keepdim=True)
        reward = (per_foot_reward * active_foot).sum(
            dim=1, keepdim=True
        ) / active_count.clamp_min(1)
        return reward, active_count > 0


class swing_foot_contact_penalty(TrackReward, namespace="mimic_lite"):
    """Penalize contact by each reference foot that should be airborne.

    Height-only terms cannot stop a toe capsule from staying on the ground
    while the ankle body origin already looks high enough.  This term uses the
    contact sensor on the foot bodies, so any planted toe/heel capsule counts.
    It returns a non-positive wrong-contact rate normalized by active-foot
    count, keeping the output in [-1, 0] during both swing and two-foot flight.
    """

    def __init__(
        self,
        env,
        body_names: str | list[str],
        weight: float,
        reference_contact_height: float = 0.015,
        reference_contact_speed: float = 0.25,
        min_reference_height: float = 0.03,
        use_sole_endpoints: bool = True,
        **kwargs,
    ):
        super().__init__(env, weight=weight, **kwargs)
        self.asset = self.env.scene.articulations["robot"]
        self.contact_sensor = self.env.scene.sensors["contact_forces"]
        self.body_indices_tracking, self.body_names = (
            _select_tracking_body_names(self.command_manager, body_names)
        )
        if len(self.body_indices_tracking) != 2:
            raise ValueError(
                "swing_foot_contact_penalty requires exactly two foot bodies"
            )
        sensor_ids, sensor_names = find_sensor_bodies(
            self.asset,
            self.contact_sensor,
            self.body_names,
        )
        if set(sensor_names) != set(self.body_names):
            missing = sorted(set(self.body_names) - set(sensor_names))
            raise RuntimeError(
                f"swing_foot_contact_penalty: missing feet in contact sensor: {missing}"
            )
        self.sensor_body_ids = torch.as_tensor(sensor_ids, device=self.device)
        self.reference_contact_height = float(reference_contact_height)
        self.reference_contact_speed = float(reference_contact_speed)
        self.min_reference_height = float(min_reference_height)
        self.use_sole_endpoints = bool(use_sole_endpoints)
        self.capsule_segments = (
            l0_foot_capsule_segments(self.device, torch.float32)
            if self.use_sole_endpoints
            else None
        )

    def _compute(self):
        ground_height = self.env.scene.env_origins[:, None, 2]
        ref_height, _ = _foot_clearance_heights(
            self.command_manager,
            self.body_indices_tracking,
            ground_height,
            use_sole_endpoints=self.use_sole_endpoints,
            capsule_segments=self.capsule_segments,
        )
        ref_vel = self.command_manager.ref_body_lin_vel_w[:, self.body_indices_tracking]
        ref_contact = _reference_foot_contact_mask(
            self.command_manager,
            self.body_names,
            ref_height,
            ref_vel,
            self.reference_contact_height,
            self.reference_contact_speed,
        )
        active_foot = _reference_airborne_foot_mask(
            ref_contact,
            ref_height,
            self.min_reference_height,
        )
        robot_contact = _current_in_contact(self.contact_sensor, self.sensor_body_ids)
        penalty = _normalized_airborne_contact_penalty(
            active_foot,
            robot_contact,
        )
        return -penalty, active_foot.any(dim=1, keepdim=True)


class _l0_flight_reward(TrackReward, namespace="mimic_lite"):
    """Shared exact-foot geometry and reference-phase gating for flight."""

    def __init__(
        self,
        env,
        body_names: str | list[str],
        weight: float,
        sigma: float,
        min_reference_clearance: float = 0.03,
        **kwargs,
    ):
        super().__init__(env, weight=weight, **kwargs)
        if sigma <= 0.0:
            raise ValueError("flight reward sigma must be positive")
        if min_reference_clearance <= 0.0:
            raise ValueError("min_reference_clearance must be positive")
        self.body_indices_tracking, self.body_names = (
            _select_tracking_body_names(self.command_manager, body_names)
        )
        if len(self.body_indices_tracking) != 2:
            raise ValueError("flight rewards require exactly two foot bodies")
        self.sigma = float(sigma)
        self.min_reference_clearance = float(min_reference_clearance)
        self.capsule_segments = l0_foot_capsule_segments(
            self.device, torch.float32
        )

    def _current_reference_flight(self) -> torch.Tensor:
        ref_contact = getattr(self.command_manager, "ref_foot_contact", None)
        if ref_contact is None:
            raise RuntimeError("flight rewards require reference contact labels")
        ground_height = self.env.scene.env_origins[:, None, 2]
        ref_height, _ = _foot_clearance_heights(
            self.command_manager,
            self.body_indices_tracking,
            ground_height,
            use_sole_endpoints=True,
            capsule_segments=self.capsule_segments,
        )
        labeled_flight = ~ref_contact.bool().any(dim=1)
        geometric_flight = ref_height.amin(dim=1).ge(
            self.min_reference_clearance
        )
        return labeled_flight & geometric_flight


class flight_root_z_tracking_exp(_l0_flight_reward, namespace="mimic_lite"):
    """Track root height only during verified reference two-foot flight."""

    def __init__(self, env, root_body_name: str, **kwargs):
        super().__init__(env, **kwargs)
        root_indices, _ = _select_tracking_body_names(
            self.command_manager, [root_body_name]
        )
        if len(root_indices) != 1:
            raise ValueError("flight_root_z_tracking_exp requires one root body")
        self.root_body_index = root_indices[0]

    def _compute(self):
        error = (
            self.command_manager.ref_body_pos_w[:, self.root_body_index, 2]
            - self.command_manager.robot_body_link_pos_w[
                :, self.root_body_index, 2
            ]
        ).abs()
        active = self._current_reference_flight().unsqueeze(1)
        return _flight_tracking_reward(error, self.sigma), active


class flight_root_vz_tracking_exp(_l0_flight_reward, namespace="mimic_lite"):
    """Track vertical root velocity through take-off preparation and flight."""

    def __init__(
        self,
        env,
        root_body_name: str,
        lookahead_steps: int = 3,
        **kwargs,
    ):
        super().__init__(env, **kwargs)
        if lookahead_steps <= 0:
            raise ValueError("lookahead_steps must be positive")
        root_indices, _ = _select_tracking_body_names(
            self.command_manager, [root_body_name]
        )
        if len(root_indices) != 1:
            raise ValueError("flight_root_vz_tracking_exp requires one root body")
        self.root_body_index = root_indices[0]
        self.lookahead_steps = int(lookahead_steps)

    def _compute(self):
        ref_contact_future = getattr(
            self.command_manager, "ref_foot_contact_future", None
        )
        if ref_contact_future is None:
            raise RuntimeError("flight rewards require future contact labels")
        _, preflight = _reference_flight_phase_masks(
            ref_contact_future,
            self.command_manager.reward_current_step_index,
            self.lookahead_steps,
        )
        active = self._current_reference_flight() | preflight
        error = (
            self.command_manager.ref_body_lin_vel_w[
                :, self.root_body_index, 2
            ]
            - self.command_manager.robot_body_lin_vel_w[
                :, self.root_body_index, 2
            ]
        ).abs()
        return _flight_tracking_reward(error, self.sigma), active.unsqueeze(1)


class flight_common_clearance_exp(_l0_flight_reward, namespace="mimic_lite"):
    """Reward the lower of the two exact sole clearances during flight.

    Taking the minimum across feet prevents one high foot from hiding a
    planted or barely lifted contralateral foot.
    """

    def __init__(
        self,
        env,
        tolerance: float = 0.005,
        clearance_margin: float = 0.005,
        **kwargs,
    ):
        super().__init__(env, **kwargs)
        if tolerance < 0.0 or clearance_margin < 0.0:
            raise ValueError(
                "flight clearance tolerance and margin must be non-negative"
            )
        self.tolerance = float(tolerance)
        self.clearance_margin = float(clearance_margin)

    def _compute(self):
        ground_height = self.env.scene.env_origins[:, None, 2]
        ref_height, robot_height = _foot_clearance_heights(
            self.command_manager,
            self.body_indices_tracking,
            ground_height,
            use_sole_endpoints=True,
            capsule_segments=self.capsule_segments,
        )
        ref_common = ref_height.amin(dim=1)
        robot_common = robot_height.amin(dim=1)
        shortfall = (
            ref_common
            + self.clearance_margin
            - robot_common
            - self.tolerance
        ).clamp_min(0.0)
        active = self._current_reference_flight().unsqueeze(1)
        return _flight_tracking_reward(shortfall, self.sigma), active



class single_support_com_exp(TrackReward, namespace="mimic_lite"):
    """Keep whole-body CoM near the actual support foot in single support."""

    supported_backends = ("mjlab",)

    def __init__(
        self,
        env,
        body_names: str | list[str],
        weight: float,
        sigma: float = 0.04,
        tolerance: float = 0.01,
        reference_contact_height: float = 0.07,
        reference_contact_speed: float = 0.25,
        use_sole_endpoints: bool = False,
        **kwargs,
    ):
        super().__init__(env, weight=weight, **kwargs)
        if sigma <= 0.0:
            raise ValueError("single_support_com_exp sigma must be positive")
        self.asset = self.env.scene.articulations["robot"]
        self.body_indices_tracking, self.body_names = (
            _select_tracking_body_names(self.command_manager, body_names)
        )
        if len(self.body_indices_tracking) != 2:
            raise ValueError(
                "single_support_com_exp requires exactly two foot bodies"
            )
        indexing = self.asset.data.indexing
        self.global_body_ids = indexing.body_ids
        self.sigma = float(sigma)
        self.tolerance = float(tolerance)
        self.reference_contact_height = float(reference_contact_height)
        self.reference_contact_speed = float(reference_contact_speed)
        self.use_sole_endpoints = bool(use_sole_endpoints)
        self.capsule_segments = (
            l0_foot_capsule_segments(self.device, torch.float32)
            if self.use_sole_endpoints
            else None
        )

    def _compute(self):
        indices = self.body_indices_tracking
        ground_height = self.env.scene.env_origins[:, None, 2]
        ref_height, _ = _foot_clearance_heights(
            self.command_manager,
            indices,
            ground_height,
            use_sole_endpoints=self.use_sole_endpoints,
            capsule_segments=self.capsule_segments,
        )
        ref_vel = self.command_manager.ref_body_lin_vel_w[:, indices]
        ref_contact = _reference_foot_contact_mask(
            self.command_manager,
            self.body_names,
            ref_height,
            ref_vel,
            self.reference_contact_height,
            self.reference_contact_speed,
        )
        single_support = ref_contact.sum(dim=1, keepdim=True) == 1

        sim_data = self.asset.data.data
        body_com_pos_w = sim_data.xipos[:, self.global_body_ids]
        body_mass = self.env.sim.model.body_mass[:, self.global_body_ids]
        total_mass = body_mass.sum(dim=1, keepdim=True).clamp_min(1e-6)
        com_xy = (
            body_com_pos_w[..., :2] * body_mass.unsqueeze(-1)
        ).sum(dim=1) / total_mass

        robot_foot_xy = self.command_manager.robot_body_link_pos_w[
            :, indices, :2
        ]
        support_foot_xy = (
            robot_foot_xy * ref_contact.unsqueeze(-1)
        ).sum(dim=1)
        support_error = (
            (com_xy - support_foot_xy).norm(dim=-1, keepdim=True)
            - self.tolerance
        ).clamp_min(0.0)
        reward = torch.exp(-support_error.square() / self.sigma**2)
        return reward, single_support


class single_support_polygon_com_exp(TrackReward, namespace="mimic_lite"):
    """Keep the CoM projection inside the robot's actual support-foot polygon.

    The term is evaluated during reference single support. If the robot does
    not have exactly one contacting foot, the active frame receives zero. When
    it does, the four transformed L0 sole points define the support polygon;
    CoM positions inside it receive full reward and only outside distance is
    shaped by the exponential kernel.
    """

    supported_backends = ("mjlab",)

    def __init__(
        self,
        env,
        body_names: str | list[str],
        weight: float,
        sigma: float = 0.08,
        tolerance: float = 0.0,
        reference_contact_height: float = 0.015,
        reference_contact_speed: float = 0.25,
        use_sole_endpoints: bool = True,
        **kwargs,
    ):
        super().__init__(env, weight=weight, **kwargs)
        if sigma <= 0.0:
            raise ValueError("single_support_polygon_com_exp sigma must be positive")
        if not use_sole_endpoints:
            raise ValueError("single_support_polygon_com_exp requires sole endpoints")

        self.asset = self.env.scene.articulations["robot"]
        self.contact_sensor = self.env.scene.sensors["contact_forces"]
        self.body_indices_tracking, self.body_names = (
            _select_tracking_body_names(self.command_manager, body_names)
        )
        if len(self.body_indices_tracking) != 2:
            raise ValueError(
                "single_support_polygon_com_exp requires exactly two foot bodies"
            )
        sensor_ids, sensor_names = find_sensor_bodies(
            self.asset,
            self.contact_sensor,
            self.body_names,
        )
        if set(sensor_names) != set(self.body_names):
            missing = sorted(set(self.body_names) - set(sensor_names))
            raise RuntimeError(
                "single_support_polygon_com_exp: missing feet in contact sensor: "
                f"{missing}"
            )

        self.sensor_body_ids = torch.as_tensor(sensor_ids, device=self.device)
        self.global_body_ids = self.asset.data.indexing.body_ids
        self.sigma = float(sigma)
        self.tolerance = float(tolerance)
        self.reference_contact_height = float(reference_contact_height)
        self.reference_contact_speed = float(reference_contact_speed)
        self.capsule_segments = l0_foot_capsule_segments(
            self.device,
            torch.float32,
        )
        self.support_polygon_offsets = l0_foot_support_polygon_offsets(
            self.device,
            torch.float32,
        )

    def _compute(self):
        indices = self.body_indices_tracking
        ground_height = self.env.scene.env_origins[:, None, 2]
        ref_height, _ = _foot_clearance_heights(
            self.command_manager,
            indices,
            ground_height,
            use_sole_endpoints=True,
            capsule_segments=self.capsule_segments,
        )
        ref_vel = self.command_manager.ref_body_lin_vel_w[:, indices]
        ref_contact = _reference_foot_contact_mask(
            self.command_manager,
            self.body_names,
            ref_height,
            ref_vel,
            self.reference_contact_height,
            self.reference_contact_speed,
        )
        reference_single_support = ref_contact.sum(dim=1, keepdim=True) == 1

        actual_contact = _current_in_contact(
            self.contact_sensor,
            self.sensor_body_ids,
        )
        actual_single_support = actual_contact.sum(dim=1, keepdim=True) == 1

        sim_data = self.asset.data.data
        body_com_pos_w = sim_data.xipos[:, self.global_body_ids]
        body_mass = self.env.sim.model.body_mass[:, self.global_body_ids]
        total_mass = body_mass.sum(dim=1, keepdim=True).clamp_min(1e-6)
        com_xy = (
            body_com_pos_w[..., :2] * body_mass.unsqueeze(-1)
        ).sum(dim=1) / total_mass

        robot_foot_pos_w = self.command_manager.robot_body_link_pos_w[:, indices]
        robot_foot_quat_w = self.command_manager.robot_body_link_quat_w[:, indices]
        sole_points_xy = foot_sole_points_w(
            robot_foot_pos_w,
            robot_foot_quat_w,
            self.support_polygon_offsets,
        )[..., :2]
        support_polygon_xy = (
            sole_points_xy * actual_contact[..., None, None].float()
        ).sum(dim=1)

        outside_distance = point_to_convex_polygon_distance_2d(
            com_xy,
            support_polygon_xy,
        ).unsqueeze(-1)
        outside_error = (outside_distance - self.tolerance).clamp_min(0.0)
        reward = torch.exp(-outside_error.square() / self.sigma**2)
        reward = reward * actual_single_support.float()
        return reward, reference_single_support


class feet_air_time(TrackReward, namespace="mimic_lite"):
    supported_backends = ("isaaclab", "mjlab")

    def __init__(
        self,
        env,
        body_names: str | list[str],
        thres: float,
        weight: float,
        height_range: tuple[float, float] | list[float] = (0.035, 0.155),
        time_factor_range: tuple[float, float] | list[float] = (0.2, 2.0),
        body2_names: str | list[str] | None = None,
        debug_first_contact_color: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 1.0),
        debug_air_color: tuple[float, float, float, float] = (0.1, 0.4, 1.0, 1.0),
        **kwargs,
    ):
        super().__init__(env, weight=weight, **kwargs)
        self.asset = self.env.scene.articulations["robot"]
        self.contact_sensor: "IsaacContactSensor" | "MJLabContactSensor" = self.env.scene.sensors["contact_forces"]
        body_indices, matched_body_names = find_bodies(self.asset, body_names)
        self.body_indices = torch.as_tensor(
            body_indices, dtype=torch.long, device=self.device
        )
        if body2_names is None:
            self.body2_indices = self.body_indices
        else:
            body2_indices, _ = find_bodies(self.asset, body2_names)
            self.body2_indices = torch.as_tensor(
                body2_indices, dtype=torch.long, device=self.device
            )
            if len(self.body2_indices) != len(self.body_indices):
                raise ValueError(
                    "body2_names must match body_names length for feet_air_time."
                )

        sensor_ids, sensor_names = find_sensor_bodies(
            self.asset,
            self.contact_sensor,
            matched_body_names,
        )
        if set(sensor_names) != set(matched_body_names):
            missing = sorted(set(matched_body_names) - set(sensor_names))
            raise RuntimeError(
                f"feet_air_time: missing feet in contact sensor: {missing}"
            )

        self.sensor_body_ids = torch.as_tensor(sensor_ids, device=self.device)
        self.current_contact = torch.zeros(
            self.num_envs, len(self.sensor_body_ids), dtype=torch.bool, device=self.device
        )
        self.prev_contact = torch.zeros_like(self.current_contact)
        self.is_first_contact = torch.zeros_like(self.current_contact)

        self.current_air_time = torch.zeros_like(self.current_contact, dtype=torch.float32)
        self.reward_time = torch.zeros_like(self.current_air_time)
        self.air_ratio = torch.zeros_like(self.current_air_time)

        self.thres = thres
        if len(height_range) != 2:
            raise ValueError("height_range must have exactly two values for feet_air_time.")
        if len(time_factor_range) != 2:
            raise ValueError("time_factor_range must have exactly two values for feet_air_time.")
        self.air_h_low = float(height_range[0])
        self.air_h_high = float(height_range[1])
        self.air_h_span = max(self.air_h_high - self.air_h_low, 1e-6)
        self.air_time_factor_low = float(time_factor_range[0])
        self.air_time_factor_high = float(time_factor_range[1])
        self.air_time_factor_span = self.air_time_factor_high - self.air_time_factor_low

        self.debug_first_contact_color = debug_first_contact_color
        self.debug_air_color = debug_air_color
        self.debug_first_contact_size = 0.2
        self.debug_air_size = 0.2

    def reset(self, env_ids):
        self.current_contact[env_ids] = False
        self.prev_contact[env_ids] = False
        self.is_first_contact[env_ids] = False
        self.current_air_time[env_ids] = 0.0
        self.reward_time[env_ids] = 0.0
        self.air_ratio[env_ids] = 0.0

    def update(self):
        self.prev_contact[:] = self.current_contact
        self.current_contact[:] = _current_in_contact(
            self.contact_sensor, self.sensor_body_ids
        )
        self.is_first_contact[:] = (~self.prev_contact) & self.current_contact

        feet_height = torch.minimum(
            self.asset.data.body_link_pos_w[:, self.body_indices, 2],
            self.asset.data.body_link_pos_w[:, self.body2_indices, 2],
        )
        air_ratio = ((feet_height - self.air_h_low) / self.air_h_span).clamp(0.0, 1.0)
        self.air_ratio.copy_(air_ratio)
        # print(feet_height[0])
        # print(air_ratio[0])
        air_time_factor = self.air_time_factor_low + air_ratio * self.air_time_factor_span

        self.current_air_time += self.env.step_dt * air_time_factor
        self.reward_time.copy_(self.current_air_time)
        self.current_air_time.masked_fill_(self.current_contact, 0.0)

    def _compute(self):
        reward = torch.sum(
            (self.reward_time - self.thres).clamp_max(0.0) * self.is_first_contact,
            dim=1,
            keepdim=True,
        )
        reward *= ~self.command_manager.is_standing_env
        return reward

    def debug_draw(self):
        positions = self.asset.data.body_link_pos_w[:, self.body_indices].clone()
        first_contact = self.is_first_contact
        in_air = ~self.current_contact
        air_ratio = self.air_ratio

        if aa.get_backend() == "isaaclab":
            debug_draw = getattr(self.env, "debug_draw", None)
            if debug_draw is None:
                return

            positions = positions.detach().cpu()
            first_contact = first_contact.detach().cpu()
            in_air = in_air.detach().cpu()
            air_ratio = air_ratio.detach().cpu()

            first_contact_points = positions[first_contact]
            if first_contact_points.numel() > 0:
                debug_draw.point(
                    first_contact_points,
                    color=self.debug_first_contact_color,
                    size=self.debug_first_contact_size,
                )

            air_points = positions[in_air]
            air_sizes = (air_ratio[in_air] * self.debug_air_size).tolist()
            if air_points.numel() > 0 and air_sizes:
                debug_draw._draw.draw_points(
                    air_points.reshape(-1, 3).tolist(),
                    [self.debug_air_color] * len(air_sizes),
                    air_sizes,
                )
            return

        viewer = getattr(self.env.sim, "viewer", None)
        if viewer is None:
            return
        scene: "ViserMujocoScene" | None = getattr(viewer, "scene", None)
        if scene is None:
            return

        positions = positions.detach().cpu()
        first_contact = first_contact.detach().cpu()
        in_air = in_air.detach().cpu()
        air_ratio = air_ratio.detach().cpu()

        if scene.show_all_envs or self.num_envs == 1:
            env_ids = range(self.num_envs)
        else:
            env_ids = [int(scene.env_idx)]

        for env_idx in env_ids:
            for body_idx in range(len(self.body_indices)):
                if first_contact[env_idx, body_idx]:
                    # print(f"env {env_idx} body {body_idx} first contact, size {self.debug_first_contact_size}")
                    scene.add_sphere(
                        positions[env_idx, body_idx],
                        self.debug_first_contact_size,
                        self.debug_first_contact_color,
                    )
                if in_air[env_idx, body_idx]:
                    # print(f"env {env_idx} body {body_idx} in air, size {self.debug_air_size}")
                    scene.add_sphere(
                        positions[env_idx, body_idx],
                        self.debug_air_size * float(air_ratio[env_idx, body_idx]),
                        self.debug_air_color,
                    )


class feet_contact_count(TrackReward, namespace="mimic_lite"):
    supported_backends = ("isaaclab", "mjlab")

    def __init__(self, env, body_names: str, weight: float, enabled: bool = True):
        super().__init__(env, weight=weight, enabled=enabled)
        self.asset = self.env.scene.articulations["robot"]
        self.contact_sensor: "IsaacContactSensor" | "MJLabContactSensor" = self.env.scene.sensors["contact_forces"]

        body_ids, self.body_names = find_sensor_bodies(
            self.asset,
            self.contact_sensor,
            body_names,
        )
        self.body_ids = torch.as_tensor(body_ids, device=self.env.device)
        self.current_contact = torch.zeros(
            self.num_envs, len(self.body_ids), dtype=torch.bool, device=self.device
        )
        self.prev_contact = torch.zeros_like(self.current_contact)
        self.is_first_contact = torch.zeros_like(self.current_contact)

    def reset(self, env_ids):
        self.current_contact[env_ids] = False
        self.prev_contact[env_ids] = False
        self.is_first_contact[env_ids] = False

    def update(self):
        self.prev_contact[:] = self.current_contact
        self.current_contact[:] = _current_in_contact(
            self.contact_sensor, self.body_ids
        )
        self.is_first_contact[:] = (~self.prev_contact) & self.current_contact

    def _compute(self):
        return self.is_first_contact.float().mean(1, keepdim=True)


class feet_contact_duration(TrackReward, namespace="mimic_lite"):
    supported_backends = ("isaaclab", "mjlab")

    def __init__(self, env, body_names: str, weight: float, enabled: bool = True):
        super().__init__(env, weight=weight, enabled=enabled)
        self.asset = self.env.scene.articulations["robot"]
        self.contact_sensor: "IsaacContactSensor" | "MJLabContactSensor" = self.env.scene.sensors["contact_forces"]

        body_ids, self.body_names = find_sensor_bodies(
            self.asset,
            self.contact_sensor,
            body_names,
        )
        self.body_ids = torch.as_tensor(body_ids, device=self.env.device)
        self.current_contact = torch.zeros(
            self.num_envs, len(self.body_ids), dtype=torch.bool, device=self.device
        )

    def reset(self, env_ids):
        self.current_contact[env_ids] = False

    def update(self):
        self.current_contact[:] = _current_in_contact(
            self.contact_sensor, self.body_ids
        )

    def _compute(self):
        return self.current_contact.float().mean(1, keepdim=True)

