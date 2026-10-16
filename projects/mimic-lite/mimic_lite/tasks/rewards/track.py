from mimic_lite.tasks.command import RobotTracking

from active_adaptation.envs.mdp.rewards.base import Reward as BaseReward
from active_adaptation.envs.utils import find_bodies, find_joints, find_sensor_bodies
from active_adaptation.utils.math import (
    quat_angle_magnitude,
    quat_conjugate,
    quat_mul,
    quat_rotate,
)
from mimic_lite.assets.l0_upper_body_kinematics import (
    L0UpperBodyKinematics,
    l0_asset_mjcf_path,
    load_l0_upper_body_kinematics,
)

from typing import List, Sequence, TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from mjlab.sensor import ContactSensor

TrackReward = BaseReward[RobotTracking]


class WindowedRootDisplacementBuffer:
    """Track XY displacement residuals without crossing episode boundaries."""

    def __init__(
        self,
        num_envs: int,
        history_steps: Sequence[int],
        device: torch.device | str,
    ):
        self.history_steps = tuple(sorted(set(int(step) for step in history_steps)))
        if not self.history_steps or self.history_steps[0] <= 0:
            raise ValueError("history_steps must contain positive integers")
        self.capacity = self.history_steps[-1] + 1
        self.robot_history = torch.zeros(num_envs, self.capacity, 2, device=device)
        self.reference_history = torch.zeros_like(self.robot_history)
        self.valid_steps = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.write_index = 0

    def reset(self, env_ids: torch.Tensor) -> None:
        self.valid_steps[env_ids] = 0

    def update(
        self,
        robot_pos_xy: torch.Tensor,
        reference_pos_xy: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        current_error = robot_pos_xy - reference_pos_xy
        residual_sum = torch.zeros_like(current_error)
        for history_step in self.history_steps:
            history_index = (self.write_index - history_step) % self.capacity
            past_error = (
                self.robot_history[:, history_index]
                - self.reference_history[:, history_index]
            )
            valid = self.valid_steps >= history_step
            residual_sum.add_(
                torch.where(valid[:, None], current_error - past_error, current_error)
            )

        mean_residual = residual_sum / len(self.history_steps)
        error = mean_residual.norm(dim=-1)
        self.robot_history[:, self.write_index] = robot_pos_xy
        self.reference_history[:, self.write_index] = reference_pos_xy
        self.write_index = (self.write_index + 1) % self.capacity
        self.valid_steps.add_(1).clamp_(max=self.capacity)
        return error, mean_residual


def _axis_quaternion(angle: torch.Tensor, axis: int) -> torch.Tensor:
    quaternion = torch.zeros(
        (*angle.shape, 4), device=angle.device, dtype=angle.dtype
    )
    half_angle = 0.5 * angle
    quaternion[..., 0] = torch.cos(half_angle)
    quaternion[..., axis + 1] = torch.sin(half_angle)
    return quaternion


# Names for the three upper-body links synthesized when motion NPZ files do not
# store them. Their geometry comes from the active asset's MJCF.
L0_HYBRID_PRIV_BODY_NAMES = (
    "left_elbow_roll_link",
    "right_elbow_roll_link",
    "neck_roll_link",
)
L0_HYBRID_ARM_JOINT_NAMES = (
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_elbow_roll_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_elbow_roll_joint",
)
L0_HYBRID_NECK_JOINT_NAMES = (
    "neck_yaw_joint",
    "neck_pitch_joint",
    "neck_roll_joint",
)


def fk_l0_elbow_roll_pose(
    root_pos_w: torch.Tensor,
    root_quat_w: torch.Tensor,
    arm_joints: torch.Tensor,
    kinematics: L0UpperBodyKinematics,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Elbow-roll poses from the active L0 MJCF kinematic chain."""
    if arm_joints.shape[-2:] != (2, 3):
        raise ValueError(f"arm_joints must end with (2, 3), got {tuple(arm_joints.shape)}")
    dtype = root_pos_w.dtype
    device = root_pos_w.device
    batch_shape = root_pos_w.shape[:-1]
    root_quat_sides = root_quat_w.unsqueeze(-2).expand(*batch_shape, 2, 4)
    shoulder_pos_root = torch.tensor(
        [item.pos for item in kinematics.shoulder_pitch],
        device=device,
        dtype=dtype,
    ).expand(*batch_shape, 2, 3)
    shoulder_quat_root = torch.tensor(
        [item.quat for item in kinematics.shoulder_pitch],
        device=device,
        dtype=dtype,
    ).expand(*batch_shape, 2, 4)
    shoulder_roll_offset = torch.tensor(
        [item.pos for item in kinematics.shoulder_roll],
        device=device,
        dtype=dtype,
    ).expand(*batch_shape, 2, 3)
    shoulder_roll_fixed_quat = torch.tensor(
        [item.quat for item in kinematics.shoulder_roll],
        device=device,
        dtype=dtype,
    ).expand(*batch_shape, 2, 4)
    elbow_offset = torch.tensor(
        [item.pos for item in kinematics.elbow_roll],
        device=device,
        dtype=dtype,
    ).expand(*batch_shape, 2, 3)
    elbow_fixed_quat = torch.tensor(
        [item.quat for item in kinematics.elbow_roll],
        device=device,
        dtype=dtype,
    ).expand(*batch_shape, 2, 4)

    shoulder_pos_w = root_pos_w.unsqueeze(-2) + quat_rotate(
        root_quat_sides, shoulder_pos_root
    )
    shoulder_quat_w = quat_mul(root_quat_sides, shoulder_quat_root)
    shoulder_quat_w = quat_mul(
        shoulder_quat_w, _axis_quaternion(arm_joints[..., 0], axis=1)
    )
    shoulder_roll_pos_w = shoulder_pos_w + quat_rotate(
        shoulder_quat_w, shoulder_roll_offset
    )
    shoulder_roll_quat_w = quat_mul(shoulder_quat_w, shoulder_roll_fixed_quat)
    shoulder_roll_quat_w = quat_mul(
        shoulder_roll_quat_w, _axis_quaternion(arm_joints[..., 1], axis=0)
    )
    elbow_pos_w = shoulder_roll_pos_w + quat_rotate(
        shoulder_roll_quat_w, elbow_offset
    )
    elbow_quat_w = quat_mul(shoulder_roll_quat_w, elbow_fixed_quat)
    elbow_quat_w = quat_mul(
        elbow_quat_w, _axis_quaternion(arm_joints[..., 2], axis=0)
    )
    return elbow_pos_w, elbow_quat_w


def fk_l0_neck_roll_pose(
    root_pos_w: torch.Tensor,
    root_quat_w: torch.Tensor,
    neck_joints: torch.Tensor,
    kinematics: L0UpperBodyKinematics,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Neck-roll pose from the active L0 MJCF yaw/pitch/roll chain."""
    if neck_joints.shape[-1] != 3:
        raise ValueError(f"neck_joints must end with 3, got {tuple(neck_joints.shape)}")
    dtype = root_pos_w.dtype
    device = root_pos_w.device
    yaw_offset = torch.tensor(kinematics.neck_yaw.pos, device=device, dtype=dtype)
    pitch_offset = torch.tensor(kinematics.neck_pitch.pos, device=device, dtype=dtype)
    roll_offset = torch.tensor(kinematics.neck_roll.pos, device=device, dtype=dtype)
    yaw_fixed = torch.tensor(kinematics.neck_yaw.quat, device=device, dtype=dtype)
    pitch_fixed = torch.tensor(kinematics.neck_pitch.quat, device=device, dtype=dtype)
    roll_fixed = torch.tensor(kinematics.neck_roll.quat, device=device, dtype=dtype)

    neck_pos_w = root_pos_w + quat_rotate(root_quat_w, yaw_offset.expand_as(root_pos_w))
    yaw_quat = quat_mul(root_quat_w, yaw_fixed.expand_as(root_quat_w))
    yaw_quat = quat_mul(yaw_quat, _axis_quaternion(neck_joints[..., 0], axis=2))
    neck_pos_w = neck_pos_w + quat_rotate(yaw_quat, pitch_offset.expand_as(root_pos_w))
    pitch_quat = quat_mul(yaw_quat, pitch_fixed.expand_as(root_quat_w))
    pitch_quat = quat_mul(
        pitch_quat, _axis_quaternion(neck_joints[..., 1], axis=1)
    )
    neck_pos_w = neck_pos_w + quat_rotate(pitch_quat, roll_offset.expand_as(root_pos_w))
    neck_quat_w = quat_mul(pitch_quat, roll_fixed.expand_as(root_quat_w))
    neck_quat_w = quat_mul(
        neck_quat_w, _axis_quaternion(neck_joints[..., 2], axis=0)
    )
    return neck_pos_w, neck_quat_w


def fk_l0_hybrid_priv_bodies(
    root_pos_w: torch.Tensor,
    root_quat_w: torch.Tensor,
    arm_joints: torch.Tensor,
    neck_joints: torch.Tensor,
    kinematics: L0UpperBodyKinematics,
) -> tuple[torch.Tensor, torch.Tensor]:
    """World poses for left elbow, right elbow, and neck roll."""
    elbow_pos_w, elbow_quat_w = fk_l0_elbow_roll_pose(
        root_pos_w, root_quat_w, arm_joints, kinematics
    )
    neck_pos_w, neck_quat_w = fk_l0_neck_roll_pose(
        root_pos_w, root_quat_w, neck_joints, kinematics
    )
    pos_w = torch.cat((elbow_pos_w, neck_pos_w.unsqueeze(-2)), dim=-2)
    quat_w = torch.cat((elbow_quat_w, neck_quat_w.unsqueeze(-2)), dim=-2)
    return pos_w, quat_w


def _select_tracking_body_names(
    command_manager: RobotTracking,
    body_names: List[str] | str,
) -> tuple[list[int], list[str]]:
    available_body_names = list(command_manager.tracking_body_names)
    _, matched_body_names = find_bodies(command_manager.asset, body_names)
    matched_name_set = set(matched_body_names)
    selected_body_names = [
        body_name for body_name in available_body_names if body_name in matched_name_set
    ]
    assert selected_body_names, "No body names matched in tracking_body_names"
    selected_body_indices = [
        available_body_names.index(body_name) for body_name in selected_body_names
    ]
    return selected_body_indices, selected_body_names


def _select_tracking_joint_names(
    command_manager: RobotTracking,
    joint_names: List[str] | str,
) -> tuple[list[int], list[str]]:
    available_joint_names = list(command_manager.tracking_joint_names)
    _, matched_joint_names = find_joints(command_manager.asset, joint_names)
    matched_name_set = set(matched_joint_names)
    selected_joint_names = [
        joint_name for joint_name in available_joint_names if joint_name in matched_name_set
    ]
    assert selected_joint_names, "No joint names matched in tracking_joint_names"
    selected_joint_indices = [
        available_joint_names.index(joint_name) for joint_name in selected_joint_names
    ]
    return selected_joint_indices, selected_joint_names


class _tracking_body(TrackReward, namespace="mimic_lite"):
    def __init__(
        self,
        env,
        body_names: List[str] | str | None = None,
        sigma: float = 0.03,
        **kwargs,
    ):
        super().__init__(env, **kwargs)
        if body_names is None:
            body_names = self.command_manager.tracking_body_names

        self.sigma = sigma
        body_indices_tracking, matched_body_names = _select_tracking_body_names(
            self.command_manager,
            body_names,
        )
        self.body_indices_tracking = list(body_indices_tracking)
        self.body_names = list(matched_body_names)
        self.num_bodies = len(self.body_names)

    def _compute(self):
        raise NotImplementedError


class body_pos_exp(_tracking_body, namespace="mimic_lite"):
    def _compute(self):
        error = self.command_manager.body_pos_error[:, self.body_indices_tracking]
        return torch.exp(-error.mean(dim=1) / self.sigma).unsqueeze(1)


class windowed_root_displacement_exp(_tracking_body, namespace="mimic_lite"):
    def __init__(
        self,
        env,
        history_steps: Sequence[int] = (200,),
        **kwargs,
    ):
        super().__init__(env, **kwargs)
        if self.num_bodies != 1:
            raise ValueError(
                "windowed_root_displacement_exp requires exactly one body, "
                f"got {self.body_names}"
            )
        self.history = WindowedRootDisplacementBuffer(
            self.num_envs,
            history_steps,
            self.device,
        )
        self.error = torch.zeros(self.num_envs, device=self.device)

    def reset(self, env_ids: torch.Tensor) -> None:
        self.history.reset(env_ids)
        self.error[env_ids] = 0.0

    def update(self) -> None:
        body_index = self.body_indices_tracking[0]
        error, _ = self.history.update(
            self.command_manager.robot_body_link_pos_w[:, body_index, :2],
            self.command_manager.ref_body_pos_w[:, body_index, :2],
        )
        self.error.copy_(error)

    def _compute(self):
        return torch.exp(-self.error / self.sigma).unsqueeze(1)


class body_pos_local_exp(_tracking_body, namespace="mimic_lite"):
    def _compute(self):
        error = self.command_manager.body_pos_error_local[:, self.body_indices_tracking]
        return torch.exp(-error.mean(dim=1) / self.sigma).unsqueeze(1)


class body_pos_error(_tracking_body, namespace="mimic_lite"):
    def _compute(self):
        error = self.command_manager.body_pos_error[:, self.body_indices_tracking]
        return error.mean(dim=1).unsqueeze(1)


class body_pos_error_local(_tracking_body, namespace="mimic_lite"):
    def _compute(self):
        error = self.command_manager.body_pos_error_local[:, self.body_indices_tracking]
        return error.mean(dim=1).unsqueeze(1)


class body_ori_exp(_tracking_body, namespace="mimic_lite"):
    def _compute(self):
        error = self.command_manager.body_ori_error[:, self.body_indices_tracking]
        return torch.exp(-error.mean(dim=1) / self.sigma).unsqueeze(1)


class body_ori_local_exp(_tracking_body, namespace="mimic_lite"):
    def _compute(self):
        error = self.command_manager.body_ori_error_local[:, self.body_indices_tracking]
        return torch.exp(-error.mean(dim=1) / self.sigma).unsqueeze(1)


class l0_head_ori_exp(TrackReward, namespace="mimic_lite"):
    """Track the L0 head orientation implied by root and hybrid neck targets."""

    def __init__(
        self,
        env,
        body_name: str,
        neck_joint_names: List[str],
        sigma: float = 0.25,
        **kwargs,
    ):
        super().__init__(env, **kwargs)
        if sigma <= 0.0:
            raise ValueError("l0_head_ori_exp sigma must be positive")
        if len(neck_joint_names) != 3:
            raise ValueError("l0_head_ori_exp expects yaw, pitch, and roll joints")

        body_indices, matched_body_names = find_bodies(
            self.command_manager.asset, [body_name]
        )
        if len(body_indices) != 1 or matched_body_names != [body_name]:
            raise ValueError(f"Expected exactly one head body named {body_name!r}")

        tracking_joint_names = self.command_manager.tracking_joint_names
        neck_joint_indices = []
        for joint_name in neck_joint_names:
            _, matched_joint_names = find_joints(
                self.command_manager.asset, [joint_name]
            )
            if matched_joint_names != [joint_name]:
                raise ValueError(f"Expected exactly one neck joint named {joint_name!r}")
            if joint_name not in tracking_joint_names:
                raise ValueError(f"Neck joint {joint_name!r} is not tracked")
            neck_joint_indices.append(tracking_joint_names.index(joint_name))

        self.sigma = float(sigma)
        self.body_index_asset = body_indices[0]
        self.neck_joint_indices_tracking = neck_joint_indices
        self.upper_body_kinematics = load_l0_upper_body_kinematics(
            l0_asset_mjcf_path(self.command_manager.asset)
        )

    def _compute(self):
        neck_joint_pos = self.command_manager.ref_joint_pos[
            :, self.neck_joint_indices_tracking
        ]
        ref_step = self.command_manager.reward_current_step_index
        _, target_head_quat_w = fk_l0_neck_roll_pose(
            self.command_manager.ref_root_pos_future_w[:, ref_step],
            self.command_manager.ref_root_quat_future_w[:, ref_step],
            neck_joint_pos,
            self.upper_body_kinematics,
        )
        robot_head_quat_w = self.command_manager.asset.data.body_link_quat_w[
            :, self.body_index_asset
        ]
        error = quat_angle_magnitude(
            quat_mul(quat_conjugate(target_head_quat_w), robot_head_quat_w)
        )
        return torch.exp(-error / self.sigma).unsqueeze(1)


class _l0_hand_endpoint_tracking(TrackReward, namespace="mimic_lite"):
    """Build L0 hand targets from reference root pose and hybrid arm targets."""

    def __init__(
        self,
        env,
        hand_body_names: List[str],
        arm_joint_names: List[str],
        sigma: float,
        **kwargs,
    ):
        super().__init__(env, **kwargs)
        if sigma <= 0.0:
            raise ValueError("L0 hand endpoint tracking sigma must be positive")
        if len(hand_body_names) != 2:
            raise ValueError("Expected left and right hand body names")
        if len(arm_joint_names) != 6:
            raise ValueError(
                "Expected left then right shoulder-pitch, shoulder-roll, and elbow joints"
            )

        body_indices, matched_body_names = find_bodies(
            self.command_manager.asset, hand_body_names
        )
        if matched_body_names != hand_body_names:
            raise ValueError(
                f"Expected hand bodies {hand_body_names}, matched {matched_body_names}"
            )

        tracking_joint_names = list(self.command_manager.tracking_joint_names)
        arm_joint_indices = []
        for joint_name in arm_joint_names:
            _, matched_joint_names = find_joints(
                self.command_manager.asset, [joint_name]
            )
            if matched_joint_names != [joint_name]:
                raise ValueError(f"Expected exactly one arm joint named {joint_name!r}")
            if joint_name not in tracking_joint_names:
                raise ValueError(f"Arm joint {joint_name!r} is not tracked")
            arm_joint_indices.append(tracking_joint_names.index(joint_name))

        self.sigma = float(sigma)
        self.hand_body_indices_asset = body_indices
        self.arm_joint_indices_tracking = arm_joint_indices
        self.upper_body_kinematics = load_l0_upper_body_kinematics(
            l0_asset_mjcf_path(self.command_manager.asset)
        )
        self.endpoint_offset = torch.tensor(
            self.upper_body_kinematics.endpoint_offset,
            device=self.device,
            dtype=torch.float32,
        )

    def _target_endpoint_pose(self) -> tuple[torch.Tensor, torch.Tensor]:
        arm_pos = self.command_manager.ref_joint_pos[
            :, self.arm_joint_indices_tracking
        ].reshape(-1, 2, 3)
        ref_step = self.command_manager.reward_current_step_index
        elbow_pos_w, elbow_quat_w = fk_l0_elbow_roll_pose(
            self.command_manager.ref_root_pos_future_w[:, ref_step],
            self.command_manager.ref_root_quat_future_w[:, ref_step],
            arm_pos,
            self.upper_body_kinematics,
        )
        endpoint_pos_w = elbow_pos_w + quat_rotate(
            elbow_quat_w,
            self.endpoint_offset[None].expand(elbow_quat_w.shape[0], -1, -1),
        )
        return endpoint_pos_w, elbow_quat_w

    def _robot_endpoint_pose(self) -> tuple[torch.Tensor, torch.Tensor]:
        elbow_pos_w = self.command_manager.asset.data.body_link_pos_w[
            :, self.hand_body_indices_asset
        ]
        elbow_quat_w = self.command_manager.asset.data.body_link_quat_w[
            :, self.hand_body_indices_asset
        ]
        endpoint_pos_w = elbow_pos_w + quat_rotate(
            elbow_quat_w,
            self.endpoint_offset[None].expand(elbow_quat_w.shape[0], -1, -1),
        )
        return endpoint_pos_w, elbow_quat_w


class l0_hand_endpoint_pos_exp(_l0_hand_endpoint_tracking, namespace="mimic_lite"):
    def _compute(self):
        target_pos_w, _ = self._target_endpoint_pose()
        robot_pos_w, _ = self._robot_endpoint_pose()
        error = torch.linalg.vector_norm(target_pos_w - robot_pos_w, dim=-1)
        return torch.exp(-error.mean(dim=1) / self.sigma).unsqueeze(1)


class l0_hand_endpoint_ori_exp(_l0_hand_endpoint_tracking, namespace="mimic_lite"):
    def _compute(self):
        _, target_quat_w = self._target_endpoint_pose()
        _, robot_quat_w = self._robot_endpoint_pose()
        error = quat_angle_magnitude(
            quat_mul(quat_conjugate(target_quat_w), robot_quat_w)
        )
        return torch.exp(-error.mean(dim=1) / self.sigma).unsqueeze(1)


class body_ori_error(_tracking_body, namespace="mimic_lite"):
    def _compute(self):
        error = self.command_manager.body_ori_error[:, self.body_indices_tracking]
        return error.mean(dim=1).unsqueeze(1)


class body_ori_error_local(_tracking_body, namespace="mimic_lite"):
    def _compute(self):
        error = self.command_manager.body_ori_error_local[:, self.body_indices_tracking]
        return error.mean(dim=1).unsqueeze(1)


class body_lin_vel_exp(_tracking_body, namespace="mimic_lite"):
    def _compute(self):
        error = self.command_manager.body_lin_vel_error[:, self.body_indices_tracking]
        return torch.exp(-error.mean(dim=1) / self.sigma).unsqueeze(1)


class body_ang_vel_exp(_tracking_body, namespace="mimic_lite"):
    def _compute(self):
        error = self.command_manager.body_ang_vel_error[:, self.body_indices_tracking]
        return torch.exp(-error.mean(dim=1) / self.sigma).unsqueeze(1)


class _tracking_joint(TrackReward, namespace="mimic_lite"):
    def __init__(
        self,
        env,
        joint_names: List[str] | str | None = None,
        sigma: float = 0.03,
        **kwargs,
    ):
        super().__init__(env, **kwargs)
        if joint_names is None:
            joint_names = self.command_manager.tracking_joint_names

        self.sigma = sigma
        joint_indices_tracking, matched_joint_names = _select_tracking_joint_names(
            self.command_manager,
            joint_names,
        )
        self.joint_indices_tracking = list(joint_indices_tracking)
        self.joint_names = list(matched_joint_names)

    def _compute(self):
        raise NotImplementedError

class joint_pos_tracking_product(_tracking_joint, namespace="mimic_lite"):
    def _compute(self):
        error = self.command_manager.joint_pos_error[:, self.joint_indices_tracking]
        return torch.exp(-error.mean(dim=1) / self.sigma).unsqueeze(1)


class joint_pos_tracking_squared_exp(_tracking_joint, namespace="mimic_lite"):
    def _compute(self):
        error = self.command_manager.joint_pos_error[:, self.joint_indices_tracking]
        return torch.exp(-error.square().mean(dim=1) / self.sigma**2).unsqueeze(1)


class joint_pos_error(_tracking_joint, namespace="mimic_lite"):
    def _compute(self):
        error = self.command_manager.joint_pos_error[:, self.joint_indices_tracking]
        return error.mean(dim=1).unsqueeze(1)


class joint_vel_tracking_product(_tracking_joint, namespace="mimic_lite"):
    def _compute(self):
        error = self.command_manager.joint_vel_error[:, self.joint_indices_tracking]
        return torch.exp(-error.mean(dim=1) / self.sigma).unsqueeze(1)


class joint_vel_tracking_squared_exp(_tracking_joint, namespace="mimic_lite"):
    def _compute(self):
        error = self.command_manager.joint_vel_error[:, self.joint_indices_tracking]
        return torch.exp(-error.square().mean(dim=1) / self.sigma**2).unsqueeze(1)


class curriculum_position_scale(TrackReward, namespace="mimic_lite"):
    def _compute(self):
        return torch.full(
            (self.num_envs, 1),
            float(self.command_manager.position_scale),
            device=self.device,
        )


class feet_air_time_ref(TrackReward, namespace="mimic_lite"):
    def __init__(self, env, body_names: List[str] | str, thres: float, **kwargs):
        super().__init__(env, **kwargs)
        self.thres = thres
        self.asset = self.command_manager.asset
        self.contact_sensor: "ContactSensor" = self.env.scene["feet_ground_contact"]

        body_indices_tracking, matched_body_names = _select_tracking_body_names(
            self.command_manager,
            body_names,
        )
        self.body_indices_tracking = list(body_indices_tracking)
        sensor_ids, sensor_names = find_sensor_bodies(
            self.asset,
            self.contact_sensor,
            matched_body_names,
        )
        if set(sensor_names) != set(matched_body_names):
            missing = sorted(set(matched_body_names) - set(sensor_names))
            raise RuntimeError(
                f"feet_air_time_ref: missing feet in contact sensor: {missing}"
            )
        self.sensor_body_ids = torch.tensor(sensor_ids, device=self.device)

        num_bodies = len(matched_body_names)
        self.reward_time = torch.zeros(self.num_envs, num_bodies, device=self.device)
        self.last_contact = torch.zeros(
            self.num_envs, num_bodies, dtype=bool, device=self.device
        )

        self.h_low, self.h_high = 0.035, 0.12
        self.c_low, self.c_high = 0.5, 2.0
        self.exp_log_c_ratio = torch.log(
            torch.tensor(self.c_high / self.c_low, device=self.device)
        )

    def reset(self, env_ids):
        self.reward_time[env_ids] = 0.0
        self.last_contact[env_ids] = False

    def _compute(self):
        current_contact = (
            self.contact_sensor.data.current_contact_time[:, self.sensor_body_ids] > 0.0
        )
        first_contact = (~self.last_contact) & current_contact
        self.last_contact[:] = current_contact

        ref_vel = self.command_manager.ref_body_lin_vel_w[:, self.body_indices_tracking]
        ref_pos = self.command_manager.ref_body_pos_w[:, self.body_indices_tracking]
        ref_feet_standing = (ref_vel.norm(dim=-1) < 0.2) & (ref_pos[..., 2] < 0.15)

        feet_height = self.command_manager.robot_body_link_pos_w[
            :, self.body_indices_tracking, 2
        ]
        t = (feet_height - self.h_low) / (self.h_high - self.h_low)
        t = torch.clamp(t, 0.0, 1.0)
        feet_height_coef = self.c_low * torch.exp(self.exp_log_c_ratio * t)

        contact_diff = ref_feet_standing ^ current_contact
        self.reward_time = self.reward_time + torch.where(
            contact_diff, -self.env.step_dt, self.env.step_dt * feet_height_coef
        )

        reward = torch.sum(
            (self.reward_time - self.thres).clamp_max(0.0) * first_contact,
            dim=1,
            keepdim=True,
        )

        self.reward_time = self.reward_time * (~current_contact)
        return reward
