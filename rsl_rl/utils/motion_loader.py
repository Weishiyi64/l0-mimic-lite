# Copyright (c) 2025-2026, The Legged Lab / AMP_mjlab Project Developers.
# All rights reserved. BSD-3-Clause.
#
# AMP expert motion loader (LeggedLab-parity port).
#
# Expert AMP motions are stored as simulator-independent TXT/JSON clips, one
# per file, whose per-frame layout is:
#   root_pos(3) | root_rot xyzw(4) | joint_pos(12) | anchor_posture(2*7=14)
#   | root_lin_vel_b(3) | root_ang_vel_b(3) | joint_vel(12)
# The loader appends projected_gravity (from root_rot) and root_pos_z, then
# exposes a 48-d per-step AMP observation:
#   [joint_pos(12), anchor(14), lin_vel(3), ang_vel(3), joint_vel(12),
#    gravity(3), root_z(1)]
# stacked over ``num_steps`` history frames. ``joint_names`` / ``anchor_names``
# select+reorder the dataset columns into the environment's active-DoF order so
# expert and policy AMP observations align column-for-column.

import json
from pathlib import Path

import numpy as np
import torch

_EPS = float(np.finfo(np.float64).eps) * 4.0

# Canonical dataset ordering (must match how the TXT clips were generated).
MUJOCO_ANCHOR_NAMES = [
    "left_ankle_roll_link",
    "right_ankle_roll_link",
]

MUJOCO_JOINT_NAMES = [
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
]


def _standardize_quaternion(q):
    """Return a quaternion with q.w >= 0 (q == -q ambiguity removed). xyzw layout."""
    if q[-1] < 0:
        q = -q
    return q


def _quaternion_normalize(q):
    q_norm = np.linalg.norm(q)
    if np.isclose(q_norm, 0.0):
        raise ValueError(f"Quaternion may not be zero in normalize: |q|={q_norm}, q={q}")
    return q / q_norm


def quaternion_slerp(q0, q1, fraction, spin=0, shortestpath=True):
    """Batch unit-quaternion spherical interpolation (xyzw)."""
    q0 = torch.nn.functional.normalize(q0, dim=-1)
    q1 = torch.nn.functional.normalize(q1, dim=-1)
    dot = torch.sum(q0 * q1, dim=-1, keepdim=True).clamp(-1.0, 1.0)
    if shortestpath:
        q1 = torch.where(dot < 0.0, -q1, q1)
        dot = dot.abs()
    angle = torch.acos(dot) + spin * torch.pi
    sine = torch.sin(angle)
    close = sine.abs() < 1.0e-6
    denominator = torch.where(close, torch.ones_like(sine), sine)
    spherical = (torch.sin((1.0 - fraction) * angle) * q0
                 + torch.sin(fraction * angle) * q1) / denominator
    linear = (1.0 - fraction) * q0 + fraction * q1
    out = torch.nn.functional.normalize(torch.where(close, linear, spherical), dim=-1)
    out = torch.where(fraction == 0.0, q0, out)
    return torch.where(fraction == 1.0, q1, out)


def _reorder_joints_from_mujoco(joint_data, reorder_indices):
    if isinstance(joint_data, np.ndarray):
        return joint_data[:, reorder_indices]
    elif torch.is_tensor(joint_data):
        index_tensor = torch.as_tensor(reorder_indices, device=joint_data.device, dtype=torch.long)
        return joint_data.index_select(dim=1, index=index_tensor)
    raise TypeError("joint_data must be np.ndarray or torch.Tensor")


def _reorder_anchor_blocks(anchor_data, reorder_indices, block_dim):
    batch_size = anchor_data.shape[0]
    num_anchors = len(reorder_indices)
    if isinstance(anchor_data, np.ndarray):
        out = np.zeros((batch_size, num_anchors * block_dim), dtype=anchor_data.dtype)
    elif torch.is_tensor(anchor_data):
        out = torch.zeros((batch_size, num_anchors * block_dim), dtype=anchor_data.dtype, device=anchor_data.device)
    else:
        raise TypeError("anchor_data must be np.ndarray or torch.Tensor")
    for gym_i, mujoco_i in enumerate(reorder_indices):
        out[:, gym_i * block_dim:(gym_i + 1) * block_dim] = anchor_data[:, mujoco_i * block_dim:(mujoco_i + 1) * block_dim]
    return out


class AMPLoader:
    POS_SIZE = 3
    ROT_SIZE = 4
    LINEAR_VEL_SIZE = 3
    ANGULAR_VEL_SIZE = 3
    ANCHOR_DIM = 7
    GRAVITY_SIZE = 3

    ROOT_POS_START_IDX = 0
    ROOT_POS_END_IDX = ROOT_POS_START_IDX + POS_SIZE
    ROOT_ROT_START_IDX = ROOT_POS_END_IDX
    ROOT_ROT_END_IDX = ROOT_ROT_START_IDX + ROT_SIZE

    def __init__(
        self,
        device,
        num_steps,
        time_between_frames,
        joint_names,
        anchor_names,
        preload_transitions=False,
        num_preload_transitions=1000000,
        motion_files=None,
    ):
        if joint_names is None or len(joint_names) == 0:
            raise ValueError("AMPLoader requires a non-empty joint_names sequence.")
        if anchor_names is None or len(anchor_names) == 0:
            raise ValueError("AMPLoader requires a non-empty anchor_names sequence.")
        if motion_files is None or len(motion_files) == 0:
            raise ValueError("AMPLoader requires a non-empty motion_files sequence.")
        self.device = device
        self.num_steps = num_steps
        self.time_between_frames = time_between_frames
        self.joint_names = list(joint_names)
        self.anchor_names = list(anchor_names)

        mj_joint = {n: i for i, n in enumerate(MUJOCO_JOINT_NAMES)}
        mj_anchor = {n: i for i, n in enumerate(MUJOCO_ANCHOR_NAMES)}
        self.joint_reorder_indices = [mj_joint[n] for n in self.joint_names]
        self.anchor_reorder_indices = [mj_anchor[n] for n in self.anchor_names]

        self.joint_pos_size = len(self.joint_names)
        self.joint_vel_size = self.joint_pos_size
        self.anchor_posture_local_size = len(self.anchor_names) * self.ANCHOR_DIM

        self.joint_pose_start_idx = self.ROOT_ROT_END_IDX
        self.joint_pose_end_idx = self.joint_pose_start_idx + self.joint_pos_size
        self.anchor_posture_local_start_idx = self.joint_pose_end_idx
        self.anchor_posture_local_end_idx = self.anchor_posture_local_start_idx + self.anchor_posture_local_size
        self.linear_vel_start_idx = self.anchor_posture_local_end_idx
        self.linear_vel_end_idx = self.linear_vel_start_idx + self.LINEAR_VEL_SIZE
        self.angular_vel_start_idx = self.linear_vel_end_idx
        self.angular_vel_end_idx = self.angular_vel_start_idx + self.ANGULAR_VEL_SIZE
        self.joint_vel_start_idx = self.angular_vel_end_idx
        self.joint_vel_end_idx = self.joint_vel_start_idx + self.joint_vel_size
        self.gravity_start_idx = self.joint_vel_end_idx
        self.gravity_end_idx = self.gravity_start_idx + self.GRAVITY_SIZE
        self.root_pos_z_start_idx = self.gravity_end_idx
        self.root_pos_z_end_idx = self.root_pos_z_start_idx + 1

        self.trajectories = []
        self.trajectories_full = []
        self.trajectory_names = []
        self.trajectory_idxs = []
        self.trajectory_lens = []
        self.trajectory_weights = []
        self.trajectory_frame_durations = []
        self.trajectory_num_frames = []

        for i, motion_file in enumerate(motion_files):
            self.trajectory_names.append(Path(motion_file).stem)
            with open(motion_file, "r") as f:
                motion_json = json.load(f)
                motion_data = np.array(motion_json["Frames"])
                motion_data = self.reorder_from_mujoco_to_isaac(motion_data)

                for f_i in range(motion_data.shape[0]):
                    root_rot = AMPLoader.get_root_rot(motion_data[f_i])
                    root_rot = _quaternion_normalize(root_rot)
                    root_rot = _standardize_quaternion(root_rot)
                    motion_data[f_i, self.POS_SIZE:(self.POS_SIZE + self.ROT_SIZE)] = root_rot

                root_state = motion_data[:, self.ROOT_POS_START_IDX:self.ROOT_ROT_END_IDX]
                amp_obs = motion_data[:, self.ROOT_ROT_END_IDX:self.gravity_end_idx]
                root_pos_z = motion_data[:, self.ROOT_POS_START_IDX + 2:self.ROOT_POS_START_IDX + 3]
                trajectory_data = np.concatenate([amp_obs, root_pos_z], axis=-1)
                trajectory_full_data = np.concatenate([root_state, trajectory_data, root_pos_z], axis=-1)
                self.trajectories.append(torch.tensor(trajectory_data, dtype=torch.float32, device=device))
                self.trajectories_full.append(torch.tensor(trajectory_full_data, dtype=torch.float32, device=device))
                self.trajectory_idxs.append(i)
                self.trajectory_weights.append(float(motion_json["MotionWeight"]))
                frame_duration = float(motion_json["FrameDuration"])
                self.trajectory_frame_durations.append(frame_duration)
                traj_len = (motion_data.shape[0] - 1) * frame_duration
                self.trajectory_lens.append(traj_len)
                self.trajectory_num_frames.append(float(motion_data.shape[0]))
            print(f"Loaded {traj_len:.3f}s. motion from {motion_file}.")

        self.trajectory_weights = np.array(self.trajectory_weights) / np.sum(self.trajectory_weights)
        self.trajectory_frame_durations = np.array(self.trajectory_frame_durations)
        self.trajectory_lens = np.array(self.trajectory_lens)
        self.trajectory_num_frames = np.array(self.trajectory_num_frames)

        self.preload_transitions = preload_transitions
        if self.preload_transitions:
            print(f"Preloading {num_preload_transitions} transitions")
            traj_idxs = self.weighted_traj_idx_sample_batch(num_preload_transitions)
            times = self.traj_time_sample_batch(traj_idxs)
            self.preloaded_s = []
            for k in range(self.num_steps):
                self.preloaded_s.append(
                    self.get_full_frame_at_time_batch(traj_idxs, times + k * self.time_between_frames)
                )
            self.preloaded_s = torch.stack(self.preloaded_s, dim=0)
            print("Finished preloading")

    def reorder_from_mujoco_to_isaac(self, motion_data):
        root_pos = self.get_root_pos_batch(motion_data)
        root_rot = self.get_root_rot_batch(motion_data)
        root_projected_gravity = self.get_root_projected_gravity_batch(root_rot)
        joint_pos = self.get_joint_pose_batch(motion_data)
        anchor_posture = self.get_anchor_posture_local_batch(motion_data)
        lin_vel = self.get_linear_vel_batch(motion_data)
        ang_vel = self.get_angular_vel_batch(motion_data)
        joint_vel = self.get_joint_vel_batch(motion_data)
        return np.hstack([root_pos, root_rot, joint_pos, anchor_posture, lin_vel, ang_vel, joint_vel, root_projected_gravity])

    def weighted_traj_idx_sample_batch(self, size):
        return np.random.choice(self.trajectory_idxs, size=size, p=self.trajectory_weights, replace=True)

    def traj_time_sample_batch(self, traj_idxs):
        per_frame_time = self.time_between_frames + self.trajectory_frame_durations[traj_idxs]
        subst = (self.num_steps - 1) * per_frame_time
        time_samples = self.trajectory_lens[traj_idxs] * np.random.uniform(size=len(traj_idxs)) - subst
        return np.maximum(np.zeros_like(time_samples), time_samples)

    def slerp(self, val0, val1, blend):
        return (1.0 - blend) * val0 + blend * val1

    def get_frame_at_time_batch(self, traj_idxs, times):
        p = times / self.trajectory_lens[traj_idxs]
        n = self.trajectory_num_frames[traj_idxs]
        n_int = n.astype(np.int64)
        idx_low = np.clip(np.floor(p * (n - 1)).astype(np.int64), 0, n_int - 1)
        idx_high = np.clip(np.ceil(p * (n - 1)).astype(np.int64), 0, n_int - 1)
        all_frame_starts = torch.zeros(len(traj_idxs), self.observation_dim, device=self.device)
        all_frame_ends = torch.zeros(len(traj_idxs), self.observation_dim, device=self.device)
        for traj_idx in set(traj_idxs):
            trajectory = self.trajectories[traj_idx]
            traj_mask = traj_idxs == traj_idx
            all_frame_starts[traj_mask] = trajectory[idx_low[traj_mask]]
            all_frame_ends[traj_mask] = trajectory[idx_high[traj_mask]]
        blend = torch.tensor(p * (n - 1) - idx_low, device=self.device, dtype=torch.float32).unsqueeze(-1)
        return self.slerp(all_frame_starts, all_frame_ends, blend)

    def get_full_frame_at_time_batch(self, traj_idxs, times):
        p = times / self.trajectory_lens[traj_idxs]
        n = self.trajectory_num_frames[traj_idxs]
        n_int = n.astype(np.int64)
        idx_low = np.clip(np.floor(p * (n - 1)).astype(np.int64), 0, n_int - 1)
        idx_high = np.clip(np.ceil(p * (n - 1)).astype(np.int64), 0, n_int - 1)
        amp_width = self.root_pos_z_end_idx - self.joint_pose_start_idx
        all_frame_pos_starts = torch.zeros(len(traj_idxs), self.POS_SIZE, device=self.device)
        all_frame_pos_ends = torch.zeros(len(traj_idxs), self.POS_SIZE, device=self.device)
        all_frame_rot_starts = torch.zeros(len(traj_idxs), self.ROT_SIZE, device=self.device)
        all_frame_rot_ends = torch.zeros(len(traj_idxs), self.ROT_SIZE, device=self.device)
        all_frame_amp_starts = torch.zeros(len(traj_idxs), amp_width, device=self.device)
        all_frame_amp_ends = torch.zeros(len(traj_idxs), amp_width, device=self.device)
        for traj_idx in set(traj_idxs):
            trajectory = self.trajectories_full[traj_idx]
            traj_mask = traj_idxs == traj_idx
            all_frame_pos_starts[traj_mask] = self.get_root_pos_batch(trajectory[idx_low[traj_mask]])
            all_frame_pos_ends[traj_mask] = self.get_root_pos_batch(trajectory[idx_high[traj_mask]])
            all_frame_rot_starts[traj_mask] = self.get_root_rot_batch(trajectory[idx_low[traj_mask]])
            all_frame_rot_ends[traj_mask] = self.get_root_rot_batch(trajectory[idx_high[traj_mask]])
            all_frame_amp_starts[traj_mask] = trajectory[idx_low[traj_mask]][:, self.joint_pose_start_idx:self.root_pos_z_end_idx]
            all_frame_amp_ends[traj_mask] = trajectory[idx_high[traj_mask]][:, self.joint_pose_start_idx:self.root_pos_z_end_idx]
        blend = torch.tensor(p * (n - 1) - idx_low, device=self.device, dtype=torch.float32).unsqueeze(-1)
        pos_blend = self.slerp(all_frame_pos_starts, all_frame_pos_ends, blend)
        rot_blend = quaternion_slerp(all_frame_rot_starts, all_frame_rot_ends, blend)
        amp_blend = self.slerp(all_frame_amp_starts, all_frame_amp_ends, blend)
        return torch.cat([pos_blend, rot_blend, amp_blend], dim=-1)

    def sample(self, num_frames: int) -> torch.Tensor:
        """Sample stacked expert AMP observations. Returns (num_frames, obs_dim * num_steps)."""
        if self.preload_transitions:
            idxs = np.random.choice(self.preloaded_s.shape[1], size=num_frames)
            s_hist = [
                self.preloaded_s[k, idxs, self.joint_pose_start_idx:self.root_pos_z_end_idx]
                for k in range(self.num_steps)
            ]
            return torch.cat(s_hist, dim=-1)
        traj_idxs = self.weighted_traj_idx_sample_batch(num_frames)
        times = self.traj_time_sample_batch(traj_idxs)
        s_hist = [
            self.get_frame_at_time_batch(traj_idxs, times + k * self.time_between_frames)
            for k in range(self.num_steps)
        ]
        return torch.cat(s_hist, dim=-1)

    def feed_forward_generator(self, num_mini_batch, mini_batch_size):
        for _ in range(num_mini_batch):
            yield self.sample(mini_batch_size)

    @property
    def observation_dim(self):
        return self.root_pos_z_end_idx - self.joint_pose_start_idx

    @property
    def num_motions(self):
        return len(self.trajectory_names)

    @staticmethod
    def get_root_pos_batch(poses):
        return poses[:, AMPLoader.ROOT_POS_START_IDX:AMPLoader.ROOT_POS_END_IDX]

    @staticmethod
    def get_root_rot(pose):
        return pose[AMPLoader.ROOT_ROT_START_IDX:AMPLoader.ROOT_ROT_END_IDX]

    @staticmethod
    def get_root_rot_batch(poses):
        return poses[:, AMPLoader.ROOT_ROT_START_IDX:AMPLoader.ROOT_ROT_END_IDX]

    @staticmethod
    def _quat_rotate_inverse(q, v):
        q_vec = q[:, :3]
        q_w = q[:, 3]
        scale = (2.0 * q_w ** 2 - 1.0)[:, np.newaxis]
        a = v * scale
        b = 2.0 * q_w[:, np.newaxis] * np.cross(q_vec, v)
        dot = np.sum(q_vec * v, axis=1, keepdims=True)
        c = 2.0 * q_vec * dot
        return a - b + c

    @staticmethod
    def get_root_projected_gravity_batch(root_rot):
        gravity_vec = np.array([0.0, 0.0, -1.0], dtype=root_rot.dtype)
        gravity_vec = np.tile(gravity_vec[None, :], (root_rot.shape[0], 1))
        return AMPLoader._quat_rotate_inverse(root_rot, gravity_vec)

    def get_joint_pose_batch(self, poses):
        joint_pos_mujoco = poses[:, self.joint_pose_start_idx:self.joint_pose_end_idx]
        return _reorder_joints_from_mujoco(joint_pos_mujoco, self.joint_reorder_indices)

    def get_anchor_posture_local_batch(self, poses):
        anchor_mujoco = poses[:, self.anchor_posture_local_start_idx:self.anchor_posture_local_end_idx]
        return _reorder_anchor_blocks(anchor_mujoco, self.anchor_reorder_indices, self.ANCHOR_DIM)

    def get_linear_vel_batch(self, poses):
        return poses[:, self.linear_vel_start_idx:self.linear_vel_end_idx]

    def get_angular_vel_batch(self, poses):
        return poses[:, self.angular_vel_start_idx:self.angular_vel_end_idx]

    def get_joint_vel_batch(self, poses):
        joint_vel_mujoco = poses[:, self.joint_vel_start_idx:self.joint_vel_end_idx]
        return _reorder_joints_from_mujoco(joint_vel_mujoco, self.joint_reorder_indices)
