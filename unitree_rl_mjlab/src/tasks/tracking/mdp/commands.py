from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

import mujoco
import numpy as np
import torch
import os

from mjlab.managers import CommandTerm, CommandTermCfg
from mjlab.utils.lab_api.math import (
  matrix_from_quat,
  quat_apply,
  quat_error_magnitude,
  quat_from_euler_xyz,
  quat_inv,
  quat_mul,
  sample_uniform,
  yaw_quat,
)
from mjlab.viewer.debug_visualizer import DebugVisualizer

if TYPE_CHECKING:
  from mjlab.entity import Entity
  from mjlab.envs import ManagerBasedRlEnv

_DESIRED_FRAME_COLORS = ((1.0, 0.5, 0.5), (0.5, 1.0, 0.5), (0.5, 0.5, 1.0))
RECOVERY_PHASE_ROLL = 0
RECOVERY_PHASE_GETUP = 1


def update_sequential_handoff_state(
  *,
  height_ratio: torch.Tensor,
  recovery_mask: torch.Tensor,
  stable_counts: torch.Tensor,
  threshold: float,
  stable_steps: int,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Advance recovery-to-tracking handoff counters for standing envs."""
  standing = recovery_mask.bool() & (height_ratio >= float(threshold))
  next_counts = torch.where(
    standing,
    stable_counts + 1,
    torch.zeros_like(stable_counts),
  )
  handoff = recovery_mask.bool() & (next_counts >= max(1, int(stable_steps)))
  return next_counts, handoff

def minmaxnorm(value):
    return (value - value.min()) / (value.max() - value.min())

def compute_sampling_prob_softmin(energy, temperature=1.0):
    """
    指数 softmin 概率：p_i = exp(-energy_i / temperature) / sum(exp(-energy_j / temperature))
    """
    logits = -energy / temperature
    prob = torch.softmax(logits, dim=0)
    return prob

class MotionLoader:
  def __init__(
    self, motion_file: str, body_indexes: torch.Tensor, device: str = "cpu", compute_kinetic_energy = False
  ) -> None:
    with np.load(motion_file, allow_pickle=False) as data:
      self.joint_pos = torch.tensor(
        data["joint_pos"], dtype=torch.float32, device=device
      )
      self.joint_vel = torch.tensor(
        data["joint_vel"], dtype=torch.float32, device=device
      )
      self._body_pos_w = torch.tensor(
        data["body_pos_w"], dtype=torch.float32, device=device
      )
      self._body_quat_w = torch.tensor(
        data["body_quat_w"], dtype=torch.float32, device=device
      )
      self._body_lin_vel_w = torch.tensor(
        data["body_lin_vel_w"], dtype=torch.float32, device=device
      )
      self._body_ang_vel_w = torch.tensor(
        data["body_ang_vel_w"], dtype=torch.float32, device=device
      )

      has_foot_contact = "foot_contact" in data.files
      has_contact_body_names = "contact_body_names" in data.files
      if has_foot_contact != has_contact_body_names:
        raise ValueError(
          "Motion contact annotations require both 'foot_contact' and "
          "'contact_body_names'."
        )

      self.foot_contact: torch.Tensor | None = None
      self.contact_body_names: tuple[str, ...] = ()
      if has_foot_contact:
        foot_contact = np.asarray(data["foot_contact"])
        contact_body_names = tuple(str(name) for name in data["contact_body_names"])
        if foot_contact.ndim != 2:
          raise ValueError(
            f"foot_contact must have shape [T, N], got {foot_contact.shape}."
          )
        if foot_contact.shape[0] != self.joint_pos.shape[0]:
          raise ValueError(
            "foot_contact frame count does not match joint_pos: "
            f"{foot_contact.shape[0]} != {self.joint_pos.shape[0]}."
          )
        if foot_contact.shape[1] != len(contact_body_names):
          raise ValueError(
            "foot_contact column count does not match contact_body_names: "
            f"{foot_contact.shape[1]} != {len(contact_body_names)}."
          )
        if len(set(contact_body_names)) != len(contact_body_names):
          raise ValueError("contact_body_names must not contain duplicates.")
        self.foot_contact = torch.tensor(
          foot_contact, dtype=torch.bool, device=device
        )
        self.contact_body_names = contact_body_names

      has_squat_weight = "squat_weight" in data.files
      has_squat_target_z = "squat_target_z" in data.files
      if has_squat_weight != has_squat_target_z:
        raise ValueError(
          "Squat annotations require both 'squat_weight' and 'squat_target_z'."
        )

      self.squat_weight: torch.Tensor | None = None
      self.squat_target_z: torch.Tensor | None = None
      if has_squat_weight:
        squat_weight = np.asarray(data["squat_weight"], dtype=np.float32)
        squat_target_z = np.asarray(data["squat_target_z"], dtype=np.float32)
        expected_shape = (self.joint_pos.shape[0],)
        if squat_weight.shape != expected_shape:
          raise ValueError(
            f"squat_weight must have shape {expected_shape}, "
            f"got {squat_weight.shape}."
          )
        if squat_target_z.shape != expected_shape:
          raise ValueError(
            f"squat_target_z must have shape {expected_shape}, "
            f"got {squat_target_z.shape}."
          )
        if not np.all(np.isfinite(squat_weight)):
          raise ValueError("squat_weight contains NaN or Inf.")
        if not np.all(np.isfinite(squat_target_z)):
          raise ValueError("squat_target_z contains NaN or Inf.")
        self.squat_weight = torch.tensor(
          np.clip(squat_weight, 0.0, 1.0),
          dtype=torch.float32,
          device=device,
        )
        self.squat_target_z = torch.tensor(
          squat_target_z,
          dtype=torch.float32,
          device=device,
        )
    self._body_indexes = body_indexes
    self.body_pos_w = self._body_pos_w[:, self._body_indexes]
    self.body_quat_w = self._body_quat_w[:, self._body_indexes]
    self.body_lin_vel_w = self._body_lin_vel_w[:, self._body_indexes]
    self.body_ang_vel_w = self._body_ang_vel_w[:, self._body_indexes]
    self.time_step_total = self.joint_pos.shape[0]
    if compute_kinetic_energy:
      kinetic_energy = self.joint_vel.pow(2).sum(-1) + self._body_lin_vel_w.norm(2,dim=-1).pow(2).sum(-1) + self._body_ang_vel_w.norm(2,dim=-1).pow(2).sum(-1)
      self.kinetic_energy_prob = minmaxnorm(compute_sampling_prob_softmin(kinetic_energy.clamp(kinetic_energy[0])))


class MotionCommand(CommandTerm):
  cfg: MotionCommandCfg
  _env: ManagerBasedRlEnv

  def __init__(self, cfg: MotionCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)

    self.robot: Entity = env.scene[cfg.entity_name]
    self.robot_anchor_body_index = self.robot.body_names.index(
      self.cfg.anchor_body_name
    )
    self.motion_anchor_body_index = self.cfg.body_names.index(self.cfg.anchor_body_name)
    self.body_indexes = torch.tensor(
      self.robot.find_bodies(self.cfg.body_names, preserve_order=True)[0],
      dtype=torch.long,
      device=self.device,
    )

    self.motion = MotionLoader(
      self.cfg.motion_file, self.body_indexes, device=self.device, compute_kinetic_energy = (self.cfg.sampling_mode == "lke")
    )
    self.left_foot_contact_index: int | None = None
    self.right_foot_contact_index: int | None = None
    if self.motion.foot_contact is not None:
      required_contact_bodies = (
        "left_ankle_roll_link",
        "right_ankle_roll_link",
      )
      missing_contact_bodies = [
        name
        for name in required_contact_bodies
        if name not in self.motion.contact_body_names
      ]
      if missing_contact_bodies:
        raise ValueError(
          "Motion foot_contact annotations are missing required bodies: "
          f"{missing_contact_bodies}."
        )
      self.left_foot_contact_index = self.motion.contact_body_names.index(
        "left_ankle_roll_link"
      )
      self.right_foot_contact_index = self.motion.contact_body_names.index(
        "right_ankle_roll_link"
      )
    self._right_swing_frame_indices = self._find_right_swing_frame_indices()
    self._validate_right_swing_phase_sampling_cfg()
    initial_right_swing_ratio = (
      self.cfg.right_swing_phase_sampling_ratio
      if self._right_swing_frame_indices.numel() > 0
      else 0.0
    )
    self._right_swing_phase_sampling_ratio = torch.tensor(
      initial_right_swing_ratio, dtype=torch.float32, device=self.device
    )
    self._right_swing_contact_rate_ema = torch.zeros(
      (), dtype=torch.float32, device=self.device
    )
    self._right_swing_lateral_error_ema = torch.zeros(
      (), dtype=torch.float32, device=self.device
    )
    self._right_swing_performance_initialized = torch.zeros(
      (), dtype=torch.bool, device=self.device
    )
    self._right_swing_successful_updates = torch.zeros(
      (), dtype=torch.long, device=self.device
    )
    self._right_swing_phase_selected = torch.zeros(
      self.num_envs, dtype=torch.float32, device=self.device
    )
    self.time_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
    self.body_pos_relative_w = torch.zeros(
      self.num_envs, len(cfg.body_names), 3, device=self.device
    )
    self.body_quat_relative_w = torch.zeros(
      self.num_envs, len(cfg.body_names), 4, device=self.device
    )
    self.body_quat_relative_w[:, :, 0] = 1.0

    self.bin_count = int(self.motion.time_step_total // (1 / env.step_dt)) + 1
    self.bin_failed_count = torch.zeros(
      self.bin_count, dtype=torch.float, device=self.device
    )
    self._current_bin_failed = torch.zeros(
      self.bin_count, dtype=torch.float, device=self.device
    )
    self.kernel = torch.tensor(
      [self.cfg.adaptive_lambda**i for i in range(self.cfg.adaptive_kernel_size)],
      device=self.device,
    )
    self.kernel = self.kernel / self.kernel.sum()

    self.metrics["error_anchor_pos"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["error_anchor_rot"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["error_anchor_lin_vel"] = torch.zeros(
      self.num_envs, device=self.device
    )
    self.metrics["error_anchor_ang_vel"] = torch.zeros(
      self.num_envs, device=self.device
    )
    self.metrics["error_body_pos"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["error_body_rot"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["error_joint_pos"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["error_joint_vel"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["sampling_entropy"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["sampling_top1_prob"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["sampling_top1_bin"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["reference_left_foot_contact"] = torch.zeros(
      self.num_envs, device=self.device
    )
    self.metrics["reference_right_foot_contact"] = torch.zeros(
      self.num_envs, device=self.device
    )
    self.metrics["reference_right_swing_gate"] = torch.zeros(
      self.num_envs, device=self.device
    )
    self.metrics["sampling_right_swing_ratio"] = torch.zeros(
      self.num_envs, device=self.device
    )
    self.metrics["sampling_right_swing_selected"] = torch.zeros(
      self.num_envs, device=self.device
    )
    self.metrics["sampling_right_swing_contact_rate_ema"] = torch.zeros(
      self.num_envs, device=self.device
    )
    self.metrics["sampling_right_swing_lateral_error_ema"] = torch.zeros(
      self.num_envs, device=self.device
    )

    # Ghost model created lazily on first visualization
    self._ghost_model: mujoco.MjModel | None = None
    self._ghost_color = np.array(cfg.viz.ghost_color, dtype=np.float32)

  @property
  def command(self) -> torch.Tensor:
    return torch.cat([self.joint_pos, self.joint_vel], dim=1)

  @property
  def joint_pos(self) -> torch.Tensor:
    return self.motion.joint_pos[self.time_steps]

  @property
  def joint_vel(self) -> torch.Tensor:
    return self.motion.joint_vel[self.time_steps]

  @property
  def ref_foot_contact(self) -> torch.Tensor | None:
    if self.motion.foot_contact is None:
      return None
    return self.motion.foot_contact[self.time_steps]

  @property
  def right_swing_gate(self) -> torch.Tensor:
    contact = self.ref_foot_contact
    if contact is None:
      return torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
    assert self.left_foot_contact_index is not None
    assert self.right_foot_contact_index is not None
    return (
      contact[:, self.left_foot_contact_index]
      & ~contact[:, self.right_foot_contact_index]
    )

  @property
  def squat_weight(self) -> torch.Tensor:
    if self.motion.squat_weight is None:
      return torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
    return self.motion.squat_weight[self.time_steps]

  @property
  def squat_target_z(self) -> torch.Tensor:
    if self.motion.squat_target_z is None:
      return torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
    return self.motion.squat_target_z[self.time_steps]

  def _find_right_swing_frame_indices(self) -> torch.Tensor:
    if self.motion.foot_contact is None:
      return torch.empty(0, dtype=torch.long, device=self.device)
    assert self.left_foot_contact_index is not None
    assert self.right_foot_contact_index is not None
    contact = self.motion.foot_contact
    return torch.where(
      contact[:, self.left_foot_contact_index]
      & ~contact[:, self.right_foot_contact_index]
    )[0]

  def _validate_right_swing_phase_sampling_cfg(self) -> None:
    initial_ratio = self.cfg.right_swing_phase_sampling_ratio
    reduced_ratio = self.cfg.right_swing_phase_sampling_reduced_ratio
    max_ratio = self.cfg.right_swing_phase_sampling_max_ratio
    if not 0.0 <= max_ratio <= 1.0:
      raise ValueError("right_swing_phase_sampling_max_ratio must be in [0, 1]")
    if not 0.0 <= initial_ratio <= max_ratio:
      raise ValueError(
        "right_swing_phase_sampling_ratio must be non-negative and no greater "
        "than right_swing_phase_sampling_max_ratio"
      )
    if not 0.0 <= reduced_ratio <= initial_ratio:
      raise ValueError(
        "right_swing_phase_sampling_reduced_ratio must be in [0, initial ratio]"
      )
    if not 0.0 <= self.cfg.right_swing_contact_rate_threshold <= 1.0:
      raise ValueError("right_swing_contact_rate_threshold must be in [0, 1]")
    if self.cfg.right_swing_lateral_error_threshold < 0.0:
      raise ValueError("right_swing_lateral_error_threshold must be non-negative")
    if not 0.0 < self.cfg.right_swing_performance_ema_alpha <= 1.0:
      raise ValueError("right_swing_performance_ema_alpha must be in (0, 1]")
    if self.cfg.right_swing_successful_updates_to_reduce < 1:
      raise ValueError("right_swing_successful_updates_to_reduce must be positive")

  def update_right_swing_sampling_performance(
    self,
    contact_rate: torch.Tensor,
    lateral_error: torch.Tensor,
    has_active_samples: torch.Tensor,
  ) -> None:
    """Update swing-phase performance and reduce its reset ratio once learned."""
    has_active_samples = has_active_samples.bool()
    alpha = float(self.cfg.right_swing_performance_ema_alpha)
    initialized = self._right_swing_performance_initialized
    next_contact_rate = torch.where(
      initialized,
      (1.0 - alpha) * self._right_swing_contact_rate_ema
      + alpha * contact_rate.detach(),
      contact_rate.detach(),
    )
    next_lateral_error = torch.where(
      initialized,
      (1.0 - alpha) * self._right_swing_lateral_error_ema
      + alpha * lateral_error.detach(),
      lateral_error.detach(),
    )
    self._right_swing_contact_rate_ema.copy_(
      torch.where(
        has_active_samples,
        next_contact_rate,
        self._right_swing_contact_rate_ema,
      )
    )
    self._right_swing_lateral_error_ema.copy_(
      torch.where(
        has_active_samples,
        next_lateral_error,
        self._right_swing_lateral_error_ema,
      )
    )
    self._right_swing_performance_initialized.logical_or_(has_active_samples)

    meets_target = (
      has_active_samples
      & self._right_swing_performance_initialized
      & (
        self._right_swing_contact_rate_ema
        <= float(self.cfg.right_swing_contact_rate_threshold)
      )
      & (
        self._right_swing_lateral_error_ema
        <= float(self.cfg.right_swing_lateral_error_threshold)
      )
    )
    self._right_swing_successful_updates.copy_(
      torch.where(
        meets_target,
        self._right_swing_successful_updates + 1,
        torch.zeros_like(self._right_swing_successful_updates),
      )
    )
    reduce_ratio = (
      self._right_swing_successful_updates
      >= int(self.cfg.right_swing_successful_updates_to_reduce)
    )
    reduced_ratio = torch.as_tensor(
      self.cfg.right_swing_phase_sampling_reduced_ratio,
      dtype=torch.float32,
      device=self.device,
    )
    self._right_swing_phase_sampling_ratio.copy_(
      torch.where(
        reduce_ratio,
        reduced_ratio,
        self._right_swing_phase_sampling_ratio,
      )
    )

  @property
  def body_pos_w(self) -> torch.Tensor:
    return (
      self.motion.body_pos_w[self.time_steps] + self._env.scene.env_origins[:, None, :]
    )

  @property
  def body_quat_w(self) -> torch.Tensor:
    return self.motion.body_quat_w[self.time_steps]

  @property
  def body_lin_vel_w(self) -> torch.Tensor:
    return self.motion.body_lin_vel_w[self.time_steps]

  @property
  def body_ang_vel_w(self) -> torch.Tensor:
    return self.motion.body_ang_vel_w[self.time_steps]

  @property
  def anchor_pos_w(self) -> torch.Tensor:
    return (
      self.motion.body_pos_w[self.time_steps, self.motion_anchor_body_index]
      + self._env.scene.env_origins
    )

  @property
  def anchor_quat_w(self) -> torch.Tensor:
    return self.motion.body_quat_w[self.time_steps, self.motion_anchor_body_index]

  @property
  def anchor_lin_vel_w(self) -> torch.Tensor:
    return self.motion.body_lin_vel_w[self.time_steps, self.motion_anchor_body_index]

  @property
  def anchor_ang_vel_w(self) -> torch.Tensor:
    return self.motion.body_ang_vel_w[self.time_steps, self.motion_anchor_body_index]

  @property
  def robot_joint_pos(self) -> torch.Tensor:
    return self.robot.data.joint_pos

  @property
  def robot_joint_vel(self) -> torch.Tensor:
    return self.robot.data.joint_vel

  @property
  def robot_body_pos_w(self) -> torch.Tensor:
    return self.robot.data.body_link_pos_w[:, self.body_indexes]

  @property
  def robot_body_quat_w(self) -> torch.Tensor:
    return self.robot.data.body_link_quat_w[:, self.body_indexes]

  @property
  def robot_body_lin_vel_w(self) -> torch.Tensor:
    return self.robot.data.body_link_lin_vel_w[:, self.body_indexes]

  @property
  def robot_body_ang_vel_w(self) -> torch.Tensor:
    return self.robot.data.body_link_ang_vel_w[:, self.body_indexes]

  @property
  def robot_anchor_pos_w(self) -> torch.Tensor:
    return self.robot.data.body_link_pos_w[:, self.robot_anchor_body_index]

  @property
  def robot_anchor_quat_w(self) -> torch.Tensor:
    return self.robot.data.body_link_quat_w[:, self.robot_anchor_body_index]

  @property
  def robot_anchor_lin_vel_w(self) -> torch.Tensor:
    return self.robot.data.body_link_lin_vel_w[:, self.robot_anchor_body_index]

  @property
  def robot_anchor_ang_vel_w(self) -> torch.Tensor:
    return self.robot.data.body_link_ang_vel_w[:, self.robot_anchor_body_index]

  def _update_metrics(self):
    self.metrics["error_anchor_pos"] = torch.norm(
      self.anchor_pos_w - self.robot_anchor_pos_w, dim=-1
    )
    self.metrics["error_anchor_rot"] = quat_error_magnitude(
      self.anchor_quat_w, self.robot_anchor_quat_w
    )
    self.metrics["error_anchor_lin_vel"] = torch.norm(
      self.anchor_lin_vel_w - self.robot_anchor_lin_vel_w, dim=-1
    )
    self.metrics["error_anchor_ang_vel"] = torch.norm(
      self.anchor_ang_vel_w - self.robot_anchor_ang_vel_w, dim=-1
    )

    self.metrics["error_body_pos"] = torch.norm(
      self.body_pos_relative_w - self.robot_body_pos_w, dim=-1
    ).mean(dim=-1)
    self.metrics["error_body_rot"] = quat_error_magnitude(
      self.body_quat_relative_w, self.robot_body_quat_w
    ).mean(dim=-1)

    self.metrics["error_body_lin_vel"] = torch.norm(
      self.body_lin_vel_w - self.robot_body_lin_vel_w, dim=-1
    ).mean(dim=-1)
    self.metrics["error_body_ang_vel"] = torch.norm(
      self.body_ang_vel_w - self.robot_body_ang_vel_w, dim=-1
    ).mean(dim=-1)

    self.metrics["error_joint_pos"] = torch.norm(
      self.joint_pos - self.robot_joint_pos, dim=-1
    )
    self.metrics["error_joint_vel"] = torch.norm(
      self.joint_vel - self.robot_joint_vel, dim=-1
    )
    contact = self.ref_foot_contact
    if contact is None:
      self.metrics["reference_left_foot_contact"].zero_()
      self.metrics["reference_right_foot_contact"].zero_()
      self.metrics["reference_right_swing_gate"].zero_()
    else:
      assert self.left_foot_contact_index is not None
      assert self.right_foot_contact_index is not None
      self.metrics["reference_left_foot_contact"] = contact[
        :, self.left_foot_contact_index
      ].float()
      self.metrics["reference_right_foot_contact"] = contact[
        :, self.right_foot_contact_index
      ].float()
      self.metrics["reference_right_swing_gate"] = self.right_swing_gate.float()
    self.metrics["sampling_right_swing_ratio"][:] = (
      self._right_swing_phase_sampling_ratio
    )
    self.metrics["sampling_right_swing_selected"] = (
      self._right_swing_phase_selected
    )
    self.metrics["sampling_right_swing_contact_rate_ema"][:] = (
      self._right_swing_contact_rate_ema
    )
    self.metrics["sampling_right_swing_lateral_error_ema"][:] = (
      self._right_swing_lateral_error_ema
    )

  def _adaptive_sampling(self, env_ids: torch.Tensor):
    episode_failed = self._env.termination_manager.terminated[env_ids]
    if torch.any(episode_failed):
      current_bin_index = torch.clamp(
        (self.time_steps * self.bin_count) // max(self.motion.time_step_total, 1),
        0,
        self.bin_count - 1,
      )
      fail_bins = current_bin_index[env_ids][episode_failed]
      self._current_bin_failed[:] = torch.bincount(fail_bins, minlength=self.bin_count)

    # Sample.
    sampling_probabilities = (
      self.bin_failed_count + self.cfg.adaptive_uniform_ratio / float(self.bin_count)
    )
    sampling_probabilities = torch.nn.functional.pad(
      sampling_probabilities.unsqueeze(0).unsqueeze(0),
      (0, self.cfg.adaptive_kernel_size - 1),  # Non-causal kernel
      mode="replicate",
    )
    sampling_probabilities = torch.nn.functional.conv1d(
      sampling_probabilities, self.kernel.view(1, 1, -1)
    ).view(-1)

    sampling_probabilities = sampling_probabilities / sampling_probabilities.sum()

    sampled_bins = torch.multinomial(
      sampling_probabilities, len(env_ids), replacement=True
    )
    self.time_steps[env_ids] = (
      (sampled_bins + sample_uniform(0.0, 1.0, (len(env_ids),), device=self.device))
      / self.bin_count
      * (self.motion.time_step_total - 1)
    ).long()

    # Preserve adaptive sampling for the majority of resets, then replace a
    # bounded fraction with uniformly sampled semantic right-swing frames.
    # These environments continue advancing normally after reset; the phase is
    # never frozen or looped at the end of the annotated window.
    self._right_swing_phase_selected[env_ids] = 0.0
    if self._right_swing_frame_indices.numel() > 0:
      select_swing = (
        torch.rand(len(env_ids), device=self.device)
        < self._right_swing_phase_sampling_ratio
      )
      swing_env_ids = env_ids[select_swing]
      if swing_env_ids.numel() > 0:
        swing_frame_ids = torch.randint(
          0,
          self._right_swing_frame_indices.numel(),
          (swing_env_ids.numel(),),
          device=self.device,
        )
        self.time_steps[swing_env_ids] = self._right_swing_frame_indices[
          swing_frame_ids
        ]
        self._right_swing_phase_selected[swing_env_ids] = 1.0

    # Update metrics.
    H = -(sampling_probabilities * (sampling_probabilities + 1e-12).log()).sum()
    H_norm = H / math.log(self.bin_count) if self.bin_count > 1 else 1.0
    pmax, imax = sampling_probabilities.max(dim=0)
    self.metrics["sampling_entropy"][:] = H_norm
    self.metrics["sampling_top1_prob"][:] = pmax
    self.metrics["sampling_top1_bin"][:] = imax.float() / self.bin_count

  def _uniform_sampling(self, env_ids: torch.Tensor):
    self.time_steps[env_ids] = torch.randint(
      0, self.motion.time_step_total, (len(env_ids),), device=self.device
    )
    self.metrics["sampling_entropy"][:] = 1.0  # Maximum entropy for uniform.
    self.metrics["sampling_top1_prob"][:] = 1.0 / self.bin_count
    self.metrics["sampling_top1_bin"][:] = 0.5  # No specific bin preference.

  def _lke_sampling(self, env_ids: torch.Tensor):
    """
      Low-kinetic-energy sampling
    """
    self.time_steps[env_ids] = torch.multinomial(self.motion.kinetic_energy_prob, env_ids.numel(), replacement=True)

  def _resample_command(self, env_ids: torch.Tensor):
    if self.cfg.sampling_mode == "start":
      self.time_steps[env_ids] = 0
    elif self.cfg.sampling_mode == "uniform":
      self._uniform_sampling(env_ids)
    elif self.cfg.sampling_mode == "lke":
      self._lke_sampling(env_ids)
    else:
      assert self.cfg.sampling_mode == "adaptive"
      self._adaptive_sampling(env_ids)

    root_pos = self.body_pos_w[:, 0].clone()
    root_ori = self.body_quat_w[:, 0].clone()
    root_lin_vel = self.body_lin_vel_w[:, 0].clone()
    root_ang_vel = self.body_ang_vel_w[:, 0].clone()

    range_list = [
      self.cfg.pose_range.get(key, (0.0, 0.0))
      for key in ["x", "y", "z", "roll", "pitch", "yaw"]
    ]
    ranges = torch.tensor(range_list, device=self.device)
    rand_samples = sample_uniform(
      ranges[:, 0], ranges[:, 1], (len(env_ids), 6), device=self.device
    )
    root_pos[env_ids] += rand_samples[:, 0:3]
    orientations_delta = quat_from_euler_xyz(
      rand_samples[:, 3], rand_samples[:, 4], rand_samples[:, 5]
    )
    root_ori[env_ids] = quat_mul(orientations_delta, root_ori[env_ids])
    range_list = [
      self.cfg.velocity_range.get(key, (0.0, 0.0))
      for key in ["x", "y", "z", "roll", "pitch", "yaw"]
    ]
    ranges = torch.tensor(range_list, device=self.device)
    rand_samples = sample_uniform(
      ranges[:, 0], ranges[:, 1], (len(env_ids), 6), device=self.device
    )
    root_lin_vel[env_ids] += rand_samples[:, :3]
    root_ang_vel[env_ids] += rand_samples[:, 3:]

    joint_pos = self.joint_pos.clone()
    joint_vel = self.joint_vel.clone()

    joint_pos += sample_uniform(
      lower=self.cfg.joint_position_range[0],
      upper=self.cfg.joint_position_range[1],
      size=joint_pos.shape,
      device=joint_pos.device,  # type: ignore
    )
    soft_joint_pos_limits = self.robot.data.soft_joint_pos_limits[env_ids]
    joint_pos[env_ids] = torch.clip(
      joint_pos[env_ids], soft_joint_pos_limits[:, :, 0], soft_joint_pos_limits[:, :, 1]
    )
    self.robot.write_joint_state_to_sim(
      joint_pos[env_ids], joint_vel[env_ids], env_ids=env_ids
    )

    root_state = torch.cat(
      [
        root_pos[env_ids],
        root_ori[env_ids],
        root_lin_vel[env_ids],
        root_ang_vel[env_ids],
      ],
      dim=-1,
    )
    self.robot.write_root_state_to_sim(root_state, env_ids=env_ids)

    self.robot.clear_state(env_ids=env_ids)

  def _update_command(self):
    self.time_steps += 1
    env_ids = torch.where(self.time_steps >= self.motion.time_step_total)[0]
    if env_ids.numel() > 0:
      self._resample_command(env_ids)

    anchor_pos_w_repeat = self.anchor_pos_w[:, None, :].repeat(
      1, len(self.cfg.body_names), 1
    )
    anchor_quat_w_repeat = self.anchor_quat_w[:, None, :].repeat(
      1, len(self.cfg.body_names), 1
    )
    robot_anchor_pos_w_repeat = self.robot_anchor_pos_w[:, None, :].repeat(
      1, len(self.cfg.body_names), 1
    )
    robot_anchor_quat_w_repeat = self.robot_anchor_quat_w[:, None, :].repeat(
      1, len(self.cfg.body_names), 1
    )

    delta_pos_w = robot_anchor_pos_w_repeat
    delta_pos_w[..., 2] = anchor_pos_w_repeat[..., 2]
    delta_ori_w = yaw_quat(
      quat_mul(robot_anchor_quat_w_repeat, quat_inv(anchor_quat_w_repeat))
    )

    self.body_quat_relative_w = quat_mul(delta_ori_w, self.body_quat_w)
    self.body_pos_relative_w = delta_pos_w + quat_apply(
      delta_ori_w, self.body_pos_w - anchor_pos_w_repeat
    )

    if self.cfg.sampling_mode == "adaptive":
      self.bin_failed_count = (
        self.cfg.adaptive_alpha * self._current_bin_failed
        + (1 - self.cfg.adaptive_alpha) * self.bin_failed_count
      )
      self._current_bin_failed.zero_()

  def _debug_vis_impl(self, visualizer: DebugVisualizer) -> None:
    """Draw ghost robot or frames based on visualization mode."""
    env_indices = visualizer.get_env_indices(self.num_envs)
    if not env_indices:
      return

    if self.cfg.viz.mode == "ghost":
      if self._ghost_model is None:
        self._ghost_model = copy.deepcopy(self._env.sim.mj_model)
        self._ghost_model.geom_rgba[:] = self._ghost_color

      entity: Entity = self._env.scene[self.cfg.entity_name]
      indexing = entity.indexing
      free_joint_q_adr = indexing.free_joint_q_adr.cpu().numpy()
      joint_q_adr = indexing.joint_q_adr.cpu().numpy()

      for batch in env_indices:
        qpos = np.zeros(self._env.sim.mj_model.nq)
        qpos[free_joint_q_adr[0:3]] = self.body_pos_w[batch, 0].cpu().numpy()
        qpos[free_joint_q_adr[3:7]] = self.body_quat_w[batch, 0].cpu().numpy()
        qpos[joint_q_adr] = self.joint_pos[batch].cpu().numpy()

        visualizer.add_ghost_mesh(qpos, model=self._ghost_model, label=f"ghost_{batch}")

    elif self.cfg.viz.mode == "frames":
      for batch in env_indices:
        desired_body_pos = self.body_pos_w[batch].cpu().numpy()
        desired_body_quat = self.body_quat_w[batch]
        desired_body_rotm = matrix_from_quat(desired_body_quat).cpu().numpy()

        current_body_pos = self.robot_body_pos_w[batch].cpu().numpy()
        current_body_quat = self.robot_body_quat_w[batch]
        current_body_rotm = matrix_from_quat(current_body_quat).cpu().numpy()

        for i, body_name in enumerate(self.cfg.body_names):
          visualizer.add_frame(
            position=desired_body_pos[i],
            rotation_matrix=desired_body_rotm[i],
            scale=0.08,
            label=f"desired_{body_name}_{batch}",
            axis_colors=_DESIRED_FRAME_COLORS,
          )
          visualizer.add_frame(
            position=current_body_pos[i],
            rotation_matrix=current_body_rotm[i],
            scale=0.12,
            label=f"current_{body_name}_{batch}",
          )

        desired_anchor_pos = self.anchor_pos_w[batch].cpu().numpy()
        desired_anchor_quat = self.anchor_quat_w[batch]
        desired_rotation_matrix = matrix_from_quat(desired_anchor_quat).cpu().numpy()
        visualizer.add_frame(
          position=desired_anchor_pos,
          rotation_matrix=desired_rotation_matrix,
          scale=0.1,
          label=f"desired_anchor_{batch}",
          axis_colors=_DESIRED_FRAME_COLORS,
        )

        current_anchor_pos = self.robot_anchor_pos_w[batch].cpu().numpy()
        current_anchor_quat = self.robot_anchor_quat_w[batch]
        current_rotation_matrix = matrix_from_quat(current_anchor_quat).cpu().numpy()
        visualizer.add_frame(
          position=current_anchor_pos,
          rotation_matrix=current_rotation_matrix,
          scale=0.15,
          label=f"current_anchor_{batch}",
        )


@dataclass(kw_only=True)
class MotionCommandCfg(CommandTermCfg):
  motion_file: str
  anchor_body_name: str
  body_names: tuple[str, ...]
  entity_name: str
  pose_range: dict[str, tuple[float, float]] = field(default_factory=dict)
  velocity_range: dict[str, tuple[float, float]] = field(default_factory=dict)
  joint_position_range: tuple[float, float] = (-0.52, 0.52)
  adaptive_kernel_size: int = 1
  adaptive_lambda: float = 0.8
  adaptive_uniform_ratio: float = 0.1
  adaptive_alpha: float = 0.001
  right_swing_phase_sampling_ratio: float = 0.0
  right_swing_phase_sampling_reduced_ratio: float = 0.0
  right_swing_phase_sampling_max_ratio: float = 0.20
  right_swing_contact_rate_threshold: float = 0.20
  right_swing_lateral_error_threshold: float = 0.02
  right_swing_performance_ema_alpha: float = 0.01
  right_swing_successful_updates_to_reduce: int = 250
  sampling_mode: Literal["adaptive", "uniform", "start", "lke"] = "adaptive"

  @dataclass
  class VizCfg:
    mode: Literal["ghost", "frames"] = "ghost"
    ghost_color: tuple[float, float, float, float] = (0.5, 0.7, 0.5, 0.5)

  viz: VizCfg = field(default_factory=VizCfg)

  def build(self, env: ManagerBasedRlEnv) -> MotionCommand:
    return MotionCommand(self, env)

def select_most_diverse_quaternions(quats, num_select):
    """
    quats: (N,4) torch.Tensor, assumed normalized
    num_select: int, number of quaternions to select
    """
    N = quats.shape[0]
    selected_idx = [torch.randint(0, N, (1,)).item()] 
    if num_select == 1:
        return quats[selected_idx]

    for _ in range(num_select - 1):
        remaining_idx = list(set(range(N)) - set(selected_idx))
        remaining_quats = quats[remaining_idx]  # (M,4)
        selected_quats = quats[selected_idx]    # (len(selected_idx),4)
        
        sim = torch.abs(remaining_quats @ selected_quats.T)  # |dot product|
        dist = 1 - sim  
        min_dist, _ = dist.min(dim=1) 

        next_idx_in_remaining = min_dist.argmax().item()
        selected_idx.append(remaining_idx[next_idx_in_remaining])
    
    return selected_idx

def _root_front_z_from_root_states(root_states: torch.Tensor) -> torch.Tensor:
  """Return world-z component of the root local +X axis from wxyz root states."""
  return _front_z_from_quat_wxyz(root_states[:, 3:7])

def _front_z_from_quat_wxyz(quat: torch.Tensor) -> torch.Tensor:
  quat = quat / quat.norm(dim=-1, keepdim=True).clamp_min(1.0e-8)
  w, x, y, z = quat.unbind(dim=-1)
  return 2.0 * (x * z - w * y)

def _recovery_phase_from_front_z(
  front_z: torch.Tensor,
  front_up_threshold: float,
) -> torch.Tensor:
  return torch.where(
    front_z > front_up_threshold,
    torch.full_like(front_z, RECOVERY_PHASE_GETUP, dtype=torch.long),
    torch.full_like(front_z, RECOVERY_PHASE_ROLL, dtype=torch.long),
  )

def _split_recovery_init_pose_ids(
  root_states: torch.Tensor,
  selected_ids: torch.Tensor | None = None,
  front_up_threshold: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor]:
  if selected_ids is None:
    selected_ids = torch.arange(root_states.shape[0], device=root_states.device)
  else:
    selected_ids = selected_ids.to(device=root_states.device, dtype=torch.long)

  selected_front_z = _root_front_z_from_root_states(root_states[selected_ids])
  front_up_ids = selected_ids[selected_front_z > front_up_threshold]
  front_down_ids = selected_ids[selected_front_z < -front_up_threshold]
  return front_up_ids.cpu(), front_down_ids.cpu()

def _sample_stratified_recovery_init_ids(
  front_up_ids: torch.Tensor,
  front_down_ids: torch.Tensor,
  num_samples: int,
  front_up_weight: float,
  device: str | torch.device,
  shuffle: bool = False,
) -> torch.Tensor:
  if num_samples <= 0:
    return torch.empty(0, device=device, dtype=torch.long)

  if front_up_ids.numel() == 0 and front_down_ids.numel() == 0:
    raise ValueError("No recovery init pose ids are available for sampling.")
  if front_up_ids.numel() == 0:
    front_up_weight = 0.0
  if front_down_ids.numel() == 0:
    front_up_weight = 1.0

  front_up_weight = max(0.0, min(1.0, front_up_weight))
  num_front_up = int(num_samples * front_up_weight + 0.5)
  num_front_down = num_samples - num_front_up

  def sample_pool(pool: torch.Tensor, count: int) -> torch.Tensor:
    if count <= 0:
      return torch.empty(0, device=device, dtype=torch.long)
    pool = pool.to(device=device, dtype=torch.long)
    pool_ids = torch.randint(0, pool.numel(), (count,), device=device)
    return pool[pool_ids]

  sampled_ids = torch.cat([
    sample_pool(front_up_ids, num_front_up),
    sample_pool(front_down_ids, num_front_down),
  ])
  if shuffle and sampled_ids.numel() > 1:
    sampled_ids = sampled_ids[torch.randperm(sampled_ids.numel(), device=device)]
  return sampled_ids

def _get_body_indexes(
  command: MotionCommand, body_names: tuple[str, ...] | None
) -> list[int]:
  return [
    i
    for i, name in enumerate(command.cfg.body_names)
    if (body_names is None) or (name in body_names)
  ]

def _advance_curriculum_weight(
  current: torch.Tensor, target: torch.Tensor, max_step: float
) -> torch.Tensor:
  if max_step <= 0.0:
    return current.clone()
  delta = target - current
  step = delta.clamp(min=-max_step, max=max_step)
  next_weight = current + step
  return torch.where(delta.abs() <= max_step, target, next_weight)


def _valid_terrain_type_ids(
  terrain_type_ids: tuple[int, ...],
  num_terrain_types: int,
) -> torch.Tensor:
  valid_ids = sorted({
    int(i)
    for i in terrain_type_ids
    if 0 <= int(i) < num_terrain_types
  })
  if not valid_ids:
    valid_ids = [0]
  return torch.tensor(valid_ids, dtype=torch.long)


def _sample_task_conditioned_terrain_types(
  recovery_mask: torch.Tensor,
  *,
  num_terrain_types: int,
  recovery_terrain_type_ids: tuple[int, ...],
  tracking_terrain_type_ids: tuple[int, ...],
  device: str | torch.device,
) -> torch.Tensor:
  recovery_ids = _valid_terrain_type_ids(
    recovery_terrain_type_ids,
    num_terrain_types,
  ).to(device)
  tracking_ids = _valid_terrain_type_ids(
    tracking_terrain_type_ids or tuple(range(num_terrain_types)),
    num_terrain_types,
  ).to(device)
  terrain_types = torch.empty(recovery_mask.numel(), device=device, dtype=torch.long)
  recovery_local_ids = torch.where(recovery_mask)[0]
  tracking_local_ids = torch.where(~recovery_mask)[0]
  if recovery_local_ids.numel() > 0:
    choices = torch.randint(
      0,
      recovery_ids.numel(),
      (recovery_local_ids.numel(),),
      device=device,
    )
    terrain_types[recovery_local_ids] = recovery_ids[choices]
  if tracking_local_ids.numel() > 0:
    choices = torch.randint(
      0,
      tracking_ids.numel(),
      (tracking_local_ids.numel(),),
      device=device,
    )
    terrain_types[tracking_local_ids] = tracking_ids[choices]
  return terrain_types

class MotionStandingCommand(MotionCommand):
  cfg: MotionStandingCommandCfg
  _env: ManagerBasedRlEnv

  def __init__(self, cfg: MotionStandingCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self.pos_file = cfg.init_pos_file
    if not os.path.exists(cfg.init_pos_file):
        raise FileNotFoundError(f"Can't find file: {cfg.init_pos_file}")
    self.init_robot_data = torch.load(cfg.init_pos_file)
    init_root_states = self.init_robot_data["robot_root_states_xyzw"]
    self.most_diverse_idxs = select_most_diverse_quaternions(
      init_root_states[:, 3:7],
      min(2048, init_root_states.shape[0]),
    )
    selected_init_ids = torch.tensor(self.most_diverse_idxs, dtype=torch.long)
    (
      self._front_up_init_ids,
      self._front_down_init_ids,
    ) = _split_recovery_init_pose_ids(
      init_root_states,
      selected_init_ids,
      cfg.recovery_front_up_threshold,
    )
    self._target_tracking_standing_weight = torch.tensor(
      cfg.tracking_standing_weight, device=self.device, dtype=torch.float32
    )
    initial_weight = cfg.tracking_standing_weight_initial or cfg.tracking_standing_weight
    self._current_tracking_standing_weight = torch.tensor(
      initial_weight, device=self.device, dtype=torch.float32
    )
    self._tracking_curriculum_ready = cfg.tracking_standing_weight_initial is None
    self._tracking_body_pos_error_ema = torch.full((), float("inf"), device=self.device)
    self._tracking_anchor_pos_error_ema = torch.full((), float("inf"), device=self.device)
    self.is_standing_task = self._sample_recovery_mask(self.num_envs)
    self.prev_anchor_pos = torch.zeros_like(self.robot_anchor_pos_w)
    self.current_anchor_pos = torch.zeros_like(self.robot_anchor_pos_w)
    self.root_index = _get_body_indexes(self, cfg.root_body_name)
    self.shoulders_indexes = _get_body_indexes(self, cfg.shoulders_body_names)
    self.feet_indexes = _get_body_indexes(self, cfg.feet_body_names)
    self.recovery_roll_body_indexes = _get_body_indexes(
      self, cfg.recovery_roll_body_names or cfg.root_body_name
    )
    self.upper_body_height_indexes = _get_body_indexes(
      self, cfg.upper_body_height_body_names
    )
    self.prev_upper_body_height = torch.zeros(self.num_envs, device=self.device)
    self.upper_body_height = torch.zeros(self.num_envs, device=self.device)
    self.recovery_initial_front_z = torch.zeros(self.num_envs, device=self.device)
    self.recovery_prev_front_z = torch.zeros(self.num_envs, device=self.device)
    self.recovery_front_z = _front_z_from_quat_wxyz(self.robot_anchor_quat_w)
    self.recovery_roll_alignment = self.recovery_front_z.clone()
    self.recovery_roll_min_alignment = self.recovery_front_z.clone()
    self.recovery_roll_success_event = torch.zeros(self.num_envs, device=self.device)
    self.recovery_phase = torch.full(
      (self.num_envs,),
      RECOVERY_PHASE_GETUP,
      device=self.device,
      dtype=torch.long,
    )
    self._sequential_handoff_stable_counts = torch.zeros(
      self.num_envs,
      device=self.device,
      dtype=torch.long,
    )
  def _update_metrics(self):
    super()._update_metrics()

    recovery_mask = self.is_standing_task
    tracking_mask = ~recovery_mask
    self.metrics["recovery/fraction"] = recovery_mask.float()
    self.metrics["tracking/fraction"] = tracking_mask.float()
    self._update_tracking_curriculum(tracking_mask)

    for metric_name in [
      "error_anchor_pos",
      "error_anchor_rot",
      "error_body_pos",
      "error_body_rot",
      "error_joint_pos",
      "error_joint_vel",
    ]:
      metric = self.metrics[metric_name]
      self.metrics[f"recovery/{metric_name}"] = self._masked_metric(metric, recovery_mask)
      self.metrics[f"tracking/{metric_name}"] = self._masked_metric(metric, tracking_mask)

    if self.upper_body_height_indexes:
      target_height = self.body_pos_relative_w[
        :, self.upper_body_height_indexes, 2
      ].mean(dim=-1)
      current_height = self.robot_body_pos_w[
        :, self.upper_body_height_indexes, 2
      ].mean(dim=-1)
      upper_body_height_error = torch.abs(
        target_height - current_height
      )
      self.metrics["error_upper_body_height"] = upper_body_height_error
      self.metrics["recovery/error_upper_body_height"] = self._masked_metric(
        upper_body_height_error, recovery_mask
      )
      self.metrics["tracking/error_upper_body_height"] = self._masked_metric(
        upper_body_height_error, tracking_mask
      )
      self._update_sequential_handoff(
        current_height / target_height.clamp_min(1.0e-6),
        recovery_mask,
      )

    weight_sum = self._current_tracking_standing_weight.sum().clamp_min(1.0e-6)
    normalized_weight = self._current_tracking_standing_weight / weight_sum
    self.metrics["curriculum/tracking_weight"] = (
      torch.zeros_like(self.metrics["error_body_pos"]) + normalized_weight[0]
    )
    self.metrics["curriculum/recovery_weight"] = (
      torch.zeros_like(self.metrics["error_body_pos"]) + normalized_weight[1]
    )
    self.metrics["curriculum/tracking_ready"] = (
      torch.zeros_like(self.metrics["error_body_pos"])
      + float(self._tracking_curriculum_ready)
    )
    self.metrics["curriculum/tracking_error_body_pos_ema"] = (
      torch.zeros_like(self.metrics["error_body_pos"]) + self._tracking_body_pos_error_ema
    )
    self.metrics["curriculum/tracking_error_anchor_pos_ema"] = (
      torch.zeros_like(self.metrics["error_body_pos"]) + self._tracking_anchor_pos_error_ema
    )
    self.metrics["recovery/front_z"] = self.recovery_front_z
    self.metrics["recovery/roll_alignment"] = (
      self.recovery_roll_alignment * recovery_mask.float()
    )
    self.metrics["recovery/roll_min_alignment"] = (
      self.recovery_roll_min_alignment * recovery_mask.float()
    )
    self.metrics["recovery/roll_phase"] = (
      self.recovery_phase == RECOVERY_PHASE_ROLL
    ).to(dtype=torch.float32)
    self.metrics["recovery/roll_success"] = (
      self.recovery_roll_alignment >= self.cfg.recovery_roll_success_threshold
    ).to(dtype=torch.float32) * recovery_mask.float()
    self.metrics["recovery/roll_success_event"] = (
      self.recovery_roll_success_event * recovery_mask.float()
    )

  def _masked_metric(self, metric: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if torch.any(mask):
      value = metric[mask].mean()
    else:
      value = torch.zeros((), device=metric.device, dtype=metric.dtype)
    return torch.zeros_like(metric) + value

  def _sample_recovery_mask(self, num_samples: int) -> torch.Tensor:
    return torch.multinomial(
      self._current_tracking_standing_weight,
      num_samples=num_samples,
      replacement=True,
    ).bool()

  def _update_sequential_handoff(
    self,
    height_ratio: torch.Tensor,
    recovery_mask: torch.Tensor,
  ) -> None:
    if not self.cfg.sequential_handoff_enabled:
      return
    getup_recovery_mask = recovery_mask & (self.recovery_phase == RECOVERY_PHASE_GETUP)
    self._sequential_handoff_stable_counts, handoff_mask = (
      update_sequential_handoff_state(
        height_ratio=height_ratio,
        recovery_mask=getup_recovery_mask,
        stable_counts=self._sequential_handoff_stable_counts,
        threshold=self.cfg.sequential_handoff_height_ratio_threshold,
        stable_steps=self.cfg.sequential_handoff_stable_steps,
      )
    )
    if not torch.any(handoff_mask):
      return

    self.is_standing_task[handoff_mask] = False
    self._sequential_handoff_stable_counts[handoff_mask] = 0
    if self.cfg.sequential_handoff_reset_time_steps:
      self.time_steps[handoff_mask] = 0

  def _update_tracking_curriculum(self, tracking_mask: torch.Tensor) -> None:
    if self.cfg.tracking_standing_weight_initial is None:
      return
    if not torch.any(tracking_mask):
      return

    alpha = self.cfg.tracking_curriculum_ema_alpha
    body_pos_error = self.metrics["error_body_pos"][tracking_mask].mean()
    anchor_pos_error = self.metrics["error_anchor_pos"][tracking_mask].mean()
    if torch.isinf(self._tracking_body_pos_error_ema):
      self._tracking_body_pos_error_ema = body_pos_error.detach()
      self._tracking_anchor_pos_error_ema = anchor_pos_error.detach()
    else:
      self._tracking_body_pos_error_ema = (
        alpha * body_pos_error.detach()
        + (1.0 - alpha) * self._tracking_body_pos_error_ema
      )
      self._tracking_anchor_pos_error_ema = (
        alpha * anchor_pos_error.detach()
        + (1.0 - alpha) * self._tracking_anchor_pos_error_ema
      )

    body_pos_threshold = self.cfg.tracking_curriculum_body_pos_threshold
    anchor_pos_threshold = self.cfg.tracking_curriculum_anchor_pos_threshold
    rollback_factor = self.cfg.tracking_curriculum_rollback_factor

    body_pos_ready = (
      body_pos_threshold is None
      or self._tracking_body_pos_error_ema <= body_pos_threshold
    )
    anchor_pos_ready = (
      anchor_pos_threshold is None
      or self._tracking_anchor_pos_error_ema <= anchor_pos_threshold
    )
    body_pos_regressed = (
      body_pos_threshold is not None
      and self._tracking_body_pos_error_ema > body_pos_threshold * rollback_factor
    )
    anchor_pos_regressed = (
      anchor_pos_threshold is not None
      and self._tracking_anchor_pos_error_ema > anchor_pos_threshold * rollback_factor
    )

    if bool(body_pos_regressed or anchor_pos_regressed):
      self._tracking_curriculum_ready = False
    elif bool(body_pos_ready and anchor_pos_ready):
      self._tracking_curriculum_ready = True

    if self._tracking_curriculum_ready:
      desired_weight = self._target_tracking_standing_weight
    else:
      desired_weight = torch.tensor(
        self.cfg.tracking_standing_weight_initial,
        device=self.device,
        dtype=torch.float32,
      )
    self._current_tracking_standing_weight = _advance_curriculum_weight(
      self._current_tracking_standing_weight,
      desired_weight,
      self.cfg.tracking_curriculum_weight_step,
    )

  def _resample_command(self, env_ids: torch.Tensor):
    if self.cfg.sampling_mode == "start":
      self.time_steps[env_ids] = 0
    elif self.cfg.sampling_mode == "uniform":
      self._uniform_sampling(env_ids)
    elif self.cfg.sampling_mode == "lke":
      self._lke_sampling(env_ids)      
    else:
      assert self.cfg.sampling_mode == "adaptive"
      self._adaptive_sampling(env_ids)

    reset_standing_indices = self._sample_recovery_mask(env_ids.numel())
    self.is_standing_task[env_ids] = reset_standing_indices
    if self.cfg.task_conditioned_terrain_origins:
      terrain = getattr(self._env.scene, "_terrain", None)
      terrain_origins = getattr(terrain, "terrain_origins", None)
      env_origins = getattr(terrain, "env_origins", None)
      if terrain is not None and terrain_origins is not None and env_origins is not None:
        _num_rows, num_cols = terrain_origins.shape[:2]
        terrain_levels = torch.zeros(
          env_ids.numel(),
          device=self.device,
          dtype=torch.long,
        )
        terrain_types = _sample_task_conditioned_terrain_types(
          reset_standing_indices,
          num_terrain_types=num_cols,
          recovery_terrain_type_ids=self.cfg.recovery_terrain_type_ids,
          tracking_terrain_type_ids=self.cfg.tracking_terrain_type_ids,
          device=self.device,
        )
        if hasattr(terrain, "terrain_levels"):
          terrain.terrain_levels[env_ids] = terrain_levels
        if hasattr(terrain, "terrain_types"):
          terrain.terrain_types[env_ids] = terrain_types
        terrain.env_origins[env_ids] = terrain_origins[terrain_levels, terrain_types]

    root_pos = self.body_pos_w[:, 0].clone()
    root_ori = self.body_quat_w[:, 0].clone()
    root_lin_vel = self.body_lin_vel_w[:, 0].clone()
    root_ang_vel = self.body_ang_vel_w[:, 0].clone()

    range_list = [
      self.cfg.pose_range.get(key, (0.0, 0.0))
      for key in ["x", "y", "z", "roll", "pitch", "yaw"]
    ]
    ranges = torch.tensor(range_list, device=self.device)
    rand_samples = sample_uniform(
      ranges[:, 0], ranges[:, 1], (len(env_ids), 6), device=self.device
    )
    root_pos[env_ids] += rand_samples[:, 0:3]
    sampled_init_ids = torch.empty(env_ids.numel(), device=self.device, dtype=torch.long)
    recovery_local_ids = torch.where(reset_standing_indices)[0]
    tracking_local_ids = torch.where(~reset_standing_indices)[0]
    if recovery_local_ids.numel() > 0:
      sampled_init_ids[recovery_local_ids] = _sample_stratified_recovery_init_ids(
        self._front_up_init_ids,
        self._front_down_init_ids,
        num_samples=recovery_local_ids.numel(),
        front_up_weight=self.cfg.recovery_front_up_weight,
        device=self.device,
        shuffle=True,
      )
    if tracking_local_ids.numel() > 0:
      most_diverse_idxs = torch.tensor(
        self.most_diverse_idxs,
        device=self.device,
        dtype=torch.long,
      )
      random_ids = torch.randint(
        low=0,
        high=most_diverse_idxs.numel(),
        size=(tracking_local_ids.numel(),),
        device=self.device,
      )
      sampled_init_ids[tracking_local_ids] = most_diverse_idxs[random_ids]
    sampled_init_ids_cpu = sampled_init_ids.cpu()
    sampled_init_root_states_xyzw = self.init_robot_data["robot_root_states_xyzw"][sampled_init_ids_cpu].to(self.device)
    sampled_init_dof_pos = self.init_robot_data["dof_pos"][sampled_init_ids_cpu].to(self.device)
    sampled_init_dof_vel = torch.zeros_like(sampled_init_dof_pos)
    sampled_init_front_z = _root_front_z_from_root_states(
      sampled_init_root_states_xyzw
    )
    
    root_pos[env_ids] = torch.where(
        reset_standing_indices.unsqueeze(1),
        torch.cat([
            root_pos[env_ids, :2],
            sampled_init_root_states_xyzw[:, 2:3]
        ], dim=1),
        root_pos[env_ids]
    )
    
    orientations_delta = quat_from_euler_xyz(
      rand_samples[:, 3], rand_samples[:, 4], rand_samples[:, 5]
    )
    root_ori[env_ids] = quat_mul(orientations_delta, root_ori[env_ids])
    root_ori[env_ids] = torch.where(
        reset_standing_indices.unsqueeze(1),
        sampled_init_root_states_xyzw[:, 3:7],
        root_ori[env_ids]
    )

    range_list = [
      self.cfg.velocity_range.get(key, (0.0, 0.0))
      for key in ["x", "y", "z", "roll", "pitch", "yaw"]
    ]
    ranges = torch.tensor(range_list, device=self.device)
    rand_samples = sample_uniform(
      ranges[:, 0], ranges[:, 1], (len(env_ids), 6), device=self.device
    )
    root_lin_vel[env_ids] += rand_samples[:, :3]
    root_ang_vel[env_ids] += rand_samples[:, 3:]
    root_lin_vel[env_ids] = torch.where(
        reset_standing_indices.unsqueeze(1),
        sampled_init_root_states_xyzw[:, 7:10],
        root_lin_vel[env_ids]
    )
    root_ang_vel[env_ids] = torch.where(
        reset_standing_indices.unsqueeze(1),
        sampled_init_root_states_xyzw[:, 10:13],
        root_ang_vel[env_ids]
    )

    joint_pos = self.joint_pos.clone()
    joint_vel = self.joint_vel.clone()

    joint_pos += sample_uniform(
      lower=self.cfg.joint_position_range[0],
      upper=self.cfg.joint_position_range[1],
      size=joint_pos.shape,
      device=joint_pos.device,  # type: ignore
    )
    soft_joint_pos_limits = self.robot.data.soft_joint_pos_limits[env_ids]
    joint_pos[env_ids] = torch.where(
        reset_standing_indices.unsqueeze(1),
        sampled_init_dof_pos[:],
        joint_pos[env_ids]
    )
    joint_vel[env_ids] = torch.where(
        reset_standing_indices.unsqueeze(1),
        sampled_init_dof_vel[:],
        joint_vel[env_ids]
    )
    joint_pos[env_ids] = torch.clip(
      joint_pos[env_ids], soft_joint_pos_limits[:, :, 0], soft_joint_pos_limits[:, :, 1]
    )
    self.robot.write_joint_state_to_sim(
      joint_pos[env_ids], joint_vel[env_ids], env_ids=env_ids
    )

    root_state = torch.cat(
      [
        root_pos[env_ids],
        root_ori[env_ids],
        root_lin_vel[env_ids],
        root_ang_vel[env_ids],
      ],
      dim=-1,
    )
    self.robot.write_root_state_to_sim(root_state, env_ids=env_ids)

    self.robot.clear_state(env_ids=env_ids)
    self.recovery_initial_front_z[env_ids] = torch.where(
      reset_standing_indices,
      sampled_init_front_z,
      torch.zeros_like(sampled_init_front_z),
    )
    self.recovery_front_z[env_ids] = torch.where(
      reset_standing_indices,
      sampled_init_front_z,
      _front_z_from_quat_wxyz(root_ori[env_ids]),
    )
    self.recovery_prev_front_z[env_ids] = self.recovery_front_z[env_ids]
    self.recovery_roll_alignment[env_ids] = self.recovery_front_z[env_ids]
    self.recovery_roll_min_alignment[env_ids] = self.recovery_front_z[env_ids]
    self.recovery_roll_success_event[env_ids] = 0.0
    self._sequential_handoff_stable_counts[env_ids] = 0
    init_phase = _recovery_phase_from_front_z(
      sampled_init_front_z,
      self.cfg.recovery_front_up_threshold,
    )
    self.recovery_phase[env_ids] = torch.where(
      reset_standing_indices,
      init_phase,
      torch.full_like(init_phase, RECOVERY_PHASE_GETUP),
    )

  def _update_command(self):
    self.time_steps += 1
    env_ids = torch.where(self.time_steps >= self.motion.time_step_total)[0]
    if env_ids.numel() > 0:
      self._resample_command(env_ids)

    self.prev_anchor_pos[:] = self.current_anchor_pos
    self.current_anchor_pos[:] = self.robot_anchor_pos_w
    self.recovery_prev_front_z[:] = self.recovery_front_z
    self.recovery_front_z[:] = _front_z_from_quat_wxyz(self.robot_anchor_quat_w)
    if self.recovery_roll_body_indexes:
      roll_body_front_z = _front_z_from_quat_wxyz(
        self.robot_body_quat_w[:, self.recovery_roll_body_indexes]
      )
      self.recovery_roll_alignment[:] = roll_body_front_z.mean(dim=-1)
      self.recovery_roll_min_alignment[:] = roll_body_front_z.min(dim=-1).values
    else:
      self.recovery_roll_alignment[:] = self.recovery_front_z
      self.recovery_roll_min_alignment[:] = self.recovery_front_z
    roll_success_mask = (
      self.is_standing_task
      & (self.recovery_phase == RECOVERY_PHASE_ROLL)
      & (self.recovery_roll_alignment >= self.cfg.recovery_roll_success_threshold)
    )
    self.recovery_roll_success_event[:] = roll_success_mask.to(dtype=torch.float32)
    self.recovery_phase[roll_success_mask] = RECOVERY_PHASE_GETUP
    if self.upper_body_height_indexes:
      self.prev_upper_body_height[:] = self.upper_body_height
      self.upper_body_height[:] = self.robot_body_pos_w[
        :, self.upper_body_height_indexes, 2
      ].mean(dim=-1)

    anchor_pos_w_repeat = self.anchor_pos_w[:, None, :].repeat(
      1, len(self.cfg.body_names), 1
    )
    anchor_quat_w_repeat = self.anchor_quat_w[:, None, :].repeat(
      1, len(self.cfg.body_names), 1
    )
    robot_anchor_pos_w_repeat = self.robot_anchor_pos_w[:, None, :].repeat(
      1, len(self.cfg.body_names), 1
    )
    robot_anchor_quat_w_repeat = self.robot_anchor_quat_w[:, None, :].repeat(
      1, len(self.cfg.body_names), 1
    )

    delta_pos_w = robot_anchor_pos_w_repeat
    delta_pos_w[..., 2] = anchor_pos_w_repeat[..., 2]
    delta_ori_w = yaw_quat(
      quat_mul(robot_anchor_quat_w_repeat, quat_inv(anchor_quat_w_repeat))
    )

    self.body_quat_relative_w = quat_mul(delta_ori_w, self.body_quat_w)
    self.body_pos_relative_w = delta_pos_w + quat_apply(
      delta_ori_w, self.body_pos_w - anchor_pos_w_repeat
    )

    if self.cfg.sampling_mode == "adaptive":
      self.bin_failed_count = (
        self.cfg.adaptive_alpha * self._current_bin_failed
        + (1 - self.cfg.adaptive_alpha) * self.bin_failed_count
      )
      self._current_bin_failed.zero_()

@dataclass(kw_only=True)
class MotionStandingCommandCfg(MotionCommandCfg):
  init_pos_file: str
  root_body_name: tuple[str, ...]
  shoulders_body_names: tuple[str, ...]
  feet_body_names: tuple[str, ...]
  upper_body_height_body_names: tuple[str, ...] = ()
  tracking_standing_weight: tuple[float, float] = (1.0, 1.0)
  tracking_standing_weight_initial: tuple[float, float] | None = None
  tracking_curriculum_body_pos_threshold: float | None = None
  tracking_curriculum_anchor_pos_threshold: float | None = None
  tracking_curriculum_ema_alpha: float = 0.02
  tracking_curriculum_rollback_factor: float = 1.5
  tracking_curriculum_weight_step: float = 5.0e-6
  recovery_front_up_weight: float = 0.5
  recovery_front_up_threshold: float = 0.5
  recovery_roll_success_threshold: float = 0.5
  recovery_roll_body_names: tuple[str, ...] = ()
  sequential_handoff_enabled: bool = False
  sequential_handoff_height_ratio_threshold: float = 0.8
  sequential_handoff_stable_steps: int = 25
  sequential_handoff_reset_time_steps: bool = True
  task_conditioned_terrain_origins: bool = False
  recovery_terrain_type_ids: tuple[int, ...] = (0,)
  tracking_terrain_type_ids: tuple[int, ...] = ()

  def build(self, env: ManagerBasedRlEnv) -> MotionStandingCommand:
    return MotionStandingCommand(self, env)
