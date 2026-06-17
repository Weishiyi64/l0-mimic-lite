"""Convert a GMR ``bvh_to_robot.py`` PKL into the L0_V2 tracking NPZ.

The PKL is the format produced by GMR's ``scripts/bvh_to_robot.py``
(``/data-ssd/zhang/LeggedRobot/GMR``), a dict with keys::

    fps:          int
    root_pos:     (N, 3)   float
    root_rot:     (N, 4)   float, quaternion in (x, y, z, w) order
    dof_pos:      (N, 21)  float, MuJoCo qpos joint order == l0_v2.xml order
    contact_mask: (N, 2)   bool, (left_foot, right_foot)
    local_body_pos / link_body_list: unused (None)

This script mirrors ``qpos_to_npz_l0_v2.py`` but reads the PKL directly:
it converts the root quaternion xyzw -> wxyz (MuJoCo), resamples the clip to
the training frame rate, replays it through the MuJoCo sim to recover body
poses/velocities via forward kinematics, and writes the keys expected by
``MotionLoader`` in ``src/tasks/tracking/mdp/commands.py``::

    fps, joint_pos, joint_vel,
    body_pos_w, body_quat_w, body_lin_vel_w, body_ang_vel_w

It also carries ``contact_mask`` (nearest-neighbour resampled) for downstream
AMP / safe-fall use; the tracking MotionLoader simply ignores extra keys.

Usage:
  python scripts/pkl_to_npz_l0_v2.py \
    --input-file src/assets/motions/l0_v2/fallAndGetUp1_subject1.pkl \
    --output-name fallAndGetUp1_subject1.npz \
    --output-fps 50
"""

import os
import pickle
from typing import Any, Literal

import numpy as np
import torch
import tyro
from tqdm import tqdm

import mjlab
from mjlab.entity import Entity
from mjlab.scene import Scene
from mjlab.sim.sim import Simulation, SimulationCfg
from mjlab.utils.lab_api.math import (
  axis_angle_from_quat,
  quat_conjugate,
  quat_mul,
  quat_slerp,
)
from mjlab.viewer.offscreen_renderer import OffscreenRenderer
from mjlab.viewer.viewer_config import ViewerConfig

from src.tasks.tracking.config.l0_v2.env_cfgs import l0_v2_flat_tracking_env_cfg


# Joint order MUST match the MJCF traversal order in
# src/assets/robots/l0_v2/xmls/l0_v2.xml. 21 hinge joints.
# GMR exports dof_pos in this same MuJoCo qpos order, so no reordering needed.
L0_V2_JOINT_NAMES = [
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
  "left_shoulder_pitch_joint",
  "left_shoulder_roll_joint",
  "left_elbow_roll_joint",
  "right_shoulder_pitch_joint",
  "right_shoulder_roll_joint",
  "right_elbow_roll_joint",
  "neck_yaw_joint",
  "neck_pitch_joint",
  "neck_roll_joint",
]

OUTPUT_DIR = "./src/assets/motions/l0_v2"

QuatFormat = Literal["xyzw", "wxyz"]


def _load_pkl_qpos(
  motion_file: str, quat_format: QuatFormat
) -> tuple[np.ndarray, np.ndarray, int]:
  """Load a GMR PKL and return (qpos[N,28] wxyz-quat, contact_mask[N,2], fps)."""
  with open(motion_file, "rb") as f:
    data = pickle.load(f)

  root_pos = np.asarray(data["root_pos"], dtype=np.float64)  # (N, 3)
  root_rot = np.asarray(data["root_rot"], dtype=np.float64)  # (N, 4)
  dof_pos = np.asarray(data["dof_pos"], dtype=np.float64)  # (N, 21)

  if dof_pos.shape[1] != len(L0_V2_JOINT_NAMES):
    raise ValueError(
      f"dof_pos has {dof_pos.shape[1]} dims, expected {len(L0_V2_JOINT_NAMES)} "
      f"(L0_V2). Is this PKL for a different robot?"
    )

  # Normalize quaternions, then convert to MuJoCo wxyz.
  root_rot = root_rot / np.linalg.norm(root_rot, axis=1, keepdims=True)
  if quat_format == "xyzw":
    root_rot_wxyz = root_rot[:, [3, 0, 1, 2]]
  elif quat_format == "wxyz":
    root_rot_wxyz = root_rot
  else:
    raise ValueError(f"Unknown quat_format: {quat_format}")

  # Resolve the sign ambiguity / keep a continuous hemisphere so slerp behaves.
  flip = root_rot_wxyz[:, 0] < 0.0
  root_rot_wxyz[flip] *= -1.0

  qpos = np.concatenate([root_pos, root_rot_wxyz, dof_pos], axis=1)

  contact_mask = data.get("contact_mask", None)
  if contact_mask is not None:
    contact_mask = np.asarray(contact_mask, dtype=np.float32).reshape(-1, 2)

  fps = int(data["fps"])
  return qpos.astype(np.float32), contact_mask, fps


class MotionLoader:
  def __init__(
    self,
    motion_file: str,
    quat_format: QuatFormat,
    output_fps: float,
    device: torch.device | str,
    input_fps_override: int | None = None,
  ):
    self.motion_file = motion_file
    self.quat_format = quat_format
    self.output_fps = output_fps
    self.output_dt = 1.0 / self.output_fps
    self.current_idx = 0
    self.device = device
    self.input_fps_override = input_fps_override
    self._load_motion()
    self._interpolate_motion()
    self._compute_velocities()

  def _load_motion(self):
    qpos_np, contact_mask_np, fps = _load_pkl_qpos(self.motion_file, self.quat_format)
    self.input_fps = self.input_fps_override or fps
    self.input_dt = 1.0 / self.input_fps

    motion = torch.from_numpy(qpos_np).to(torch.float32).to(self.device)
    self.motion_base_poss_input = motion[:, :3]
    self.motion_base_rots_input = motion[:, 3:7]
    self.motion_dof_poss_input = motion[:, 7:]

    self.contact_mask_input = (
      torch.from_numpy(contact_mask_np).to(torch.float32).to(self.device)
      if contact_mask_np is not None
      else None
    )

    self.input_frames = motion.shape[0]
    self.duration = (self.input_frames - 1) * self.input_dt

  def _interpolate_motion(self):
    times = torch.arange(
      0, self.duration, self.output_dt, device=self.device, dtype=torch.float32
    )
    self.output_frames = times.shape[0]
    index_0, index_1, blend = self._compute_frame_blend(times)
    self.motion_base_poss = self._lerp(
      self.motion_base_poss_input[index_0],
      self.motion_base_poss_input[index_1],
      blend.unsqueeze(1),
    )
    self.motion_base_rots = self._slerp(
      self.motion_base_rots_input[index_0],
      self.motion_base_rots_input[index_1],
      blend,
    )
    self.motion_dof_poss = self._lerp(
      self.motion_dof_poss_input[index_0],
      self.motion_dof_poss_input[index_1],
      blend.unsqueeze(1),
    )
    # Contact is binary; nearest-neighbour resample to avoid fractional values.
    if self.contact_mask_input is not None:
      nearest = torch.where(blend < 0.5, index_0, index_1)
      self.contact_mask = self.contact_mask_input[nearest]
    else:
      self.contact_mask = None
    print(
      f"Motion interpolated, input frames: {self.input_frames}, "
      f"input fps: {self.input_fps}, "
      f"output frames: {self.output_frames}, "
      f"output fps: {self.output_fps}"
    )

  def _lerp(
    self, a: torch.Tensor, b: torch.Tensor, blend: torch.Tensor
  ) -> torch.Tensor:
    return a * (1 - blend) + b * blend

  def _slerp(
    self, a: torch.Tensor, b: torch.Tensor, blend: torch.Tensor
  ) -> torch.Tensor:
    slerped_quats = torch.zeros_like(a)
    for i in range(a.shape[0]):
      slerped_quats[i] = quat_slerp(a[i], b[i], float(blend[i]))
    return slerped_quats

  def _compute_frame_blend(
    self, times: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    phase = times / self.duration
    index_0 = (phase * (self.input_frames - 1)).floor().long()
    index_1 = torch.minimum(index_0 + 1, torch.tensor(self.input_frames - 1))
    blend = phase * (self.input_frames - 1) - index_0
    return index_0, index_1, blend

  def _compute_velocities(self):
    self.motion_base_lin_vels = torch.gradient(
      self.motion_base_poss, spacing=self.output_dt, dim=0
    )[0]
    self.motion_dof_vels = torch.gradient(
      self.motion_dof_poss, spacing=self.output_dt, dim=0
    )[0]
    self.motion_base_ang_vels = self._so3_derivative(
      self.motion_base_rots, self.output_dt
    )

  def _so3_derivative(self, rotations: torch.Tensor, dt: float) -> torch.Tensor:
    q_prev, q_next = rotations[:-2], rotations[2:]
    q_rel = quat_mul(q_next, quat_conjugate(q_prev))
    omega = axis_angle_from_quat(q_rel) / (2.0 * dt)
    omega = torch.cat([omega[:1], omega, omega[-1:]], dim=0)
    return omega

  def get_next_state(self):
    state = (
      self.motion_base_poss[self.current_idx : self.current_idx + 1],
      self.motion_base_rots[self.current_idx : self.current_idx + 1],
      self.motion_base_lin_vels[self.current_idx : self.current_idx + 1],
      self.motion_base_ang_vels[self.current_idx : self.current_idx + 1],
      self.motion_dof_poss[self.current_idx : self.current_idx + 1],
      self.motion_dof_vels[self.current_idx : self.current_idx + 1],
    )
    self.current_idx += 1
    reset_flag = False
    if self.current_idx >= self.output_frames:
      self.current_idx = 0
      reset_flag = True
    return state, reset_flag


def run_sim(
  sim: Simulation,
  scene: Scene,
  joint_names,
  motion: MotionLoader,
  output_fps,
  output_name,
  render,
  renderer: OffscreenRenderer | None = None,
):
  robot: Entity = scene["robot"]
  robot_joint_indexes = robot.find_joints(joint_names, preserve_order=True)[0]

  log: dict[str, Any] = {
    "fps": [output_fps],
    "joint_pos": [],
    "joint_vel": [],
    "body_pos_w": [],
    "body_quat_w": [],
    "body_lin_vel_w": [],
    "body_ang_vel_w": [],
  }
  file_saved = False

  frames = []
  scene.reset()

  print(f"\nStarting simulation with {motion.output_frames} frames...")
  if render:
    print("Rendering enabled - generating video frames...")

  pbar = tqdm(
    total=motion.output_frames,
    desc="Processing frames",
    unit="frame",
    ncols=100,
    bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]",
  )

  frame_count = 0
  while not file_saved:
    (
      (
        motion_base_pos,
        motion_base_rot,
        motion_base_lin_vel,
        motion_base_ang_vel,
        motion_dof_pos,
        motion_dof_vel,
      ),
      reset_flag,
    ) = motion.get_next_state()

    root_states = robot.data.default_root_state.clone()
    root_states[:, 0:3] = motion_base_pos
    root_states[:, :2] += scene.env_origins[:, :2]
    root_states[:, 3:7] = motion_base_rot
    root_states[:, 7:10] = motion_base_lin_vel
    root_states[:, 10:] = motion_base_ang_vel
    robot.write_root_state_to_sim(root_states)

    joint_pos = robot.data.default_joint_pos.clone()
    joint_vel = robot.data.default_joint_vel.clone()
    joint_pos[:, robot_joint_indexes] = motion_dof_pos
    joint_vel[:, robot_joint_indexes] = motion_dof_vel
    robot.write_joint_state_to_sim(joint_pos, joint_vel)

    sim.forward()
    scene.update(sim.mj_model.opt.timestep)
    if render and renderer is not None:
      renderer.update(sim.data)
      frames.append(renderer.render())

    if not file_saved:
      log["joint_pos"].append(robot.data.joint_pos[0, :].cpu().numpy().copy())
      log["joint_vel"].append(robot.data.joint_vel[0, :].cpu().numpy().copy())
      log["body_pos_w"].append(robot.data.body_link_pos_w[0, :].cpu().numpy().copy())
      log["body_quat_w"].append(robot.data.body_link_quat_w[0, :].cpu().numpy().copy())
      log["body_lin_vel_w"].append(
        robot.data.body_link_lin_vel_w[0, :].cpu().numpy().copy()
      )
      log["body_ang_vel_w"].append(
        robot.data.body_link_ang_vel_w[0, :].cpu().numpy().copy()
      )

      frame_count += 1
      pbar.update(1)

      if frame_count % 100 == 0:
        elapsed_time = frame_count / output_fps
        pbar.set_description(f"Processing frames (t={elapsed_time:.1f}s)")

      if reset_flag and not file_saved:
        file_saved = True
        pbar.close()

        print("\nStacking arrays and saving data...")
        for k in (
          "joint_pos",
          "joint_vel",
          "body_pos_w",
          "body_quat_w",
          "body_lin_vel_w",
          "body_ang_vel_w",
        ):
          log[k] = np.stack(log[k], axis=0)

        # Carry contact_mask (resampled to output_fps) when available.
        if motion.contact_mask is not None:
          log["contact_mask"] = motion.contact_mask.cpu().numpy().astype(np.float32)

        os.makedirs(OUTPUT_DIR, exist_ok=True)
        out_path = f"{OUTPUT_DIR}/{output_name}"
        np.savez(out_path, **log)  # type: ignore[arg-type]
        print(f"Saved {out_path}")

        if render and renderer is not None and len(frames) > 0:
          try:
            import imageio.v2 as imageio

            video_path = out_path.replace(".npz", "_preview.mp4")
            imageio.mimsave(video_path, frames, fps=int(output_fps))
            print(f"Saved preview video {video_path}")
          except Exception as e:  # pragma: no cover - best effort preview
            print(f"[warn] could not write preview video: {e}")


def main(
  input_file: str,
  output_name: str,
  output_fps: float = 50.0,
  quat_format: QuatFormat = "xyzw",
  input_fps: int | None = None,
  device: str = "cuda:0",
  render: bool = False,
):
  """Convert a GMR bvh_to_robot PKL into a tracking-ready L0_V2 NPZ.

  Args:
    input_file: Path to the input GMR ``.pkl`` (keys: fps, root_pos, root_rot,
      dof_pos, contact_mask).
    output_name: Output filename (relative to src/assets/motions/l0_v2/).
    output_fps: Desired output frame rate. Must match the env step_dt reciprocal
      used at training time (typically 50 Hz).
    quat_format: Quaternion order of ``root_rot`` in the PKL. GMR
      ``bvh_to_robot.py`` saves ``xyzw`` (the default here).
    input_fps: Override the PKL's stored fps (rarely needed).
    device: Torch device.
    render: Whether to render the replay and save a preview video next to the NPZ.
  """
  sim_cfg = SimulationCfg()
  sim_cfg.mujoco.timestep = 1.0 / output_fps

  scene = Scene(l0_v2_flat_tracking_env_cfg().scene, device=device)
  model = scene.compile()

  sim = Simulation(num_envs=1, cfg=sim_cfg, model=model, device=device)
  scene.initialize(sim.mj_model, sim.model, sim.data)

  motion = MotionLoader(
    motion_file=input_file,
    quat_format=quat_format,
    output_fps=output_fps,
    device=sim.device,
    input_fps_override=input_fps,
  )

  renderer = None
  if render:
    viewer_cfg = ViewerConfig(
      height=480,
      width=640,
      origin_type=ViewerConfig.OriginType.ASSET_ROOT,
      distance=2.0,
      elevation=-5.0,
      azimuth=20,
    )
    renderer = OffscreenRenderer(
      model=sim.mj_model,
      cfg=viewer_cfg,
      scene=scene,
    )
    renderer.initialize()

  run_sim(
    sim=sim,
    scene=scene,
    joint_names=L0_V2_JOINT_NAMES,
    motion=motion,
    output_fps=output_fps,
    output_name=output_name,
    render=render,
    renderer=renderer,
  )


if __name__ == "__main__":
  tyro.cli(main, config=mjlab.TYRO_FLAGS)
