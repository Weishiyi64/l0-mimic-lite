"""Convert L0_V2 CSV motion clips into tracking-ready NPZ assets.

Expected CSV columns match the IsaacLab converter used by the source dataset:

  root_pos_xyz, root_quat_xyzw, 21 L0_V2 joint positions, contact_mask_lr

The output NPZ is written under ``src/assets/motions/l0_v2/`` and contains the
keys consumed by ``src/tasks/tracking/mdp/commands.py``.
"""

from pathlib import Path
import re
import sys
from typing import Literal

import mjlab
import numpy as np
import torch
import tyro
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


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
  sys.path.insert(0, str(PROJECT_ROOT))

import pkl_to_npz_l0_v2 as pkl_converter
from src.tasks.tracking.config.l0_v2.env_cfgs import l0_v2_flat_tracking_env_cfg


QuatFormat = Literal["xyzw", "wxyz"]
_FPS_RE = re.compile(r"(?P<fps>\d+(?:\.\d+)?)fps", re.IGNORECASE)


def _infer_input_fps(path: str) -> float:
  match = _FPS_RE.search(Path(path).name)
  if match is None:
    raise ValueError(
      f"Could not infer input fps from {path!r}; pass --input-fps explicitly."
    )
  return float(match.group("fps"))


def _slice_csv_motion(
  motion_file: str, frame_range: tuple[int, int] | None
) -> np.ndarray:
  if frame_range is None:
    motion = np.loadtxt(motion_file, delimiter=",")
  else:
    start, end = frame_range
    if start < 1 or end < start:
      raise ValueError(
        f"frame_range must be 1-indexed inclusive START END, got {frame_range}"
      )
    motion = np.loadtxt(
      motion_file,
      delimiter=",",
      skiprows=start - 1,
      max_rows=end - start + 1,
    )

  if motion.ndim == 1:
    motion = motion[None, :]
  if motion.ndim != 2:
    raise ValueError(f"CSV motion must have shape [T, D], got {motion.shape}")
  return motion


def _load_csv_qpos(
  motion_file: str,
  quat_format: QuatFormat,
  input_fps: float | None,
  frame_range: tuple[int, int] | None,
) -> tuple[np.ndarray, np.ndarray | None, float]:
  """Load CSV and return (qpos[N,28] with wxyz quaternion, contact[N,2], fps)."""
  motion = _slice_csv_motion(motion_file, frame_range)
  joint_count = len(pkl_converter.L0_V2_JOINT_NAMES)
  expected_no_contact = 7 + joint_count
  expected_with_contact = expected_no_contact + 2

  if motion.shape[1] == expected_with_contact:
    dof_pos = motion[:, 7:-2]
    contact_mask = motion[:, -2:].astype(np.float32)
  elif motion.shape[1] == expected_no_contact:
    dof_pos = motion[:, 7:]
    contact_mask = None
  else:
    raise ValueError(
      f"CSV has {motion.shape[1]} columns; expected {expected_with_contact} "
      f"(root + {joint_count} joints + contact) or {expected_no_contact} "
      f"(without contact)."
    )

  root_rot = motion[:, 3:7].astype(np.float64)
  quat_norm = np.linalg.norm(root_rot, axis=1, keepdims=True)
  if np.any(quat_norm <= 0.0):
    raise ValueError("CSV contains a zero-norm root quaternion.")
  root_rot = root_rot / quat_norm

  if quat_format == "xyzw":
    root_rot_wxyz = root_rot[:, [3, 0, 1, 2]]
  elif quat_format == "wxyz":
    root_rot_wxyz = root_rot
  else:
    raise ValueError(f"Unknown quat_format: {quat_format}")

  flip = root_rot_wxyz[:, 0] < 0.0
  root_rot_wxyz[flip] *= -1.0

  qpos = np.concatenate([motion[:, 0:3], root_rot_wxyz, dof_pos], axis=1)
  fps = float(input_fps) if input_fps is not None else _infer_input_fps(motion_file)
  if fps <= 0.0:
    raise ValueError(f"input fps must be positive, got {fps}")
  return qpos.astype(np.float32), contact_mask, fps


class MotionLoader:
  def __init__(
    self,
    motion_file: str,
    quat_format: QuatFormat,
    output_fps: float,
    device: torch.device | str,
    input_fps: float | None = None,
    frame_range: tuple[int, int] | None = None,
  ):
    self.motion_file = motion_file
    self.quat_format = quat_format
    self.output_fps = output_fps
    self.output_dt = 1.0 / self.output_fps
    self.device = device
    self.input_fps_override = input_fps
    self.frame_range = frame_range
    self.current_idx = 0
    self._load_motion()
    self._interpolate_motion()
    self._compute_velocities()

  def _load_motion(self):
    qpos_np, contact_mask_np, fps = _load_csv_qpos(
      self.motion_file,
      quat_format=self.quat_format,
      input_fps=self.input_fps_override,
      frame_range=self.frame_range,
    )
    self.input_fps = fps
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
    if self.duration <= 0.0:
      raise ValueError(f"Need at least 2 frames, got {self.input_frames}")

  def _interpolate_motion(self):
    times = torch.arange(
      0.0, self.duration, self.output_dt, device=self.device, dtype=torch.float32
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
    if self.contact_mask_input is not None:
      nearest = torch.where(blend < 0.5, index_0, index_1)
      self.contact_mask = self.contact_mask_input[nearest]
    else:
      self.contact_mask = None
    print(
      f"Motion interpolated, input frames: {self.input_frames}, "
      f"input fps: {self.input_fps:g}, output frames: {self.output_frames}, "
      f"output fps: {self.output_fps:g}"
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
    index_1 = torch.minimum(
      index_0 + 1,
      torch.full_like(index_0, self.input_frames - 1),
    )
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
    if rotations.shape[0] < 3:
      return torch.zeros((rotations.shape[0], 3), dtype=rotations.dtype, device=rotations.device)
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


def main(
  input_file: str,
  output_name: str | None = None,
  output_fps: float = 50.0,
  input_fps: float | None = None,
  quat_format: QuatFormat = "xyzw",
  frame_range: tuple[int, int] | None = None,
  device: str = "cuda:0",
  render: bool = False,
):
  """Convert one L0_V2 CSV into ``src/assets/motions/l0_v2/{output_name}``."""
  input_path = Path(input_file)
  if output_name is None:
    output_name = input_path.with_suffix(".npz").name
  if not output_name.endswith(".npz"):
    output_name = f"{output_name}.npz"

  pkl_converter.OUTPUT_DIR = str(PROJECT_ROOT / "src/assets/motions/l0_v2")

  sim_cfg = SimulationCfg()
  sim_cfg.mujoco.timestep = 1.0 / output_fps

  scene = Scene(l0_v2_flat_tracking_env_cfg().scene, device=device)
  model = scene.compile()

  sim = Simulation(num_envs=1, cfg=sim_cfg, model=model, device=device)
  scene.initialize(sim.mj_model, sim.model, sim.data)

  motion = MotionLoader(
    motion_file=str(input_path),
    quat_format=quat_format,
    output_fps=output_fps,
    device=sim.device,
    input_fps=input_fps,
    frame_range=frame_range,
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
    renderer = OffscreenRenderer(model=sim.mj_model, cfg=viewer_cfg, scene=scene)
    renderer.initialize()

  pkl_converter.run_sim(
    sim=sim,
    scene=scene,
    joint_names=pkl_converter.L0_V2_JOINT_NAMES,
    motion=motion,
    output_fps=output_fps,
    output_name=output_name,
    render=render,
    renderer=renderer,
  )


if __name__ == "__main__":
  tyro.cli(main, config=mjlab.TYRO_FLAGS)
