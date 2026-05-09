"""Convert an L0_V2 CSV motion into a MJLab tracking-ready NPZ.

Input CSV layout:
  root_pos_xyz(3), root_quat(4), joint_pos(21), optional contact_mask(2)

The output contains the fields expected by
``src.tasks.tracking.mdp.commands.MotionLoader``:
  fps, joint_pos, joint_vel, body_pos_w, body_quat_w,
  body_lin_vel_w, body_ang_vel_w

It also stores metadata fields used by debug/preview tools:
  root_pos_w, root_quat_w, root_lin_vel_w, root_ang_vel_w,
  joint_names, body_names, contact_mask
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Literal

import numpy as np


QuatFormat = Literal["xyzw", "wxyz"]
FootLockPoint = Literal["sole", "body-origin"]

L0_V2_JOINT_NAMES = (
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
)

DEFAULT_XML_FILE = "src/assets/robots/l0_v2/xmls/l0_v2.xml"
DEFAULT_OUTPUT_DIR = "src/assets/motions/l0_v2"
LEFT_FOOT_BODY_NAME = "left_ankle_roll_link"
RIGHT_FOOT_BODY_NAME = "right_ankle_roll_link"


def _repo_root() -> Path:
  return Path(__file__).resolve().parents[1]


def _resolve_path(path_like: str) -> Path:
  path = Path(path_like).expanduser()
  if path.is_absolute() or path.exists():
    return path.resolve()
  return (_repo_root() / path).resolve()


def _resolve_output_path(input_file: Path, output_file: str | None) -> Path:
  if output_file is not None:
    path = Path(output_file).expanduser()
    if not path.is_absolute():
      path = _repo_root() / path
    if path.suffix != ".npz":
      path = path.with_suffix(".npz")
    return path.resolve()
  return (_repo_root() / DEFAULT_OUTPUT_DIR / f"{input_file.stem}.npz").resolve()


def _resolve_frame_range(path: Path, frame_range: tuple[int, int] | None) -> np.ndarray:
  if frame_range is None:
    motion = np.loadtxt(path, delimiter=",")
  else:
    start, end = frame_range
    if start < 1 or end < start:
      raise ValueError("--frame-range is 1-based inclusive and must satisfy START >= 1 and END >= START")
    motion = np.loadtxt(
      path,
      delimiter=",",
      skiprows=start - 1,
      max_rows=end - start + 1,
    )
  if motion.ndim == 1:
    motion = motion[None, :]
  if motion.ndim != 2:
    raise ValueError(f"CSV motion must have shape [T, D], got {motion.shape}")
  return np.asarray(motion, dtype=np.float64)


def _extract_motion_columns(
  motion: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
  dof_count = len(L0_V2_JOINT_NAMES)
  min_cols = 7 + dof_count
  if motion.shape[1] < min_cols:
    raise ValueError(
      f"L0_V2 CSV must have at least {min_cols} columns "
      f"(3 root pos + 4 quat + {dof_count} joints), got {motion.shape[1]}"
    )

  root_pos = motion[:, 0:3]
  root_quat = motion[:, 3:7]
  joint_pos = motion[:, 7 : 7 + dof_count]
  contact_mask = None
  if motion.shape[1] >= min_cols + 2:
    contact_mask = motion[:, min_cols : min_cols + 2]
  return root_pos, root_quat, joint_pos, contact_mask


def _validate_finite(name: str, array: np.ndarray) -> None:
  if not np.all(np.isfinite(array)):
    bad = np.argwhere(~np.isfinite(array))
    raise ValueError(f"{name} contains non-finite values, first bad index: {bad[0]}")


def _normalize_quat(quat: np.ndarray) -> np.ndarray:
  norm = np.linalg.norm(quat, axis=-1, keepdims=True)
  if np.any(norm <= 1e-12):
    raise ValueError("Quaternion contains near-zero norm entries")
  return quat / norm


def _quat_to_wxyz(quat: np.ndarray, quat_format: QuatFormat) -> np.ndarray:
  if quat.shape[-1] != 4:
    raise ValueError(f"Quaternion last dimension must be 4, got {quat.shape}")
  if quat_format == "wxyz":
    return _normalize_quat(quat)
  if quat_format == "xyzw":
    return _normalize_quat(quat[..., [3, 0, 1, 2]])
  raise ValueError(f"Unsupported quaternion format: {quat_format}")


def _quat_conjugate(quat: np.ndarray) -> np.ndarray:
  out = quat.copy()
  out[..., 1:] *= -1.0
  return out


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
  aw, ax, ay, az = np.moveaxis(a, -1, 0)
  bw, bx, by, bz = np.moveaxis(b, -1, 0)
  return np.stack(
    (
      aw * bw - ax * bx - ay * by - az * bz,
      aw * bx + ax * bw + ay * bz - az * by,
      aw * by - ax * bz + ay * bw + az * bx,
      aw * bz + ax * by - ay * bx + az * bw,
    ),
    axis=-1,
  )


def _quat_rotate(quat: np.ndarray, vec: np.ndarray) -> np.ndarray:
  zeros = np.zeros(vec.shape[:-1] + (1,), dtype=vec.dtype)
  vec_quat = np.concatenate([zeros, vec], axis=-1)
  return _quat_mul(_quat_mul(quat, vec_quat), _quat_conjugate(quat))[..., 1:4]


def _axis_angle_from_quat(quat: np.ndarray) -> np.ndarray:
  quat = _normalize_quat(quat)
  sign = np.where(quat[..., 0:1] < 0.0, -1.0, 1.0)
  quat = quat * sign
  xyz = quat[..., 1:4]
  xyz_norm = np.linalg.norm(xyz, axis=-1, keepdims=True)
  angle = 2.0 * np.arctan2(xyz_norm, np.clip(quat[..., 0:1], -1.0, 1.0))
  small = xyz_norm < 1e-8
  axis = np.divide(xyz, xyz_norm, out=np.zeros_like(xyz), where=~small)
  return axis * angle


def _ensure_quat_continuity(quat: np.ndarray) -> np.ndarray:
  out = quat.copy()
  flat = out.reshape(out.shape[0], -1, 4)
  for i in range(1, flat.shape[0]):
    dots = np.sum(flat[i - 1] * flat[i], axis=-1)
    flat[i, dots < 0.0] *= -1.0
  return out


def _slerp_pair(q0: np.ndarray, q1: np.ndarray, blend: np.ndarray) -> np.ndarray:
  q0 = _normalize_quat(q0)
  q1 = _normalize_quat(q1)
  dot = np.sum(q0 * q1, axis=-1, keepdims=True)
  q1 = np.where(dot < 0.0, -q1, q1)
  dot = np.abs(dot)

  linear = dot > 0.9995
  theta_0 = np.arccos(np.clip(dot, -1.0, 1.0))
  sin_theta_0 = np.sin(theta_0)
  theta = theta_0 * blend
  sin_theta = np.sin(theta)

  s0 = np.cos(theta) - dot * sin_theta / np.where(sin_theta_0 == 0.0, 1.0, sin_theta_0)
  s1 = sin_theta / np.where(sin_theta_0 == 0.0, 1.0, sin_theta_0)
  out = s0 * q0 + s1 * q1
  out = np.where(linear, q0 * (1.0 - blend) + q1 * blend, out)
  return _normalize_quat(out)


def _interpolate_motion(
  root_pos: np.ndarray,
  root_quat: np.ndarray,
  joint_pos: np.ndarray,
  contact_mask: np.ndarray | None,
  input_fps: float,
  output_fps: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
  if input_fps <= 0 or output_fps <= 0:
    raise ValueError("FPS values must be positive")
  if root_pos.shape[0] < 2:
    return root_pos, root_quat, joint_pos, contact_mask

  input_frames = root_pos.shape[0]
  duration = (input_frames - 1) / input_fps
  times = np.arange(0.0, duration, 1.0 / output_fps, dtype=np.float64)
  if times.size == 0:
    times = np.array([0.0], dtype=np.float64)
  phase = times / duration
  index_0 = np.floor(phase * (input_frames - 1)).astype(np.int64)
  index_1 = np.minimum(index_0 + 1, input_frames - 1)
  blend = (phase * (input_frames - 1) - index_0)[:, None]

  root_pos_out = root_pos[index_0] * (1.0 - blend) + root_pos[index_1] * blend
  root_quat_out = _slerp_pair(root_quat[index_0], root_quat[index_1], blend)
  joint_pos_out = joint_pos[index_0] * (1.0 - blend) + joint_pos[index_1] * blend
  contact_out = None
  if contact_mask is not None:
    contact_out = np.rint(contact_mask[index_0] * (1.0 - blend) + contact_mask[index_1] * blend)
  return root_pos_out, root_quat_out, joint_pos_out, contact_out


def _gradient(values: np.ndarray, dt: float) -> np.ndarray:
  if values.shape[0] <= 1:
    return np.zeros_like(values)
  return np.gradient(values, dt, axis=0)


def _contact_mask_to_bool(
  contact_mask: np.ndarray,
  foot_order: Literal["left-right", "right-left"],
) -> np.ndarray:
  contact = np.asarray(contact_mask).reshape(contact_mask.shape[0], -1)
  if contact.shape[1] < 2:
    raise ValueError(f"contact_mask must have at least 2 columns, got {contact.shape}")
  contact = contact[:, :2] > 0.5
  if foot_order == "right-left":
    contact = contact[:, [1, 0]]
  elif foot_order != "left-right":
    raise ValueError(f"Unsupported foot order: {foot_order}")
  return contact


def _apply_contact_foot_lock_xy(
  root_pos: np.ndarray,
  foot_lock_points_w: np.ndarray,
  contact_mask: np.ndarray | None,
  foot_order: Literal["left-right", "right-left"],
  *,
  fill_gaps: bool = False,
  smooth_frames: int = 0,
  prioritize_older_contact: bool = True,
) -> tuple[np.ndarray, int]:
  if contact_mask is None:
    return root_pos, 0
  contact = _contact_mask_to_bool(contact_mask, foot_order)
  if contact.shape[0] != root_pos.shape[0]:
    raise ValueError(
      f"contact_mask frame count {contact.shape[0]} does not match root_pos {root_pos.shape[0]}"
    )
  if foot_lock_points_w.shape[:2] != (root_pos.shape[0], 2):
    raise ValueError(
      "foot_lock_points_w must have shape [T, 2, 3], got "
      f"{foot_lock_points_w.shape}"
    )

  adjusted = root_pos.copy()
  locked_frames = 0

  anchors = np.full((root_pos.shape[0], 2, 2), np.nan, dtype=np.float64)
  contact_age = np.zeros((root_pos.shape[0], 2), dtype=np.int64)
  for foot_index in range(2):
    start: int | None = None
    for i in range(root_pos.shape[0] + 1):
      in_contact = i < root_pos.shape[0] and bool(contact[i, foot_index])
      if in_contact and start is None:
        start = i
      if (not in_contact) and start is not None:
        end = i
        anchor = foot_lock_points_w[start, foot_index, 0:2].astype(np.float64)
        anchors[start:end, foot_index, :] = anchor
        contact_age[start:end, foot_index] = np.arange(end - start, dtype=np.int64)
        start = None

  target_offsets = np.full((root_pos.shape[0], 2), np.nan, dtype=np.float64)
  for i in range(root_pos.shape[0]):
    active_feet = np.where(contact[i])[0]
    if active_feet.size == 0:
      continue
    if prioritize_older_contact:
      active_ages = contact_age[i, active_feet]
      oldest_age = active_ages.max()
      active_feet = active_feet[active_ages == oldest_age]
    desired_offsets = (
      anchors[i, active_feet] - foot_lock_points_w[i, active_feet, 0:2]
    )
    target_offsets[i] = desired_offsets.mean(axis=0)
    locked_frames += 1

  known = np.where(~np.isnan(target_offsets[:, 0]))[0]
  if known.size == 0:
    return adjusted, 0

  offsets = np.zeros((root_pos.shape[0], 2), dtype=np.float64)
  if fill_gaps:
    frames = np.arange(root_pos.shape[0])
    offsets[:, 0] = np.interp(frames, known, target_offsets[known, 0])
    offsets[:, 1] = np.interp(frames, known, target_offsets[known, 1])
    apply_mask = np.ones(root_pos.shape[0], dtype=bool)
  else:
    offsets[known] = target_offsets[known]
    apply_mask = np.zeros(root_pos.shape[0], dtype=bool)
    apply_mask[known] = True

  if smooth_frames > 1:
    if smooth_frames % 2 == 0:
      smooth_frames += 1
    pad = smooth_frames // 2
    kernel = np.ones(smooth_frames, dtype=np.float64) / smooth_frames
    for axis in range(2):
      padded = np.pad(offsets[:, axis], (pad, pad), mode="edge")
      offsets[:, axis] = np.convolve(padded, kernel, mode="valid")

  adjusted[apply_mask, 0:2] += offsets[apply_mask]
  return adjusted, locked_frames


def _lowest_collision_points_local(xml_file: Path, body_names: tuple[str, str]) -> np.ndarray:
  import mujoco

  model = mujoco.MjModel.from_xml_path(str(xml_file))
  points = []
  for body_name in body_names:
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if body_id < 0:
      raise ValueError(f"Body {body_name!r} not found in {xml_file}")

    bottom_points = []
    for geom_id in range(model.ngeom):
      if model.geom_bodyid[geom_id] != body_id:
        continue
      geom_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or ""
      mesh_id = model.geom_dataid[geom_id]
      if "collision" not in geom_name or mesh_id < 0:
        continue

      vert_start = model.mesh_vertadr[mesh_id]
      vert_count = model.mesh_vertnum[mesh_id]
      mesh_vertices = model.mesh_vert[vert_start : vert_start + vert_count]
      geom_quat = np.repeat(model.geom_quat[geom_id][None, :], vert_count, axis=0)
      vertices_body = (
        _quat_rotate(geom_quat, mesh_vertices.astype(np.float64))
        + model.geom_pos[geom_id]
      )
      z_min = vertices_body[:, 2].min()
      bottom_points.append(vertices_body[vertices_body[:, 2] <= z_min + 0.003])

    if not bottom_points:
      raise ValueError(f"No collision mesh found for foot body {body_name!r}")
    foot_bottom = np.concatenate(bottom_points, axis=0)
    points.append(foot_bottom.mean(axis=0))
  return np.asarray(points, dtype=np.float64)


def _foot_lock_points_w(
  xml_file: Path,
  body_pos_w: np.ndarray,
  body_quat_w: np.ndarray,
  body_names: tuple[str, ...],
  foot_body_indexes: list[int],
  foot_lock_point: FootLockPoint,
) -> np.ndarray:
  foot_body_pos_w = body_pos_w[:, foot_body_indexes, :]
  if foot_lock_point == "body-origin":
    return foot_body_pos_w
  if foot_lock_point != "sole":
    raise ValueError(f"Unsupported foot lock point: {foot_lock_point}")

  local_points = _lowest_collision_points_local(
    xml_file, (LEFT_FOOT_BODY_NAME, RIGHT_FOOT_BODY_NAME)
  )
  local_points_t = np.repeat(local_points[None, :, :], body_pos_w.shape[0], axis=0)
  return foot_body_pos_w + _quat_rotate(
    body_quat_w[:, foot_body_indexes, :],
    local_points_t,
  )


def _so3_derivative(quat: np.ndarray, dt: float) -> np.ndarray:
  if quat.shape[0] <= 1:
    return np.zeros(quat.shape[:-1] + (3,), dtype=np.float64)
  quat = _ensure_quat_continuity(_normalize_quat(quat))
  if quat.shape[0] == 2:
    q_rel = _quat_mul(quat[1:2], _quat_conjugate(quat[0:1]))
    omega = _axis_angle_from_quat(q_rel) / dt
    return np.repeat(omega, 2, axis=0)
  q_rel = _quat_mul(quat[2:], _quat_conjugate(quat[:-2]))
  omega_mid = _axis_angle_from_quat(q_rel) / (2.0 * dt)
  return np.concatenate([omega_mid[0:1], omega_mid, omega_mid[-1:]], axis=0)


def _compute_body_kinematics(
  xml_file: Path,
  root_pos: np.ndarray,
  root_quat: np.ndarray,
  joint_pos: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
  import mujoco

  model = mujoco.MjModel.from_xml_path(str(xml_file))
  data = mujoco.MjData(model)
  expected_nq = 7 + len(L0_V2_JOINT_NAMES)
  if model.nq != expected_nq:
    raise ValueError(f"Expected L0_V2 model.nq={expected_nq}, got {model.nq}: {xml_file}")
  if joint_pos.shape[1] != len(L0_V2_JOINT_NAMES):
    raise ValueError(
      f"Expected {len(L0_V2_JOINT_NAMES)} joint columns, got {joint_pos.shape[1]}"
    )

  body_pos = np.zeros((root_pos.shape[0], model.nbody - 1, 3), dtype=np.float64)
  body_quat = np.zeros((root_pos.shape[0], model.nbody - 1, 4), dtype=np.float64)
  for i in range(root_pos.shape[0]):
    data.qpos[:3] = root_pos[i]
    data.qpos[3:7] = root_quat[i]
    data.qpos[7:] = joint_pos[i]
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)
    body_pos[i] = data.xpos[1:].copy()
    body_quat[i] = data.xquat[1:].copy()

  body_names = tuple(
    mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i)
    for i in range(1, model.nbody)
  )
  return body_pos, _ensure_quat_continuity(body_quat), body_names


def _build_qpos(
  root_pos: np.ndarray,
  root_quat: np.ndarray,
  joint_pos: np.ndarray,
) -> np.ndarray:
  if root_pos.ndim != 2 or root_pos.shape[1] != 3:
    raise ValueError(f"root_pos must have shape [T, 3], got {root_pos.shape}")
  if root_quat.ndim != 2 or root_quat.shape[1] != 4:
    raise ValueError(f"root_quat must have shape [T, 4], got {root_quat.shape}")
  if joint_pos.ndim != 2:
    raise ValueError(f"joint_pos must have shape [T, D], got {joint_pos.shape}")
  if not (root_pos.shape[0] == root_quat.shape[0] == joint_pos.shape[0]):
    raise ValueError(
      "Frame counts differ: "
      f"root_pos={root_pos.shape[0]}, "
      f"root_quat={root_quat.shape[0]}, "
      f"joint_pos={joint_pos.shape[0]}"
    )
  return np.concatenate([root_pos, root_quat, joint_pos], axis=1)


def _make_output_payload(
  output_fps: float,
  root_pos: np.ndarray,
  root_quat: np.ndarray,
  root_lin_vel: np.ndarray,
  root_ang_vel: np.ndarray,
  joint_pos: np.ndarray,
  joint_vel: np.ndarray,
  body_pos_w: np.ndarray,
  body_quat_w: np.ndarray,
  body_lin_vel_w: np.ndarray,
  body_ang_vel_w: np.ndarray,
  body_names: tuple[str, ...],
  contact_mask: np.ndarray | None,
) -> dict[str, np.ndarray]:
  qpos = _build_qpos(root_pos, root_quat, joint_pos)
  root_state_w = np.concatenate(
    [root_pos, root_quat, root_lin_vel, root_ang_vel],
    axis=1,
  )
  payload: dict[str, np.ndarray] = {
    "fps": np.array([output_fps], dtype=np.float64),
    "root_pos_w": root_pos.astype(np.float32),
    "root_quat_w": root_quat.astype(np.float32),
    "root_lin_vel_w": root_lin_vel.astype(np.float32),
    "root_ang_vel_w": root_ang_vel.astype(np.float32),
    "root_state_w": root_state_w.astype(np.float32),
    "qpos": qpos.astype(np.float32),
    "joint_pos": joint_pos.astype(np.float32),
    "joint_vel": joint_vel.astype(np.float32),
    "dof_pos": joint_pos.astype(np.float32),
    "dof_vel": joint_vel.astype(np.float32),
    "body_pos_w": body_pos_w.astype(np.float32),
    "body_quat_w": body_quat_w.astype(np.float32),
    "body_lin_vel_w": body_lin_vel_w.astype(np.float32),
    "body_ang_vel_w": body_ang_vel_w.astype(np.float32),
    "joint_names": np.array(L0_V2_JOINT_NAMES, dtype=np.str_),
    "body_names": np.array(body_names, dtype=np.str_),
    "quat_format": np.array(["wxyz"], dtype=np.str_),
    "joint_order": np.array(["l0_v2_xml"], dtype=np.str_),
    "body_order": np.array(["l0_v2_xml"], dtype=np.str_),
  }
  if contact_mask is not None:
    payload["contact_mask"] = contact_mask.astype(np.float32)
  return payload


def convert_csv_to_mjlab_npz(
  input_file: Path,
  output_file: Path,
  xml_file: Path,
  input_fps: float,
  output_fps: float,
  quat_format: QuatFormat,
  frame_range: tuple[int, int] | None,
  lock_contact_feet: bool,
  contact_foot_order: Literal["left-right", "right-left"],
  foot_lock_point: FootLockPoint,
  foot_lock_smooth_frames: int,
) -> None:
  motion = _resolve_frame_range(input_file, frame_range)
  root_pos, root_quat_raw, joint_pos, contact_mask = _extract_motion_columns(motion)
  root_quat = _quat_to_wxyz(root_quat_raw, quat_format)

  for name, array in (
    ("root_pos", root_pos),
    ("root_quat", root_quat),
    ("joint_pos", joint_pos),
  ):
    _validate_finite(name, array)
  if contact_mask is not None:
    _validate_finite("contact_mask", contact_mask)

  root_pos, root_quat, joint_pos, contact_mask = _interpolate_motion(
    root_pos=root_pos,
    root_quat=root_quat,
    joint_pos=joint_pos,
    contact_mask=contact_mask,
    input_fps=input_fps,
    output_fps=output_fps,
  )

  body_pos_w, body_quat_w, body_names = _compute_body_kinematics(
    xml_file=xml_file,
    root_pos=root_pos,
    root_quat=root_quat,
    joint_pos=joint_pos,
  )
  if lock_contact_feet:
    body_name_list = list(body_names)
    left_foot_index = body_name_list.index(LEFT_FOOT_BODY_NAME)
    right_foot_index = body_name_list.index(RIGHT_FOOT_BODY_NAME)
    foot_points_w = _foot_lock_points_w(
      xml_file=xml_file,
      body_pos_w=body_pos_w,
      body_quat_w=body_quat_w,
      body_names=body_names,
      foot_body_indexes=[left_foot_index, right_foot_index],
      foot_lock_point=foot_lock_point,
    )
    root_pos, locked_frames = _apply_contact_foot_lock_xy(
      root_pos=root_pos,
      foot_lock_points_w=foot_points_w,
      contact_mask=contact_mask,
      foot_order=contact_foot_order,
      fill_gaps=True,
      smooth_frames=foot_lock_smooth_frames,
      prioritize_older_contact=True,
    )
    body_pos_w, body_quat_w, body_names = _compute_body_kinematics(
      xml_file=xml_file,
      root_pos=root_pos,
      root_quat=root_quat,
      joint_pos=joint_pos,
    )
    print(f"[INFO] Applied contact foot-lock to {locked_frames} frames ({foot_lock_point})")

  dt = 1.0 / output_fps
  root_lin_vel = _gradient(root_pos, dt)
  root_ang_vel = _so3_derivative(root_quat, dt)
  joint_vel = _gradient(joint_pos, dt)
  body_lin_vel_w = _gradient(body_pos_w, dt)
  body_ang_vel_w = _so3_derivative(body_quat_w, dt)

  output_file.parent.mkdir(parents=True, exist_ok=True)
  payload = _make_output_payload(
    output_fps=output_fps,
    root_pos=root_pos,
    root_quat=root_quat,
    root_lin_vel=root_lin_vel,
    root_ang_vel=root_ang_vel,
    joint_pos=joint_pos,
    joint_vel=joint_vel,
    body_pos_w=body_pos_w,
    body_quat_w=body_quat_w,
    body_lin_vel_w=body_lin_vel_w,
    body_ang_vel_w=body_ang_vel_w,
    body_names=body_names,
    contact_mask=contact_mask,
  )
  np.savez(output_file, **payload)

  print(f"[INFO] Saved MJLab motion: {output_file}")
  print(f"[INFO] Frames: {joint_pos.shape[0]}, fps: {output_fps:g}")
  print(f"[INFO] joint_pos: {joint_pos.shape}, body_pos_w: {body_pos_w.shape}")
  print("[INFO] Stored qpos/root_state_w plus joint_names/body_names order metadata")


def main() -> None:
  parser = argparse.ArgumentParser(
    description="Convert an L0_V2 CSV motion to a MJLab tracking-ready NPZ."
  )
  parser.add_argument("--input-file", required=True, help="CSV file to convert.")
  parser.add_argument(
    "--output-file",
    default=None,
    help=(
      "Output NPZ path. Defaults to "
      "src/assets/motions/l0_v2/<input_stem>.npz under unitree_rl_mjlab."
    ),
  )
  parser.add_argument("--xml-file", default=DEFAULT_XML_FILE)
  parser.add_argument("--input-fps", type=float, default=30.0)
  parser.add_argument("--output-fps", type=float, default=50.0)
  parser.add_argument(
    "--quat-format",
    choices=("xyzw", "wxyz"),
    default="xyzw",
    help="Quaternion format of CSV columns 3:7. IsaacLab CSV exports usually use xyzw.",
  )
  parser.add_argument(
    "--frame-range",
    nargs=2,
    type=int,
    metavar=("START", "END"),
    default=None,
    help="1-based inclusive CSV frame range, matching the IsaacLab converter convention.",
  )
  parser.add_argument(
    "--lock-contact-feet",
    action="store_true",
    help=(
      "Use the CSV contact mask to keep contacting foot XY positions fixed over "
      "each contact segment by adjusting root_pos_w. This is useful when retargeted "
      "CSV motions contain small stance-foot drift."
    ),
  )
  parser.add_argument(
    "--contact-foot-order",
    choices=("left-right", "right-left"),
    default="left-right",
    help="Mapping of the two contact-mask columns to L0 feet.",
  )
  parser.add_argument(
    "--foot-lock-point",
    choices=("sole", "body-origin"),
    default="sole",
    help=(
      "Point to keep fixed during contact. 'sole' uses the lowest collision mesh "
      "region and is the right choice for visible foot-ground sliding."
    ),
  )
  parser.add_argument(
    "--foot-lock-smooth-frames",
    type=int,
    default=5,
    help=(
      "Odd-sized moving-average window for the root XY correction. "
      "Use 0 or 1 for exact but less smooth contact locking."
    ),
  )
  args = parser.parse_args()

  input_file = _resolve_path(args.input_file)
  xml_file = _resolve_path(args.xml_file)
  output_file = _resolve_output_path(input_file, args.output_file)
  if not input_file.exists():
    raise FileNotFoundError(input_file)
  if not xml_file.exists():
    raise FileNotFoundError(xml_file)

  frame_range = tuple(args.frame_range) if args.frame_range is not None else None
  convert_csv_to_mjlab_npz(
    input_file=input_file,
    output_file=output_file,
    xml_file=xml_file,
    input_fps=args.input_fps,
    output_fps=args.output_fps,
    quat_format=args.quat_format,
    frame_range=frame_range,  # type: ignore[arg-type]
    lock_contact_feet=args.lock_contact_feet,
    contact_foot_order=args.contact_foot_order,
    foot_lock_point=args.foot_lock_point,
    foot_lock_smooth_frames=args.foot_lock_smooth_frames,
  )


if __name__ == "__main__":
  main()
