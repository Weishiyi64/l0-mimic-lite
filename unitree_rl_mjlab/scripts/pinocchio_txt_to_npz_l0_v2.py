"""Convert an L0_V2 Pinocchio qpos TXT into a tracking-ready NPZ.

The expected TXT layout is one frame per row:

  root_pos_xyz, root_quat_xyzw, 21 L0_V2 joint positions, optional extra columns

Only the first 28 columns are used.  The output matches the NPZ format consumed
by the tracking MotionLoader and preview scripts.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import mujoco
import numpy as np


DEFAULT_INPUT = "src/assets/motions/l0_v2/l0_result_pinocchio_quat.txt"
DEFAULT_OUTPUT = "src/assets/motions/l0_v2/l0_result_pinocchio_quat.npz"
DEFAULT_XML = "src/assets/robots/l0_v2/xmls/l0_v2.xml"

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


def _repo_root() -> Path:
  return Path(__file__).resolve().parents[1]


def _resolve_path(path_like: str) -> Path:
  path = Path(path_like).expanduser()
  if path.is_absolute():
    return path.resolve()
  cwd_path = (Path.cwd() / path).resolve()
  if cwd_path.exists():
    return cwd_path
  package_root = _repo_root()
  if path.parts and path.parts[0] == package_root.name:
    return (package_root.parent / path).resolve()
  return (package_root / path).resolve()


def _normalize_quat(q: np.ndarray) -> np.ndarray:
  norm = np.linalg.norm(q, axis=-1, keepdims=True)
  if np.any(norm <= 0.0):
    raise ValueError("Quaternion with zero norm found")
  return q / norm


def _ensure_quat_continuity(q: np.ndarray) -> np.ndarray:
  out = q.copy()
  flat = out.reshape(out.shape[0], -1, 4)
  for frame in range(1, flat.shape[0]):
    flip = np.sum(flat[frame - 1] * flat[frame], axis=-1) < 0.0
    flat[frame, flip] *= -1.0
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


def _quat_conj(q: np.ndarray) -> np.ndarray:
  out = q.copy()
  out[..., 1:] *= -1.0
  return out


def _quat_to_rotvec(q: np.ndarray) -> np.ndarray:
  q = _normalize_quat(q)
  q = np.where(q[..., :1] < 0.0, -q, q)
  xyz = q[..., 1:]
  sin_half = np.linalg.norm(xyz, axis=-1, keepdims=True)
  angle = 2.0 * np.arctan2(sin_half, q[..., :1])
  scale = np.divide(angle, sin_half, out=np.full_like(sin_half, 2.0), where=sin_half > 1e-8)
  return xyz * scale


def _quat_angular_velocity_w(quat_wxyz: np.ndarray, dt: float) -> np.ndarray:
  quat = _ensure_quat_continuity(_normalize_quat(quat_wxyz))
  omega = np.zeros(quat.shape[:-1] + (3,), dtype=np.float64)
  for frame in range(quat.shape[0]):
    if frame == 0:
      prev_frame, next_frame, span = 0, 1, dt
    elif frame == quat.shape[0] - 1:
      prev_frame, next_frame, span = frame - 1, frame, dt
    else:
      prev_frame, next_frame, span = frame - 1, frame + 1, 2.0 * dt
    delta = _quat_mul(quat[next_frame], _quat_conj(quat[prev_frame]))
    omega[frame] = _quat_to_rotvec(delta) / span
  return omega


def _finite_difference(values: np.ndarray, dt: float) -> np.ndarray:
  edge_order = 2 if values.shape[0] > 2 else 1
  return np.gradient(values, dt, axis=0, edge_order=edge_order)


def _xml_joint_names(model: mujoco.MjModel) -> tuple[str, ...]:
  names: list[str] = []
  for joint_id in range(model.njnt):
    if model.jnt_type[joint_id] == mujoco.mjtJoint.mjJNT_FREE:
      continue
    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint_id)
    if name is None:
      raise ValueError(f"Joint {joint_id} has no name")
    names.append(name)
  return tuple(names)


def _xml_body_names(model: mujoco.MjModel) -> tuple[str, ...]:
  names: list[str] = []
  for body_id in range(1, model.nbody):
    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id)
    if name is None:
      raise ValueError(f"Body {body_id} has no name")
    names.append(name)
  return tuple(names)


def _load_txt_qpos(input_file: Path) -> np.ndarray:
  raw = np.loadtxt(input_file, dtype=np.float64)
  if raw.ndim == 1:
    raw = raw[None, :]
  if raw.shape[1] < 28:
    raise ValueError(f"{input_file} has {raw.shape[1]} columns, expected at least 28")
  if raw.shape[1] > 28:
    print(f"[INFO] Ignoring extra TXT columns: using first 28 of {raw.shape[1]}")
  qpos = raw[:, :28].copy()
  qpos[:, 3:7] = _normalize_quat(qpos[:, [6, 3, 4, 5]])
  qpos[:, 3:7] = _ensure_quat_continuity(qpos[:, 3:7])
  return qpos


def convert(input_file: Path, output_file: Path, xml_file: Path, fps: float) -> None:
  model = mujoco.MjModel.from_xml_path(str(xml_file))
  data = mujoco.MjData(model)

  if model.nq != 28:
    raise ValueError(f"{xml_file} has nq={model.nq}, expected 28 for L0_V2")
  joint_names = _xml_joint_names(model)
  if joint_names != L0_V2_JOINT_NAMES:
    raise ValueError(
      "L0_V2 joint order mismatch.\n"
      f"XML:      {joint_names}\n"
      f"Expected: {L0_V2_JOINT_NAMES}"
    )
  body_names = _xml_body_names(model)

  qpos = _load_txt_qpos(input_file)
  if not np.all(np.isfinite(qpos)):
    raise ValueError("Input qpos contains non-finite values")

  frame_count = qpos.shape[0]
  body_pos_w = np.zeros((frame_count, len(body_names), 3), dtype=np.float64)
  body_quat_w = np.zeros((frame_count, len(body_names), 4), dtype=np.float64)

  for frame in range(frame_count):
    data.qpos[:] = qpos[frame]
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)
    body_pos_w[frame] = data.xpos[1:]
    body_quat_w[frame] = data.xquat[1:]

  dt = 1.0 / fps
  root_pos_w = qpos[:, :3]
  root_quat_w = qpos[:, 3:7]
  joint_pos = qpos[:, 7:]
  root_lin_vel_w = _finite_difference(root_pos_w, dt)
  root_ang_vel_w = _quat_angular_velocity_w(root_quat_w, dt)
  joint_vel = _finite_difference(joint_pos, dt)
  body_lin_vel_w = _finite_difference(body_pos_w, dt)
  body_ang_vel_w = _quat_angular_velocity_w(body_quat_w, dt)
  root_state_w = np.concatenate(
    [root_pos_w, root_quat_w, root_lin_vel_w, root_ang_vel_w], axis=-1
  )

  arrays = {
    "root_pos_w": root_pos_w,
    "root_quat_w": root_quat_w,
    "root_lin_vel_w": root_lin_vel_w,
    "root_ang_vel_w": root_ang_vel_w,
    "root_state_w": root_state_w,
    "qpos": qpos,
    "joint_pos": joint_pos,
    "joint_vel": joint_vel,
    "dof_pos": joint_pos,
    "dof_vel": joint_vel,
    "body_pos_w": body_pos_w,
    "body_quat_w": body_quat_w,
    "body_lin_vel_w": body_lin_vel_w,
    "body_ang_vel_w": body_ang_vel_w,
  }
  for name, array in arrays.items():
    if not np.all(np.isfinite(array)):
      bad = np.argwhere(~np.isfinite(array))[0]
      raise ValueError(f"{name} contains non-finite value at {bad.tolist()}")

  output_file.parent.mkdir(parents=True, exist_ok=True)
  np.savez(
    output_file,
    fps=np.array([fps], dtype=np.float64),
    **{name: array.astype(np.float32) for name, array in arrays.items()},
    joint_names=np.array(joint_names),
    body_names=np.array(body_names),
    quat_format=np.array(["wxyz"]),
    joint_order=np.array(["l0_v2_xml"]),
    body_order=np.array(["l0_v2_xml"]),
  )
  print(f"[INFO] Saved {output_file}")
  print(f"[INFO] Frames: {frame_count}, fps: {fps:g}, duration: {frame_count / fps:.3f}s")


def _parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--input-file", default=DEFAULT_INPUT)
  parser.add_argument("--output-file", default=DEFAULT_OUTPUT)
  parser.add_argument("--xml-file", default=DEFAULT_XML)
  parser.add_argument("--fps", type=float, default=50.0)
  return parser


def main() -> None:
  args = _parser().parse_args()
  convert(
    input_file=_resolve_path(args.input_file),
    output_file=_resolve_path(args.output_file),
    xml_file=_resolve_path(args.xml_file),
    fps=args.fps,
  )


if __name__ == "__main__":
  main()
