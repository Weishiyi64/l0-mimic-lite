"""Add a smooth terminal slowdown and static hold to an L0_V2 motion NPZ.

The source motion's final ``--tail-seconds`` are replayed over twice that
duration with a monotonic ease-out time warp.  The time warp starts at the
source speed, decreases monotonically, and reaches exactly zero speed at the
terminal pose.  A static ``--hold-seconds`` segment is then appended.

All root, joint, and body velocities are recomputed.  Body poses are rebuilt
with MuJoCo forward kinematics so every output field remains mutually
consistent.  The terminal pose and the complete hold segment have exactly zero
root, joint, and body velocity.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import mujoco
import numpy as np


DEFAULT_INPUT = "src/assets/motions/l0_v2/l0_LieDown_new_tracking.npz"
DEFAULT_OUTPUT = "src/assets/motions/l0_v2/l0_LieDown_new_tracking_terminal_hold.npz"
DEFAULT_XML = "src/assets/robots/l0_v2/xmls/l0_v2.xml"


def _repo_root() -> Path:
  return Path(__file__).resolve().parents[1]


def _resolve(path_like: str) -> Path:
  path = Path(path_like).expanduser()
  return path.resolve() if path.is_absolute() else (_repo_root() / path).resolve()


def _normalize_quat(quat: np.ndarray) -> np.ndarray:
  norm = np.linalg.norm(quat, axis=-1, keepdims=True)
  if np.any(norm <= 0.0):
    raise ValueError("Quaternion with zero norm found")
  return quat / norm


def _ensure_quat_continuity(quat: np.ndarray) -> np.ndarray:
  out = _normalize_quat(quat).copy()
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


def _quat_conj(quat: np.ndarray) -> np.ndarray:
  out = quat.copy()
  out[..., 1:] *= -1.0
  return out


def _quat_to_rotvec(quat: np.ndarray) -> np.ndarray:
  quat = _normalize_quat(quat)
  quat = np.where(quat[..., :1] < 0.0, -quat, quat)
  xyz = quat[..., 1:]
  sin_half = np.linalg.norm(xyz, axis=-1, keepdims=True)
  angle = 2.0 * np.arctan2(sin_half, quat[..., :1])
  scale = np.divide(
    angle,
    sin_half,
    out=np.full_like(sin_half, 2.0),
    where=sin_half > 1e-8,
  )
  return xyz * scale


def _quat_angular_velocity_w(quat: np.ndarray, dt: float) -> np.ndarray:
  quat = _ensure_quat_continuity(quat)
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


def _linear_sample(values: np.ndarray, source_indices: np.ndarray) -> np.ndarray:
  lower = np.floor(source_indices).astype(np.int64)
  upper = np.minimum(lower + 1, values.shape[0] - 1)
  alpha = source_indices - lower
  alpha = alpha.reshape((-1,) + (1,) * (values.ndim - 1))
  return (1.0 - alpha) * values[lower] + alpha * values[upper]


def _slerp_pair(q0: np.ndarray, q1: np.ndarray, alpha: float) -> np.ndarray:
  q0 = q0 / np.linalg.norm(q0)
  q1 = q1 / np.linalg.norm(q1)
  dot = float(np.dot(q0, q1))
  if dot < 0.0:
    q1 = -q1
    dot = -dot
  dot = float(np.clip(dot, -1.0, 1.0))
  if dot > 0.9995:
    return _normalize_quat((1.0 - alpha) * q0 + alpha * q1)
  theta = np.arccos(dot)
  sin_theta = np.sin(theta)
  return (
    np.sin((1.0 - alpha) * theta) / sin_theta * q0
    + np.sin(alpha * theta) / sin_theta * q1
  )


def _quat_sample(quat: np.ndarray, source_indices: np.ndarray) -> np.ndarray:
  quat = _ensure_quat_continuity(quat)
  out = np.empty((len(source_indices), 4), dtype=np.float64)
  for i, source_index in enumerate(source_indices):
    lower = int(np.floor(source_index))
    upper = min(lower + 1, quat.shape[0] - 1)
    out[i] = _slerp_pair(quat[lower], quat[upper], float(source_index - lower))
  return _ensure_quat_continuity(out)


def _ease_out_phase(u: np.ndarray) -> np.ndarray:
  """2x-duration ease-out with source-speed ratio decreasing from 1 to 0."""
  return 2.0 * u - 2.0 * u**3 + u**4


def _build_fk(
  xml_file: Path,
  root_pos: np.ndarray,
  root_quat: np.ndarray,
  joint_pos: np.ndarray,
  joint_names: list[str],
  body_names: list[str],
) -> tuple[np.ndarray, np.ndarray]:
  model = mujoco.MjModel.from_xml_path(str(xml_file))
  data = mujoco.MjData(model)
  if model.nq != 7 + len(joint_names):
    raise ValueError(
      f"XML nq={model.nq}, expected {7 + len(joint_names)} for the motion"
    )

  joint_qpos_addresses = []
  for name in joint_names:
    joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    if joint_id < 0:
      raise ValueError(f"Joint not found in XML: {name}")
    joint_qpos_addresses.append(int(model.jnt_qposadr[joint_id]))

  body_ids = []
  for name in body_names:
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
    if body_id < 0:
      raise ValueError(f"Body not found in XML: {name}")
    body_ids.append(body_id)

  frame_count = joint_pos.shape[0]
  body_pos = np.empty((frame_count, len(body_ids), 3), dtype=np.float64)
  body_quat = np.empty((frame_count, len(body_ids), 4), dtype=np.float64)
  for frame in range(frame_count):
    data.qpos[:3] = root_pos[frame]
    data.qpos[3:7] = root_quat[frame]
    for joint_index, qpos_address in enumerate(joint_qpos_addresses):
      data.qpos[qpos_address] = joint_pos[frame, joint_index]
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)
    body_pos[frame] = data.xpos[body_ids]
    body_quat[frame] = data.xquat[body_ids]
  return body_pos, _ensure_quat_continuity(body_quat)


def add_terminal_hold(
  input_file: Path,
  output_file: Path,
  xml_file: Path,
  tail_seconds: float,
  slowdown_seconds: float,
  hold_seconds: float,
) -> None:
  if input_file.resolve() == output_file.resolve():
    raise ValueError("Input and output paths must differ; the source is never overwritten")
  if tail_seconds <= 0.0 or slowdown_seconds <= 0.0 or hold_seconds <= 0.0:
    raise ValueError("Tail, slowdown, and hold durations must all be positive")
  if not np.isclose(slowdown_seconds, 2.0 * tail_seconds, atol=1e-9):
    raise ValueError("For monotonic smooth deceleration, slowdown_seconds must equal 2 * tail_seconds")

  with np.load(input_file, allow_pickle=False) as source:
    data = {name: source[name].copy() for name in source.files}

  fps = float(np.asarray(data["fps"]).reshape(-1)[0])
  root_pos_source = np.asarray(data["root_pos_w"], dtype=np.float64)
  root_quat_source = _ensure_quat_continuity(
    np.asarray(data["root_quat_w"], dtype=np.float64)
  )
  joint_pos_source = np.asarray(data["joint_pos"], dtype=np.float64)
  joint_names = [str(name) for name in data["joint_names"]]
  body_names = [str(name) for name in data["body_names"]]

  frame_count = joint_pos_source.shape[0]
  tail_intervals = int(round(tail_seconds * fps))
  slowdown_intervals = int(round(slowdown_seconds * fps))
  hold_intervals = int(round(hold_seconds * fps))
  if tail_intervals < 2 or tail_intervals >= frame_count:
    raise ValueError(
      f"tail_seconds selects {tail_intervals} intervals for a {frame_count}-frame motion"
    )

  tail_start = frame_count - 1 - tail_intervals
  u = np.linspace(0.0, 1.0, slowdown_intervals + 1, dtype=np.float64)
  source_indices = tail_start + tail_intervals * _ease_out_phase(u)

  root_pos_slowdown = _linear_sample(root_pos_source, source_indices)
  root_quat_slowdown = _quat_sample(root_quat_source, source_indices)
  joint_pos_slowdown = _linear_sample(joint_pos_source, source_indices)

  root_pos = np.concatenate(
    [
      root_pos_source[:tail_start],
      root_pos_slowdown,
      np.repeat(root_pos_slowdown[-1:], hold_intervals, axis=0),
    ],
    axis=0,
  )
  root_quat = _ensure_quat_continuity(
    np.concatenate(
      [
        root_quat_source[:tail_start],
        root_quat_slowdown,
        np.repeat(root_quat_slowdown[-1:], hold_intervals, axis=0),
      ],
      axis=0,
    )
  )
  joint_pos = np.concatenate(
    [
      joint_pos_source[:tail_start],
      joint_pos_slowdown,
      np.repeat(joint_pos_slowdown[-1:], hold_intervals, axis=0),
    ],
    axis=0,
  )

  stop_frame = tail_start + slowdown_intervals
  body_pos, body_quat = _build_fk(
    xml_file, root_pos, root_quat, joint_pos, joint_names, body_names
  )

  dt = 1.0 / fps
  root_lin_vel = _finite_difference(root_pos, dt)
  root_ang_vel = _quat_angular_velocity_w(root_quat, dt)
  joint_vel = _finite_difference(joint_pos, dt)
  body_lin_vel = _finite_difference(body_pos, dt)
  body_ang_vel = _quat_angular_velocity_w(body_quat, dt)

  # The analytical time warp reaches zero speed at stop_frame.  Make this exact
  # in the sampled reference and throughout the static hold.
  root_lin_vel[stop_frame:] = 0.0
  root_ang_vel[stop_frame:] = 0.0
  joint_vel[stop_frame:] = 0.0
  body_lin_vel[stop_frame:] = 0.0
  body_ang_vel[stop_frame:] = 0.0

  qpos = np.concatenate([root_pos, root_quat, joint_pos], axis=-1)
  root_state = np.concatenate(
    [root_pos, root_quat, root_lin_vel, root_ang_vel], axis=-1
  )

  output = {
    "fps": np.array([fps], dtype=np.float64),
    "root_pos_w": root_pos.astype(np.float32),
    "root_quat_w": root_quat.astype(np.float32),
    "root_lin_vel_w": root_lin_vel.astype(np.float32),
    "root_ang_vel_w": root_ang_vel.astype(np.float32),
    "root_state_w": root_state.astype(np.float32),
    "qpos": qpos.astype(np.float32),
    "joint_pos": joint_pos.astype(np.float32),
    "joint_vel": joint_vel.astype(np.float32),
    "dof_pos": joint_pos.astype(np.float32),
    "dof_vel": joint_vel.astype(np.float32),
    "body_pos_w": body_pos.astype(np.float32),
    "body_quat_w": body_quat.astype(np.float32),
    "body_lin_vel_w": body_lin_vel.astype(np.float32),
    "body_ang_vel_w": body_ang_vel.astype(np.float32),
    "joint_names": data["joint_names"],
    "body_names": data["body_names"],
    "quat_format": data["quat_format"],
    "joint_order": data["joint_order"],
    "body_order": data["body_order"],
  }

  for name, value in output.items():
    if value.dtype.kind == "f" and not np.all(np.isfinite(value)):
      bad = np.argwhere(~np.isfinite(value))[0]
      raise ValueError(f"{name} contains a non-finite value at {bad.tolist()}")

  static_position_fields = (
    "root_pos_w",
    "root_quat_w",
    "joint_pos",
    "body_pos_w",
    "body_quat_w",
  )
  for name in static_position_fields:
    if not np.all(output[name][stop_frame:] == output[name][stop_frame]):
      raise ValueError(f"Static hold validation failed for {name}")
  velocity_fields = (
    "root_lin_vel_w",
    "root_ang_vel_w",
    "joint_vel",
    "body_lin_vel_w",
    "body_ang_vel_w",
  )
  for name in velocity_fields:
    if np.count_nonzero(output[name][stop_frame:]) != 0:
      raise ValueError(f"Terminal zero-velocity validation failed for {name}")

  output_file.parent.mkdir(parents=True, exist_ok=True)
  np.savez(output_file, **output)
  print(f"[INFO] Wrote: {output_file}")
  print(f"[INFO] Original: {frame_count} frames, {(frame_count - 1) / fps:.3f} s")
  print(
    f"[INFO] Slowdown: source frames {tail_start}..{frame_count - 1} "
    f"({tail_seconds:.3f} s) -> {slowdown_seconds:.3f} s"
  )
  print(
    f"[INFO] Terminal pose: frame {stop_frame}, {stop_frame / fps:.3f} s; "
    f"static hold: {hold_seconds:.3f} s"
  )
  print(
    f"[INFO] Output: {joint_pos.shape[0]} frames, "
    f"{(joint_pos.shape[0] - 1) / fps:.3f} s"
  )


def _parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--input-file", default=DEFAULT_INPUT)
  parser.add_argument("--output-file", default=DEFAULT_OUTPUT)
  parser.add_argument("--xml-file", default=DEFAULT_XML)
  parser.add_argument("--tail-seconds", type=float, default=0.5)
  parser.add_argument("--slowdown-seconds", type=float, default=1.0)
  parser.add_argument("--hold-seconds", type=float, default=1.0)
  return parser


def main() -> None:
  args = _parser().parse_args()
  input_file = _resolve(args.input_file)
  output_file = _resolve(args.output_file)
  xml_file = _resolve(args.xml_file)
  if not input_file.is_file():
    raise FileNotFoundError(f"Input motion not found: {input_file}")
  if not xml_file.is_file():
    raise FileNotFoundError(f"XML not found: {xml_file}")
  add_terminal_hold(
    input_file=input_file,
    output_file=output_file,
    xml_file=xml_file,
    tail_seconds=args.tail_seconds,
    slowdown_seconds=args.slowdown_seconds,
    hold_seconds=args.hold_seconds,
  )


if __name__ == "__main__":
  main()
