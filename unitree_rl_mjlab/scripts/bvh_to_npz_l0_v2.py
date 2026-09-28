"""Convert a directly exported L0 V2 BVH motion into a tracking NPZ.

The supported BVH layout uses a ``base`` node for the floating root and the
same L0 V2 joint names as ``l0_v2.xml``.  Each hinge joint is read from the
Euler component aligned with its MuJoCo hinge axis.  The clip is resampled to
the requested training rate, then replayed through MuJoCo by the existing
``pinocchio_txt_to_npz_l0_v2`` converter to generate all FK-derived arrays.

This intentionally creates a new output file; it never overwrites a motion.
"""

from __future__ import annotations

import argparse
import re
import tempfile
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from pinocchio_txt_to_npz_l0_v2 import L0_V2_JOINT_NAMES, convert


# The component for each L0 V2 MuJoCo hinge in the BVH's XYZ Euler channels.
JOINT_AXIS_COMPONENT = {
  "left_hip_pitch_joint": "Y",
  "left_hip_roll_joint": "X",
  "left_hip_yaw_joint": "Z",
  "left_knee_joint": "Y",
  "left_ankle_pitch_joint": "Y",
  "left_ankle_roll_joint": "X",
  "right_hip_pitch_joint": "Y",
  "right_hip_roll_joint": "X",
  "right_hip_yaw_joint": "Z",
  "right_knee_joint": "Y",
  "right_ankle_pitch_joint": "Y",
  "right_ankle_roll_joint": "X",
  "left_shoulder_pitch_joint": "Y",
  "left_shoulder_roll_joint": "X",
  "left_elbow_roll_joint": "X",
  "right_shoulder_pitch_joint": "Y",
  "right_shoulder_roll_joint": "X",
  "right_elbow_roll_joint": "X",
  "neck_yaw_joint": "Z",
  "neck_pitch_joint": "Y",
  "neck_roll_joint": "X",
}


def _parse_nodes(header: str) -> dict[str, tuple[int, tuple[str, ...]]]:
  """Return ``name -> (column start, channel names)`` in BVH channel order."""
  nodes: list[tuple[str, tuple[str, ...]]] = []
  pending_name: str | None = None

  for raw_line in header.splitlines():
    line = raw_line.strip()
    match = re.match(r"^(ROOT|JOINT)\s+(.+)$", line)
    if match is not None:
      pending_name = match.group(2).strip()
      continue

    parts = line.split()
    if parts and parts[0] == "CHANNELS":
      if pending_name is None:
        raise ValueError(f"Found CHANNELS without a preceding ROOT/JOINT: {line}")
      declared_count = int(parts[1])
      channels = tuple(parts[2:])
      if len(channels) != declared_count:
        raise ValueError(
          f"BVH node {pending_name!r} declares {declared_count} channels, "
          f"found {len(channels)}."
        )
      nodes.append((pending_name, channels))
      pending_name = None

  starts: dict[str, tuple[int, tuple[str, ...]]] = {}
  start = 0
  for name, channels in nodes:
    if name in starts:
      raise ValueError(f"Duplicate BVH joint name: {name!r}")
    starts[name] = (start, channels)
    start += len(channels)
  return starts


def _parse_bvh(path: Path) -> tuple[dict[str, tuple[int, tuple[str, ...]]], np.ndarray, float]:
  text = path.read_text(encoding="utf-8")
  if "MOTION" not in text:
    raise ValueError(f"{path} does not contain a BVH MOTION section.")
  header, motion = text.split("MOTION", maxsplit=1)
  nodes = _parse_nodes(header)

  frame_match = re.search(r"Frames:\s*(\d+)", motion)
  time_match = re.search(r"Frame Time:\s*([0-9.eE+-]+)", motion)
  if frame_match is None or time_match is None:
    raise ValueError("BVH MOTION section is missing Frames or Frame Time.")
  frame_count = int(frame_match.group(1))
  frame_time = float(time_match.group(1))
  if frame_count < 2 or frame_time <= 0.0:
    raise ValueError(
      f"BVH requires at least two positive-duration frames, got "
      f"frames={frame_count}, frame_time={frame_time}."
    )

  motion_lines = motion.splitlines()
  frame_time_line = next(
    index for index, line in enumerate(motion_lines) if "Frame Time:" in line
  )
  values = np.asarray(
    [np.fromstring(line, sep=" ") for line in motion_lines[frame_time_line + 1 :] if line.strip()],
    dtype=np.float64,
  )
  expected_columns = sum(len(channels) for _, channels in nodes.values())
  if values.shape != (frame_count, expected_columns):
    raise ValueError(
      f"BVH motion has shape {values.shape}, expected "
      f"({frame_count}, {expected_columns})."
    )
  if not np.all(np.isfinite(values)):
    raise ValueError("BVH motion contains NaN or Inf.")
  return nodes, values, 1.0 / frame_time


def _channel_values(
  values: np.ndarray,
  node: tuple[int, tuple[str, ...]],
  channel_names: tuple[str, ...],
) -> np.ndarray:
  start, available = node
  indexes = []
  for channel in channel_names:
    if channel not in available:
      raise ValueError(f"BVH node is missing required channel {channel!r}.")
    indexes.append(start + available.index(channel))
  return values[:, indexes]


def _resample_qpos(
  root_pos: np.ndarray,
  root_quat_xyzw: np.ndarray,
  joint_pos: np.ndarray,
  input_fps: float,
  output_fps: float,
) -> np.ndarray:
  input_times = np.arange(len(root_pos), dtype=np.float64) / input_fps
  duration = input_times[-1]
  # Keep all resampling instants inside the source clip.  In particular, do
  # not round the final instant up: SciPy's Slerp correctly rejects a time
  # beyond the last source BVH frame.
  output_times = np.arange(0.0, duration, 1.0 / output_fps, dtype=np.float64)
  root_pos_out = np.stack(
    [np.interp(output_times, input_times, root_pos[:, axis]) for axis in range(3)],
    axis=-1,
  )
  joint_pos_out = np.stack(
    [np.interp(output_times, input_times, joint_pos[:, joint]) for joint in range(joint_pos.shape[1])],
    axis=-1,
  )
  root_quat_out = Slerp(
    input_times, Rotation.from_quat(root_quat_xyzw)
  )(output_times).as_quat()
  return np.concatenate([root_pos_out, root_quat_out, joint_pos_out], axis=-1)


def _clip_joint_positions_to_xml_limits(
  joint_pos: np.ndarray, xml_file: Path
) -> np.ndarray:
  """Clamp finite hinge references to the exact MuJoCo joint ranges."""
  model = mujoco.MjModel.from_xml_path(str(xml_file))
  lower = []
  upper = []
  for name in L0_V2_JOINT_NAMES:
    joint_id = model.joint(name).id
    if model.jnt_limited[joint_id]:
      lower.append(model.jnt_range[joint_id, 0])
      upper.append(model.jnt_range[joint_id, 1])
    else:
      lower.append(-np.inf)
      upper.append(np.inf)
  clipped = np.clip(joint_pos, np.asarray(lower), np.asarray(upper))
  changed = int(np.count_nonzero(clipped != joint_pos))
  if changed:
    print(f"[INFO] Clipped {changed} BVH joint samples to XML joint limits.")
  return clipped


def convert_bvh(
  input_file: Path,
  output_file: Path,
  xml_file: Path,
  output_fps: float,
  root_node: str,
  root_euler_order: str,
) -> None:
  if input_file.resolve() == output_file.resolve():
    raise ValueError("Input and output paths must differ.")
  if output_file.exists():
    raise FileExistsError(f"Refusing to overwrite existing output: {output_file}")
  if output_fps <= 0.0:
    raise ValueError("output_fps must be positive.")

  nodes, values, input_fps = _parse_bvh(input_file)
  missing = [name for name in (*L0_V2_JOINT_NAMES, root_node) if name not in nodes]
  if missing:
    raise ValueError(f"BVH is missing required L0 V2 nodes: {missing}")

  root_pos = _channel_values(
    values, nodes[root_node], ("Xposition", "Yposition", "Zposition")
  )
  root_euler = _channel_values(
    values, nodes[root_node], ("Xrotation", "Yrotation", "Zrotation")
  )
  root_quat_xyzw = Rotation.from_euler(
    root_euler_order, root_euler, degrees=True
  ).as_quat()

  joint_pos = np.stack(
    [
      _channel_values(
        values, nodes[name], (f"{JOINT_AXIS_COMPONENT[name]}rotation",)
      )[:, 0]
      for name in L0_V2_JOINT_NAMES
    ],
    axis=-1,
  )
  joint_pos = np.deg2rad(joint_pos)
  joint_pos = _clip_joint_positions_to_xml_limits(joint_pos, xml_file)
  qpos_xyzw = _resample_qpos(
    root_pos, root_quat_xyzw, joint_pos, input_fps, output_fps
  )

  with tempfile.NamedTemporaryFile(suffix=".txt", mode="w", delete=False) as tmp:
    tmp_path = Path(tmp.name)
    np.savetxt(tmp, qpos_xyzw, fmt="%.10g")
  try:
    convert(tmp_path, output_file, xml_file, output_fps)
  finally:
    tmp_path.unlink(missing_ok=True)

  print(
    f"[INFO] BVH input: {len(values)} frames at {input_fps:g} Hz; "
    f"output: {len(qpos_xyzw)} frames at {output_fps:g} Hz."
  )


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--input-file", type=Path, required=True)
  parser.add_argument("--output-file", type=Path, required=True)
  parser.add_argument(
    "--xml-file",
    type=Path,
    default=Path("src/assets/robots/l0_v2/xmls/l0_v2.xml"),
  )
  parser.add_argument("--output-fps", type=float, default=50.0)
  parser.add_argument("--root-node", default="base")
  parser.add_argument(
    "--root-euler-order",
    default="XYZ",
    choices=("XYZ", "ZYX"),
    help="BVH root Euler convention; this L0 export uses XYZ.",
  )
  args = parser.parse_args()
  convert_bvh(
    input_file=args.input_file.expanduser().resolve(),
    output_file=args.output_file.expanduser().resolve(),
    xml_file=args.xml_file.expanduser().resolve(),
    output_fps=args.output_fps,
    root_node=args.root_node,
    root_euler_order=args.root_euler_order,
  )


if __name__ == "__main__":
  main()
