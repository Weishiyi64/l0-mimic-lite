"""Visualize recovery/standing initial states for Unitree G1.

This script is intentionally separate from ``play.py``. The play config disables
standing-task sampling, while this utility shows the raw states stored in
``robot_init_states_8192.pth``.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np
import torch


DEFAULT_STATE_FILE = "src/assets/motions/g1/robot_init_states_8192.pth"
DEFAULT_XML_FILE = "src/assets/robots/unitree_g1/xmls/g1.xml"


def _repo_root() -> Path:
  return Path(__file__).resolve().parents[1]


def _parse_indices(spec: str | None, count: int) -> list[int]:
  if spec is None:
    return list(range(count))

  indices: list[int] = []
  for part in spec.split(","):
    part = part.strip()
    if not part:
      continue
    if ":" in part:
      pieces = [int(x) if x else None for x in part.split(":")]
      if len(pieces) > 3:
        raise ValueError(f"Invalid index range: {part}")
      start, stop, step = (pieces + [None, None, None])[:3]
      indices.extend(range(start or 0, stop if stop is not None else count, step or 1))
    else:
      indices.append(int(part))

  bad = [i for i in indices if i < 0 or i >= count]
  if bad:
    raise ValueError(f"Index out of range for {count} states: {bad[:5]}")
  return indices


def _quat_xyzw_to_wxyz(quat_xyzw: np.ndarray) -> np.ndarray:
  return quat_xyzw[[3, 0, 1, 2]]


def _quat_to_euler_xyz(quat_wxyz: np.ndarray) -> np.ndarray:
  mat = np.zeros(9)
  mujoco.mju_quat2Mat(mat, quat_wxyz)
  rot = mat.reshape(3, 3)
  sy = np.sqrt(rot[0, 0] * rot[0, 0] + rot[1, 0] * rot[1, 0])
  singular = sy < 1e-6

  if not singular:
    roll = np.arctan2(rot[2, 1], rot[2, 2])
    pitch = np.arctan2(-rot[2, 0], sy)
    yaw = np.arctan2(rot[1, 0], rot[0, 0])
  else:
    roll = np.arctan2(-rot[1, 2], rot[1, 1])
    pitch = np.arctan2(-rot[2, 0], sy)
    yaw = 0.0

  return np.rad2deg(np.array([roll, pitch, yaw]))


def _load_state_file(path: Path) -> tuple[np.ndarray, np.ndarray]:
  states = torch.load(path, map_location="cpu")
  required = {"robot_root_states_xyzw", "dof_pos"}
  missing = required.difference(states)
  if missing:
    raise KeyError(f"{path} is missing keys: {sorted(missing)}")

  root_states = states["robot_root_states_xyzw"].detach().cpu().numpy()
  dof_pos = states["dof_pos"].detach().cpu().numpy()
  if root_states.ndim != 2 or root_states.shape[1] < 7:
    raise ValueError(
      "robot_root_states_xyzw must have shape [N, >=7], "
      f"got {root_states.shape}"
    )
  if dof_pos.ndim != 2:
    raise ValueError(f"dof_pos must have shape [N, D], got {dof_pos.shape}")
  if root_states.shape[0] != dof_pos.shape[0]:
    raise ValueError(
      "root and dof state counts differ: "
      f"{root_states.shape[0]} vs {dof_pos.shape[0]}"
    )
  return root_states, dof_pos


def _apply_state(
  model: mujoco.MjModel,
  data: mujoco.MjData,
  root_state_xyzw: np.ndarray,
  dof_pos: np.ndarray,
  center_xy: bool,
) -> None:
  data.qpos[:] = model.key_qpos[0] if model.nkey > 0 else 0.0
  data.qvel[:] = 0.0

  data.qpos[0:3] = root_state_xyzw[0:3]
  if center_xy:
    data.qpos[0:2] = 0.0
  data.qpos[3:7] = _quat_xyzw_to_wxyz(root_state_xyzw[3:7])

  qpos_dof_count = model.nq - 7
  if dof_pos.shape[0] != qpos_dof_count:
    raise ValueError(
      "dof_pos width does not match model nq-7: "
      f"{dof_pos.shape[0]} vs {qpos_dof_count}"
    )
  data.qpos[7:] = dof_pos
  mujoco.mj_forward(model, data)


def _print_state(index: int, root_state_xyzw: np.ndarray) -> None:
  quat_wxyz = _quat_xyzw_to_wxyz(root_state_xyzw[3:7])
  roll, pitch, yaw = _quat_to_euler_xyz(quat_wxyz)
  pos = root_state_xyzw[0:3]
  lin_vel = root_state_xyzw[7:10] if root_state_xyzw.shape[0] >= 10 else None
  ang_vel = root_state_xyzw[10:13] if root_state_xyzw.shape[0] >= 13 else None
  msg = (
    f"[state {index:04d}] "
    f"root_pos=({pos[0]:+.3f}, {pos[1]:+.3f}, {pos[2]:+.3f}) "
    f"rpy_deg=({roll:+.1f}, {pitch:+.1f}, {yaw:+.1f})"
  )
  if lin_vel is not None and ang_vel is not None:
    msg += (
      f" lin_vel_norm={np.linalg.norm(lin_vel):.3f}"
      f" ang_vel_norm={np.linalg.norm(ang_vel):.3f}"
    )
  print(msg, flush=True)


def main() -> None:
  parser = argparse.ArgumentParser(
    description="Visualize states from robot_init_states_8192.pth."
  )
  parser.add_argument("--state-file", default=DEFAULT_STATE_FILE)
  parser.add_argument("--xml-file", default=DEFAULT_XML_FILE)
  parser.add_argument(
    "--indices",
    default=None,
    help="Comma/range selection, e.g. '0,5,10:20:2'. Defaults to all states.",
  )
  parser.add_argument("--random", action="store_true", help="Shuffle selected states.")
  parser.add_argument("--limit", type=int, default=None, help="Maximum states to show.")
  parser.add_argument("--sleep", type=float, default=0.8, help="Seconds per state.")
  parser.add_argument("--loop", action="store_true", help="Loop over the selection.")
  parser.add_argument(
    "--keep-xy",
    action="store_true",
    help="Keep original x/y root positions instead of centering each state.",
  )
  parser.add_argument(
    "--summary-only",
    action="store_true",
    help="Load and print selected states without opening a viewer.",
  )
  args = parser.parse_args()

  root = _repo_root()
  state_file = Path(args.state_file)
  if not state_file.is_absolute():
    state_file = root / state_file
  xml_file = Path(args.xml_file)
  if not xml_file.is_absolute():
    xml_file = root / xml_file

  if not state_file.exists():
    raise FileNotFoundError(state_file)
  if not xml_file.exists():
    raise FileNotFoundError(xml_file)

  root_states, dof_pos = _load_state_file(state_file)
  indices = _parse_indices(args.indices, root_states.shape[0])
  if args.random:
    rng = np.random.default_rng()
    indices = list(rng.permutation(indices))
  if args.limit is not None:
    indices = indices[: args.limit]
  if not indices:
    raise ValueError("No states selected.")

  model = mujoco.MjModel.from_xml_path(str(xml_file))
  data = mujoco.MjData(model)

  print(f"[INFO] Loaded {root_states.shape[0]} states from {state_file}")
  print(f"[INFO] State tensors: root={root_states.shape}, dof_pos={dof_pos.shape}")
  print(f"[INFO] Model: nq={model.nq}, nv={model.nv}, nu={model.nu}")
  print(f"[INFO] Showing {len(indices)} states with model {xml_file}")
  if args.summary_only:
    for index in indices:
      _apply_state(model, data, root_states[index], dof_pos[index], not args.keep_xy)
      _print_state(index, root_states[index])
    return

  print("[INFO] Close the viewer window or press Ctrl-C to stop.")

  with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running():
      for index in indices:
        if not viewer.is_running():
          break
        _apply_state(model, data, root_states[index], dof_pos[index], not args.keep_xy)
        _print_state(index, root_states[index])
        viewer.sync()
        time.sleep(args.sleep)
      if not args.loop:
        break


if __name__ == "__main__":
  main()
