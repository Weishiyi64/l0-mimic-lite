"""Record quality-filtered in-place turn/stop AMP motions from an ONNX policy.

The deployment controller and MuJoCo model are shared with ``sim2sim_l0.py``.
Each accepted clip starts at the turn command, ends after a zero-command dwell,
and uses the simulator-independent frame layout consumed by ``AMPLoader``.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
from datetime import datetime, timezone

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import sim2sim_l0 as deploy
from scripts.diagnose_turn_stop import simulate

MUJOCO_JOINT_NAMES = deploy.JOINT_ORDER_MJ[:12]
MUJOCO_ANCHOR_NAMES = ("left_ankle_roll_link", "right_ankle_roll_link")


def _sha256(path: Path) -> str:
  return hashlib.sha256(path.read_bytes()).hexdigest()


def _quat_conjugate(q: np.ndarray) -> np.ndarray:
  return q * np.array([1.0, -1.0, -1.0, -1.0])


def _quat_multiply(a: np.ndarray, b: np.ndarray) -> np.ndarray:
  out = np.empty(4)
  mujoco.mju_mulQuat(out, a, b)
  return out


def _xyzw(q_wxyz: np.ndarray) -> np.ndarray:
  q = q_wxyz[[1, 2, 3, 0]]
  return -q if q[-1] < 0.0 else q


def _motion_frames(model: mujoco.MjModel, qpos: np.ndarray, qvel: np.ndarray) -> list[list[float]]:
  """Convert recorded MuJoCo states to the canonical 51-column AMP layout."""
  data = mujoco.MjData(model)
  joint_qpos = np.array([model.joint(n).qposadr[0] for n in MUJOCO_JOINT_NAMES])
  joint_dof = np.array([model.joint(n).dofadr[0] for n in MUJOCO_JOINT_NAMES])
  anchor_ids = [model.body(n).id for n in MUJOCO_ANCHOR_NAMES]
  frames = []
  for position, velocity in zip(qpos, qvel):
    data.qpos[:] = position
    data.qvel[:] = velocity
    mujoco.mj_forward(model, data)
    root_q = data.qpos[3:7]
    anchors = []
    for body_id in anchor_ids:
      local_p = deploy.quat_rotate_inverse_np(root_q, data.xpos[body_id] - data.qpos[:3])
      local_q = _quat_multiply(_quat_conjugate(root_q), data.xquat[body_id])
      anchors.extend((*local_p, *_xyzw(local_q)))
    root_lin_b = deploy.quat_rotate_inverse_np(root_q, velocity[:3])
    # MuJoCo free-joint angular velocity is already expressed in the body frame.
    frame = np.concatenate((
      position[:3], _xyzw(root_q), position[joint_qpos], np.asarray(anchors),
      root_lin_b, velocity[3:6], velocity[joint_dof],
    ))
    if frame.shape != (51,) or not np.isfinite(frame).all():
      raise RuntimeError(f"Invalid AMP frame shape/data: {frame.shape}")
    frames.append(frame.tolist())
  return frames


def _turn_motion(
  model: mujoco.MjModel, trace: np.ndarray, qpos: np.ndarray, turn_s: float,
) -> dict[str, float | list[float]]:
  """Measure actual heading change and per-foot world motion during the command."""
  ids = np.flatnonzero((trace[:, 0] >= 2.0) & (trace[:, 0] <= 2.0 + turn_s))
  if len(ids) < 2:
    raise RuntimeError("Turn interval contains fewer than two recorded states")
  yaw = np.unwrap(trace[ids, 4])
  data = mujoco.MjData(model)
  foot_ids = [model.body(f"{side}_ankle_roll_link").id for side in ("left", "right")]
  positions = []
  for index in ids:
    data.qpos[:] = qpos[index]
    mujoco.mj_forward(model, data)
    positions.append(data.xpos[foot_ids].copy())
  positions = np.asarray(positions)
  displacement = np.linalg.norm(positions - positions[0], axis=2).max(axis=0)
  path_length = np.linalg.norm(np.diff(positions, axis=0), axis=2).sum(axis=0)
  return {
    "actual_heading_change_rad": float(abs(yaw[-1] - yaw[0])),
    "foot_max_displacement_m": displacement.tolist(),
    "foot_path_length_m": path_length.tolist(),
  }


def _quality(
  trace: np.ndarray, stop_at: float, settle_window_s: float,
  turn_motion: dict[str, float | list[float]],
) -> dict[str, float | bool | list[float]]:
  settled = trace[trace[:, 0] >= trace[-1, 0] - settle_window_s]
  foot_yaw = settled[:, 21:23]
  fore_aft = settled[:, 18]
  contacts = settled[:, 25:27]
  return turn_motion | {
    "fell": bool(trace[-1, 0] < stop_at + settle_window_s),
    "final_max_foot_to_body_yaw_deg": float(np.rad2deg(np.max(np.abs(foot_yaw)))),
    "final_mean_foot_yaw_difference_deg": float(np.rad2deg(np.mean(np.abs(foot_yaw[:, 0] - foot_yaw[:, 1])))),
    "final_mean_fore_aft_offset_m": float(np.mean(np.abs(fore_aft))),
    "final_mean_root_linear_speed_m_s": float(np.mean(np.linalg.norm(settled[:, 6:9], axis=1))),
    "final_mean_root_angular_speed_rad_s": float(np.mean(np.linalg.norm(settled[:, 9:12], axis=1))),
    "final_min_mean_foot_normal_force_N": float(np.min(np.mean(contacts, axis=0))),
  }


def _score(q: dict[str, float | bool]) -> float:
  return (
    float(q["final_max_foot_to_body_yaw_deg"]) / 8.0
    + float(q["final_mean_foot_yaw_difference_deg"]) / 5.0
    + float(q["final_mean_fore_aft_offset_m"]) / 0.03
    + float(q["final_mean_root_linear_speed_m_s"]) / 0.08
    + float(q["final_mean_root_angular_speed_rad_s"]) / 0.15
  )


def _passes(
  q: dict[str, float | bool | list[float]],
  min_heading_change_rad: float,
  min_foot_displacement_m: float,
) -> bool:
  return (
    not q["fell"]
    and q["actual_heading_change_rad"] >= min_heading_change_rad
    and min(q["foot_max_displacement_m"]) >= min_foot_displacement_m
    and q["final_max_foot_to_body_yaw_deg"] <= 30.0
    and q["final_mean_foot_yaw_difference_deg"] <= 50.0
    and q["final_mean_fore_aft_offset_m"] <= 0.10
    and q["final_mean_root_linear_speed_m_s"] <= 0.12
    and q["final_mean_root_angular_speed_rad_s"] <= 0.25
    and q["final_min_mean_foot_normal_force_N"] >= 1.0
  )


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--policy", type=Path, required=True)
  parser.add_argument("--output", type=Path, required=True)
  parser.add_argument("--rates", type=float, nargs="+", default=[
    .4, .6, .8, 1., 1.25, 1.5, 1.75, 2., 2.25, 2.5, 2.75, 3., 3.14,
  ])
  parser.add_argument("--stop-s", type=float, default=2.0)
  parser.add_argument("--max-clip-s", type=float, default=5.0)
  parser.add_argument("--settle-window-s", type=float, default=.5)
  parser.add_argument("--attempts", type=int, default=11)
  parser.add_argument("--min-commanded-turn-rad", type=float, default=.5)
  parser.add_argument("--min-heading-change-rad", type=float, default=.25)
  parser.add_argument("--min-foot-displacement-m", type=float, default=.02)
  parser.add_argument("--workers", type=int, default=4)
  parser.add_argument("--seed", type=int, default=6200)
  parser.add_argument("--motion-weight", type=float, default=1.0)
  args = parser.parse_args()
  if not 0.0 < args.stop_s < args.max_clip_s <= 5.0:
    raise ValueError("Require 0 < stop-s < max-clip-s <= 5")
  args.output.mkdir(parents=True, exist_ok=True)
  policy = args.policy.resolve()
  xml = (ROOT / deploy.XML_PATH).resolve()
  model = mujoco.MjModel.from_xml_path(str(xml))
  model.opt.timestep = deploy.SIMULATION_DT
  report = {
    "policy": str(policy), "policy_sha256": _sha256(policy),
    "xml": str(xml), "xml_sha256": _sha256(xml),
    "frame_duration": deploy.SIMULATION_DT * deploy.CONTROL_DECIMATION,
    "motion_weight_per_clip": args.motion_weight,
    "quality_thresholds": {
      "min_actual_heading_change_rad": args.min_heading_change_rad,
      "min_each_foot_displacement_m": args.min_foot_displacement_m,
      "max_foot_to_body_yaw_deg": 30.0, "foot_yaw_difference_deg": 50.0,
      "fore_aft_offset_m": .10, "root_linear_speed_m_s": .12,
      "root_angular_speed_rad_s": .25, "foot_normal_force_N": 1.0,
    },
    "clips": [],
  }
  max_turn_s = args.max_clip_s - args.stop_s
  with ProcessPoolExecutor(max_workers=args.workers) as pool:
    for magnitude in args.rates:
      if not .4 <= magnitude <= 3.14:
        raise ValueError(f"Rate magnitude outside [0.4, 3.14]: {magnitude}")
      min_turn_s = max(.2, args.min_commanded_turn_rad / magnitude)
      if min_turn_s > max_turn_s:
        raise ValueError(
          f"Cannot reach {args.min_commanded_turn_rad} commanded radians at yaw={magnitude:g} "
          f"within a {args.max_clip_s:g}s clip"
        )
      for direction in (1, -1):
        rate = direction * magnitude
        candidates = []
        # A stratified duration sweep covers different gait phases reproducibly.
        # We evaluate every candidate because a merely passing stop can be much
        # less aligned than the best stop phase for the same commanded rate.
        durations = [float(v) for v in np.linspace(min_turn_s, max_turn_s, args.attempts)]
        futures = [
          pool.submit(simulate, policy, rate, turn_s, args.seed + attempt, False, 0.0, False)
          for attempt, turn_s in enumerate(durations)
        ]
        for turn_s, future in zip(durations, futures):
          summary, details = future.result()
          stop_at = 2.0 + turn_s
          motion = _turn_motion(model, details["trace"], details["qpos"], turn_s)
          quality = _quality(details["trace"], stop_at, args.settle_window_s, motion)
          candidates.append((_score(quality), turn_s, summary, details, quality))
        passing = [
          item for item in candidates
          if _passes(item[4], args.min_heading_change_rad, args.min_foot_displacement_m)
        ]
        if not passing:
          best = min(candidates, key=lambda item: item[0])
          raise RuntimeError(f"No quality-passing clip for yaw={rate:g}; best={best[4]}")
        score, turn_s, summary, details, quality = min(passing, key=lambda item: item[0])
        # simulate() has a 2 s warm-up. Save turn + requested zero-command dwell.
        time = details["trace"][:, 0]
        keep = (time >= 2.0) & (time <= 2.0 + turn_s + args.stop_s + 1.0e-9)
        frames = _motion_frames(model, details["qpos"][keep], details["qvel"][keep])
        name = f"turn_stop_yaw_{rate:+.2f}_turn_{turn_s:.2f}s".replace("+", "p").replace("-", "m")
        motion_path = args.output / f"{name}.txt"
        payload = {
        "LoopMode": "Clamp", "FrameDuration": report["frame_duration"],
        "EnableCycleOffsetPosition": False, "EnableCycleOffsetRotation": False,
        "MotionWeight": args.motion_weight,
        "Capture": {
          "policy": str(policy), "policy_sha256": report["policy_sha256"],
          "source_xml": str(xml), "source_xml_sha256": report["xml_sha256"],
          "created_utc": datetime.now(timezone.utc).isoformat(),
          "command": [0.0, 0.0, rate], "turn_duration_s": turn_s,
          "stop_duration_s": args.stop_s, "sample_kind": "post-control-step MuJoCo state",
          "joint_names": list(MUJOCO_JOINT_NAMES), "anchor_names": list(MUJOCO_ANCHOR_NAMES),
          "quality": quality,
        },
        "Frames": frames,
        }
        motion_path.write_text(json.dumps(payload, indent=2) + "\n")
        row = {
        "file": motion_path.name, "sha256": _sha256(motion_path), "rate": rate,
        "turn_duration_s": turn_s, "clip_duration_s": (len(frames) - 1) * report["frame_duration"],
        "frames": len(frames), "score": score, "quality": quality,
        }
        report["clips"].append(row)
        print(json.dumps(row), flush=True)
  (args.output / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
  print(f"Wrote {len(report['clips'])} accepted AMP clips to {args.output}")


if __name__ == "__main__":
  main()
