"""Check whether an L0_V2 reference motion respects motor speed limits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
from typing import Any

import numpy as np

from src.assets.robots import L0_V2_ACTION_VELOCITY_LIMIT


DEFAULT_MOTION_FILE = Path(
  "src/assets/motions/l0_v2/"
  "dance1_subject2_feet_ground_best_mjlab_footlock_smooth.npz"
)


def compute_joint_speed_ratios(
  joint_pos: np.ndarray,
  velocity_limit: np.ndarray,
  *,
  dt: float,
) -> np.ndarray:
  if joint_pos.ndim != 2:
    raise ValueError(f"joint_pos must have shape [frames, joints], got {joint_pos.shape}")
  if joint_pos.shape[0] < 2:
    raise ValueError("joint_pos must contain at least two frames")
  velocity_limit = np.asarray(velocity_limit, dtype=np.float64)
  if velocity_limit.shape != (joint_pos.shape[1],):
    raise ValueError(
      "velocity_limit must have one value per joint: "
      f"{velocity_limit.shape} vs {joint_pos.shape[1]}"
    )
  if dt <= 0.0:
    raise ValueError(f"dt must be positive, got {dt}")

  joint_speed = np.abs(np.diff(joint_pos.astype(np.float64), axis=0)) / float(dt)
  safe_limit = np.maximum(velocity_limit, 1.0e-9)
  return joint_speed / safe_limit.reshape(1, -1)


def summarize_joint_speed_ratios(
  ratios: np.ndarray,
  *,
  joint_names: list[str],
) -> dict[str, Any]:
  if ratios.ndim != 2:
    raise ValueError(f"ratios must have shape [frames - 1, joints], got {ratios.shape}")
  if ratios.shape[1] != len(joint_names):
    raise ValueError("joint_names length must match ratio joint dimension")

  by_joint = []
  for joint_id, joint_name in enumerate(joint_names):
    values = ratios[:, joint_id]
    by_joint.append({
      "joint_name": joint_name,
      "max_ratio": round(float(np.max(values)), 6),
      "p95_ratio": round(float(np.quantile(values, 0.95)), 6),
      "over_limit_pct": round(100.0 * float(np.mean(values >= 1.0)), 6),
    })
  worst_joint_id = int(np.argmax([row["max_ratio"] for row in by_joint]))
  return {
    "frames_checked": int(ratios.shape[0]),
    "joint_count": int(ratios.shape[1]),
    "max_ratio": round(float(np.max(ratios)), 6),
    "p95_ratio": round(float(np.quantile(ratios, 0.95)), 6),
    "over_limit_pct": round(100.0 * float(np.mean(ratios >= 1.0)), 6),
    "worst_joint": by_joint[worst_joint_id]["joint_name"],
    "by_joint": by_joint,
  }


def velocity_limit_array_from_patterns(
  joint_names: list[str],
  velocity_limit_by_pattern: dict[str, float],
) -> np.ndarray:
  limits = []
  for joint_name in joint_names:
    matches = [
      float(limit)
      for pattern, limit in velocity_limit_by_pattern.items()
      if re.fullmatch(pattern, joint_name)
    ]
    if not matches:
      raise ValueError(f"No L0_V2 velocity limit matched joint {joint_name!r}")
    limits.append(matches[0])
  return np.asarray(limits, dtype=np.float64)


def load_motion_joint_data(path: Path) -> tuple[np.ndarray, list[str], float]:
  data = np.load(path)
  joint_pos = np.asarray(data["joint_pos"], dtype=np.float64)
  if "joint_names" in data:
    joint_names = [str(name) for name in data["joint_names"].tolist()]
  else:
    joint_names = [f"joint_{index}" for index in range(joint_pos.shape[1])]
  if "fps" in data:
    fps = float(np.asarray(data["fps"]).reshape(-1)[0])
  else:
    fps = 50.0
  return joint_pos, joint_names, 1.0 / fps


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(
    description="Report per-joint reference speed ratios for an L0_V2 motion NPZ."
  )
  parser.add_argument("--motion-file", type=Path, default=DEFAULT_MOTION_FILE)
  parser.add_argument("--dt", type=float, default=None)
  parser.add_argument("--top-k", type=int, default=8)
  parser.add_argument("--json-out", type=Path, default=None)
  return parser.parse_args()


def main() -> None:
  args = parse_args()
  joint_pos, joint_names, motion_dt = load_motion_joint_data(args.motion_file)
  dt = float(args.dt) if args.dt is not None else motion_dt
  velocity_limit = velocity_limit_array_from_patterns(
    joint_names,
    L0_V2_ACTION_VELOCITY_LIMIT,
  )
  ratios = compute_joint_speed_ratios(joint_pos, velocity_limit, dt=dt)
  summary = summarize_joint_speed_ratios(ratios, joint_names=joint_names)
  summary["motion_file"] = str(args.motion_file)
  summary["dt"] = dt
  summary["top_joints"] = sorted(
    summary["by_joint"],
    key=lambda row: row["max_ratio"],
    reverse=True,
  )[: max(1, int(args.top_k))]

  if args.json_out is not None:
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
  print(json.dumps(summary, indent=2))


if __name__ == "__main__":
  main()
