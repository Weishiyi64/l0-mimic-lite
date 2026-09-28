"""Add direct squat-height labels to an L0 V2 LieDown2 motion."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


EXPECTED_FRAMES = 257
EXPECTED_FPS = 50.0

SQUAT_START_FRAME = 45
SQUAT_TARGET_FRAME = 125
SQUAT_HOLD_END_FRAME = 170
SQUAT_FADE_END_FRAME = 190

SQUAT_START_Z = 0.33
SQUAT_TARGET_Z = 0.145


def smoothstep(x: np.ndarray) -> np.ndarray:
  x = np.clip(x, 0.0, 1.0)
  return x * x * (3.0 - 2.0 * x)


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--input", type=Path, required=True)
  parser.add_argument("--output", type=Path, required=True)
  args = parser.parse_args()

  if args.input.resolve() == args.output.resolve():
    raise ValueError("Input and output must be different.")
  if args.output.exists():
    raise FileExistsError(f"Refusing to overwrite: {args.output}")

  with np.load(args.input, allow_pickle=False) as source:
    arrays = {name: source[name].copy() for name in source.files}

  frames = int(arrays["joint_pos"].shape[0])
  fps = float(np.asarray(arrays["fps"]).reshape(-1)[0])
  if frames != EXPECTED_FRAMES or not np.isclose(fps, EXPECTED_FPS):
    raise ValueError(
      f"Expected {EXPECTED_FRAMES} frames at {EXPECTED_FPS} Hz, "
      f"got {frames} frames at {fps} Hz."
    )

  frame_ids = np.arange(frames, dtype=np.float32)

  # Frames 45-125 lower smoothly, 125-170 hold the low target, and
  # 170-190 smoothly remove this auxiliary reward while the motion proceeds
  # into the fall.  The target itself never rises again.
  lowering = smoothstep(
    (frame_ids - SQUAT_START_FRAME)
    / (SQUAT_TARGET_FRAME - SQUAT_START_FRAME)
  )
  release = 1.0 - smoothstep(
    (frame_ids - SQUAT_HOLD_END_FRAME)
    / (SQUAT_FADE_END_FRAME - SQUAT_HOLD_END_FRAME)
  )
  squat_weight = (lowering * release).astype(np.float32)

  # This is a direct base-height target, intentionally independent of the
  # reference motion's base height.
  squat_target_z = (
    SQUAT_START_Z + lowering * (SQUAT_TARGET_Z - SQUAT_START_Z)
  ).astype(np.float32)

  if np.any(np.diff(squat_target_z[: SQUAT_TARGET_FRAME + 1]) > 0.0):
    raise ValueError("Squat target must decrease monotonically during lowering.")
  if np.any(squat_weight[:SQUAT_START_FRAME] != 0.0):
    raise ValueError("Squat weight activated before the labeled phase.")
  if np.any(squat_weight[SQUAT_FADE_END_FRAME:] != 0.0):
    raise ValueError("Squat weight remained active after the labeled phase.")

  arrays["squat_weight"] = squat_weight
  arrays["squat_target_z"] = squat_target_z

  args.output.parent.mkdir(parents=True, exist_ok=True)
  np.savez_compressed(args.output, **arrays)

  print(f"[INFO] Wrote: {args.output}")
  print("[INFO] Squat phase: frames 45-125 lower, 125-170 hold, 170-190 fade")
  print(f"[INFO] Target base height: {SQUAT_START_Z:.3f} -> {SQUAT_TARGET_Z:.3f} m")


if __name__ == "__main__":
  main()
