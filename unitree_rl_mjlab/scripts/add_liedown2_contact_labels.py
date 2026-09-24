"""Add semantic foot-contact labels to the L0 V2 LieDown2 motion.

The labels describe the intended support phases rather than instantaneous
MuJoCo contacts, which can flicker because of millimetre-scale reference-pose
clearance and penetration.  The source NPZ is never modified.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


EXPECTED_FRAMES = 257
EXPECTED_FPS = 50.0
CONTACT_BODY_NAMES = np.asarray(
  ["left_ankle_roll_link", "right_ankle_roll_link"]
)


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--input", type=Path, required=True)
  parser.add_argument("--output", type=Path, required=True)
  args = parser.parse_args()

  if args.input.resolve() == args.output.resolve():
    raise ValueError("Input and output must be different; the source is read-only.")
  if args.output.exists():
    raise FileExistsError(f"Refusing to overwrite existing file: {args.output}")

  with np.load(args.input, allow_pickle=False) as source:
    arrays = {name: source[name].copy() for name in source.files}

  frames = int(arrays["joint_pos"].shape[0])
  fps = float(np.asarray(arrays["fps"]).reshape(-1)[0])
  if frames != EXPECTED_FRAMES or not np.isclose(fps, EXPECTED_FPS):
    raise ValueError(
      f"Unexpected motion layout: {frames} frames at {fps:g} Hz; "
      f"expected {EXPECTED_FRAMES} frames at {EXPECTED_FPS:g} Hz."
    )

  body_names = {str(name) for name in arrays["body_names"]}
  missing = [name for name in CONTACT_BODY_NAMES if name not in body_names]
  if missing:
    raise ValueError(f"Contact bodies are absent from body_names: {missing}")

  # Column order is [left foot, right foot].  True means intended ground contact.
  foot_contact = np.ones((frames, 2), dtype=np.bool_)

  # Early right-foot outward step: take-off at frame 2, landing at frame 23.
  foot_contact[2:23, 1] = False

  # During the final backward lie-down both feet leave the floor and remain up.
  # The left foot takes off one frame before the right in this reference motion.
  foot_contact[208:, 0] = False
  foot_contact[209:, 1] = False

  arrays["foot_contact"] = foot_contact
  arrays["contact_body_names"] = CONTACT_BODY_NAMES

  args.output.parent.mkdir(parents=True, exist_ok=True)
  np.savez_compressed(args.output, **arrays)

  print(f"Wrote: {args.output}")
  print("foot_contact columns: left_ankle_roll_link, right_ankle_roll_link")
  print("semantic phases:")
  print("  frames   0-1   (0.00-0.02 s): left=contact, right=contact")
  print("  frames   2-22  (0.04-0.44 s): left=contact, right=non-contact")
  print("  frames  23-207 (0.46-4.14 s): left=contact, right=contact")
  print("  frame  208     (4.16 s):      left=non-contact, right=contact")
  print("  frames 209-256 (4.18-5.12 s): left=non-contact, right=non-contact")


if __name__ == "__main__":
  main()
