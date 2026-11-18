#!/usr/bin/env python3
"""Replay one or more L0 AMP expert motions in MuJoCo."""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.amp_replay import (
  AMPReplay,
  DEFAULT_MODEL_PATH,
  DEFAULT_MOTION_PATH,
  load_amp_sources,
)


DEFAULT_VIDEO_DIR = ROOT / "recordings/amp_replay"


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("path", type=Path, nargs="?", help="AMP .txt file or directory")
  parser.add_argument(
    "--motion", "--motion-path", dest="motion", type=Path,
    help="AMP .txt file or directory (directories are searched recursively)",
  )
  parser.add_argument(
    "--input-file", nargs="+", type=Path,
    help="Compatibility option: explicitly load one or more files/directories",
  )
  parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH, help="L0 MuJoCo XML")
  parser.add_argument("--speed", type=float, default=1.0, help="playback speed multiplier")
  parser.add_argument("--start", type=int, default=0, help="zero-based initial clip index")
  parser.add_argument("--once", action="store_true", help="exit after every clip plays once")
  parser.add_argument("--fixed-camera", action="store_true", help="disable root-following camera")
  parser.add_argument("--include-mirrored", action="store_true", help="include mirrored clips")
  parser.add_argument("--validate-only", action="store_true", help="validate without opening a window")
  parser.add_argument(
    "--record", action="store_true",
    help=f"record MP4 instead of opening a window (default directory: {DEFAULT_VIDEO_DIR})",
  )
  parser.add_argument(
    "--video-dir", "--record-dir", dest="video_dir", type=Path,
    help="recording output directory; also enables recording",
  )
  parser.add_argument(
    "--seconds", type=float,
    help="maximum recorded seconds per clip (default: record the complete clip)",
  )
  parser.add_argument("--fps", type=int, default=30, help="rendered video frame rate")
  args = parser.parse_args()
  selected = sum(value is not None for value in (args.path, args.motion, args.input_file))
  if selected > 1:
    parser.error("specify motion input only once: PATH, --motion, or --input-file")
  if not math.isfinite(args.speed) or args.speed <= 0.0:
    parser.error("--speed must be positive and finite")
  if args.seconds is not None and (not math.isfinite(args.seconds) or args.seconds <= 0.0):
    parser.error("--seconds must be positive and finite")
  if args.fps <= 0:
    parser.error("--fps must be positive")
  return args


def recording_directory(args: argparse.Namespace) -> Path | None:
  """Resolve the explicit directory or the default used by ``--record``."""
  if args.video_dir is not None:
    return args.video_dir
  return DEFAULT_VIDEO_DIR if args.record else None


def main() -> None:
  args = parse_args()
  sources = args.input_file or [args.motion or args.path or DEFAULT_MOTION_PATH]
  clips = load_amp_sources(sources)
  if not args.include_mirrored:
    clips = [clip for clip in clips if "mirrored" not in clip.path.stem]
  if not clips:
    raise ValueError("No clips remain after excluding mirrored motions")
  replay = AMPReplay(clips, model_path=args.model)
  total_frames = sum(clip.num_frames for clip in clips)
  total_duration = sum(clip.duration for clip in clips)
  print(
    f"Loaded {len(clips)} AMP clip(s), {total_frames} frames, "
    f"{total_duration:.3f}s from {', '.join(str(Path(s).resolve()) for s in sources)}",
    flush=True,
  )
  if args.validate_only:
    return
  video_dir = recording_directory(args)
  if video_dir is not None:
    print(f"Recording AMP video(s) to: {video_dir.expanduser().resolve()}", flush=True)
    replay.render_videos(
      video_dir, speed=args.speed, seconds=args.seconds, fps=args.fps,
      show_viewer=args.record,
    )
  else:
    replay.play(
      speed=args.speed, loop=not args.once, start_clip=args.start,
      track_camera=not args.fixed_camera,
    )


def entrypoint() -> None:
  try:
    main()
  except KeyboardInterrupt:
    print("\nAMP replay stopped by Ctrl+C.", flush=True)


if __name__ == "__main__":
  entrypoint()
