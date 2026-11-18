import hashlib
import json
from pathlib import Path

import numpy as np

import src.tasks  # noqa: F401 - register task configs
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "src/assets/motions/luvbotic_l0/amp_symmetric_turn"
TURN_STOP = ROOT / "src/assets/motions/luvbotic_l0/amp_turn_stop_policy6200_v2"


def test_base_turn_clip_is_the_exact_mirrored_turn_stop_pair():
  original_path = BASE / "turn_stop_yaw_m2.25_turn_3.00s.txt"
  mirrored_path = BASE / "turn_stop_yaw_m2.25_turn_3.00s_mirrored.txt"
  assert not (BASE / "turn_around_001.txt").exists()
  assert not (BASE / "turn_around_001_mirrored.txt").exists()

  source = json.loads((TURN_STOP / "turn_stop_yaw_m2.25_turn_3.00s.txt").read_text())
  original = json.loads(original_path.read_text())
  mirrored = json.loads(mirrored_path.read_text())
  source_frames = np.asarray(source["Frames"])
  original_frames = np.asarray(original["Frames"])
  mirrored_frames = np.asarray(mirrored["Frames"])
  np.testing.assert_array_equal(original_frames, source_frames)
  assert original["MotionWeight"] == mirrored["MotionWeight"] == 1.0

  expected = source_frames.copy()
  signs = np.asarray([1, -1, -1, 1, 1, -1] * 2)
  swap = np.r_[6:12, 0:6]
  expected[:, :3] *= [1, -1, 1]
  expected[:, 3:7] *= [-1, 1, -1, 1]
  expected[:, 7:19] = source_frames[:, 7:19][:, swap] * signs
  expected[:, 19:33] = (
    source_frames[:, 19:33].reshape(-1, 2, 7)[:, ::-1].reshape(-1, 14)
    * np.tile([1, -1, 1, -1, 1, -1, 1], 2)
  )
  expected[:, 33:36] *= [1, -1, 1]
  expected[:, 36:39] *= [-1, 1, -1]
  expected[:, 39:51] = source_frames[:, 39:51][:, swap] * signs
  np.testing.assert_array_equal(mirrored_frames, expected)


def test_turn_stop_corpus_coverage_quality_and_weights():
  manifest = json.loads((TURN_STOP / "manifest.json").read_text())
  clips = manifest["clips"]
  assert len(clips) == 18
  assert sorted(c["rate"] for c in clips) == sorted(
    sign * rate
    for rate in (.4, .6, .8, 1., 1.5, 1.75, 2., 2.25, 2.5)
    for sign in (-1, 1)
  )
  for clip in clips:
    path = TURN_STOP / clip["file"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == clip["sha256"]
    motion = json.loads(path.read_text())
    assert 0.0 < clip["clip_duration_s"] <= 5.0
    assert {len(frame) for frame in motion["Frames"]} == {51}
    quality = clip["quality"]
    assert not quality["fell"]
    assert quality["actual_heading_change_rad"] >= .25
    assert min(quality["foot_max_displacement_m"]) >= .02
    assert quality["final_max_foot_to_body_yaw_deg"] <= 30.0
    assert quality["final_mean_foot_yaw_difference_deg"] <= 50.0
    assert quality["final_mean_fore_aft_offset_m"] <= .10

  base_weight = sum(json.loads(p.read_text())["MotionWeight"] for p in BASE.glob("*.txt"))
  stop_weight = sum(json.loads(p.read_text())["MotionWeight"] for p in TURN_STOP.glob("*.txt"))
  assert abs(stop_weight / (base_weight + stop_weight) - 0.1) < 1.0e-12


def test_turn_stop_environment_and_motion_sources():
  command = load_env_cfg("l0_flat_amp").commands["twist"]
  assert command.turn_stop_fraction == .1
  assert command.turn_stop_rate_range == (.4, 3.14)
  assert command.turn_stop_dwell_range == (.2, 5.0)
  sources = tuple(Path(p) for p in load_rl_cfg("l0_flat_amp").amp_motion_files)
  assert sources == (BASE, TURN_STOP)


