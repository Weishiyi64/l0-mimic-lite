import json

import numpy as np
import pytest

from scripts.amp_replay import (
  AMPReplay,
  DEFAULT_MODEL_PATH,
  discover_amp_files,
  load_amp_clip,
)
from scripts import replay_motion


def _write_clip(path, frames=2, dt=.04, width=51):
  data = np.zeros((frames, width))
  data[:, 2] = .45
  data[:, 6] = 1.0
  data[:, 7] = np.arange(frames)
  path.write_text(json.dumps({"FrameDuration": dt, "MotionWeight": 1.0, "Frames": data.tolist()}))
  return data


def test_discover_file_and_recursive_directory(tmp_path):
  first = tmp_path / "b.txt"
  second = tmp_path / "nested/a.txt"
  second.parent.mkdir()
  _write_clip(first)
  _write_clip(second)
  (tmp_path / "ignored.json").write_text("{}")
  assert discover_amp_files(first) == [first.resolve()]
  assert discover_amp_files(tmp_path) == [first.resolve(), second.resolve()]


def test_load_interpolate_and_trim_legacy_columns(tmp_path):
  path = tmp_path / "motion.txt"
  _write_clip(path, width=54)
  clip = load_amp_clip(path)
  assert clip.frames.shape == (2, 51)
  assert clip.duration == pytest.approx(.04)
  assert clip.pose_at(.02)[7] == pytest.approx(.5)
  assert np.linalg.norm(clip.pose_at(.02)[3:7]) == pytest.approx(1.0)


def test_invalid_frame_width_is_rejected(tmp_path):
  path = tmp_path / "bad.txt"
  _write_clip(path, width=50)
  with pytest.raises(ValueError, match="shape"):
    load_amp_clip(path)


def test_replay_maps_xyzw_and_named_leg_joints(tmp_path):
  path = tmp_path / "motion.txt"
  frames = _write_clip(path)
  frames[1, 3:7] = [0.0, 0.0, np.sqrt(.5), np.sqrt(.5)]
  frames[1, 7:19] = np.linspace(-.2, .3, 12)
  path.write_text(json.dumps({"FrameDuration": .04, "Frames": frames.tolist()}))
  replay = AMPReplay(path, model_path=DEFAULT_MODEL_PATH)
  replay.set_time(0, .04)
  root = replay._root_qpos_address
  np.testing.assert_allclose(replay.data.qpos[root + 3:root + 7], frames[1, [6, 3, 4, 5]])
  np.testing.assert_allclose(replay.data.qpos[replay._joint_qpos_addresses], frames[1, 7:19])
  world_geoms = np.flatnonzero(replay.model.geom_bodyid == 0)
  assert len(world_geoms) > 0
  assert np.all(replay.model.geom_contype[world_geoms] == 0)
  assert np.all(replay.model.geom_conaffinity[world_geoms] == 0)


def test_cli_ctrl_c_exits_without_traceback(monkeypatch, capsys):
  def interrupt():
    raise KeyboardInterrupt

  monkeypatch.setattr(replay_motion, "main", interrupt)
  replay_motion.entrypoint()
  assert "stopped by Ctrl+C" in capsys.readouterr().out


def test_record_flag_uses_default_video_directory(monkeypatch):
  monkeypatch.setattr("sys.argv", ["replay_motion.py", "--record"])
  args = replay_motion.parse_args()
  assert replay_motion.recording_directory(args) == replay_motion.DEFAULT_VIDEO_DIR
  assert args.seconds is None


def test_record_dir_alias_enables_recording(monkeypatch, tmp_path):
  monkeypatch.setattr(
    "sys.argv", ["replay_motion.py", "--record-dir", str(tmp_path), "--seconds", "1.5"],
  )
  args = replay_motion.parse_args()
  assert replay_motion.recording_directory(args) == tmp_path
  assert args.seconds == pytest.approx(1.5)
