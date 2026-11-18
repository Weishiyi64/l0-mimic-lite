"""Reusable kinematic MuJoCo playback API for L0 AMP expert motions."""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from queue import Empty, Queue, SimpleQueue
import signal
import threading
import time
from typing import Iterable

import mujoco
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "src/assets/robots/luvbotic_l0/xmls/l0.xml"
DEFAULT_MOTION_PATH = PROJECT_ROOT / "src/assets/motions/luvbotic_l0/amp_symmetric_turn"

JOINT_NAMES = (
  "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
  "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
  "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
  "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
)
FRAME_SIZE = 51
LEGACY_FRAME_SIZE = 54
ROOT_POSITION = slice(0, 3)
ROOT_QUATERNION_XYZW = slice(3, 7)
JOINT_POSITION = slice(7, 19)


@dataclass(frozen=True)
class AMPClip:
  """One validated AMP motion clip."""

  path: Path
  frames: np.ndarray
  frame_duration: float
  motion_weight: float

  @property
  def name(self) -> str:
    return self.path.stem

  @property
  def num_frames(self) -> int:
    return len(self.frames)

  @property
  def duration(self) -> float:
    """Timestamp of the final frame."""
    return max(0, self.num_frames - 1) * self.frame_duration

  @property
  def playback_duration(self) -> float:
    return self.num_frames * self.frame_duration

  def pose_at(self, motion_time: float) -> np.ndarray:
    """Interpolate a canonical 51-D frame at ``motion_time`` seconds."""
    if not math.isfinite(motion_time):
      raise ValueError("motion_time must be finite")
    if self.num_frames == 1:
      return self.frames[0].copy()
    position = float(np.clip(motion_time / self.frame_duration, 0.0, self.num_frames - 1))
    low = int(math.floor(position))
    high = min(low + 1, self.num_frames - 1)
    blend = position - low
    frame = (1.0 - blend) * self.frames[low] + blend * self.frames[high]
    frame[ROOT_QUATERNION_XYZW] = _slerp_xyzw(
      self.frames[low, ROOT_QUATERNION_XYZW],
      self.frames[high, ROOT_QUATERNION_XYZW], blend,
    )
    return frame


def discover_amp_files(source: str | Path) -> list[Path]:
  """Resolve one TXT file or recursively discover TXT motions in a directory."""
  path = Path(source).expanduser().resolve()
  if not path.exists():
    raise FileNotFoundError(f"AMP path does not exist: {path}")
  if path.is_file():
    if path.suffix.lower() != ".txt":
      raise ValueError(f"AMP motion must be a .txt file: {path}")
    return [path]
  files = sorted(
    (candidate for candidate in path.rglob("*.txt") if candidate.is_file()),
    key=lambda candidate: candidate.relative_to(path).as_posix(),
  )
  if not files:
    raise ValueError(f"No .txt AMP motion files found under: {path}")
  return files


def load_amp_clip(path: str | Path) -> AMPClip:
  """Load and validate one JSON-formatted AMP TXT file."""
  clip_path = Path(path).expanduser().resolve()
  try:
    payload = json.loads(clip_path.read_text(encoding="utf-8"))
  except (OSError, json.JSONDecodeError) as exc:
    raise ValueError(f"Failed to read AMP motion {clip_path}: {exc}") from exc
  if not isinstance(payload, dict):
    raise ValueError(f"AMP motion root must be a JSON object: {clip_path}")
  try:
    frames = np.asarray(payload["Frames"], dtype=np.float64)
    frame_duration = float(payload["FrameDuration"])
    motion_weight = float(payload.get("MotionWeight", 1.0))
  except (KeyError, TypeError, ValueError) as exc:
    raise ValueError(f"Invalid AMP fields in {clip_path}: {exc}") from exc
  if frames.ndim != 2 or frames.shape[0] < 1 or frames.shape[1] not in (FRAME_SIZE, LEGACY_FRAME_SIZE):
    raise ValueError(
      f"AMP Frames in {clip_path} must have shape (N, 51) or (N, 54), got {frames.shape}"
    )
  if not np.isfinite(frames).all():
    raise ValueError(f"AMP Frames contain non-finite values: {clip_path}")
  if not math.isfinite(frame_duration) or frame_duration <= 0.0:
    raise ValueError(f"FrameDuration must be positive in {clip_path}")
  if not math.isfinite(motion_weight) or motion_weight < 0.0:
    raise ValueError(f"MotionWeight must be finite and non-negative in {clip_path}")
  quaternion_norms = np.linalg.norm(frames[:, ROOT_QUATERNION_XYZW], axis=1)
  if np.any(quaternion_norms < 1.0e-8):
    raise ValueError(f"AMP Frames contain a zero root quaternion: {clip_path}")
  frames = frames[:, :FRAME_SIZE].copy()
  frames[:, ROOT_QUATERNION_XYZW] /= quaternion_norms[:, None]
  return AMPClip(clip_path, frames, frame_duration, motion_weight)


def load_amp_clips(source: str | Path) -> list[AMPClip]:
  return [load_amp_clip(path) for path in discover_amp_files(source)]


def load_amp_sources(sources: Iterable[str | Path]) -> list[AMPClip]:
  clips, seen = [], set()
  for source in sources:
    for path in discover_amp_files(source):
      if path not in seen:
        clips.append(load_amp_clip(path))
        seen.add(path)
  if not clips:
    raise ValueError("No AMP clips were provided")
  return clips


class AMPReplay:
  """Reusable AMP state setter, viewer, and off-screen renderer."""

  def __init__(
    self, source: str | Path | Iterable[AMPClip],
    model_path: str | Path = DEFAULT_MODEL_PATH,
  ) -> None:
    if isinstance(source, (str, Path)):
      self.clips = load_amp_clips(source)
    else:
      self.clips = list(source)
      if not self.clips or not all(isinstance(clip, AMPClip) for clip in self.clips):
        raise ValueError("source must contain at least one AMPClip")
    self.model_path = Path(model_path).expanduser().resolve(strict=True)
    self.model = self._make_model()
    self.data = mujoco.MjData(self.model)
    self._root_qpos_address = self._find_root_qpos_address()
    self._joint_qpos_addresses = self._find_joint_qpos_addresses()
    self.apply_pose(self.clips[0].frames[0])

  def _make_model(self) -> mujoco.MjModel:
    spec = mujoco.MjSpec.from_file(str(self.model_path))
    spec.worldbody.add_geom(
      name="amp_replay_floor", type=mujoco.mjtGeom.mjGEOM_PLANE,
      size=[0, 0, .05], material="groundplane", contype=0, conaffinity=0,
    )
    spec.worldbody.add_light(name="amp_replay_light", pos=[0, 0, 4], dir=[0, 0, -1])
    model = spec.compile()
    model.vis.global_.offwidth = 960
    model.vis.global_.offheight = 720
    world_geoms = np.flatnonzero(model.geom_bodyid == 0)
    model.geom_contype[world_geoms] = 0
    model.geom_conaffinity[world_geoms] = 0
    return model

  def _find_root_qpos_address(self) -> int:
    joint_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "floating_base")
    if joint_id < 0 or self.model.jnt_type[joint_id] != mujoco.mjtJoint.mjJNT_FREE:
      raise ValueError("MuJoCo model must contain free joint 'floating_base'")
    return int(self.model.jnt_qposadr[joint_id])

  def _find_joint_qpos_addresses(self) -> np.ndarray:
    addresses = []
    for name in JOINT_NAMES:
      joint_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
      if joint_id < 0 or self.model.jnt_type[joint_id] != mujoco.mjtJoint.mjJNT_HINGE:
        raise ValueError(f"MuJoCo model is missing hinge joint {name!r}")
      addresses.append(int(self.model.jnt_qposadr[joint_id]))
    return np.asarray(addresses, dtype=np.int32)

  def apply_pose(self, frame: np.ndarray) -> None:
    """Write one raw AMP frame into MuJoCo and run collision-free kinematics."""
    frame = np.asarray(frame, dtype=np.float64)
    if frame.shape != (FRAME_SIZE,):
      raise ValueError(f"frame must have shape ({FRAME_SIZE},), got {frame.shape}")
    quaternion = frame[ROOT_QUATERNION_XYZW]
    norm = np.linalg.norm(quaternion)
    if not np.isfinite(frame).all() or norm < 1.0e-8:
      raise ValueError("frame must be finite and contain a non-zero root quaternion")
    self.data.qpos[:] = self.model.qpos0
    self.data.qvel[:] = 0.0
    root = self._root_qpos_address
    self.data.qpos[root:root + 3] = frame[ROOT_POSITION]
    self.data.qpos[root + 3:root + 7] = quaternion[[3, 0, 1, 2]] / norm
    self.data.qpos[self._joint_qpos_addresses] = frame[JOINT_POSITION]
    mujoco.mj_forward(self.model, self.data)

  def set_time(self, clip_index: int, motion_time: float) -> np.ndarray:
    if not 0 <= clip_index < len(self.clips):
      raise IndexError(f"clip_index {clip_index} is outside [0, {len(self.clips)})")
    frame = self.clips[clip_index].pose_at(motion_time)
    self.apply_pose(frame)
    self.data.time = float(np.clip(motion_time, 0.0, self.clips[clip_index].duration))
    return frame

  def play(
    self, *, speed: float = 1.0, loop: bool = True, start_clip: int = 0,
    track_camera: bool = True,
  ) -> None:
    """Open a viewer; N/P switch clips, Space pauses, R restarts, F follows."""
    if not math.isfinite(speed) or speed <= 0.0:
      raise ValueError("speed must be positive and finite")
    if not 0 <= start_clip < len(self.clips):
      raise IndexError(f"start_clip {start_clip} is outside [0, {len(self.clips)})")
    import mujoco.viewer

    keys = SimpleQueue()
    stop_requested = threading.Event()
    old_sigint_handler = None
    if threading.current_thread() is threading.main_thread():
      old_sigint_handler = signal.getsignal(signal.SIGINT)
      signal.signal(signal.SIGINT, lambda _signum, _frame: stop_requested.set())
    clip_index, motion_time, paused = start_clip, 0.0, False
    follow = track_camera
    previous_root = self.set_time(clip_index, 0.0)[ROOT_POSITION].copy()
    print(self._clip_status(clip_index), flush=True)
    viewer = None
    viewer_thread = None
    try:
      viewer, viewer_thread = _launch_passive_interruptible(
        self.model, self.data, keys.put, stop_requested,
      )
      if viewer is None:
        message = "AMP replay stopped by Ctrl+C." if stop_requested.is_set() else "AMP replay window closed."
        print(message, flush=True)
        return
      _set_camera(viewer.cam, previous_root)
      viewer.opt.sitegroup[:] = 0
      viewer.opt.geomgroup[1] = 0
      last_tick = time.perf_counter()
      while True:
        if stop_requested.is_set():
          print("AMP replay stopped by Ctrl+C.", flush=True)
          return
        # Check the real GUI thread first. This avoids the MuJoCo 3.5 stale
        # is_running() state that otherwise spins forever after window close.
        if ((viewer_thread is not None and not viewer_thread.is_alive())
            or not viewer.is_running()):
          print("AMP replay window closed.", flush=True)
          return
        now = time.perf_counter()
        elapsed, last_tick = now - last_tick, now
        while not keys.empty():
          key = keys.get()
          if key in (78, 80):
            clip_index = (clip_index + (1 if key == 78 else -1)) % len(self.clips)
            motion_time = 0.0
            print(self._clip_status(clip_index), flush=True)
          elif key == 32:
            paused = not paused
          elif key == 82:
            motion_time = 0.0
          elif key == 70:
            follow = not follow
        clip = self.clips[clip_index]
        if not paused:
          motion_time += elapsed * speed
        if motion_time >= clip.playback_duration:
          clip_index += 1
          if clip_index >= len(self.clips):
            if not loop:
              break
            clip_index = 0
          clip, motion_time = self.clips[clip_index], 0.0
          print(self._clip_status(clip_index), flush=True)
        # Match the reference replay implementation: update mjData and copy it
        # into the viewer serially on this thread.  mj_forward and sync must
        # never run concurrently because both use the same mjData stack.
        frame = self.set_time(clip_index, min(motion_time, clip.duration))
        if follow:
          viewer.cam.lookat[:] += frame[ROOT_POSITION] - previous_root
        previous_root[:] = frame[ROOT_POSITION]
        viewer.set_texts((
          mujoco.mjtFontScale.mjFONTSCALE_100, mujoco.mjtGridPos.mjGRID_TOPLEFT,
          f"L0 AMP replay ({clip_index + 1}/{len(self.clips)})\n{clip.path.name}\n"
          f"{min(motion_time, clip.duration):.2f}/{clip.duration:.2f}s  {speed:g}x  "
          f"{'PAUSED' if paused else 'PLAYING'}\n"
          "N/P: next/previous | Space: pause | R: restart | F: follow", "",
        ))
        viewer.sync()
        time.sleep(max(0.0, 1.0 / 120.0 - (time.perf_counter() - now)))
    finally:
      if old_sigint_handler is not None:
        signal.signal(signal.SIGINT, old_sigint_handler)
      if viewer is not None and (viewer_thread is None or viewer_thread.is_alive()):
        viewer.close()

  def render_videos(
    self, directory: str | Path, *, speed: float = 1.0,
    seconds: float | None = None, fps: int = 30, show_viewer: bool = False,
  ) -> list[Path]:
    """Render every loaded clip to MP4, optionally showing synchronized playback."""
    if not math.isfinite(speed) or speed <= 0.0:
      raise ValueError("speed must be positive and finite")
    if seconds is not None and (not math.isfinite(seconds) or seconds <= 0.0):
      raise ValueError("seconds must be positive and finite when provided")
    if fps <= 0:
      raise ValueError("fps must be positive")
    import imageio.v2 as imageio
    from PIL import Image, ImageDraw

    output_dir = Path(directory).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    camera, option = mujoco.MjvCamera(), mujoco.MjvOption()
    option.sitegroup[:] = 0
    option.geomgroup[1] = 0
    outputs = []
    viewer = viewer_thread = None
    stop_requested = threading.Event()
    try:
      if show_viewer:
        viewer, viewer_thread = _launch_passive_interruptible(
          self.model, self.data, lambda _key: None, stop_requested,
        )
        if viewer is None:
          raise RuntimeError("MuJoCo viewer closed before recording started")
        viewer.opt.sitegroup[:] = 0
        viewer.opt.geomgroup[1] = 0
        print("Visible recording started; close the MuJoCo window to stop early.", flush=True)

      aborted = False
      with mujoco.Renderer(self.model, height=720, width=960) as renderer:
        for clip_index, clip in enumerate(self.clips):
          output = output_dir / f"{clip.path.stem}_v5.mp4"
          rendered_duration = clip.playback_duration / speed
          if seconds is not None:
            rendered_duration = min(seconds, rendered_duration)
          count = max(1, math.ceil(rendered_duration * fps))
          playback_started = time.perf_counter()
          with imageio.get_writer(output, fps=fps, codec="libx264", quality=8) as writer:
            for index in range(count):
              if viewer is not None and (
                (viewer_thread is not None and not viewer_thread.is_alive())
                or not viewer.is_running()
              ):
                aborted = True
                break
              motion_time = min(index / fps * speed, clip.duration)
              frame = self.set_time(clip_index, motion_time)
              if viewer is not None:
                _set_camera(viewer.cam, frame[ROOT_POSITION])
                viewer.set_texts((
                  mujoco.mjtFontScale.mjFONTSCALE_100, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                  f"L0 AMP recording ({clip_index + 1}/{len(self.clips)})\n"
                  f"{clip.path.name}\n{motion_time:.2f}/{clip.duration:.2f}s  {speed:g}x", "",
                ))
                viewer.sync()
              _set_camera(camera, frame[ROOT_POSITION])
              renderer.update_scene(self.data, camera=camera, scene_option=option)
              picture = Image.fromarray(renderer.render())
              draw = ImageDraw.Draw(picture)
              draw.rectangle((0, 0, 960, 44), fill=(25, 25, 25))
              draw.text((12, 7), f"L0 V5 | {clip.name}", fill="white")
              draw.text((12, 25), f"AMP replay | {motion_time:.2f}s | {speed:g}x", fill="white")
              writer.append_data(np.asarray(picture))
              if index == count // 2:
                picture.save(output.with_suffix(".png"))
              if viewer is not None:
                deadline = playback_started + (index + 1) / fps
                time.sleep(max(0.0, deadline - time.perf_counter()))
          outputs.append(output)
          print(f"Video: {output}", flush=True)
          if aborted:
            print("Visible recording stopped because the MuJoCo window was closed.", flush=True)
            break
    finally:
      if viewer is not None and (viewer_thread is None or viewer_thread.is_alive()):
        viewer.close()
    return outputs

  def _clip_status(self, clip_index: int) -> str:
    clip = self.clips[clip_index]
    return (
      f"Playing [{clip_index + 1}/{len(self.clips)}] {clip.path} "
      f"({clip.num_frames} frames, {clip.duration:.3f}s)"
    )


def replay_amp(
  source: str | Path, *, model_path: str | Path = DEFAULT_MODEL_PATH,
  speed: float = 1.0, loop: bool = True, start_clip: int = 0,
  track_camera: bool = True,
) -> AMPReplay:
  replay = AMPReplay(source, model_path=model_path)
  replay.play(speed=speed, loop=loop, start_clip=start_clip, track_camera=track_camera)
  return replay


def _launch_passive_interruptible(model, data, key_callback, stop_requested):
  """Launch MuJoCo without letting its pre-Handle queue wait trap the CLI."""
  import mujoco.viewer

  result = Queue(maxsize=1)
  threads_before = set(threading.enumerate())

  def launch():
    try:
      handle = mujoco.viewer.launch_passive(
        model, data, key_callback=key_callback,
        show_left_ui=False, show_right_ui=False,
      )
      result.put((handle, None))
    except BaseException as exc:  # Forward viewer-thread initialization errors.
      result.put((None, exc))

  launcher = threading.Thread(target=launch, name="amp-replay-launcher", daemon=True)
  launcher.start()
  viewer_thread = None
  saw_viewer_thread = False
  while True:
    try:
      viewer, error = result.get(timeout=.05)
    except Empty:
      candidates = [
        thread for thread in threading.enumerate()
        if thread not in threads_before and "_launch_internal" in thread.name
      ]
      if candidates:
        viewer_thread = candidates[0]
        saw_viewer_thread = True
      if stop_requested.is_set():
        return None, viewer_thread
      if saw_viewer_thread and viewer_thread is not None and not viewer_thread.is_alive():
        return None, viewer_thread
      continue
    if error is not None:
      raise error
    if viewer_thread is None:
      candidates = [
        thread for thread in threading.enumerate()
        if thread not in threads_before and "_launch_internal" in thread.name
      ]
      viewer_thread = candidates[0] if len(candidates) == 1 else None
    if stop_requested.is_set():
      viewer.close()
      return None, viewer_thread
    return viewer, viewer_thread


def _set_camera(camera: mujoco.MjvCamera, root: np.ndarray) -> None:
  camera.type = mujoco.mjtCamera.mjCAMERA_FREE
  camera.lookat[:] = root + np.array([0.0, 0.0, 0.08])
  camera.distance, camera.azimuth, camera.elevation = 1.75, 135, -15


def _slerp_xyzw(q0: np.ndarray, q1: np.ndarray, blend: float) -> np.ndarray:
  q0 = np.asarray(q0, dtype=np.float64) / np.linalg.norm(q0)
  q1 = np.asarray(q1, dtype=np.float64) / np.linalg.norm(q1)
  dot = float(np.dot(q0, q1))
  if dot < 0.0:
    q1, dot = -q1, -dot
  dot = float(np.clip(dot, -1.0, 1.0))
  if dot > .9995:
    result = q0 + blend * (q1 - q0)
    return result / np.linalg.norm(result)
  theta = math.acos(dot)
  sin_theta = math.sin(theta)
  return (
    math.sin((1.0 - blend) * theta) / sin_theta * q0
    + math.sin(blend * theta) / sin_theta * q1
  )
