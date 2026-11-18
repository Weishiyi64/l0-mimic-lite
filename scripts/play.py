"""Script to play RL agent with RSL-RL."""

import glob
import os
import inspect
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from typing import Literal, Optional

import numpy as np
import torch
import tyro

REPO_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT_STR = str(REPO_ROOT)
if REPO_ROOT_STR in sys.path:
  sys.path.remove(REPO_ROOT_STR)
sys.path.insert(0, REPO_ROOT_STR)

import mjlab
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.tasks.tracking.mdp import MotionCommandCfg
from mjlab.utils.os import get_wandb_checkpoint_path
from mjlab.utils.torch import configure_torch_backends
from mjlab.utils.wrappers import VideoRecorder
from mjlab.viewer import NativeMujocoViewer, ViserPlayViewer
from mjlab.viewer.base import VerbosityLevel
from mjlab.viewer.native.viewer import PlotCfg

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

try:
  import pygame
  PYGAME_AVAILABLE = True
except ImportError:
  PYGAME_AVAILABLE = False

try:
  from pynput import keyboard as pynput_keyboard
  PYNPUT_AVAILABLE = True
except ImportError:
  PYNPUT_AVAILABLE = False


# ---------------------------------------------------------------------------
# Gamepad helpers (mirrors sim2sim_l0.py)
# ---------------------------------------------------------------------------

GAMEPAD_PROFILES = {"xbox": (0, 1, 3), "betop": (0, 1, 2), "ps": (0, 1, 2)}
_GAMEPAD_BLOCKLIST = ("keyboard", "mouse", "dongle", "multi axis", "consumer control", "system control")


def _detect_gamepad_profile(name: str) -> str:
  name = name.lower()
  if any(k in name for k in ("betop", "北通", "bt", "gamepad")):
    return "betop"
  if any(k in name for k in ("xbox", "xinput", "045e")):
    return "xbox"
  if any(k in name for k in ("sony", "dualshock", "dualsense", "ps4", "ps5", "054c")):
    return "ps"
  return "xbox"


def _looks_like_gamepad(joy) -> bool:
  name = joy.get_name().lower()
  if any(k in name for k in _GAMEPAD_BLOCKLIST):
    return False
  return joy.get_numaxes() >= 4 and joy.get_numbuttons() >= 4


def init_gamepad():
  """Return (joystick, profile) or (None, None)."""
  if not PYGAME_AVAILABLE:
    return None, None
  candidates = sorted(glob.glob("/dev/input/js*")) or [None]
  for dev in candidates:
    if dev is not None:
      os.environ["SDL_JOYSTICK_DEVICE"] = dev
    pygame.joystick.quit()
    pygame.init()
    pygame.joystick.init()
    if pygame.joystick.get_count() == 0:
      continue
    joy = pygame.joystick.Joystick(0)
    joy.init()
    if not _looks_like_gamepad(joy):
      joy.quit()
      continue
    profile = _detect_gamepad_profile(joy.get_name())
    print(f"[INFO] Gamepad: {joy.get_name()}  profile={profile}")
    return joy, profile
  print("[INFO] No gamepad detected, using keyboard control")
  return None, None


def _apply_deadzone(val: float, threshold: float) -> float:
  if abs(val) < threshold:
    return 0.0
  sign = 1.0 if val >= 0 else -1.0
  return sign * (abs(val) - threshold) / (1.0 - threshold)


def read_gamepad(joy, profile: str, deadzone: float, right_deadzone: float,
                 max_vx: float, min_vx: float, max_vy: float, max_wz: float):
  """Return (vx, vy, wz) from gamepad axes."""
  pygame.event.pump()
  ax, ay, ar = GAMEPAD_PROFILES[profile]
  left_x = joy.get_axis(ax)
  left_y = -joy.get_axis(ay)
  right_x = joy.get_axis(ar) if joy.get_numaxes() > ar else 0.0
  vx_raw = _apply_deadzone(left_y, deadzone)
  vx = vx_raw * max_vx if vx_raw >= 0 else vx_raw * abs(min_vx)
  vy = -_apply_deadzone(left_x, deadzone) * max_vy
  wz = -_apply_deadzone(right_x, right_deadzone) * max_wz
  return float(vx), float(vy), float(wz)


@dataclass(frozen=True)
class PlayConfig:
  agent: Literal["zero", "random", "trained"] = "trained"
  symmetric_robot: bool = False
  checkpoint_file: str | None = None
  motion_file: str | None = None
  num_envs: int | None = None
  device: str | None = None
  video: bool = False
  video_length: int = 200
  video_height: int | None = None
  video_width: int | None = None
  camera: int | str | None = None
  viewer: Literal["auto", "native", "viser"] = "auto"
  no_terminations: bool = False
  export_onnx: bool = True
  """Export loaded trained policy to ONNX under current run directory/export."""
  """Disable all termination conditions (useful for viewing motions with dummy agents)."""

  # Gamepad / keyboard command control (native viewer only).
  # Defaults mirror sim2sim_l0.py and the trained command distribution: no strafe
  # (lin_vel_y=0 in training), full ±3.14 yaw rate. Backward is enabled by default
  # (allow_backward) since the policy is now trained with lin_vel_x down to -1.0.
  no_gamepad: bool = False
  """Disable gamepad; fall back to keyboard control."""
  allow_backward: bool = True
  """Allow backward vx (down to cmd_min_vx). Off forces forward-only."""
  cmd_max_vx: float = 1.6
  cmd_min_vx: float = -1.0
  cmd_max_vy: float = 0.0
  cmd_max_wz: float = 3.14
  cmd_deadzone: float = 0.15
  cmd_right_deadzone: float = 0.10

  # Internal flag used by demo script.
  _demo_mode: tyro.conf.Suppress[bool] = False


# ---------------------------------------------------------------------------
# Gamepad-aware viewer subclass
# ---------------------------------------------------------------------------

class _GamepadNativeMujocoViewer(NativeMujocoViewer):
  """NativeMujocoViewer with gamepad/keyboard velocity command injection."""

  def __init__(self, env, policy, cfg: PlayConfig, **kwargs):
    super().__init__(env, policy, **kwargs)
    self._gcfg = cfg
    self._min_vx = cfg.cmd_min_vx if cfg.allow_backward else 0.0
    self._cmd_vx = 0.0
    self._cmd_vy = 0.0
    self._cmd_wz = 0.0
    self._joystick = None
    self._gamepad_profile = "xbox"
    self._kb_listener = None

    if not cfg.no_gamepad:
      self._joystick, profile = init_gamepad()
      if profile:
        self._gamepad_profile = profile

    if self._joystick is None and PYNPUT_AVAILABLE:
      self._start_keyboard()

  def _start_keyboard(self) -> None:
    cfg = self._gcfg

    def on_press(key):
      char = getattr(key, "char", None)
      if char is None:
        vk = getattr(key, "vk", None)
        if isinstance(vk, int) and 96 <= vk <= 105:
          char = str(vk - 96)
      if char == "8":
        self._cmd_vx += 0.2
      elif char == "2":
        self._cmd_vx -= 0.2
      elif char == "4":
        self._cmd_vy += 0.1
      elif char == "6":
        self._cmd_vy -= 0.1
      elif char in ("7", "1"):
        self._cmd_wz += 0.2
      elif char in ("9", "3"):
        self._cmd_wz -= 0.2
      elif char == "0":
        self._cmd_vx = self._cmd_vy = self._cmd_wz = 0.0
      else:
        return
      self._cmd_vx = float(np.clip(self._cmd_vx, self._min_vx, cfg.cmd_max_vx))
      self._cmd_vy = float(np.clip(self._cmd_vy, -cfg.cmd_max_vy, cfg.cmd_max_vy))
      self._cmd_wz = float(np.clip(self._cmd_wz, -cfg.cmd_max_wz, cfg.cmd_max_wz))
      print(f"[CMD] vx={self._cmd_vx:.2f} vy={self._cmd_vy:.2f} wz={self._cmd_wz:.2f}")

    try:
      listener = pynput_keyboard.Listener(on_press=on_press)
      listener.daemon = True
      listener.start()
      self._kb_listener = listener
      print("[INFO] Keyboard: 8/2 vx  4/6 vy  7/1 left  9/3 right  0 zero")
    except Exception as e:
      print(f"[WARN] Keyboard listener failed: {e}")

  def _poll_gamepad(self) -> None:
    """Poll gamepad and update internal cmd state."""
    if self._joystick is None:
      return
    cfg = self._gcfg
    self._cmd_vx, self._cmd_vy, self._cmd_wz = read_gamepad(
      self._joystick, self._gamepad_profile,
      cfg.cmd_deadzone, cfg.cmd_right_deadzone,
      cfg.cmd_max_vx, self._min_vx, cfg.cmd_max_vy, cfg.cmd_max_wz,
    )

  def _write_cmd_to_env(self) -> None:
    """Overwrite vel_command_b with the current gamepad/keyboard command.

    Called after every env.step() so that episode resets (which re-sample
    random commands) never get to pollute the observation.
    """
    try:
      term = self.env.unwrapped.command_manager.get_term("twist")
      term.vel_command_b[:, 0] = self._cmd_vx
      term.vel_command_b[:, 1] = self._cmd_vy
      term.vel_command_b[:, 2] = self._cmd_wz
    except Exception:
      pass  # non-locomotion tasks may not have a "twist" command term

  def sync_viewer_to_env(self) -> None:
    super().sync_viewer_to_env()
    self._poll_gamepad()
    self._write_cmd_to_env()

  def _execute_step(self) -> bool:
    result = super()._execute_step()
    # Re-apply after every step: command_manager resamples on reset and would
    # overwrite our gamepad command otherwise.
    if result:
      self._write_cmd_to_env()
    return result

  def close(self) -> None:
    if self._kb_listener is not None:
      self._kb_listener.stop()
    if self._joystick is not None and PYGAME_AVAILABLE:
      pygame.quit()
    super().close()


def run_play(task_id: str, cfg: PlayConfig):
  def onnx_export_kwargs_single_file() -> dict:
    """Build kwargs that request single-file ONNX export across torch versions."""
    try:
      params = inspect.signature(torch.onnx.export).parameters
    except (TypeError, ValueError):
      return {}

    if "external_data" in params:
      return {"external_data": False}
    if "use_external_data_format" in params:
      return {"use_external_data_format": False}
    return {}

  def inline_external_onnx_data(onnx_path: Path) -> None:
    """Merge external tensor data back into a single ONNX file if needed."""
    data_path = Path(str(onnx_path) + ".data")
    if not data_path.exists():
      return

    try:
      import onnx

      model = onnx.load(str(onnx_path), load_external_data=True)
      onnx.save_model(model, str(onnx_path), save_as_external_data=False)
      if data_path.exists():
        data_path.unlink()
      print(f"[INFO]: Inlined external ONNX data into single file: {onnx_path}")
    except Exception as exc:
      print(f"[WARN]: Failed to inline ONNX external data for {onnx_path}: {exc}")

  class _OnnxPolicyWrapper(torch.nn.Module):
    """Expose act_inference as forward and optionally include obs normalizer."""

    def __init__(self, actor_critic: torch.nn.Module, obs_normalizer: Any = None):
      super().__init__()
      self.actor_critic = actor_critic
      self.obs_normalizer = obs_normalizer

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
      if self.obs_normalizer is not None:
        obs = self.obs_normalizer(obs)
      return self.actor_critic.act_inference(obs)

  def export_runner_policy_to_onnx(runner: Any, output_path: Path):
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Prefer runner-provided exporters to keep behavior consistent with training.
    if hasattr(runner, "export_policy_to_onnx"):
      runner.export_policy_to_onnx(str(output_path.parent), output_path.name)
      inline_external_onnx_data(output_path)
      return
    if hasattr(runner, "_export_policy_to_onnx"):
      runner._export_policy_to_onnx(str(output_path.parent), output_path.name)
      inline_external_onnx_data(output_path)
      return

    # Fallback exporter for runners without explicit ONNX export helper.
    policy = runner.alg.policy
    obs_normalizer = None
    if getattr(runner, "empirical_normalization", False) and hasattr(
      runner, "obs_normalizer"
    ):
      obs_normalizer = runner.obs_normalizer
      obs_normalizer.to("cpu")
      obs_normalizer.eval()

    wrapper = _OnnxPolicyWrapper(policy, obs_normalizer)
    wrapper.to("cpu")
    wrapper.eval()
    num_obs = policy.actor[0].in_features
    dummy_input = torch.zeros(1, num_obs)
    torch.onnx.export(
      wrapper,
      dummy_input,
      str(output_path),
      export_params=True,
      opset_version=18,
      input_names=["obs"],
      output_names=["actions"],
      dynamic_axes={"obs": {0: "batch"}, "actions": {0: "batch"}},
      **onnx_export_kwargs_single_file(),
    )
    inline_external_onnx_data(output_path)

    runner_device = getattr(runner, "device", None)
    if runner_device is not None:
      policy.to(runner_device)
      if obs_normalizer is not None:
        obs_normalizer.to(runner_device)

  configure_torch_backends()

  device = cfg.device or ("cuda:0" if torch.cuda.is_available() else "cpu")

  env_cfg = load_env_cfg(task_id, play=True)
  agent_cfg = load_rl_cfg(task_id)
  if cfg.symmetric_robot:
    from src.assets.robots.luvbotic_l0.l0_constants import get_symmetric_spec

    env_cfg.scene.entities["robot"].spec_fn = get_symmetric_spec

  DUMMY_MODE = cfg.agent in {"zero", "random"}
  TRAINED_MODE = not DUMMY_MODE

  # Disable terminations if requested (useful for viewing motions).
  if cfg.no_terminations:
    env_cfg.terminations = {}
    print("[INFO]: Terminations disabled")

  # Check if this is a tracking task by checking for motion command.
  is_tracking_task = "motion" in env_cfg.commands and isinstance(
    env_cfg.commands["motion"], MotionCommandCfg
  )

  if is_tracking_task and cfg._demo_mode:
    # Demo mode: use uniform sampling to see more diversity with num_envs > 1.
    motion_cmd = env_cfg.commands["motion"]
    assert isinstance(motion_cmd, MotionCommandCfg)
    motion_cmd.sampling_mode = "uniform"

  if is_tracking_task:
    motion_cmd = env_cfg.commands["motion"]
    assert isinstance(motion_cmd, MotionCommandCfg)

    # Check for local motion file first (works for both dummy and trained modes).
    if cfg.motion_file is not None and Path(cfg.motion_file).exists():
      print(f"[INFO]: Using local motion file: {cfg.motion_file}")
      motion_cmd.motion_file = cfg.motion_file
    elif DUMMY_MODE:
      if not cfg.registry_name:
        raise ValueError(
          "Tracking tasks require either:\n"
          "  --motion-file /path/to/motion.npz (local file)\n"
          "  --registry-name your-org/motions/motion-name (download from WandB)"
        )
  log_dir: Path | None = None
  resume_path: Path | None = None
  if TRAINED_MODE:
    log_root_path = (Path("logs") / "rsl_rl" / agent_cfg.experiment_name).resolve()
    if cfg.checkpoint_file is not None:
      resume_path = Path(cfg.checkpoint_file)
      if not resume_path.exists():
        raise FileNotFoundError(f"Checkpoint file not found: {resume_path}")
      print(f"[INFO]: Loading checkpoint: {resume_path.name}")
    else:
      # Auto-detect: latest run dir that has a model_*.pt, then latest checkpoint.
      import re as _re
      run_dirs = sorted(
        (d for d in log_root_path.iterdir()
         if d.is_dir() and _re.match(r"^\d{4}-\d{2}-\d{2}_", d.name)),
        key=lambda d: d.name,
      )
      if not run_dirs:
        raise FileNotFoundError(
          f"No timestamped run directories found in {log_root_path}. "
          "Train first or pass --checkpoint-file."
        )
      # Pick the latest run that is actually trained (a checkpoint past model_0).
      # A just-started/in-progress run only has model_0.pt (random init); loading it
      # would deploy an untrained policy and the robot would go crazy. Skip those.
      # Pass --checkpoint-file to select a checkpoint deterministically.
      resume_path = None
      for run_dir in reversed(run_dirs):
        ckpts = sorted(
          (f for f in run_dir.iterdir() if _re.match(r"model_\d+\.pt$", f.name)),
          key=lambda f: int(_re.search(r"model_(\d+)\.pt", f.name).group(1)),
        )
        if ckpts and int(_re.search(r"model_(\d+)\.pt", ckpts[-1].name).group(1)) > 0:
          resume_path = ckpts[-1]
          break
      if resume_path is None:
        raise FileNotFoundError(
          f"No trained checkpoint (past model_0) found in {log_root_path}. "
          "Train longer or pass --checkpoint-file."
        )
      print(f"[INFO]: Auto-detected checkpoint: {resume_path} (run: {resume_path.parent.name})")
    log_dir = resume_path.parent

  if cfg.num_envs is not None:
    env_cfg.scene.num_envs = cfg.num_envs
  if cfg.video_height is not None:
    env_cfg.viewer.height = cfg.video_height
  if cfg.video_width is not None:
    env_cfg.viewer.width = cfg.video_width

  render_mode = "rgb_array" if (TRAINED_MODE and cfg.video) else None
  if cfg.video and DUMMY_MODE:
    print(
      "[WARN] Video recording with dummy agents is disabled (no checkpoint/log_dir)."
    )
  from src.tasks.amp_loco.amp_env import amp_env_class
  env_cls = amp_env_class(env_cfg, agent_cfg)
  env = env_cls(cfg=env_cfg, device=device, render_mode=render_mode)

  if TRAINED_MODE and cfg.video:
    print("[INFO] Recording videos during play")
    assert log_dir is not None  # log_dir is set in TRAINED_MODE block
    env = VideoRecorder(
      env,
      video_folder=log_dir / "videos" / "play",
      step_trigger=lambda step: step == 0,
      video_length=cfg.video_length,
      disable_logger=True,
    )

  env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
  if DUMMY_MODE:
    action_shape: tuple[int, ...] = env.unwrapped.action_space.shape
    if cfg.agent == "zero":

      class PolicyZero:
        def __call__(self, obs) -> torch.Tensor:
          del obs
          return torch.zeros(action_shape, device=env.unwrapped.device)

      policy = PolicyZero()
    else:

      class PolicyRandom:
        def __call__(self, obs) -> torch.Tensor:
          del obs
          return 2 * torch.rand(action_shape, device=env.unwrapped.device) - 1

      policy = PolicyRandom()
  else:
    runner_cls = load_runner_cls(task_id) or MjlabOnPolicyRunner
    runner_config = asdict(agent_cfg)
    if runner_cls.__module__.startswith("src.tasks.amp_loco"):
      from rsl_rl.modules.policy_checkpoint import policy_config_from_checkpoint
      saved = torch.load(str(resume_path), map_location="cpu", weights_only=False)
      spec = policy_config_from_checkpoint(saved)
      for key in ("num_actor_obs", "num_critic_obs", "num_actions"):
        spec.pop(key)
      runner_config["policy"] = spec
      runner_config["empirical_normalization"] = "obs_norm_state_dict" in saved
      runner_config["symmetry_cfg"] = None
      # Inference needs no expert transition pool or discriminator updates.
      runner_config["amp_preload_transitions"] = False
      del saved
    runner = runner_cls(env, runner_config, device=device)
    runner.load(str(resume_path), load_optimizer=False)
    policy = runner.get_inference_policy(device=device)

    if cfg.export_onnx:
      safe_task_name = task_id.replace("/", "_").replace(":", "_")
      checkpoint_stem = resume_path.stem if resume_path is not None else "policy"
      export_root = log_dir if log_dir is not None else Path("logs")
      onnx_path = (export_root / "export" / f"{safe_task_name}_{checkpoint_stem}.onnx").resolve()
      try:
        export_runner_policy_to_onnx(runner, onnx_path)
        print(f"[INFO]: Exported ONNX policy to: {onnx_path}")
      except Exception as exc:
        print(f"[WARN]: Failed to export ONNX policy: {exc}")
  if DUMMY_MODE and cfg.export_onnx:
    print("[WARN]: ONNX export is only available for trained agents.")

  # Handle "auto" viewer selection.
  if cfg.viewer == "auto":
    has_display = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    resolved_viewer = "native" if has_display else "viser"
    del has_display
  else:
    resolved_viewer = cfg.viewer

  if resolved_viewer == "native":
    _GamepadNativeMujocoViewer(env, policy, cfg).run()
  elif resolved_viewer == "viser":
    ViserPlayViewer(env, policy).run()
  else:
    raise RuntimeError(f"Unsupported viewer backend: {resolved_viewer}")

  env.close()


def main():
  # Parse first argument to choose the task.
  # Import tasks to populate the registry.
  import mjlab.tasks  # noqa: F401
  import src.tasks

  all_tasks = list_tasks()
  chosen_task, remaining_args = tyro.cli(
    tyro.extras.literal_type_from_choices(all_tasks),
    add_help=False,
    return_unknown_args=True,
    config=mjlab.TYRO_FLAGS,
  )

  # Parse the rest of the arguments + allow overriding env_cfg and agent_cfg.
  agent_cfg = load_rl_cfg(chosen_task)

  args = tyro.cli(
    PlayConfig,
    args=remaining_args,
    default=PlayConfig(),
    prog=sys.argv[0] + f" {chosen_task}",
    config=mjlab.TYRO_FLAGS,
  )
  del remaining_args, agent_cfg

  run_play(chosen_task, args)


if __name__ == "__main__":
  main()
