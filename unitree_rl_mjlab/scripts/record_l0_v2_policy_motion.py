"""Record an L0_V2 policy rollout as a reusable motion NPZ."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch


DEFAULT_TASK_ID = "L0_V2-Pure-Mimic"
DEFAULT_MOTION_FILE = (
  "src/assets/motions/l0_v2/"
  "dance1_subject2_feet_ground_best_mjlab_footlock_smooth.npz"
)


@dataclass(frozen=True)
class RecordedMotion:
  fps: float
  root_pos_w: np.ndarray
  root_quat_w: np.ndarray
  root_lin_vel_w: np.ndarray
  root_ang_vel_w: np.ndarray
  joint_pos: np.ndarray
  joint_vel: np.ndarray
  body_pos_w: np.ndarray
  body_quat_w: np.ndarray
  body_lin_vel_w: np.ndarray
  body_ang_vel_w: np.ndarray
  joint_names: tuple[str, ...]
  body_names: tuple[str, ...]


def root_state_from_components(
  root_pos_w: np.ndarray,
  root_quat_w: np.ndarray,
  root_lin_vel_w: np.ndarray,
  root_ang_vel_w: np.ndarray,
) -> np.ndarray:
  return np.concatenate(
    [root_pos_w, root_quat_w, root_lin_vel_w, root_ang_vel_w],
    axis=-1,
  ).astype(np.float32)


def qpos_from_root_and_joints(
  root_pos_w: np.ndarray,
  root_quat_w: np.ndarray,
  joint_pos: np.ndarray,
) -> np.ndarray:
  return np.concatenate([root_pos_w, root_quat_w, joint_pos], axis=-1).astype(
    np.float32
  )


def _validate_motion_array(name: str, array: np.ndarray) -> None:
  if not np.all(np.isfinite(array)):
    bad = np.argwhere(~np.isfinite(array))[0]
    raise ValueError(f"{name} contains non-finite value at index {bad.tolist()}")


def save_recorded_motion_npz(out_file: Path, motion: RecordedMotion) -> None:
  out_file = out_file.expanduser().resolve()
  out_file.parent.mkdir(parents=True, exist_ok=True)

  root_state_w = root_state_from_components(
    motion.root_pos_w,
    motion.root_quat_w,
    motion.root_lin_vel_w,
    motion.root_ang_vel_w,
  )
  qpos = qpos_from_root_and_joints(
    motion.root_pos_w,
    motion.root_quat_w,
    motion.joint_pos,
  )

  arrays = {
    "root_pos_w": motion.root_pos_w,
    "root_quat_w": motion.root_quat_w,
    "root_lin_vel_w": motion.root_lin_vel_w,
    "root_ang_vel_w": motion.root_ang_vel_w,
    "root_state_w": root_state_w,
    "qpos": qpos,
    "joint_pos": motion.joint_pos,
    "joint_vel": motion.joint_vel,
    "dof_pos": motion.joint_pos,
    "dof_vel": motion.joint_vel,
    "body_pos_w": motion.body_pos_w,
    "body_quat_w": motion.body_quat_w,
    "body_lin_vel_w": motion.body_lin_vel_w,
    "body_ang_vel_w": motion.body_ang_vel_w,
  }
  for name, array in arrays.items():
    _validate_motion_array(name, array)

  np.savez(
    out_file,
    fps=np.array([motion.fps], dtype=np.float64),
    **{name: array.astype(np.float32) for name, array in arrays.items()},
    joint_names=np.array(motion.joint_names),
    body_names=np.array(motion.body_names),
    quat_format=np.array(["wxyz"]),
    joint_order=np.array(["l0_v2_xml"]),
    body_order=np.array(["l0_v2_xml"]),
  )


def _repo_root() -> Path:
  return Path(__file__).resolve().parents[1]


def _resolve_path(path_like: str) -> Path:
  path = Path(path_like).expanduser()
  if path.is_absolute():
    return path.resolve()
  return (_repo_root() / path).resolve()


def _fps_from_motion_file(motion_file: Path) -> float:
  with np.load(motion_file) as data:
    if "fps" not in data.files:
      return 50.0
    fps = np.asarray(data["fps"], dtype=np.float64).reshape(-1)
  if fps.size != 1 or not np.isfinite(fps[0]) or fps[0] <= 0:
    raise ValueError(f"Invalid fps in {motion_file}: {fps!r}")
  return float(fps[0])


def _default_steps_from_motion_file(motion_file: Path) -> int:
  with np.load(motion_file) as data:
    if "joint_pos" not in data.files:
      raise KeyError(f"{motion_file} has no joint_pos key")
    steps = int(data["joint_pos"].shape[0])
  if steps < 2:
    raise ValueError(f"Need at least 2 motion frames to record, got {steps}")
  return steps


def _to_numpy(tensor: torch.Tensor, env_index: int) -> np.ndarray:
  return tensor[env_index].detach().cpu().numpy().astype(np.float32).copy()


def _capture_frame(robot, env_index: int) -> dict[str, np.ndarray]:
  return {
    "root_pos_w": _to_numpy(robot.data.root_link_pos_w, env_index),
    "root_quat_w": _to_numpy(robot.data.root_link_quat_w, env_index),
    "root_lin_vel_w": _to_numpy(robot.data.root_link_lin_vel_w, env_index),
    "root_ang_vel_w": _to_numpy(robot.data.root_link_ang_vel_w, env_index),
    "joint_pos": _to_numpy(robot.data.joint_pos, env_index),
    "joint_vel": _to_numpy(robot.data.joint_vel, env_index),
    "body_pos_w": _to_numpy(robot.data.body_link_pos_w, env_index),
    "body_quat_w": _to_numpy(robot.data.body_link_quat_w, env_index),
    "body_lin_vel_w": _to_numpy(robot.data.body_link_lin_vel_w, env_index),
    "body_ang_vel_w": _to_numpy(robot.data.body_link_ang_vel_w, env_index),
  }


def _stack_frames(frames: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
  if not frames:
    raise ValueError("No frames recorded")
  return {
    name: np.stack([frame[name] for frame in frames], axis=0).astype(np.float32)
    for name in frames[0]
  }


def configure_record_env(args: argparse.Namespace):
  import mjlab.tasks  # noqa: F401
  import src.tasks  # noqa: F401
  from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

  env_cfg = load_env_cfg(args.task_id, play=True)
  agent_cfg = load_rl_cfg(args.task_id)
  env_cfg.scene.num_envs = args.num_envs
  env_cfg.terminations = {}
  if args.disable_events:
    env_cfg.events = {}
  else:
    env_cfg.events.pop("push_robot", None)

  if "actor" in env_cfg.observations:
    env_cfg.observations["actor"].enable_corruption = False

  motion_cmd = env_cfg.commands["motion"]
  motion_cmd.motion_file = str(args.motion_file)
  motion_cmd.sampling_mode = "start"
  motion_cmd.pose_range = {}
  motion_cmd.velocity_range = {}
  if hasattr(motion_cmd, "joint_position_range"):
    motion_cmd.joint_position_range = (0.0, 0.0)

  return env_cfg, agent_cfg


def load_policy(task_id: str, wrapped_env, agent_cfg, checkpoint_file: Path, device: str):
  import src.tasks  # noqa: F401
  from mjlab.rl import MjlabOnPolicyRunner
  from mjlab.tasks.registry import load_runner_cls

  runner_cls = load_runner_cls(task_id) or MjlabOnPolicyRunner
  runner = runner_cls(wrapped_env, asdict(agent_cfg), device=device)
  runner.load(
    str(checkpoint_file),
    load_cfg={"actor": True},
    strict=True,
    map_location=device,
  )
  return runner.get_inference_policy(device=device)


def record_policy_motion(args: argparse.Namespace) -> RecordedMotion:
  import os

  os.environ.setdefault("MUJOCO_GL", "egl")
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import RslRlVecEnvWrapper
  from mjlab.utils.torch import configure_torch_backends

  configure_torch_backends()
  torch.manual_seed(args.seed)

  env_cfg, agent_cfg = configure_record_env(args)
  env = ManagerBasedRlEnv(cfg=env_cfg, device=args.device, render_mode=None)
  wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
  policy = load_policy(args.task_id, wrapped, agent_cfg, args.checkpoint_file, args.device)

  if not 0 <= args.record_env_index < wrapped.num_envs:
    raise IndexError(
      f"--record-env-index {args.record_env_index} out of range for "
      f"{wrapped.num_envs} envs"
    )

  robot = wrapped.unwrapped.scene["robot"]
  obs = wrapped.get_observations()
  frames = [_capture_frame(robot, args.record_env_index)]

  with torch.inference_mode():
    for _ in range(args.steps - 1):
      action = policy(obs)
      obs, _reward, _done, _extras = wrapped.step(action)
      frames.append(_capture_frame(robot, args.record_env_index))

  stacked = _stack_frames(frames)
  wrapped.close()
  return RecordedMotion(
    fps=args.fps,
    root_pos_w=stacked["root_pos_w"],
    root_quat_w=stacked["root_quat_w"],
    root_lin_vel_w=stacked["root_lin_vel_w"],
    root_ang_vel_w=stacked["root_ang_vel_w"],
    joint_pos=stacked["joint_pos"],
    joint_vel=stacked["joint_vel"],
    body_pos_w=stacked["body_pos_w"],
    body_quat_w=stacked["body_quat_w"],
    body_lin_vel_w=stacked["body_lin_vel_w"],
    body_ang_vel_w=stacked["body_ang_vel_w"],
    joint_names=tuple(robot.joint_names),
    body_names=tuple(robot.body_names),
  )


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(
    description="Record an L0_V2 policy rollout as a reusable motion NPZ."
  )
  parser.add_argument("--task-id", default=DEFAULT_TASK_ID)
  parser.add_argument("--checkpoint-file", required=True)
  parser.add_argument("--motion-file", default=DEFAULT_MOTION_FILE)
  parser.add_argument("--out-file", required=True)
  parser.add_argument("--num-envs", type=int, default=1)
  parser.add_argument("--record-env-index", type=int, default=0)
  parser.add_argument("--steps", type=int, default=None)
  parser.add_argument("--fps", type=float, default=None)
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--seed", type=int, default=42)
  parser.add_argument(
    "--disable-events",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="Disable startup randomization and pushes for clean reference recording.",
  )
  args = parser.parse_args()
  args.motion_file = _resolve_path(args.motion_file)
  args.checkpoint_file = _resolve_path(args.checkpoint_file)
  args.out_file = _resolve_path(args.out_file)
  if args.steps is None:
    args.steps = _default_steps_from_motion_file(args.motion_file)
  if args.steps < 2:
    raise ValueError("--steps must be at least 2")
  if args.fps is None:
    args.fps = _fps_from_motion_file(args.motion_file)
  if not args.checkpoint_file.exists():
    raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint_file}")
  if not args.motion_file.exists():
    raise FileNotFoundError(f"Motion file not found: {args.motion_file}")
  return args


def main() -> None:
  args = parse_args()
  motion = record_policy_motion(args)
  save_recorded_motion_npz(args.out_file, motion)
  print(f"Wrote {args.out_file}")
  print(f"frames={motion.joint_pos.shape[0]} fps={motion.fps:.6g}")
  print(f"duration_s={motion.joint_pos.shape[0] / motion.fps:.6f}")


if __name__ == "__main__":
  main()
