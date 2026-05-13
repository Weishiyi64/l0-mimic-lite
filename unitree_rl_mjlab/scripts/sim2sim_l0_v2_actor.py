"""MuJoCo sim2sim evaluator for pure L0_V2 actor ONNX policies.

Usage examples:
  # 78d actor policy with external motion reference
  python scripts/sim2sim_l0_v2_actor.py \
    --policy-path logs/l0_v2_exports/.../policy.onnx \
    --motion-file src/assets/motions/l0_v2/dance1_subject2_feet_ground_best_mjlab_footlock_smooth.npz \
    --viewer

  # Recovery-state init with recording
  python scripts/sim2sim_l0_v2_actor.py \
    --policy-path logs/l0_v2_exports/.../policy.onnx \
    --motion-file src/assets/motions/l0_v2/dance1_subject2_feet_ground_best_mjlab_footlock_smooth.npz \
    --init-mode recovery_state --record
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import imageio
import mujoco
import mujoco.viewer
import numpy as np
import onnx


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_XML = Path("src/assets/robots/l0_v2/xmls/l0_v2_sim2sim.xml")
DEFAULT_LOG_ROOT = Path("logs/l0_v2_exports")
DEFAULT_OUT_ROOT = Path("logs/l0_v2_mujoco_eval")
DEFAULT_RECOVERY_FILE = Path("src/assets/motions/l0_v2/robot_init_states_8192.pth")
DEFAULT_MOTION_FILE = Path(
  "src/assets/motions/l0_v2/dance1_subject2_feet_ground_best_mjlab_footlock_smooth.npz"
)

SIM_DT = 0.005
CONTROL_DEC = 4
CONTROL_DT = SIM_DT * CONTROL_DEC
NUM_ACTIONS = 21
GHOST_RGBA = np.array([0.3, 0.7, 1.0, 0.5], dtype=np.float32)
ANCHOR_BODY_NAME = "base_link"
REQUIRED_METADATA_KEYS = (
  "joint_names",
  "observation_names",
  "default_joint_pos",
  "joint_stiffness",
  "joint_damping",
  "action_scale",
)

JOINT_NAMES_MJ = [
  "left_hip_pitch_joint",
  "left_hip_roll_joint",
  "left_hip_yaw_joint",
  "left_knee_joint",
  "left_ankle_pitch_joint",
  "left_ankle_roll_joint",
  "right_hip_pitch_joint",
  "right_hip_roll_joint",
  "right_hip_yaw_joint",
  "right_knee_joint",
  "right_ankle_pitch_joint",
  "right_ankle_roll_joint",
  "left_shoulder_pitch_joint",
  "left_shoulder_roll_joint",
  "left_elbow_roll_joint",
  "right_shoulder_pitch_joint",
  "right_shoulder_roll_joint",
  "right_elbow_roll_joint",
  "neck_yaw_joint",
  "neck_pitch_joint",
  "neck_roll_joint",
]

_TORQUE_LIMITS = {
  "hip_pitch": 36.0,
  "hip_roll": 27.0,
  "hip_yaw": 12.5,
  "knee": 36.0,
  "ankle_pitch": 14.0,
  "ankle_roll": 12.0,
  "shoulder_pitch": 5.5,
  "shoulder_roll": 5.5,
  "elbow_roll": 5.5,
  "neck_yaw": 12.0,
  "neck_pitch": 12.0,
  "neck_roll": 12.0,
}

_MOTOR_SPEED_LIMITS_RAD_S = {
  "DM4340P": 3.768,
  "RS00": 32.777,
  "RS05": 51.313,
  "4310P": 25.12,
  "EC2806": 21.666,
  "RS06": 53.407,
}

_JOINT_MOTOR_TYPES = {
  "hip_pitch": "RS06",
  "knee": "RS06",
  "hip_roll": "DM4340P",
  "hip_yaw": "4310P",
  "ankle_pitch": "RS00",
  "ankle_roll": "EC2806",
  "shoulder_pitch": "RS05",
  "shoulder_roll": "RS05",
  "elbow_roll": "RS05",
  "neck_yaw": "EC2806",
  "neck_pitch": "EC2806",
  "neck_roll": "EC2806",
}


@dataclass(frozen=True)
class ObservationLayout:
  names: tuple[str, ...]
  slices: dict[str, slice]
  total_dim: int

  @classmethod
  def from_names(
    cls,
    names: Iterable[str],
    *,
    num_actions: int,
    motion_command_dim: int,
  ) -> "ObservationLayout":
    dims = {
      "command": motion_command_dim,
      "motion_anchor_pos_b": 3,
      "motion_anchor_ori_b": 6,
      "base_lin_vel": 3,
      "base_ang_vel": 3,
      "joint_pos": num_actions,
      "joint_vel": num_actions,
      "actions": num_actions,
    }
    offset = 0
    slices: dict[str, slice] = {}
    names = tuple(names)
    for name in names:
      slices[name] = slice(offset, offset + dims[name])
      offset += dims[name]
    return cls(names=names, slices=slices, total_dim=offset)


@dataclass
class ActorPolicyBundle:
  path: Path
  session: Any
  metadata: dict[str, str]
  obs_dim: int
  joint_names: list[str]
  default_pos: np.ndarray
  stiffness: np.ndarray
  damping: np.ndarray
  action_scale: np.ndarray
  layout: ObservationLayout


@dataclass
class MotionReference:
  path: Path
  joint_names: list[str]
  body_names: list[str]
  joint_pos: np.ndarray
  joint_vel: np.ndarray
  body_pos_w: np.ndarray
  body_quat_w: np.ndarray
  root_pos_w: np.ndarray
  root_quat_w: np.ndarray
  anchor_body_index: int
  time_step_total: int


def resolve_repo_path(path: Path) -> Path:
  return path if path.is_absolute() else ROOT / path


def _float_arr(md: dict[str, str], key: str) -> np.ndarray:
  return np.array([float(x) for x in md[key].split(",")], dtype=np.float32)


def _names_arr(values: np.ndarray) -> list[str]:
  return [str(v) for v in values.tolist()]


def _read_onnx_metadata(path: Path) -> dict[str, str]:
  model = onnx.load(path)
  return {prop.key: prop.value for prop in model.metadata_props}


def _find_metadata_fallback_onnx(policy_path: Path) -> Path | None:
  candidates = sorted(
    path for path in policy_path.parent.glob("*.onnx")
    if path.name != policy_path.name and not path.name.endswith(".data")
  )
  for candidate in candidates:
    metadata = _read_onnx_metadata(candidate)
    if all(key in metadata for key in REQUIRED_METADATA_KEYS):
      return candidate
  return None


def _load_metadata_with_fallback(path: Path) -> dict[str, str]:
  metadata = _read_onnx_metadata(path)
  if all(key in metadata for key in REQUIRED_METADATA_KEYS):
    return metadata

  fallback = _find_metadata_fallback_onnx(path)
  if fallback is not None:
    return _read_onnx_metadata(fallback)

  missing = [key for key in REQUIRED_METADATA_KEYS if key not in metadata]
  raise RuntimeError(
    f"Missing metadata {missing} in {path}. If this is an actor-only policy.onnx, "
    "keep the bundled stage3 ONNX with metadata in the same run directory."
  )


def _isaac_to_mj(v: np.ndarray, j_i: list[str], j_m: list[str]) -> np.ndarray:
  return np.array([v[j_i.index(j)] for j in j_m], dtype=np.float32)


def _mj_to_isaac(v: np.ndarray, j_i: list[str], j_m: list[str]) -> np.ndarray:
  return np.array([v[j_m.index(j)] for j in j_i], dtype=np.float32)


def _qc(q: np.ndarray) -> np.ndarray:
  return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)


def _qm(a: np.ndarray, b: np.ndarray) -> np.ndarray:
  w1, x1, y1, z1 = a
  w2, x2, y2, z2 = b
  return np.array(
    [
      w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
      w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
      w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
      w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ],
    dtype=np.float64,
  )


def _qri(q: np.ndarray, v: np.ndarray) -> np.ndarray:
  qi = _qc(q / max(np.linalg.norm(q), 1e-8))
  vq = np.array([0.0, v[0], v[1], v[2]], dtype=np.float64)
  return _qm(_qm(qi, vq), _qc(qi))[1:]


def _euler(q: np.ndarray) -> tuple[float, float, float]:
  w, x, y, z = q
  return (
    np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)),
    np.arcsin(np.clip(2 * (w * y - z * x), -1, 1)),
    np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)),
  )


def _quat_euler(roll: float, pitch: float, yaw: float) -> np.ndarray:
  cy, sy = np.cos(yaw * 0.5), np.sin(yaw * 0.5)
  cp, sp = np.cos(pitch * 0.5), np.sin(pitch * 0.5)
  cr, sr = np.cos(roll * 0.5), np.sin(roll * 0.5)
  return np.array(
    [
      cr * cp * cy + sr * sp * sy,
      sr * cp * cy - cr * sp * sy,
      cr * sp * cy + sr * cp * sy,
      cr * cp * sy - sr * sp * cy,
    ],
    dtype=np.float64,
  )


def _q6d(q: np.ndarray) -> np.ndarray:
  mat = np.zeros(9, dtype=np.float64)
  mujoco.mju_quat2Mat(mat, q.astype(np.float64))
  return mat.reshape(3, 3)[:, :2].reshape(-1).astype(np.float32)


def _pd(
  target_q: np.ndarray,
  q: np.ndarray,
  kp: np.ndarray,
  target_dq: np.ndarray,
  dq: np.ndarray,
  kd: np.ndarray,
) -> np.ndarray:
  return (target_q - q) * kp + (target_dq - dq) * kd


def _torque_limit_for_joint(name: str) -> float:
  for key, val in _TORQUE_LIMITS.items():
    if key in name:
      return val
  return 25.0


def _motor_velocity_limit_for_joint(name: str) -> float:
  for key, motor_type in _JOINT_MOTOR_TYPES.items():
    if key in name:
      return _MOTOR_SPEED_LIMITS_RAD_S[motor_type]
  return 20.0


def _rate_limit_target_position(
  desired: np.ndarray,
  previous: np.ndarray,
  velocity_limits: np.ndarray,
  dt: float,
) -> np.ndarray:
  max_delta = velocity_limits * dt
  return previous + np.clip(desired - previous, -max_delta, max_delta)


def _sensor(model, data, name: str) -> np.ndarray:
  sensor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, name)
  sensor_start = int(model.sensor_adr[sensor_id])
  sensor_dim = int(model.sensor_dim[sensor_id])
  return data.sensordata[sensor_start : sensor_start + sensor_dim].copy()


def find_actor_policy_onnx(run_dir: Path) -> Path:
  policy_path = run_dir / "policy.onnx"
  if not policy_path.exists():
    raise FileNotFoundError(f"No actor policy.onnx in {run_dir}")
  return policy_path


def _find_latest_actor_policy_onnx(root: Path) -> Path:
  run_dirs = [p for p in root.iterdir() if p.is_dir()] if root.exists() else []
  candidates: list[Path] = []
  for run_dir in run_dirs:
    try:
      candidates.append(find_actor_policy_onnx(run_dir))
    except FileNotFoundError:
      pass
  if not candidates:
    raise FileNotFoundError(f"No actor policy.onnx under {root}")
  return max(candidates, key=lambda p: p.stat().st_mtime)


def load_actor_policy(path: Path) -> ActorPolicyBundle:
  import onnxruntime

  md = _load_metadata_with_fallback(path)

  session = onnxruntime.InferenceSession(str(path))
  input_names = {inp.name for inp in session.get_inputs()}
  output_names = {out.name for out in session.get_outputs()}
  if "obs" not in input_names:
    raise RuntimeError(f"Missing input 'obs' in {path}")
  if "actions" not in output_names:
    raise RuntimeError(f"Missing output 'actions' in {path}")
  if "time_step" in input_names:
    raise RuntimeError(
      f"{path} looks like a bundled motion policy. Use scripts/sim2sim_l0_v2.py instead."
    )

  obs_dim = int(next(inp for inp in session.get_inputs() if inp.name == "obs").shape[-1])
  joint_names = md["joint_names"].split(",")
  layout = ObservationLayout.from_names(
    md["observation_names"].split(","),
    num_actions=len(joint_names),
    motion_command_dim=len(joint_names) * 2,
  )

  return ActorPolicyBundle(
    path=path,
    session=session,
    metadata=md,
    obs_dim=obs_dim,
    joint_names=joint_names,
    default_pos=_float_arr(md, "default_joint_pos"),
    stiffness=_float_arr(md, "joint_stiffness"),
    damping=_float_arr(md, "joint_damping"),
    action_scale=_float_arr(md, "action_scale"),
    layout=layout,
  )


def load_motion_reference(
  path: Path,
  *,
  target_joint_names: list[str],
  anchor_body_name: str = ANCHOR_BODY_NAME,
) -> MotionReference:
  data = np.load(path)
  required = ("joint_pos", "joint_vel", "body_pos_w", "body_quat_w", "joint_names", "body_names")
  for key in required:
    if key not in data:
      raise RuntimeError(f"Motion file missing key '{key}': {path}")

  source_joint_names = _names_arr(data["joint_names"])
  body_names = _names_arr(data["body_names"])
  try:
    joint_indexes = [source_joint_names.index(name) for name in target_joint_names]
  except ValueError as exc:
    raise RuntimeError("Motion joint order does not match policy joint names") from exc
  try:
    anchor_body_index = body_names.index(anchor_body_name)
  except ValueError as exc:
    raise RuntimeError(f"Anchor body {anchor_body_name} not found in motion file") from exc

  joint_pos = np.asarray(data["joint_pos"], dtype=np.float32)[:, joint_indexes]
  joint_vel = np.asarray(data["joint_vel"], dtype=np.float32)[:, joint_indexes]
  body_pos_w = np.asarray(data["body_pos_w"], dtype=np.float32)
  body_quat_w = np.asarray(data["body_quat_w"], dtype=np.float32)

  if "root_pos_w" in data and "root_quat_w" in data:
    root_pos_w = np.asarray(data["root_pos_w"], dtype=np.float32)
    root_quat_w = np.asarray(data["root_quat_w"], dtype=np.float32)
  else:
    root_pos_w = body_pos_w[:, anchor_body_index]
    root_quat_w = body_quat_w[:, anchor_body_index]

  return MotionReference(
    path=path,
    joint_names=target_joint_names,
    body_names=body_names,
    joint_pos=joint_pos,
    joint_vel=joint_vel,
    body_pos_w=body_pos_w,
    body_quat_w=body_quat_w,
    root_pos_w=root_pos_w,
    root_quat_w=root_quat_w,
    anchor_body_index=anchor_body_index,
    time_step_total=joint_pos.shape[0],
  )


def build_policy_observation(
  *,
  layout: ObservationLayout,
  ref_joint_pos: np.ndarray,
  ref_joint_vel: np.ndarray,
  motion_anchor_pos_b: np.ndarray,
  motion_anchor_ori_b: np.ndarray,
  base_lin_vel: np.ndarray,
  base_ang_vel: np.ndarray,
  joint_pos: np.ndarray,
  default_joint_pos: np.ndarray,
  joint_vel: np.ndarray,
  previous_action: np.ndarray,
) -> np.ndarray:
  obs = np.zeros(layout.total_dim, dtype=np.float32)
  values = {
    "command": np.concatenate([ref_joint_pos, ref_joint_vel]).astype(np.float32),
    "motion_anchor_pos_b": motion_anchor_pos_b.astype(np.float32),
    "motion_anchor_ori_b": motion_anchor_ori_b.astype(np.float32),
    "base_lin_vel": base_lin_vel.astype(np.float32),
    "base_ang_vel": base_ang_vel.astype(np.float32),
    "joint_pos": (joint_pos - default_joint_pos).astype(np.float32),
    "joint_vel": joint_vel.astype(np.float32),
    "actions": previous_action.astype(np.float32),
  }
  for name in layout.names:
    obs[layout.slices[name]] = values[name]
  return obs


def _init_from_motion(
  root_pos: np.ndarray,
  root_quat: np.ndarray,
  rng: np.random.Generator,
  noise_pos: float,
  noise: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  _, _, yaw = _euler(root_quat)
  rpy = rng.uniform(-noise, noise, 3)
  rpy[2] += yaw
  return (
    root_pos + rng.uniform(-noise_pos, noise_pos, 3),
    _quat_euler(*rpy),
    rng.uniform(-noise, noise, NUM_ACTIONS),
  )


def _load_recovery(file: Path, rng: np.random.Generator, state_id: int | None = None):
  import torch

  data = torch.load(file, map_location="cpu")
  root_states = data["robot_root_states_xyzw"].numpy().astype(np.float64)
  dof_pos = data["dof_pos"].numpy().astype(np.float64)
  if state_id is not None:
    if state_id < 0 or state_id >= root_states.shape[0]:
      raise ValueError(f"state_id {state_id} out of range [0, {root_states.shape[0] - 1}]")
  else:
    state_id = int(rng.integers(0, root_states.shape[0]))
  return state_id, root_states[state_id], dof_pos[state_id]


def run(args) -> None:
  policy_path = resolve_repo_path(args.policy_path) if args.policy_path else (
    find_actor_policy_onnx(resolve_repo_path(args.run_dir)) if args.run_dir else
    _find_latest_actor_policy_onnx(resolve_repo_path(args.log_root))
  )
  motion_path = resolve_repo_path(args.motion_file)
  xml_path = resolve_repo_path(args.xml_path)
  if not xml_path.exists():
    raise FileNotFoundError(f"MJCF not found: {xml_path}")
  if not motion_path.exists():
    raise FileNotFoundError(f"Motion file not found: {motion_path}")

  policy = load_actor_policy(policy_path)
  motion = load_motion_reference(motion_path, target_joint_names=policy.joint_names)
  if sorted(policy.joint_names) != sorted(JOINT_NAMES_MJ):
    raise RuntimeError("ONNX joint names do not match MJCF")

  model = mujoco.MjModel.from_xml_path(str(xml_path))
  data = mujoco.MjData(model)
  model.opt.timestep = SIM_DT
  base_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, ANCHOR_BODY_NAME)

  rng = np.random.default_rng(args.seed)
  start = min(max(0, args.start_step), motion.time_step_total - 1)
  ref_root_pos0 = motion.root_pos_w[start].astype(np.float64)
  ref_root_quat0 = motion.root_quat_w[start].astype(np.float64)
  ref_joint_pos0 = motion.joint_pos[start].astype(np.float32)

  recovery_state_id = None
  if args.init_mode == "recovery_state":
    recovery_state_id, root_state, dof_pos = _load_recovery(
      resolve_repo_path(args.recovery_init_file),
      rng,
      args.recovery_state_id,
    )
    dof_pos_mj = _isaac_to_mj(dof_pos.astype(np.float32), policy.joint_names, JOINT_NAMES_MJ)
    root_pos = root_state[:3].copy()
    root_pos[:2] = ref_root_pos0[:2]
    data.qpos[:] = np.concatenate([root_pos, root_state[3:7], dof_pos_mj])
    data.qvel[:] = np.concatenate([root_state[7:13], np.zeros(NUM_ACTIONS)])
  else:
    init_pos, init_quat, init_joint_noise = _init_from_motion(
      ref_root_pos0,
      ref_root_quat0,
      rng,
      args.noise_pos,
      args.noise,
    )
    data.qpos[:] = np.concatenate([
      init_pos,
      init_quat,
      _isaac_to_mj(ref_joint_pos0, policy.joint_names, JOINT_NAMES_MJ) + init_joint_noise,
    ])
    data.qvel[:] = 0.0
  mujoco.mj_forward(model, data)

  default_pos_mj = _isaac_to_mj(policy.default_pos, policy.joint_names, JOINT_NAMES_MJ)
  kp = _isaac_to_mj(policy.stiffness, policy.joint_names, JOINT_NAMES_MJ)
  kd = _isaac_to_mj(policy.damping, policy.joint_names, JOINT_NAMES_MJ)
  torque_limits = np.array([_torque_limit_for_joint(name) for name in JOINT_NAMES_MJ], dtype=np.float64)
  motor_velocity_limits = np.array(
    [_motor_velocity_limit_for_joint(name) for name in JOINT_NAMES_MJ],
    dtype=np.float64,
  )

  max_steps = int(args.duration_s / CONTROL_DT) if args.duration_s else args.max_steps
  max_steps = max(1, max_steps)

  out_root = resolve_repo_path(args.out_root)
  run_name = policy_path.parent.name
  video_path = resolve_repo_path(args.video_path) if args.video_path else (
    out_root / run_name / f"{datetime.now():%Y-%m-%d_%H-%M-%S}_sim2sim_actor.mp4"
  )

  renderer = writer = render_camera = None
  if args.record:
    video_path.parent.mkdir(parents=True, exist_ok=True)
    renderer = mujoco.Renderer(model, args.height, args.width)
    writer = imageio.get_writer(video_path, fps=args.fps, codec="libx264", quality=8)
    render_camera = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(render_camera)

  ghost_data = ghost_opt = ghost_pert = None
  if args.show_ghost or args.record:
    ghost_data = mujoco.MjData(model)
    ghost_data.qpos[:] = np.concatenate([
      ref_root_pos0,
      ref_root_quat0,
      _isaac_to_mj(ref_joint_pos0, policy.joint_names, JOINT_NAMES_MJ),
    ])
    mujoco.mj_forward(model, ghost_data)
    ghost_opt = mujoco.MjvOption()
    ghost_pert = mujoco.MjvPerturb()

  target_joint_pos_mj = data.qpos[7:].copy()
  previous_action = np.zeros(NUM_ACTIONS, dtype=np.float32)
  zero_joint_vel = np.zeros(NUM_ACTIONS, dtype=np.float64)

  viewer_ctx = mujoco.viewer.launch_passive(model, data) if args.viewer else None
  viewer = viewer_ctx.__enter__() if viewer_ctx else None

  print(f"init_mode={args.init_mode}  pol={policy_path.name}")
  print(f"motion_file={motion_path.name}  obs_dim={policy.obs_dim}")
  if recovery_state_id is not None:
    print(f"  recovery_state_id={recovery_state_id}")

  try:
    for step in range(max_steps):
      motion_step = min(start + step, motion.time_step_total - 1)
      loop_start_time = time.time()
      for _ in range(CONTROL_DEC):
        torque = _pd(target_joint_pos_mj, data.qpos[7:], kp, zero_joint_vel, data.qvel[6:], kd)
        data.ctrl[:] = np.clip(torque, -torque_limits, torque_limits)
        mujoco.mj_step(model, data)

      ref_joint_pos = motion.joint_pos[motion_step].astype(np.float32)
      ref_joint_vel = motion.joint_vel[motion_step].astype(np.float32)
      ref_root_pos = motion.root_pos_w[motion_step].astype(np.float32)
      ref_root_quat = motion.root_quat_w[motion_step].astype(np.float32)
      ref_anchor_pos = motion.body_pos_w[motion_step, motion.anchor_body_index].astype(np.float32)
      ref_anchor_quat = motion.body_quat_w[motion_step, motion.anchor_body_index].astype(np.float32)

      robot_root_pos = data.xpos[base_body_id].copy()
      robot_root_quat = data.xquat[base_body_id].copy()
      anchor_pos_b = _qri(robot_root_quat, ref_anchor_pos - robot_root_pos)
      anchor_ori_b = _q6d(_qm(_qc(robot_root_quat), ref_anchor_quat))
      base_lin_vel = _sensor(model, data, "imu_lin_vel")
      base_ang_vel = _sensor(model, data, "imu_ang_vel")
      joint_pos_i = _mj_to_isaac(data.qpos[7:], policy.joint_names, JOINT_NAMES_MJ)
      joint_vel_i = _mj_to_isaac(data.qvel[6:], policy.joint_names, JOINT_NAMES_MJ)

      obs = build_policy_observation(
        layout=policy.layout,
        ref_joint_pos=ref_joint_pos,
        ref_joint_vel=ref_joint_vel,
        motion_anchor_pos_b=anchor_pos_b,
        motion_anchor_ori_b=anchor_ori_b,
        base_lin_vel=base_lin_vel,
        base_ang_vel=base_ang_vel,
        joint_pos=joint_pos_i,
        default_joint_pos=policy.default_pos,
        joint_vel=joint_vel_i,
        previous_action=previous_action,
      )

      previous_action = policy.session.run(
        ["actions"],
        {"obs": obs.reshape(1, -1).astype(np.float32)},
      )[0].reshape(-1).astype(np.float32)
      desired_target_joint_pos_mj = _isaac_to_mj(
        previous_action * policy.action_scale + policy.default_pos,
        policy.joint_names,
        JOINT_NAMES_MJ,
      )
      target_joint_pos_mj = _rate_limit_target_position(
        desired_target_joint_pos_mj,
        target_joint_pos_mj,
        motor_velocity_limits,
        CONTROL_DT,
      )

      if ghost_data is not None:
        ghost_data.qpos[:3] = ref_root_pos
        ghost_data.qpos[3:7] = ref_root_quat
        ghost_data.qpos[7:7 + NUM_ACTIONS] = _isaac_to_mj(
          ref_joint_pos,
          policy.joint_names,
          JOINT_NAMES_MJ,
        )
        mujoco.mj_forward(model, ghost_data)

      if viewer:
        viewer.cam.lookat[:] = robot_root_pos
        if ghost_data is not None and hasattr(viewer, "user_scn"):
          viewer.user_scn.ngeom = 0
          mujoco.mjv_addGeoms(
            model,
            ghost_data,
            ghost_opt,
            ghost_pert,
            mujoco.mjtCatBit.mjCAT_DYNAMIC.value,
            viewer.user_scn,
          )
          for geom_index in range(viewer.user_scn.ngeom):
            viewer.user_scn.geoms[geom_index].rgba[:] = GHOST_RGBA
        viewer.sync()
        if not viewer.is_running():
          break
        time.sleep(max(0.0, CONTROL_DT - (time.time() - loop_start_time)))

      if writer and renderer and render_camera:
        render_camera.lookat[:] = robot_root_pos
        render_camera.distance = 2.0
        render_camera.azimuth = -45
        render_camera.elevation = -15
        renderer.update_scene(data, camera=render_camera)
        scene = renderer.scene
        ghost_start = scene.ngeom
        if ghost_data is not None:
          mujoco.mjv_addGeoms(
            model,
            ghost_data,
            ghost_opt,
            ghost_pert,
            mujoco.mjtCatBit.mjCAT_DYNAMIC,
            scene,
          )
          for geom_index in range(ghost_start, scene.ngeom):
            scene.geoms[geom_index].rgba[:] = GHOST_RGBA
        writer.append_data(renderer.render())
        scene.ngeom = ghost_start

      if step % 50 == 0:
        print(f"  step {step:4d}  root_z={robot_root_pos[2]:.3f}")
  finally:
    if viewer_ctx:
      viewer_ctx.__exit__(None, None, None)
    if writer:
      writer.close()
    if renderer:
      renderer.close()

  if args.record:
    print(f"Video saved: {video_path}")


def create_arg_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser("MuJoCo sim2sim for L0_V2 actor-only ONNX policies")
  parser.add_argument("--policy-path", type=Path)
  parser.add_argument("--run-dir", type=Path)
  parser.add_argument("--log-root", type=Path, default=DEFAULT_LOG_ROOT)
  parser.add_argument("--motion-file", type=Path, default=DEFAULT_MOTION_FILE)
  parser.add_argument("--xml-path", type=Path, default=DEFAULT_XML)
  parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
  parser.add_argument("--video-path", type=Path)
  parser.add_argument("--max-steps", type=int, default=1500)
  parser.add_argument("--duration-s", type=float)
  parser.add_argument("--start-step", type=int, default=0)
  parser.add_argument("--viewer", action="store_true")
  parser.add_argument("--record", action="store_true")
  parser.add_argument("--width", type=int, default=1280)
  parser.add_argument("--height", type=int, default=720)
  parser.add_argument("--fps", type=int, default=50)
  parser.add_argument("--seed", type=int, default=41)
  parser.add_argument(
    "--init-mode",
    choices=("motion_start", "recovery_state"),
    default="motion_start",
  )
  parser.add_argument("--recovery-init-file", type=Path, default=DEFAULT_RECOVERY_FILE)
  parser.add_argument("--recovery-state-id", type=int)
  parser.add_argument("--show-ghost", action="store_true")
  parser.add_argument("--noise-pos", type=float, default=0.05)
  parser.add_argument("--noise", type=float, default=0.1)
  return parser


def main() -> None:
  try:
    run(create_arg_parser().parse_args())
  except RuntimeError as exc:
    print(f"ERROR: {exc}", file=sys.stderr)
    raise SystemExit(1) from exc


if __name__ == "__main__":
  main()
