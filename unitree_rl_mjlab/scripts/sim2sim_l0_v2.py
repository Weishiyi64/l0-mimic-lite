"""MuJoCo sim2sim evaluator for L0_V2 ONNX policies.

Usage examples:
  # Interactive viewer
  python scripts/sim2sim_l0_v2.py \\
    --policy-path logs/rsl_rl/l0_v2_tracking/.../exported.onnx \\
    --viewer

  # Recovery state init with recording
  python scripts/sim2sim_l0_v2.py \\
    --policy-path logs/rsl_rl/l0_v2_tracking/.../exported.onnx \\
    --init-mode recovery_state --record
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import imageio
import mujoco
import mujoco.viewer
import numpy as np
import onnx

# ── Paths ────────────────────────────────────────────────────────────────────

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_XML = Path("src/assets/robots/l0_v2/xmls/l0_v2_sim2sim.xml")
DEFAULT_LOG_ROOT = Path("logs/rsl_rl/l0_v2_tracking")
DEFAULT_OUT_ROOT = Path("logs/l0_v2_mujoco_eval")
DEFAULT_RECOVERY_FILE = Path("src/assets/motions/l0_v2/robot_init_states_8192.pth")

# ── Simulation constants ─────────────────────────────────────────────────────

SIM_DT = 0.005
CONTROL_DEC = 4
CONTROL_DT = SIM_DT * CONTROL_DEC
NUM_ACTIONS = 21
GHOST_RGBA = np.array([0.3, 0.7, 1.0, 0.5], dtype=np.float32)
COM_RGBA = np.array([1.0, 0.1, 0.05, 0.95], dtype=np.float32)
SUPPORT_RGBA = np.array([0.1, 1.0, 0.2, 0.9], dtype=np.float32)
SUPPORT_POINT_RGBA = np.array([0.2, 1.0, 0.35, 0.8], dtype=np.float32)
FOOT_CENTER_RGBA = np.array([1.0, 0.85, 0.05, 0.9], dtype=np.float32)
FOOT_CENTER_POINT_RGBA = np.array([1.0, 0.95, 0.25, 0.9], dtype=np.float32)
OVERLAY_Z = 0.012
TRAINING_INIT_ROOT_POS_NOISE = np.array([0.05, 0.05, 0.01], dtype=np.float64)
TRAINING_INIT_ROOT_RPY_NOISE = np.array([0.1, 0.1, 0.2], dtype=np.float64)
TRAINING_INIT_ROOT_LIN_VEL_NOISE = np.array([0.5, 0.5, 0.2], dtype=np.float64)
TRAINING_INIT_ROOT_ANG_VEL_NOISE = np.array([0.52, 0.52, 0.78], dtype=np.float64)
TRAINING_INIT_JOINT_NOISE = 0.1
SIM2REAL_BASE_COM_RANGE = np.array(
    [(-0.05, 0.025), (-0.05, 0.05), (-0.05, 0.05)], dtype=np.float64)
SIM2REAL_BASE_MASS_SCALE_RANGE = (0.8, 1.2)
SIM2REAL_ENCODER_BIAS_RANGE = (-0.01, 0.01)
SIM2REAL_FOOT_FRICTION_RANGE = (0.3, 1.2)
SIM2REAL_PD_GAIN_RANGE = (0.95, 1.05)
SIM2REAL_DELAY_LAG_RANGE = (0, 5)
SIM2REAL_TN_TORQUE_SCALE_RANGE = (0.95, 1.05)
MIMIC_WO_LEG_PD_GAIN_RANGE = (0.8, 1.2)
MIMIC_WO_LEG_DELAY_LAG_RANGE = (0, 8)
MIMIC_WO_LEG_ENCODER_BIAS_RANGE = (-0.05, 0.05)
MIMIC_WO_LEG_TN_TORQUE_SCALE_RANGE = (0.8, 1.0)
MIMIC_WO_LEG_JOINT_FRICTION_RANGE = (0.01, 0.3)
MIMIC_WO_LEG_ARMATURE_RANGE = (0.8, 1.2)
LEG_JOINT_PATTERNS = (
    r".*_hip_pitch_joint",
    r".*_hip_roll_joint",
    r".*_hip_yaw_joint",
    r".*_knee_joint",
    r".*_ankle_pitch_joint",
    r".*_ankle_roll_joint",
)

JOINT_NAMES_MJ = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_elbow_roll_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_elbow_roll_joint",
    "neck_yaw_joint", "neck_pitch_joint", "neck_roll_joint",
]

# ── Observation layout ───────────────────────────────────────────────────────

@dataclass(frozen=True)
class ObsLayout:
    names: tuple[str, ...]
    slices: dict[str, slice]
    dim: int

    @classmethod
    def from_names(cls, names: Iterable[str], *, num_actions: int,
                   mc_dim: int) -> "ObsLayout":
        dims = {
            "command": mc_dim, "motion_anchor_pos_b": 3,
            "motion_anchor_ori_b": 6, "base_lin_vel": 3,
            "base_ang_vel": 3, "joint_pos": num_actions,
            "joint_vel": num_actions, "actions": num_actions,
        }
        off, sl = 0, {}
        names = tuple(names)
        for n in names:
            sl[n] = slice(off, off + dims[n])
            off += dims[n]
        return cls(names=names, slices=sl, dim=off)

# ── Policy bundle ────────────────────────────────────────────────────────────

@dataclass
class PolicyBundle:
    path: Path
    session: Any
    motion_path: Path | None
    motion_session: Any | None
    metadata: dict[str, str]
    obs_dim: int
    joint_names: list[str]
    default_pos: np.ndarray
    stiffness: np.ndarray
    damping: np.ndarray
    action_scale: np.ndarray
    layout: ObsLayout

@dataclass
class HeatmapLogs:
    torques: np.ndarray
    velocities: np.ndarray

@dataclass
class DomainRandomization:
    base_com_offset: np.ndarray
    base_mass_scale: float
    foot_friction: float
    encoder_bias_isaac: np.ndarray
    kp_scale_mj: np.ndarray
    kd_scale_mj: np.ndarray
    actuator_lag_steps_mj: np.ndarray
    tn_torque_scale_mj: np.ndarray
    leg_joint_friction: np.ndarray
    leg_joint_armature_scale: np.ndarray

@dataclass(frozen=True)
class OnnxPaths:
    policy_path: Path
    motion_path: Path | None = None

# ── Helpers ──────────────────────────────────────────────────────────────────

def _resolve(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path

def _float_arr(md: dict, key: str) -> np.ndarray:
    return np.array([float(x) for x in md[key].split(",")], dtype=np.float32)

def _isaac_to_mj(v: np.ndarray, j_i: list[str], j_m: list[str]) -> np.ndarray:
    return np.array([v[j_i.index(j)] for j in j_m], dtype=np.float32)

def _mj_to_isaac(v: np.ndarray, j_i: list[str], j_m: list[str]) -> np.ndarray:
    return np.array([v[j_m.index(j)] for j in j_i], dtype=np.float32)

def _leg_joint_mask(joint_names: Iterable[str]) -> np.ndarray:
    return np.array(
        [
            any(re.fullmatch(pattern, name) for pattern in LEG_JOINT_PATTERNS)
            for name in joint_names
        ],
        dtype=bool,
    )

def _apply_startup_randomization(mj: mujoco.MjModel, rng) -> tuple[np.ndarray, float, float]:
    base_com_offset = rng.uniform(
        SIM2REAL_BASE_COM_RANGE[:, 0],
        SIM2REAL_BASE_COM_RANGE[:, 1],
    )
    base_mass_scale = float(rng.uniform(*SIM2REAL_BASE_MASS_SCALE_RANGE))
    base_id = mujoco.mj_name2id(mj, mujoco.mjtObj.mjOBJ_BODY, "base_link")
    if base_id >= 0:
        mj.body_ipos[base_id] += base_com_offset
        mj.body_mass[base_id] *= base_mass_scale
        mj.body_inertia[base_id] *= base_mass_scale

    foot_friction = float(rng.uniform(*SIM2REAL_FOOT_FRICTION_RANGE))
    for geom_id in range(mj.ngeom):
        name = mujoco.mj_id2name(mj, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or ""
        if re.fullmatch(r"(left|right)_ankle_roll_link_collision", name):
            mj.geom_friction[geom_id, 0] = foot_friction

    return base_com_offset, base_mass_scale, foot_friction

def _apply_leg_dof_randomization(mj: mujoco.MjModel, rng) -> tuple[np.ndarray, np.ndarray]:
    leg_mask = _leg_joint_mask(JOINT_NAMES_MJ)
    friction = np.zeros(NUM_ACTIONS, dtype=np.float64)
    armature_scale = np.ones(NUM_ACTIONS, dtype=np.float64)
    friction[leg_mask] = rng.uniform(
        *MIMIC_WO_LEG_JOINT_FRICTION_RANGE, int(leg_mask.sum()))
    armature_scale[leg_mask] = rng.uniform(
        *MIMIC_WO_LEG_ARMATURE_RANGE, int(leg_mask.sum()))
    for joint_index, is_leg in enumerate(leg_mask):
        if not is_leg:
            continue
        dof_index = 6 + joint_index
        mj.dof_frictionloss[dof_index] = friction[joint_index]
        mj.dof_armature[dof_index] *= armature_scale[joint_index]
    return friction, armature_scale

def _sample_domain_randomization(
    mj: mujoco.MjModel,
    bundle: PolicyBundle,
    rng,
) -> DomainRandomization:
    base_com_offset, base_mass_scale, foot_friction = _apply_startup_randomization(mj, rng)
    leg_joint_friction, leg_joint_armature_scale = _apply_leg_dof_randomization(mj, rng)
    num_joints = len(JOINT_NAMES_MJ)
    kp_scale = rng.uniform(*SIM2REAL_PD_GAIN_RANGE, num_joints).astype(np.float64)
    kd_scale = rng.uniform(*SIM2REAL_PD_GAIN_RANGE, num_joints).astype(np.float64)
    tn_torque_scale = rng.uniform(
        *SIM2REAL_TN_TORQUE_SCALE_RANGE, num_joints).astype(np.float64)
    actuator_lag_steps = np.full(
        num_joints,
        int(rng.integers(SIM2REAL_DELAY_LAG_RANGE[0], SIM2REAL_DELAY_LAG_RANGE[1] + 1)),
        dtype=np.int64,
    )

    encoder_bias_isaac = rng.uniform(
        *SIM2REAL_ENCODER_BIAS_RANGE, len(bundle.joint_names)).astype(np.float32)

    leg_mask_mj = _leg_joint_mask(JOINT_NAMES_MJ)
    kp_scale[leg_mask_mj] = rng.uniform(
        *MIMIC_WO_LEG_PD_GAIN_RANGE, int(leg_mask_mj.sum()))
    kd_scale[leg_mask_mj] = rng.uniform(
        *MIMIC_WO_LEG_PD_GAIN_RANGE, int(leg_mask_mj.sum()))
    tn_torque_scale[leg_mask_mj] = rng.uniform(
        *MIMIC_WO_LEG_TN_TORQUE_SCALE_RANGE, int(leg_mask_mj.sum()))
    actuator_lag_steps[leg_mask_mj] = int(
        rng.integers(MIMIC_WO_LEG_DELAY_LAG_RANGE[0], MIMIC_WO_LEG_DELAY_LAG_RANGE[1] + 1)
    )

    leg_mask_isaac = _leg_joint_mask(bundle.joint_names)
    encoder_bias_isaac[leg_mask_isaac] = rng.uniform(
        *MIMIC_WO_LEG_ENCODER_BIAS_RANGE,
        int(leg_mask_isaac.sum()),
    ).astype(np.float32)

    return DomainRandomization(
        base_com_offset=base_com_offset,
        base_mass_scale=base_mass_scale,
        foot_friction=foot_friction,
        encoder_bias_isaac=encoder_bias_isaac,
        kp_scale_mj=kp_scale,
        kd_scale_mj=kd_scale,
        actuator_lag_steps_mj=actuator_lag_steps,
        tn_torque_scale_mj=tn_torque_scale,
        leg_joint_friction=leg_joint_friction,
        leg_joint_armature_scale=leg_joint_armature_scale,
    )

def _disabled_domain_randomization(bundle: PolicyBundle) -> DomainRandomization:
    return DomainRandomization(
        base_com_offset=np.zeros(3, dtype=np.float64),
        base_mass_scale=1.0,
        foot_friction=float("nan"),
        encoder_bias_isaac=np.zeros(len(bundle.joint_names), dtype=np.float32),
        kp_scale_mj=np.ones(NUM_ACTIONS, dtype=np.float64),
        kd_scale_mj=np.ones(NUM_ACTIONS, dtype=np.float64),
        actuator_lag_steps_mj=np.zeros(NUM_ACTIONS, dtype=np.int64),
        tn_torque_scale_mj=np.ones(NUM_ACTIONS, dtype=np.float64),
        leg_joint_friction=np.zeros(NUM_ACTIONS, dtype=np.float64),
        leg_joint_armature_scale=np.ones(NUM_ACTIONS, dtype=np.float64),
    )

def _qc(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)

def _qm(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = a; w2, x2, y2, z2 = b
    return np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2, w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2, w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ], dtype=np.float64)

def _qri(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    qi = _qc(q / max(np.linalg.norm(q), 1e-8))
    vq = np.array([0., v[0], v[1], v[2]], dtype=np.float64)
    return _qm(_qm(qi, vq), _qc(qi))[1:]

def _euler(q: np.ndarray):
    w, x, y, z = q
    return (np.arctan2(2*(w*x + y*z), 1 - 2*(x*x + y*y)),
            np.arcsin(np.clip(2*(w*y - z*x), -1, 1)),
            np.arctan2(2*(w*z + x*y), 1 - 2*(y*y + z*z)))

def _quat_euler(r, p, y):
    cy, sy = np.cos(y*.5), np.sin(y*.5)
    cp, sp = np.cos(p*.5), np.sin(p*.5)
    cr, sr = np.cos(r*.5), np.sin(r*.5)
    return np.array([cr*cp*cy + sr*sp*sy, sr*cp*cy - cr*sp*sy,
                     cr*sp*cy + sr*cp*sy, cr*cp*sy - sr*sp*cy], dtype=np.float64)

def _q6d(q: np.ndarray) -> np.ndarray:
    m = np.zeros(9, dtype=np.float64)
    mujoco.mju_quat2Mat(m, q.astype(np.float64))
    return m.reshape(3, 3)[:, :2].reshape(-1).astype(np.float32)

def _pd(tq, q, kp, tdq, dq, kd):
    return (tq - q) * kp + (tdq - dq) * kd

def _torque_limit_for_joint(name: str) -> float:
    from src.assets.robots.l0_v2.l0_v2_constants import L0_V2_JOINT_TORQUE_LIMITS

    return float(L0_V2_JOINT_TORQUE_LIMITS[name])

def _match_l0_v2_regex_value(name: str, values: dict[str, float]) -> float:
    matches = [float(value) for pattern, value in values.items()
               if re.fullmatch(pattern, name)]
    if len(matches) != 1:
        raise ValueError(f"Expected one L0_V2 value for {name}, got {matches}")
    return matches[0]

def _l0_v2_actuator_for_joint(name: str):
    from src.assets.robots.l0_v2.l0_v2_constants import L0_V2_ARTICULATION

    matches = [
        actuator
        for actuator in L0_V2_ARTICULATION.actuators
        if any(re.fullmatch(pattern, name) for pattern in actuator.target_names_expr)
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected one L0_V2 actuator for {name}, got {matches}")
    return matches[0]

def _l0_v2_stiffness_for_joint(name: str) -> float:
    return float(_l0_v2_actuator_for_joint(name).stiffness)

def _l0_v2_damping_for_joint(name: str) -> float:
    return float(_l0_v2_actuator_for_joint(name).damping)

def _l0_v2_stiffness_for_joints(joint_names: Iterable[str]) -> np.ndarray:
    return np.array([_l0_v2_stiffness_for_joint(name) for name in joint_names],
                    dtype=np.float32)

def _l0_v2_damping_for_joints(joint_names: Iterable[str]) -> np.ndarray:
    return np.array([_l0_v2_damping_for_joint(name) for name in joint_names],
                    dtype=np.float32)

def _tn_table_for_joint(name: str):
    from src.assets.robots.l0_v2.l0_v2_constants import L0_V2_MOTOR_TN_TABLES
    from src.assets.robots.l0_v2.l0_v2_constants import l0_v2_motor_type_for_joint

    return L0_V2_MOTOR_TN_TABLES[l0_v2_motor_type_for_joint(name)]

def _tn_torque_limit_for_joint(name: str, joint_vel: float) -> float:
    table = _tn_table_for_joint(name)
    return float(
        np.interp(
            abs(joint_vel),
            np.asarray(table.speed, dtype=np.float64),
            np.asarray(table.torque, dtype=np.float64),
            left=table.torque[0],
            right=table.torque[-1],
        )
    )

def _clip_torque_with_constant_limits(
    torque: np.ndarray,
    joint_names: Iterable[str],
    torque_scale: np.ndarray,
) -> np.ndarray:
    limits = np.array([_torque_limit_for_joint(name) for name in joint_names],
                      dtype=np.float64) * torque_scale
    return np.clip(torque, -limits, limits)

def _clip_torque_with_tn_limits(
    torque: np.ndarray,
    joint_vel: np.ndarray,
    joint_names: Iterable[str],
    torque_scale: np.ndarray,
) -> np.ndarray:
    joint_names = tuple(joint_names)
    if torque.shape != joint_vel.shape:
        raise ValueError(
            f"torque shape {torque.shape} does not match joint velocity shape "
            f"{joint_vel.shape}"
        )
    limits = np.array(
        [
            min(
                _tn_torque_limit_for_joint(name, vel) * scale,
                _torque_limit_for_joint(name) * scale,
            )
            for name, vel, scale in zip(joint_names, joint_vel, torque_scale, strict=True)
        ],
        dtype=np.float64,
    )
    return np.clip(torque, -limits, limits)

def _clip_torque_for_sim2sim(
    torque: np.ndarray,
    joint_vel: np.ndarray,
    joint_names: Iterable[str],
    *,
    use_tn_limits: bool,
    torque_scale: np.ndarray,
) -> np.ndarray:
    if use_tn_limits:
        return _clip_torque_with_tn_limits(torque, joint_vel, joint_names, torque_scale)
    return _clip_torque_with_constant_limits(torque, joint_names, torque_scale)

def _motor_velocity_limit_for_joint(name: str) -> float:
    from src.assets.robots.l0_v2.l0_v2_constants import L0_V2_ACTION_VELOCITY_LIMIT

    return _match_l0_v2_regex_value(name, L0_V2_ACTION_VELOCITY_LIMIT)

def _rate_limit_target_position(
    desired: np.ndarray,
    previous: np.ndarray,
    velocity_limits: np.ndarray,
    dt: float,
) -> np.ndarray:
    max_delta = velocity_limits * dt
    return previous + np.clip(desired - previous, -max_delta, max_delta)

def _select_target_position(
    desired: np.ndarray,
    previous: np.ndarray,
    velocity_limits: np.ndarray,
    dt: float,
    *,
    target_rate_limit: bool,
) -> np.ndarray:
    if not target_rate_limit:
        return desired.copy()
    return _rate_limit_target_position(desired, previous, velocity_limits, dt)

def _make_target_delay_queues(target: np.ndarray, lag_steps: np.ndarray):
    return [
        deque([float(value)] * (int(lag) + 1), maxlen=int(lag) + 1)
        for value, lag in zip(target, lag_steps, strict=True)
    ]

def _delayed_target_position(target: np.ndarray, target_queues) -> np.ndarray:
    delayed = np.empty_like(target)
    for joint_id, queue in enumerate(target_queues):
        queue.append(float(target[joint_id]))
        delayed[joint_id] = queue[0]
    return delayed

def _range_str(values) -> str:
    return "(" + ", ".join(f"{float(v):.3g}" for v in values) + ")"

def _array_range_str(values: np.ndarray) -> str:
    return "[" + ", ".join(_range_str(row) for row in values) + "]"

def _sample_range_str(values: np.ndarray) -> str:
    return f"[{float(values.min()):.3f}, {float(values.max()):.3f}]"

def _robot_com(mj: mujoco.MjModel, d: mujoco.MjData) -> np.ndarray:
    masses = mj.body_mass[1:]
    total_mass = float(np.sum(masses))
    if total_mass <= 0.0:
        return d.xpos[mujoco.mj_name2id(mj, mujoco.mjtObj.mjOBJ_BODY, "base_link")].copy()
    return (d.xipos[1:] * masses[:, None]).sum(axis=0) / total_mass

def _foot_pressure_average_points(
    mj: mujoco.MjModel,
    d: mujoco.MjData,
    foot_geom_ids_by_side: dict[str, set[int]],
    floor_geom_id: int,
) -> np.ndarray:
    weighted_points = {
        side: np.zeros(3, dtype=np.float64)
        for side, geom_ids in foot_geom_ids_by_side.items()
        if geom_ids
    }
    normal_forces = {side: 0.0 for side in weighted_points}
    contact_points = {side: [] for side in weighted_points}
    contact_force = np.zeros(6, dtype=np.float64)

    for contact_id in range(d.ncon):
        contact = d.contact[contact_id]
        geom_pair = {int(contact.geom1), int(contact.geom2)}
        if floor_geom_id not in geom_pair:
            continue
        for side, geom_ids in foot_geom_ids_by_side.items():
            if not (geom_pair & geom_ids):
                continue
            p = np.array(contact.pos, dtype=np.float64)
            p[2] = OVERLAY_Z
            contact_points[side].append(p)
            mujoco.mj_contactForce(mj, d, contact_id, contact_force)
            normal_force = max(float(contact_force[0]), 0.0)
            if normal_force <= 1e-6:
                continue
            weighted_points[side] += p * normal_force
            normal_forces[side] += normal_force

    points = []
    for side in ("left", "right"):
        total_force = normal_forces.get(side, 0.0)
        if total_force > 1e-6:
            points.append(weighted_points[side] / total_force)
        elif contact_points.get(side):
            points.append(np.mean(contact_points[side], axis=0))
    return np.array(points, dtype=np.float64)

def _foot_center_points(
    d: mujoco.MjData,
    foot_geom_ids_by_side: dict[str, set[int]],
) -> np.ndarray:
    points = []
    for side in ("left", "right"):
        geom_ids = sorted(foot_geom_ids_by_side.get(side, set()))
        if not geom_ids:
            continue
        p = np.mean(d.geom_xpos[geom_ids], axis=0)
        p[2] = OVERLAY_Z + 0.01
        points.append(p)
    return np.array(points, dtype=np.float64)

def _scene_has_room(scene) -> bool:
    return scene.ngeom < len(scene.geoms)

def _add_sphere(scene, pos: np.ndarray, radius: float, rgba: np.ndarray) -> None:
    if not _scene_has_room(scene):
        return
    mujoco.mjv_initGeom(
        scene.geoms[scene.ngeom],
        mujoco.mjtGeom.mjGEOM_SPHERE,
        np.array([radius, radius, radius], dtype=np.float64),
        pos.astype(np.float64),
        np.eye(3, dtype=np.float64).reshape(-1),
        rgba,
    )
    scene.ngeom += 1

def _add_segment(scene, start: np.ndarray, end: np.ndarray, width: float, rgba: np.ndarray) -> None:
    if not _scene_has_room(scene):
        return
    mujoco.mjv_connector(
        scene.geoms[scene.ngeom],
        mujoco.mjtGeom.mjGEOM_CYLINDER,
        width,
        start.astype(np.float64),
        end.astype(np.float64),
    )
    scene.geoms[scene.ngeom].rgba[:] = rgba
    scene.ngeom += 1

def _draw_balance_overlay(
    scene,
    mj: mujoco.MjModel,
    d: mujoco.MjData,
    foot_geom_ids_by_side: dict[str, set[int]],
    floor_geom_id: int,
) -> None:
    com = _robot_com(mj, d)
    com_projection = com.copy()
    com_projection[2] = OVERLAY_Z
    _add_sphere(scene, com_projection, 0.025, COM_RGBA)
    _add_segment(scene, com, com_projection, 0.006, COM_RGBA)

    support = _foot_pressure_average_points(
        mj,
        d,
        foot_geom_ids_by_side,
        floor_geom_id,
    )
    for point in support:
        _add_sphere(scene, point, 0.015, SUPPORT_POINT_RGBA)
    if support.shape[0] == 2:
        _add_segment(scene, support[0], support[1], 0.008, SUPPORT_RGBA)

    foot_centers = _foot_center_points(d, foot_geom_ids_by_side)
    for point in foot_centers:
        _add_sphere(scene, point, 0.014, FOOT_CENTER_POINT_RGBA)
    if foot_centers.shape[0] == 2:
        _add_segment(scene, foot_centers[0], foot_centers[1], 0.006, FOOT_CENTER_RGBA)

def _apply_joint_velocity_hard_limit(
    qvel: np.ndarray,
    velocity_limits: np.ndarray,
) -> None:
    joint_vel = qvel[6:]
    if joint_vel.shape != velocity_limits.shape:
        raise ValueError(
            f"joint velocity shape {joint_vel.shape} does not match "
            f"limit shape {velocity_limits.shape}"
        )
    np.clip(joint_vel, -velocity_limits, velocity_limits, out=joint_vel)

def _create_heatmap_logs(enabled: bool, max_steps: int) -> HeatmapLogs | None:
    if not enabled:
        return None
    return HeatmapLogs(
        torques=np.zeros((max_steps, NUM_ACTIONS), dtype=np.float64),
        velocities=np.zeros((max_steps, NUM_ACTIONS), dtype=np.float64),
    )

def _write_heatmap_sample(logs: HeatmapLogs | None, step: int,
                          torques: np.ndarray, velocities: np.ndarray) -> None:
    if logs is None:
        return
    logs.torques[step] = torques
    logs.velocities[step] = velocities

def _plot_heatmap_logs(logs: HeatmapLogs | None, steps: int,
                       output_dir: Path, prefix: str,
                       *, use_tn_limits: bool) -> None:
    if logs is None or steps <= 0:
        return
    from plot_sim2sim_heatmap import plot_joint_heatmaps

    print("\nGenerating heatmaps...")
    plot_joint_heatmaps(
        logs.torques[:steps],
        logs.velocities[:steps],
        JOINT_NAMES_MJ,
        _resolve(output_dir),
        prefix,
        envelope="tn" if use_tn_limits else "constant",
    )
    print(f"\nHeatmaps saved to {_resolve(output_dir)}")

def _sensor(model, data, name: str) -> np.ndarray:
    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, name)
    s = int(model.sensor_adr[sid])
    return data.sensordata[s:s + int(model.sensor_dim[sid])].copy()

def _find_split_onnx(run_dir: Path) -> OnnxPaths | None:
    policy_path = run_dir / "policy.onnx"
    motion_path = run_dir / "motion.onnx"
    if policy_path.exists() and motion_path.exists():
        return OnnxPaths(policy_path=policy_path, motion_path=motion_path)
    return None

def _find_legacy_motion_policy_onnx(run_dir: Path) -> Path:
    cands = sorted(
        p for p in run_dir.glob("*.onnx")
        if p.name not in {"policy.onnx", "motion.onnx"} and not p.name.endswith(".data")
    )
    if not cands:
        raise FileNotFoundError(f"No ONNX in {run_dir}")
    return cands[-1]

def _find_onnx(run_dir: Path) -> Path:
    return _find_legacy_motion_policy_onnx(run_dir)

def _find_onnx_paths(run_dir: Path) -> OnnxPaths:
    split = _find_split_onnx(run_dir)
    if split is not None:
        return split
    return OnnxPaths(policy_path=_find_legacy_motion_policy_onnx(run_dir))

def _find_latest_onnx_paths(root: Path) -> OnnxPaths:
    dirs = [p for p in root.iterdir() if p.is_dir()] if root.exists() else []
    cands: list[OnnxPaths] = []
    for d in dirs:
        try:
            cands.append(_find_onnx_paths(d))
        except FileNotFoundError:
            pass
    if not cands:
        raise FileNotFoundError(f"No ONNX under {root}")
    return max(
        cands,
        key=lambda p: max(
            p.policy_path.stat().st_mtime,
            p.motion_path.stat().st_mtime if p.motion_path is not None else 0.0,
        ),
    )

def _find_latest_onnx(root: Path) -> Path:
    return _find_latest_onnx_paths(root).policy_path

# ── ONNX loader ──────────────────────────────────────────────────────────────

def load_policy(path: Path, motion_path: Path | None = None) -> PolicyBundle:
    import onnxruntime
    model = onnx.load(path)
    md = {p.key: p.value for p in model.metadata_props}
    for k in ("joint_names", "observation_names"):
        if k not in md:
            raise RuntimeError(f"Missing metadata '{k}' in {path}")

    jnames = md["joint_names"].split(",")
    dpos = _float_arr(md, "default_joint_pos")
    asc = _float_arr(md, "action_scale")
    na = len(jnames)
    # L0_V2 uses task-local software PD actuators. The generic ONNX exporter
    # reads MuJoCo motor gain/bias metadata, which is 1/0 for these torque
    # motors, so sim2sim must take the gains from the training actuator config.
    stiff = _l0_v2_stiffness_for_joints(jnames)
    damp = _l0_v2_damping_for_joints(jnames)

    sess = onnxruntime.InferenceSession(str(path))
    motion_sess = onnxruntime.InferenceSession(str(motion_path)) if motion_path else None
    inames = {i.name for i in sess.get_inputs()}
    onames = {o.name for o in sess.get_outputs()}
    if "obs" not in inames:
        raise RuntimeError(f"Missing input 'obs' in {path}")
    if "actions" not in onames:
        raise RuntimeError(f"Missing output 'actions' in {path}")
    ref_input_names = inames
    ref_output_names = onames
    ref_path = path
    if motion_sess is not None:
        ref_input_names = {i.name for i in motion_sess.get_inputs()}
        ref_output_names = {o.name for o in motion_sess.get_outputs()}
        ref_path = motion_path
    else:
        if "time_step" not in inames:
            raise RuntimeError(
                f"Missing input 'time_step' in {path}; pass --motion-path for split ONNX"
            )
    if "time_step" not in ref_input_names:
        raise RuntimeError(f"Missing input 'time_step' in {ref_path}")
    for n in ("joint_pos", "joint_vel", "body_pos_w", "body_quat_w"):
        if n not in ref_output_names:
            raise RuntimeError(f"Missing output '{n}' in {ref_path}")

    odim = next(i for i in sess.get_inputs() if i.name == "obs").shape[-1]
    layout = ObsLayout.from_names(
        md["observation_names"].split(","), num_actions=na, mc_dim=na * 2,
    )
    return PolicyBundle(
        path=path, session=sess, motion_path=motion_path, motion_session=motion_sess,
        metadata=md, obs_dim=int(odim),
        joint_names=jnames, default_pos=dpos, stiffness=stiff,
        damping=damp, action_scale=asc, layout=layout,
    )

def _time_step_input(time_step: int) -> dict[str, np.ndarray]:
    return {"time_step": np.array([[float(time_step)]], np.float32)}

def run_motion_reference(bundle: PolicyBundle, time_step: int):
    session = bundle.motion_session or bundle.session
    feed = _time_step_input(time_step)
    if bundle.motion_session is None:
        feed["obs"] = np.zeros((1, bundle.obs_dim), np.float32)
    return session.run(
        ["joint_pos", "joint_vel", "body_pos_w", "body_quat_w"],
        feed,
    )

def run_policy_actions(bundle: PolicyBundle, obs: np.ndarray, time_step: int) -> np.ndarray:
    feed = {"obs": obs.reshape(1, -1).astype(np.float32)}
    if bundle.motion_session is None:
        feed.update(_time_step_input(time_step))
    return bundle.session.run(["actions"], feed)[0].reshape(-1).astype(np.float32)

# ── Init state helpers ───────────────────────────────────────────────────────

def _init_from_source(
    root_pos,
    root_quat,
    rng,
    noise_pos,
    noise,
    joint_noise,
    init_randomization: bool = True,
):
    _, _, yaw = _euler(root_quat)
    pos_noise = (
        TRAINING_INIT_ROOT_POS_NOISE
        if noise_pos is None
        else np.full(3, noise_pos, dtype=np.float64)
    )
    rpy_noise = (
        TRAINING_INIT_ROOT_RPY_NOISE
        if noise is None
        else np.full(3, noise, dtype=np.float64)
    )
    joint_noise = TRAINING_INIT_JOINT_NOISE if joint_noise is None else joint_noise
    if not init_randomization:
        pos_noise = np.zeros(3, dtype=np.float64)
        rpy_noise = np.zeros(3, dtype=np.float64)
        joint_noise = 0.0

    rpy = rng.uniform(-rpy_noise, rpy_noise, 3)
    rpy[2] += yaw
    if init_randomization:
        root_vel = np.concatenate([
            rng.uniform(
                -TRAINING_INIT_ROOT_LIN_VEL_NOISE,
                TRAINING_INIT_ROOT_LIN_VEL_NOISE,
                3,
            ),
            rng.uniform(
                -TRAINING_INIT_ROOT_ANG_VEL_NOISE,
                TRAINING_INIT_ROOT_ANG_VEL_NOISE,
                3,
            ),
        ])
    else:
        root_vel = np.zeros(6, dtype=np.float64)
    return (
        root_pos + rng.uniform(-pos_noise, pos_noise, 3),
        _quat_euler(*rpy),
        root_vel,
        rng.uniform(-joint_noise, joint_noise, NUM_ACTIONS),
    )

def _load_recovery(file: Path, rng, state_id=None):
    import torch
    data = torch.load(file, map_location="cpu")
    rstates = data["robot_root_states_xyzw"].numpy().astype(np.float64)
    dpos = data["dof_pos"].numpy().astype(np.float64)
    if state_id is not None:
        if state_id < 0 or state_id >= rstates.shape[0]:
            raise ValueError(f"state_id {state_id} out of range [0, {rstates.shape[0]-1}]")
    else:
        state_id = int(rng.integers(0, rstates.shape[0]))
    return state_id, rstates[state_id], dpos[state_id]

# ── Core simulation ──────────────────────────────────────────────────────────

def run(args):
    if args.policy_path:
        onnx_paths = OnnxPaths(
            policy_path=_resolve(args.policy_path),
            motion_path=_resolve(args.motion_path) if args.motion_path else None,
        )
    elif args.run_dir:
        onnx_paths = _find_onnx_paths(_resolve(args.run_dir))
    else:
        onnx_paths = _find_latest_onnx_paths(_resolve(args.log_root))
    pol_path = onnx_paths.policy_path
    motion_path = onnx_paths.motion_path
    xml_path = _resolve(args.xml_path)
    if not xml_path.exists():
        raise FileNotFoundError(f"MJCF not found: {xml_path}")

    b = load_policy(pol_path, motion_path)
    if sorted(b.joint_names) != sorted(JOINT_NAMES_MJ):
        raise RuntimeError("ONNX joint names don't match MJCF")

    mj = mujoco.MjModel.from_xml_path(str(xml_path))
    d = mujoco.MjData(mj)
    mj.opt.timestep = SIM_DT
    bid = mujoco.mj_name2id(mj, mujoco.mjtObj.mjOBJ_BODY, "base_link")
    floor_geom_id = mujoco.mj_name2id(mj, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    foot_geom_ids_by_side = {"left": set(), "right": set()}
    for geom_id in range(mj.ngeom):
        geom_name = mujoco.mj_id2name(mj, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or ""
        match = re.fullmatch(r"(left|right)_foot\d+_collision", geom_name)
        if match:
            foot_geom_ids_by_side[match.group(1)].add(geom_id)

    seed = args.seed
    if seed is None:
        seed = int(np.random.SeedSequence().entropy)
    rng = np.random.default_rng(seed)
    if args.sim2real_randomization:
        domain_rand = _sample_domain_randomization(mj, b, rng)
    else:
        domain_rand = _disabled_domain_randomization(b)
    effective_init_randomization = args.init_randomization and args.sim2real_randomization
    start = max(0, args.start_step)
    m0 = run_motion_reference(b, start)
    rp0, rq0 = m0[2][0, 0], m0[3][0, 0]

    rec_id = None
    if args.init_mode == "recovery_state":
        rec_id, rs, _jp = _load_recovery(
            _resolve(args.recovery_init_file), rng, args.recovery_state_id)
        rp = rs[:3].copy(); rp[:2] = rp0[:2]
        ip, iq, iv, ij = _init_from_source(
            rp,
            rs[3:7],
            rng,
            args.noise_pos,
            args.noise,
            args.joint_noise,
            effective_init_randomization,
        )
        d.qpos[:] = np.concatenate([ip, iq, ij])
        d.qvel[:] = np.concatenate([iv, np.zeros(NUM_ACTIONS)])
    else:
        ip, iq, iv, ij = _init_from_source(
            rp0,
            rq0,
            rng,
            args.noise_pos,
            args.noise,
            args.joint_noise,
            effective_init_randomization,
        )
        d.qpos[:] = np.concatenate([
            ip, iq,
            ij,
        ])
        d.qvel[:] = np.concatenate([iv, np.zeros(NUM_ACTIONS)])
    mujoco.mj_forward(mj, d)

    dq = _isaac_to_mj(b.default_pos, b.joint_names, JOINT_NAMES_MJ)
    kp = _isaac_to_mj(b.stiffness, b.joint_names, JOINT_NAMES_MJ) * domain_rand.kp_scale_mj
    kd = _isaac_to_mj(b.damping, b.joint_names, JOINT_NAMES_MJ) * domain_rand.kd_scale_mj
    vl = np.array([_motor_velocity_limit_for_joint(j) for j in JOINT_NAMES_MJ],
                  dtype=np.float64)

    max_steps = int(args.duration_s / CONTROL_DT) if args.duration_s else args.max_steps
    max_steps = max(1, max_steps)
    heatmap_logs = _create_heatmap_logs(args.plot_heatmap, max_steps)
    heatmap_steps = 0

    out = _resolve(args.out_root)
    rname = pol_path.parent.name
    vpath = _resolve(args.video_path) if args.video_path else (
        out / rname / f"{datetime.now():%Y-%m-%d_%H-%M-%S}_sim2sim.mp4")

    renderer = writer = rcam = None
    if args.record:
        vpath.parent.mkdir(parents=True, exist_ok=True)
        renderer = mujoco.Renderer(mj, args.height, args.width)
        writer = imageio.get_writer(vpath, fps=args.fps, codec="libx264", quality=8)
        rcam = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(rcam)

    # Ghost robot for reference motion overlay
    ghost_data = ghost_opt = ghost_pert = None
    if args.show_ghost:
        ghost_data = mujoco.MjData(mj)
        ghost_root_pos = np.array(rp0, copy=True)
        ghost_root_pos[1] += args.ghost_offset_y
        ghost_data.qpos[:] = np.concatenate([
            ghost_root_pos, rq0,
            _isaac_to_mj(m0[0][0], b.joint_names, JOINT_NAMES_MJ),
        ])
        mujoco.mj_forward(mj, ghost_data)
        ghost_opt = mujoco.MjvOption()
        ghost_pert = mujoco.MjvPerturb()

    tgt = d.qpos[7:].copy()
    target_queues = _make_target_delay_queues(tgt, domain_rand.actuator_lag_steps_mj)
    act = np.zeros(NUM_ACTIONS, np.float32)

    vctx = mujoco.viewer.launch_passive(mj, d) if args.viewer else None
    viewer = vctx.__enter__() if vctx else None

    print(f"init_mode={args.init_mode}  pol={pol_path.name}  seed={seed}")
    if not effective_init_randomization:
        print("  init_randomization=disabled")
    leg_mask_mj = _leg_joint_mask(JOINT_NAMES_MJ)
    leg_delay = np.unique(domain_rand.actuator_lag_steps_mj[leg_mask_mj])
    if not args.sim2real_randomization:
        print("  sim2real_profile=disabled")
        print("    base_com_offset=(0, 0, 0) base_mass_scale=1 foot_friction=xml")
        print("    leg_joint_randomization=disabled")
        print("    pd_gain_scale=1 actuator_delay=0 tn_torque_scale=1 encoder_bias=0")
    else:
        print("  sim2real_profile=wo_estimation global_randomization:")
        print(
            "    base_com_offset "
            f"range={_array_range_str(SIM2REAL_BASE_COM_RANGE)} "
            f"sample={_range_str(domain_rand.base_com_offset)}"
        )
        print(
            "    base_mass_scale "
            f"range={_range_str(SIM2REAL_BASE_MASS_SCALE_RANGE)} "
            f"sample={domain_rand.base_mass_scale:.3f}"
        )
        print(
            "    foot_friction "
            f"range={_range_str(SIM2REAL_FOOT_FRICTION_RANGE)} "
            f"sample={domain_rand.foot_friction:.3f}"
        )
        print("  leg_joint_randomization:")
        print(
            "    pd_gain_scale "
            f"range={_range_str(MIMIC_WO_LEG_PD_GAIN_RANGE)} "
            f"kp_sample={_sample_range_str(domain_rand.kp_scale_mj[leg_mask_mj])} "
            f"kd_sample={_sample_range_str(domain_rand.kd_scale_mj[leg_mask_mj])}"
        )
        print(
            "    actuator_delay "
            f"range={MIMIC_WO_LEG_DELAY_LAG_RANGE} "
            f"sample={leg_delay.tolist()}"
        )
        print(
            "    tn_torque_scale "
            f"range={_range_str(MIMIC_WO_LEG_TN_TORQUE_SCALE_RANGE)} "
            f"sample={_sample_range_str(domain_rand.tn_torque_scale_mj[leg_mask_mj])}"
        )
        print(
            "    joint_friction "
            f"range={_range_str(MIMIC_WO_LEG_JOINT_FRICTION_RANGE)} "
            f"sample={_sample_range_str(domain_rand.leg_joint_friction[leg_mask_mj])}"
        )
        print(
            "    armature_scale "
            f"range={_range_str(MIMIC_WO_LEG_ARMATURE_RANGE)} "
            f"sample={_sample_range_str(domain_rand.leg_joint_armature_scale[leg_mask_mj])}"
        )
        leg_mask_isaac = _leg_joint_mask(b.joint_names)
        print(
            "    encoder_bias "
            f"range={_range_str(MIMIC_WO_LEG_ENCODER_BIAS_RANGE)} "
            f"sample={_sample_range_str(domain_rand.encoder_bias_isaac[leg_mask_isaac])}"
        )
    if rec_id is not None:
        print(f"  recovery_state_id={rec_id}")

    try:
        for t in range(max_steps):
            mt = start + t
            t0 = time.time()
            for _ in range(CONTROL_DEC):
                delayed_tgt = _delayed_target_position(tgt, target_queues)
                tau = _pd(delayed_tgt, d.qpos[7:], kp, np.zeros(NUM_ACTIONS), d.qvel[6:], kd)
                d.ctrl[:] = _clip_torque_for_sim2sim(
                    tau,
                    d.qvel[6:],
                    JOINT_NAMES_MJ,
                    use_tn_limits=args.tn_limits,
                    torque_scale=domain_rand.tn_torque_scale_mj,
                )
                mujoco.mj_step(mj, d)
                if args.hard_joint_velocity_limit:
                    _apply_joint_velocity_hard_limit(d.qvel, vl)
                    mujoco.mj_forward(mj, d)
            _write_heatmap_sample(heatmap_logs, t, d.ctrl, d.qvel[6:])
            heatmap_steps = t + 1

            ref = run_motion_reference(b, mt)
            rjp, rjv = ref[0][0].astype(np.float32), ref[1][0].astype(np.float32)
            rbp, rbq = ref[2][0].astype(np.float32), ref[3][0].astype(np.float32)

            rp = d.xpos[bid].copy(); rq = d.xquat[bid].copy()
            abp = _qri(rq, rbp[0] - rp)
            abo = _q6d(_qm(_qc(rq), rbq[0]))
            lv, av = _sensor(mj, d, "imu_lin_vel"), _sensor(mj, d, "imu_ang_vel")
            jp_i = (
                _mj_to_isaac(d.qpos[7:], b.joint_names, JOINT_NAMES_MJ)
                + domain_rand.encoder_bias_isaac
            )
            jv_i = _mj_to_isaac(d.qvel[6:], b.joint_names, JOINT_NAMES_MJ)

            obs = np.zeros(b.obs_dim, np.float32)
            vals = {
                "command": np.concatenate([rjp, rjv]),
                "motion_anchor_pos_b": abp, "motion_anchor_ori_b": abo,
                "base_lin_vel": lv, "base_ang_vel": av,
                "joint_pos": jp_i - b.default_pos, "joint_vel": jv_i,
                "actions": act,
            }
            for n in b.layout.names:
                obs[b.layout.slices[n]] = vals[n]

            act = run_policy_actions(b, obs, mt)
            desired_tgt = _isaac_to_mj(act * b.action_scale + b.default_pos,
                                       b.joint_names, JOINT_NAMES_MJ)
            tgt = _select_target_position(
                desired_tgt,
                tgt,
                vl,
                CONTROL_DT,
                target_rate_limit=args.target_rate_limit,
            )

            # Update ghost to reference pose
            if ghost_data is not None:
                ghost_data.qpos[:3] = rbp[0]
                ghost_data.qpos[1] += args.ghost_offset_y
                ghost_data.qpos[3:7] = rbq[0]
                ghost_data.qpos[7:7 + NUM_ACTIONS] = _isaac_to_mj(
                    rjp, b.joint_names, JOINT_NAMES_MJ)
                mujoco.mj_forward(mj, ghost_data)

            if viewer:
                viewer.cam.lookat[:] = rp
                if hasattr(viewer, "user_scn"):
                    viewer.user_scn.ngeom = 0
                    if ghost_data is not None:
                        mujoco.mjv_addGeoms(
                            mj, ghost_data, ghost_opt, ghost_pert,
                            mujoco.mjtCatBit.mjCAT_DYNAMIC.value,
                            viewer.user_scn,
                        )
                        for i in range(viewer.user_scn.ngeom):
                            viewer.user_scn.geoms[i].rgba[:] = GHOST_RGBA
                    if args.show_balance_overlay:
                        _draw_balance_overlay(
                            viewer.user_scn,
                            mj,
                            d,
                            foot_geom_ids_by_side,
                            floor_geom_id,
                        )
                viewer.sync()
                if not viewer.is_running():
                    break
                time.sleep(max(0, CONTROL_DT - (time.time() - t0)))

            if writer and renderer and rcam:
                rcam.lookat[:] = rp
                rcam.distance = 2.0; rcam.azimuth = -45; rcam.elevation = -15
                renderer.update_scene(d, camera=rcam)
                scene = renderer.scene
                ghost_start = scene.ngeom
                if ghost_data is not None:
                    mujoco.mjv_addGeoms(
                        mj, ghost_data, ghost_opt, ghost_pert,
                        mujoco.mjtCatBit.mjCAT_DYNAMIC, scene,
                    )
                    for i in range(ghost_start, scene.ngeom):
                        scene.geoms[i].rgba[:] = GHOST_RGBA
                if args.show_balance_overlay:
                    _draw_balance_overlay(
                        scene,
                        mj,
                        d,
                        foot_geom_ids_by_side,
                        floor_geom_id,
                    )
                writer.append_data(renderer.render())
                scene.ngeom = ghost_start

    finally:
        if vctx: vctx.__exit__(None, None, None)
        if writer: writer.close()
        if renderer: renderer.close()

    if args.record:
        print(f"Video saved: {vpath}")
    _plot_heatmap_logs(
        heatmap_logs,
        heatmap_steps,
        args.heatmap_output_dir,
        args.heatmap_prefix,
        use_tn_limits=args.tn_limits,
    )

# ── CLI ──────────────────────────────────────────────────────────────────────

def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser("MuJoCo sim2sim for L0_V2 ONNX policies")
    p.add_argument("--policy-path", type=Path)
    p.add_argument("--motion-path", type=Path,
                   help="Reference-only ONNX for split policy/motion export")
    p.add_argument("--run-dir", type=Path)
    p.add_argument("--log-root", type=Path, default=DEFAULT_LOG_ROOT)
    p.add_argument("--xml-path", type=Path, default=DEFAULT_XML)
    p.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    p.add_argument("--video-path", type=Path)
    p.add_argument("--max-steps", type=int, default=6000)
    p.add_argument("--duration-s", type=float)
    p.add_argument("--start-step", type=int, default=0)
    p.add_argument("--viewer", action="store_true")
    p.add_argument("--record", action="store_true")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--fps", type=int, default=50)
    p.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed. Default samples a fresh seed each run.",
    )
    p.add_argument("--init-mode", choices=("motion_start", "recovery_state"),
                   default="motion_start")
    p.add_argument("--recovery-init-file", type=Path, default=DEFAULT_RECOVERY_FILE)
    p.add_argument("--recovery-state-id", type=int)
    p.add_argument(
        "--init-randomization",
        dest="init_randomization",
        action="store_true",
        help="Enable randomized initial root pose/velocity and joint pose.",
    )
    p.add_argument(
        "--no-init-randomization",
        dest="init_randomization",
        action="store_false",
        help="Disable randomized initial root pose/velocity and joint pose.",
    )
    p.set_defaults(init_randomization=True)
    p.add_argument("--show-ghost", action="store_true",
                   help="Overlay translucent reference-motion ghost")
    p.add_argument(
        "--ghost-offset-y",
        type=float,
        default=0.0,
        help="Shift the reference ghost laterally to avoid mesh overlap",
    )
    p.add_argument(
        "--show-balance-overlay",
        action="store_true",
        help="Overlay COM and foot-support debug geometry",
    )
    p.add_argument(
        "--sim2real-randomization",
        dest="sim2real_randomization",
        action="store_true",
        help="Enable all sim2sim randomization.",
    )
    p.add_argument(
        "--no-sim2real-randomization",
        dest="sim2real_randomization",
        action="store_false",
        help="Disable all sim2sim randomization, including domain and initialization randomization.",
    )
    p.set_defaults(sim2real_randomization=True)
    p.add_argument("--no-target-rate-limit", dest="target_rate_limit",
                   action="store_false",
                   help="Use policy target joint positions directly without motor speed target-rate limiting")
    p.set_defaults(target_rate_limit=True)
    p.add_argument("--hard-joint-velocity-limit", action="store_true",
                   help="Clamp MuJoCo actual joint velocities to per-joint motor velocity limits after every simulation step")
    p.add_argument("--tn-limits", dest="tn_limits", action="store_true",
                   help="Clip actuator torques by the L0_V2 TN torque-speed curves")
    p.add_argument("--no-tn-limits", dest="tn_limits", action="store_false",
                   help="Use constant actuator torque limits instead of TN torque-speed curves")
    p.set_defaults(tn_limits=True)
    p.add_argument("--plot-heatmap", action="store_true",
                   help="Save torque-vs-speed heatmaps after the sim2sim run")
    p.add_argument("--heatmap-output-dir", type=Path,
                   default=Path("figures/sim2sim_heatmaps"))
    p.add_argument("--heatmap-prefix", type=str, default="sim2sim",
                   help="Prefix for generated heatmap filenames")
    p.add_argument(
        "--noise-pos",
        type=float,
        default=None,
        help=(
            "Scalar root position init noise for x/y/z. "
            "Default uses training ranges [0.05, 0.05, 0.01]."
        ),
    )
    p.add_argument(
        "--noise",
        type=float,
        default=None,
        help=(
            "Scalar root rpy init noise. "
            "Default uses training ranges [0.1, 0.1, 0.2]."
        ),
    )
    p.add_argument(
        "--joint-noise",
        type=float,
        default=None,
        help="Joint init noise around zero. Default uses training range 0.1.",
    )
    return p

def main():
    try:
        run(_parser().parse_args())
    except RuntimeError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        raise SystemExit(1) from e

if __name__ == "__main__":
    main()
