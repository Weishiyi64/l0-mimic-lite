"""Run sim2sim and plot per-joint torque-vs-speed density plots with limit lines.

Usage:
  python3 scripts/plot_sim2sim_heatmap.py \\
    --policy-path logs/rsl_rl/l0_v2_tracking/.../exported.onnx \\
    --duration-s 10 --output-dir figures/sim2sim_heatmaps

Default init-mode is recovery_state (ground-prone). Use --init-mode motion_start
to start from the motion's initial standing pose.
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
import onnx

# ── Constants ────────────────────────────────────────────────────────────────

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_XML = Path("src/assets/robots/l0_v2/xmls/l0_v2_sim2sim.xml")
DEFAULT_LOG_ROOT = Path("logs/rsl_rl/l0_v2_tracking")
DEFAULT_RECOVERY_FILE = Path("src/assets/motions/l0_v2/robot_init_states_8192.pth")

SIM_DT = 0.005
CONTROL_DEC = 4
CONTROL_DT = SIM_DT * CONTROL_DEC
NUM_ACTIONS = 21

JOINT_NAMES_MJ = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_elbow_roll_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_elbow_roll_joint",
    "neck_yaw_joint", "neck_pitch_joint", "neck_roll_joint",
]

_TORQUE_LIMITS = {
    "hip_pitch": 36.0, "hip_roll": 27.0, "hip_yaw": 12.5,
    "knee": 36.0, "ankle_pitch": 24.5, "ankle_roll": 12.0,
    "shoulder_pitch": 5.5, "shoulder_roll": 5.5, "elbow_roll": 5.5,
    "neck_yaw": 12.0, "neck_pitch": 12.0, "neck_roll": 12.0,
}

_MOTOR_SPEED_LIMITS_RAD_S = {
    "DM4340P": 3.768, "PA431040": 8.587, "RS05": 51.313,
    "4310P": 25.12, "EC2806": 21.666, "RS06": 53.407,
}

_JOINT_MOTOR_TYPES = {
    "hip_pitch": "RS06", "knee": "RS06", "hip_roll": "DM4340P",
    "hip_yaw": "4310P", "ankle_pitch": "PA431040", "ankle_roll": "EC2806",
    "shoulder_pitch": "RS05", "shoulder_roll": "RS05", "elbow_roll": "RS05",
    "neck_yaw": "EC2806", "neck_pitch": "EC2806", "neck_roll": "EC2806",
}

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

@dataclass
class PolicyBundle:
    path: Path
    session: Any
    metadata: dict[str, str]
    obs_dim: int
    joint_names: list[str]
    default_pos: np.ndarray
    stiffness: np.ndarray
    damping: np.ndarray
    action_scale: np.ndarray
    layout: ObsLayout

# ── Helpers ──────────────────────────────────────────────────────────────────

def _resolve(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path

def _float_arr(md: dict, key: str) -> np.ndarray:
    return np.array([float(x) for x in md[key].split(",")], dtype=np.float32)

def _isaac_to_mj(v: np.ndarray, j_i: list[str], j_m: list[str]) -> np.ndarray:
    return np.array([v[j_i.index(j)] for j in j_m], dtype=np.float32)

def _mj_to_isaac(v: np.ndarray, j_i: list[str], j_m: list[str]) -> np.ndarray:
    return np.array([v[j_m.index(j)] for j in j_i], dtype=np.float32)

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

def _q6d(q: np.ndarray) -> np.ndarray:
    m = np.zeros(9, dtype=np.float64)
    mujoco.mju_quat2Mat(m, q.astype(np.float64))
    return m.reshape(3, 3)[:, :2].reshape(-1).astype(np.float32)

def _pd(tq, q, kp, tdq, dq, kd):
    return (tq - q) * kp + (tdq - dq) * kd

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

def _tn_envelope_for_joint(name: str, samples: int = 257):
    table = _tn_table_for_joint(name)
    speed = np.linspace(-float(table.max_speed), float(table.max_speed), samples)
    torque = np.array(
        [_tn_torque_limit_for_joint(name, vel) for vel in speed],
        dtype=np.float64,
    )
    return speed, torque

def _limit_spans_for_joint(name: str, envelope: str) -> tuple[float, float]:
    if envelope == "tn":
        table = _tn_table_for_joint(name)
        return float(max(table.torque)), float(table.max_speed)
    if envelope == "constant":
        return _torque_limit_for_joint(name), _motor_velocity_limit_for_joint(name)
    raise ValueError(f"Unsupported heatmap envelope: {envelope}")

def _draw_limit_envelope(ax, joint_name: str, envelope: str) -> None:
    if envelope == "tn":
        speed, torque = _tn_envelope_for_joint(joint_name)
        ax.plot(torque, speed, color="#ef4444", linewidth=1.5,
                label="TN torque-speed envelope")
        ax.plot(-torque, speed, color="#ef4444", linewidth=1.5)
        ax.fill_betweenx(speed, -torque, torque, color="#ef4444", alpha=0.06)
        v_lim = float(np.abs(speed).max())
        ax.axhline(v_lim, color="#f97316", linestyle="--", linewidth=1.0,
                   label=f"TN max speed +/-{v_lim:.1f} rad/s")
        ax.axhline(-v_lim, color="#f97316", linestyle="--", linewidth=1.0)
        return
    if envelope == "constant":
        t_lim = _torque_limit_for_joint(joint_name)
        v_lim = _motor_velocity_limit_for_joint(joint_name)
        ax.axvline(t_lim, color="#ef4444", linestyle="--", linewidth=1.2,
                   label=f"torque limit +/-{t_lim:.1f} Nm")
        ax.axvline(-t_lim, color="#ef4444", linestyle="--", linewidth=1.2)
        ax.axhline(v_lim, color="#f97316", linestyle="--", linewidth=1.2,
                   label=f"speed limit +/-{v_lim:.1f} rad/s")
        ax.axhline(-v_lim, color="#f97316", linestyle="--", linewidth=1.2)
        return
    raise ValueError(f"Unsupported heatmap envelope: {envelope}")

def _rate_limit_target_position(desired, previous, velocity_limits, dt):
    max_delta = velocity_limits * dt
    return previous + np.clip(desired - previous, -max_delta, max_delta)

def _apply_joint_velocity_hard_limit(qvel, velocity_limits):
    joint_vel = qvel[6:]
    if joint_vel.shape != velocity_limits.shape:
        raise ValueError(
            f"joint velocity shape {joint_vel.shape} does not match "
            f"limit shape {velocity_limits.shape}"
        )
    np.clip(joint_vel, -velocity_limits, velocity_limits, out=joint_vel)

def _sensor(model, data, name: str) -> np.ndarray:
    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, name)
    s = int(model.sensor_adr[sid])
    return data.sensordata[s:s + int(model.sensor_dim[sid])].copy()

def _find_onnx(run_dir: Path) -> Path:
    cands = sorted(
        p for p in run_dir.glob("*.onnx")
        if p.name != "policy.onnx" and not p.name.endswith(".data")
    )
    if not cands:
        raise FileNotFoundError(f"No ONNX in {run_dir}")
    return cands[-1]

def _find_latest_onnx(root: Path) -> Path:
    dirs = [p for p in root.iterdir() if p.is_dir()] if root.exists() else []
    cands = []
    for d in dirs:
        try:
            cands.append(_find_onnx(d))
        except FileNotFoundError:
            pass
    if not cands:
        raise FileNotFoundError(f"No ONNX under {root}")
    return max(cands, key=lambda p: p.stat().st_mtime)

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

def _init_from_motion(root_pos, root_quat, rng, noise_pos, noise):
    _, _, yaw = _euler(root_quat)
    rpy = rng.uniform(-noise, noise, 3)
    rpy[2] += yaw
    return (
        root_pos + rng.uniform(-noise_pos, noise_pos, 3),
        _quat_euler(*rpy),
        rng.uniform(-noise, noise, NUM_ACTIONS),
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

# ── ONNX loader ──────────────────────────────────────────────────────────────

def load_policy(path: Path) -> PolicyBundle:
    import onnxruntime
    model = onnx.load(path)
    md = {p.key: p.value for p in model.metadata_props}
    for k in ("joint_names", "observation_names"):
        if k not in md:
            raise RuntimeError(f"Missing metadata '{k}' in {path}")

    jnames = md["joint_names"].split(",")
    dpos = _float_arr(md, "default_joint_pos")
    stiff = _float_arr(md, "joint_stiffness")
    damp = _float_arr(md, "joint_damping")
    asc = _float_arr(md, "action_scale")
    na = len(jnames)

    sess = onnxruntime.InferenceSession(str(path))
    inames = {i.name for i in sess.get_inputs()}
    onames = {o.name for o in sess.get_outputs()}
    for n in ("obs", "time_step"):
        if n not in inames:
            raise RuntimeError(f"Missing input '{n}'")
    for n in ("actions", "joint_pos", "joint_vel", "body_pos_w", "body_quat_w"):
        if n not in onames:
            raise RuntimeError(f"Missing output '{n}'")

    odim = next(i for i in sess.get_inputs() if i.name == "obs").shape[-1]
    layout = ObsLayout.from_names(
        md["observation_names"].split(","), num_actions=na, mc_dim=na * 2,
    )
    return PolicyBundle(
        path=path, session=sess, metadata=md, obs_dim=int(odim),
        joint_names=jnames, default_pos=dpos, stiffness=stiff,
        damping=damp, action_scale=asc, layout=layout,
    )

# ── Core simulation ──────────────────────────────────────────────────────────

def run_sim2sim_with_logging(args):
    """Run sim2sim and return logged torque and velocity data."""
    pol_path = _resolve(args.policy_path) if args.policy_path else (
        _find_onnx(_resolve(args.run_dir)) if args.run_dir else
        _find_latest_onnx(_resolve(args.log_root))
    )
    xml_path = _resolve(args.xml_path)
    if not xml_path.exists():
        raise FileNotFoundError(f"MJCF not found: {xml_path}")

    b = load_policy(pol_path)
    if sorted(b.joint_names) != sorted(JOINT_NAMES_MJ):
        raise RuntimeError("ONNX joint names don't match MJCF")

    mj = mujoco.MjModel.from_xml_path(str(xml_path))
    d = mujoco.MjData(mj)
    mj.opt.timestep = SIM_DT
    bid = mujoco.mj_name2id(mj, mujoco.mjtObj.mjOBJ_BODY, "base_link")

    rng = np.random.default_rng(args.seed)
    start = max(0, args.start_step)
    m0 = b.session.run(
        ["joint_pos", "joint_vel", "body_pos_w", "body_quat_w"],
        {"obs": np.zeros((1, b.obs_dim), np.float32),
         "time_step": np.array([[float(start)]], np.float32)},
    )
    rp0, rq0 = m0[2][0, 0], m0[3][0, 0]

    if args.init_mode == "recovery_state":
        _, rs, jp = _load_recovery(
            _resolve(args.recovery_init_file), rng, args.recovery_state_id)
        jp_mj = _isaac_to_mj(jp.astype(np.float32), b.joint_names, JOINT_NAMES_MJ)
        rp = rs[:3].copy(); rp[:2] = rp0[:2]
        d.qpos[:] = np.concatenate([rp, rs[3:7], jp_mj])
        d.qvel[:] = np.concatenate([rs[7:13], np.zeros(NUM_ACTIONS)])
    else:
        ip, iq, ij = _init_from_motion(rp0, rq0, rng, args.noise_pos, args.noise)
        d.qpos[:] = np.concatenate([
            ip, iq,
            _isaac_to_mj(m0[0][0], b.joint_names, JOINT_NAMES_MJ) + ij,
        ])
        d.qvel[:] = 0
    mujoco.mj_forward(mj, d)

    dq = _isaac_to_mj(b.default_pos, b.joint_names, JOINT_NAMES_MJ)
    kp = _isaac_to_mj(b.stiffness, b.joint_names, JOINT_NAMES_MJ)
    kd = _isaac_to_mj(b.damping, b.joint_names, JOINT_NAMES_MJ)
    tl = np.array([_torque_limit_for_joint(j) for j in JOINT_NAMES_MJ], dtype=np.float64)
    vl = np.array([_motor_velocity_limit_for_joint(j) for j in JOINT_NAMES_MJ],
                  dtype=np.float64)

    max_steps = int(args.duration_s / CONTROL_DT) if args.duration_s else args.max_steps
    max_steps = max(1, max_steps)

    # Data logging arrays
    log_torques = np.zeros((max_steps, NUM_ACTIONS))
    log_velocities = np.zeros((max_steps, NUM_ACTIONS))
    log_joint_pos = np.zeros((max_steps, NUM_ACTIONS))
    log_target_pos = np.zeros((max_steps, NUM_ACTIONS))

    tgt = d.qpos[7:].copy()
    act = np.zeros(NUM_ACTIONS, np.float32)

    print(f"Running sim2sim for {max_steps} steps...")
    for t in range(max_steps):
        mt = start + t
        for _ in range(CONTROL_DEC):
            tau = _pd(tgt, d.qpos[7:], kp, np.zeros(NUM_ACTIONS), d.qvel[6:], kd)
            d.ctrl[:] = np.clip(tau, -tl, tl)
            mujoco.mj_step(mj, d)
            if args.hard_joint_velocity_limit:
                _apply_joint_velocity_hard_limit(d.qvel, vl)
                mujoco.mj_forward(mj, d)

        # Log torque and velocity
        log_torques[t] = d.ctrl.copy()
        log_velocities[t] = d.qvel[6:].copy()
        log_joint_pos[t] = d.qpos[7:].copy()
        log_target_pos[t] = tgt.copy()

        ref = b.session.run(
            ["joint_pos", "joint_vel", "body_pos_w", "body_quat_w"],
            {"obs": np.zeros((1, b.obs_dim), np.float32),
             "time_step": np.array([[float(mt)]], np.float32)},
        )
        rjp, rjv = ref[0][0].astype(np.float32), ref[1][0].astype(np.float32)
        rbp, rbq = ref[2][0].astype(np.float32), ref[3][0].astype(np.float32)

        rp = d.xpos[bid].copy(); rq = d.xquat[bid].copy()
        abp = _qri(rq, rbp[0] - rp)
        abo = _q6d(_qm(_qc(rq), rbq[0]))
        lv, av = _sensor(mj, d, "imu_lin_vel"), _sensor(mj, d, "imu_ang_vel")
        jp_i = _mj_to_isaac(d.qpos[7:], b.joint_names, JOINT_NAMES_MJ)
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

        act = b.session.run(["actions"], {
            "obs": obs.reshape(1, -1).astype(np.float32),
            "time_step": np.array([[float(mt)]], np.float32),
        })[0].reshape(-1).astype(np.float32)
        desired_tgt = _isaac_to_mj(act * b.action_scale + b.default_pos,
                                   b.joint_names, JOINT_NAMES_MJ)
        tgt = _rate_limit_target_position(desired_tgt, tgt, vl, CONTROL_DT)

        if t % 100 == 0:
            print(f"  step {t:4d}  root_z={rp[2]:.3f}")

    return log_torques, log_velocities, log_joint_pos, log_target_pos, JOINT_NAMES_MJ

# ── Plotting ─────────────────────────────────────────────────────────────────

def plot_joint_heatmaps(
    torques,
    velocities,
    joint_names,
    output_dir,
    prefix="sim2sim",
    *,
    envelope: str = "constant",
):
    """Create per-joint torque-vs-speed scatter plots with limit lines."""
    from matplotlib.colors import LogNorm

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    n_joints = len(joint_names)

    # ── Per-joint torque-vs-speed plots ─────────────────────────────────────
    for i, joint_name in enumerate(joint_names):
        t_arr = torques[:, i]
        v_arr = velocities[:, i]
        t_lim, v_lim = _limit_spans_for_joint(joint_name, envelope)

        t_span = max(t_lim, float(np.abs(t_arr).max()), 1.0) * 1.08
        v_span = max(v_lim, float(np.abs(v_arr).max()), 1.0) * 1.08

        fig, ax = plt.subplots(figsize=(8.5, 7.2), dpi=160)
        hist = ax.hist2d(
            t_arr, v_arr, bins=80,
            range=[[-t_span, t_span], [-v_span, v_span]],
            cmap="viridis", norm=LogNorm(),
        )
        cb = fig.colorbar(hist[3], ax=ax)
        cb.set_label("sample count")

        _draw_limit_envelope(ax, joint_name, envelope)

        # Annotate max torque / max speed points
        mt_idx = int(np.abs(t_arr).argmax())
        ms_idx = int(np.abs(v_arr).argmax())
        ax.scatter([t_arr[mt_idx]], [v_arr[mt_idx]], marker="o", s=72,
                   color="#ffffff", edgecolor="#111827", linewidth=1.1,
                   label="max |torque| sample", zorder=5)
        ax.annotate(
            f"max |T|={abs(t_arr[mt_idx]):.2f} Nm\nv={v_arr[mt_idx]:.2f} rad/s",
            (t_arr[mt_idx], v_arr[mt_idx]), xytext=(8, 8),
            textcoords="offset points", fontsize=8, color="#111827",
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "white",
                  "edgecolor": "#d4d4d8", "alpha": 0.88},
        )
        ax.scatter([t_arr[ms_idx]], [v_arr[ms_idx]], marker="X", s=86,
                   color="#facc15", edgecolor="#111827", linewidth=1.0,
                   label="max |speed| sample", zorder=5)
        ax.annotate(
            f"max |v|={abs(v_arr[ms_idx]):.2f} rad/s\nT={t_arr[ms_idx]:.2f} Nm",
            (t_arr[ms_idx], v_arr[ms_idx]), xytext=(8, -34),
            textcoords="offset points", fontsize=8, color="#111827",
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "white",
                  "edgecolor": "#d4d4d8", "alpha": 0.88},
        )

        ax.set_title(joint_name, fontsize=12, fontweight='bold')
        ax.set_xlabel("actuator torque (Nm)")
        ax.set_ylabel("joint velocity (rad/s)")
        ax.set_xlim(-t_span, t_span)
        ax.set_ylim(-v_span, v_span)
        ax.grid(True, color="#e4e4e7", linewidth=0.7, alpha=0.75)
        ax.legend(loc="upper right", fontsize=8, framealpha=0.9)

        plt.tight_layout()
        save_path = output_dir / f"{prefix}_{joint_name}_torque_speed.png"
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f"  Saved: {save_path}")

    # ── Combined overview: one subplot per joint ────────────────────────────
    ncols = 4
    nrows = int(np.ceil(n_joints / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4.5 * nrows), dpi=130)
    axes_flat = axes.flatten()

    for i, joint_name in enumerate(joint_names):
        ax = axes_flat[i]
        t_arr = torques[:, i]
        v_arr = velocities[:, i]
        t_lim, v_lim = _limit_spans_for_joint(joint_name, envelope)
        t_span = max(t_lim, float(np.abs(t_arr).max()), 1.0) * 1.08
        v_span = max(v_lim, float(np.abs(v_arr).max()), 1.0) * 1.08

        ax.hist2d(t_arr, v_arr, bins=50,
                  range=[[-t_span, t_span], [-v_span, v_span]],
                  cmap="viridis", norm=LogNorm())
        _draw_limit_envelope(ax, joint_name, envelope)
        ax.set_title(joint_name, fontsize=9)
        ax.set_xlabel("torque (Nm)", fontsize=7)
        ax.set_ylabel("velocity (rad/s)", fontsize=7)
        ax.set_xlim(-t_span, t_span)
        ax.set_ylim(-v_span, v_span)
        ax.tick_params(labelsize=7)

    for j in range(n_joints, len(axes_flat)):
        axes_flat[j].set_visible(False)

    fig.suptitle("Torque vs Speed — All Joints", fontsize=14, fontweight='bold')
    plt.tight_layout()
    save_path = output_dir / f"{prefix}_all_joints_torque_speed.png"
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {save_path}")


# ── CLI ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser("Plot sim2sim joint torque & velocity heatmaps")
    parser.add_argument("--policy-path", type=Path)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--log-root", type=Path, default=DEFAULT_LOG_ROOT)
    parser.add_argument("--xml-path", type=Path, default=DEFAULT_XML)
    parser.add_argument("--max-steps", type=int, default=1500)
    parser.add_argument("--duration-s", type=float)
    parser.add_argument("--start-step", type=int, default=0)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--hard-joint-velocity-limit", action="store_true",
                        help="Clamp MuJoCo actual joint velocities to per-joint motor velocity limits after every simulation step")
    parser.add_argument("--init-mode", choices=("motion_start", "recovery_state"),
                       default="recovery_state")
    parser.add_argument("--recovery-init-file", type=Path, default=DEFAULT_RECOVERY_FILE)
    parser.add_argument("--recovery-state-id", type=int)
    parser.add_argument("--noise-pos", type=float, default=0.05)
    parser.add_argument("--noise", type=float, default=0.1)
    parser.add_argument("--output-dir", type=Path, default=Path("figures/sim2sim_heatmaps"))
    parser.add_argument("--prefix", type=str, default="sim2sim",
                       help="Prefix for output filenames")
    parser.add_argument("--envelope", choices=("constant", "tn"), default="constant",
                       help="Limit envelope drawn on heatmaps")
    args = parser.parse_args()

    # Run sim2sim and collect data
    torques, velocities, joint_pos, target_pos, joint_names = run_sim2sim_with_logging(args)

    # Plot heatmaps
    print(f"\nGenerating heatmaps...")
    plot_joint_heatmaps(
        torques,
        velocities,
        joint_names,
        args.output_dir,
        args.prefix,
        envelope=args.envelope,
    )

    print(f"\nDone! Heatmaps saved to {args.output_dir}")


if __name__ == "__main__":
    main()
