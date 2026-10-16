#!/usr/bin/env python3
"""Run a native MimicLite L0 policy ONNX in standalone V5 MuJoCo."""

from __future__ import annotations

import argparse
import json
import re
import runpy
import time
from collections import deque
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import onnx
import onnxruntime as ort


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL = (
    SCRIPT_DIR.parents[3]
    / "l0_v5_description"
    / "mjcf"
    / "l0.xml"
)
MOTION_OUTPUTS = (
    "joint_pos",
    "joint_vel",
    "body_pos_w",
    "body_quat_w",
    "body_lin_vel_w",
    "body_ang_vel_w",
)

_V5 = runpy.run_path(
    str(SCRIPT_DIR.parents[3] / "l0_v5_description/l0_constants.py")
)
TN_TABLES = {
    name: (curve["speed"], curve["torque"])
    for name, curve in _V5["MOTOR_TN_TABLES"].items()
}
JOINT_MOTORS = _V5["JOINT_MOTORS"]


def _quat_normalize(q: np.ndarray) -> np.ndarray:
    return q / max(float(np.linalg.norm(q)), 1e-12)


def _quat_conjugate(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    return np.array([q[0], -q[1], -q[2], -q[3]])


def _quat_multiply(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ]
    )


def _quat_rotate_inverse(q: np.ndarray, vector: np.ndarray) -> np.ndarray:
    q = _quat_normalize(np.asarray(q, dtype=np.float64))
    pure = np.array([0.0, *np.asarray(vector, dtype=np.float64)])
    return _quat_multiply(_quat_multiply(_quat_conjugate(q), pure), q)[1:]


def _quat_to_matrix(q: np.ndarray) -> np.ndarray:
    w, x, y, z = _quat_normalize(np.asarray(q, dtype=np.float64))
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def _yaw_quaternion(q: np.ndarray) -> np.ndarray:
    w, x, y, z = _quat_normalize(np.asarray(q, dtype=np.float64))
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])


def _append_reference_ghost(
    model: mujoco.MjModel,
    reference_data: mujoco.MjData,
    option: mujoco.MjvOption,
    perturb: mujoco.MjvPerturb,
    scene: mujoco.MjvScene,
    color: list[float] | tuple[float, float, float, float],
) -> None:
    """Append translucent reference geoms to a MuJoCo viewer scene."""
    first_ghost_geom = scene.ngeom
    mujoco.mjv_addGeoms(
        model,
        reference_data,
        option,
        perturb,
        mujoco.mjtCatBit.mjCAT_DYNAMIC,
        scene,
    )
    ghost_rgba = np.asarray(color, dtype=np.float32)
    for geom_index in range(first_ghost_geom, scene.ngeom):
        scene.geoms[geom_index].rgba[:] = ghost_rgba


def action_to_position_target(
    action: np.ndarray, scale: np.ndarray, offset: np.ndarray
) -> np.ndarray:
    return np.asarray(action, dtype=np.float64) * scale + offset


def pd_torque(
    target: np.ndarray,
    joint_pos: np.ndarray,
    joint_vel: np.ndarray,
    stiffness: np.ndarray,
    damping: np.ndarray,
    effort_limit: np.ndarray,
) -> np.ndarray:
    torque = stiffness * (target - joint_pos) - damping * joint_vel
    return np.clip(torque, -effort_limit, effort_limit)


def clip_torque_by_speed(
    torque: np.ndarray,
    joint_vel: np.ndarray,
    joint_names: list[str],
    effort_limit: np.ndarray,
) -> np.ndarray:
    """Apply the V5 training torque-speed envelope by canonical joint name."""
    available = np.empty_like(torque)
    for index, joint_name in enumerate(joint_names):
        try:
            speeds, torques = TN_TABLES[JOINT_MOTORS[joint_name]]
        except KeyError as exc:
            raise ValueError(
                f"No L0 V5 TN motor table for joint: {joint_name}"
            ) from exc
        available[index] = np.interp(
            abs(joint_vel[index]), speeds, torques,
            left=torques[0], right=0.0,
        )
    available = np.minimum(available, np.abs(effort_limit))
    return np.clip(torque, -available, available)


def match_onnx_input_rank(values: np.ndarray, declared_shape: list[Any]) -> np.ndarray:
    """Match a single-sample tensor to a static batched or unbatched ONNX input."""
    values = np.asarray(values, dtype=np.float32)
    if len(declared_shape) == values.ndim:
        return values
    if len(declared_shape) == values.ndim - 1 and values.shape[0] == 1:
        return values[0]
    raise ValueError(
        f"Cannot adapt runtime input shape {values.shape} to ONNX shape {declared_shape}"
    )


class NativeObservationBuilder:
    """Build the exact two-input tracking-base MimicLite deploy ABI."""

    def __init__(
        self,
        *,
        joint_count: int,
        history_steps: list[int],
        future_steps: list[int],
        default_joint_pos: np.ndarray,
        noise_std: dict[str, float] | None = None,
        rng: np.random.Generator | None = None,
    ) -> None:
        self.joint_count = int(joint_count)
        self.history_steps = tuple(int(value) for value in history_steps)
        self.future_steps = tuple(int(value) for value in future_steps)
        self.default_joint_pos = np.asarray(default_joint_pos, dtype=np.float32)
        self.noise_std = noise_std or {}
        self.rng = rng
        if self.default_joint_pos.shape != (joint_count,):
            raise ValueError("default_joint_pos has the wrong shape")
        self._states: deque[tuple[np.ndarray, ...]] = deque(
            maxlen=max(self.history_steps) + 1
        )
        self._actions: deque[np.ndarray] = deque(maxlen=3)
        for _ in range(3):
            self._actions.append(np.zeros(joint_count, dtype=np.float32))

    def push_robot_state(
        self,
        *,
        root_ang_vel: np.ndarray,
        projected_gravity: np.ndarray,
        joint_pos: np.ndarray,
        joint_vel: np.ndarray,
    ) -> None:
        names = ("root_ang_vel", "projected_gravity", "joint_pos", "joint_vel")
        values = (root_ang_vel, projected_gravity, joint_pos, joint_vel)
        noisy = []
        for name, value in zip(names, values, strict=True):
            value = np.asarray(value, dtype=np.float32).copy()
            std = float(self.noise_std.get(name, 0.0))
            if self.rng is not None and std > 0.0:
                value += np.clip(self.rng.normal(size=value.shape), -3.0, 3.0) * std
                if name == "projected_gravity":
                    value /= max(float(np.linalg.norm(value)), 1e-6)
            noisy.append(value.astype(np.float32))
        state = tuple(noisy)
        if not self._states:
            for _ in range(self._states.maxlen or 1):
                self._states.append(state)
        else:
            self._states.append(state)

    def push_action(self, action: np.ndarray) -> None:
        self._actions.appendleft(np.asarray(action, dtype=np.float32).copy())

    def policy_input(self) -> np.ndarray:
        if not self._states:
            raise RuntimeError("No robot state has been pushed")
        newest_first = list(reversed(self._states))
        groups = []
        for field_index in range(4):
            groups.append(
                np.concatenate(
                    [newest_first[offset][field_index] for offset in self.history_steps]
                )
            )
        groups.append(np.concatenate(list(self._actions)))
        return np.concatenate(groups).astype(np.float32)[None, :]

    def command_input(
        self,
        *,
        robot_root_pos: np.ndarray,
        robot_root_quat: np.ndarray,
        reference_frames: list[dict[str, np.ndarray]],
        root_body_index: int,
    ) -> np.ndarray:
        if len(reference_frames) != len(self.future_steps):
            raise ValueError("Reference frame count does not match future_steps")
        zero_index = self.future_steps.index(0)
        current = reference_frames[zero_index]
        anchor_pos = current["body_pos_w"][root_body_index].copy()
        anchor_pos[2] = 0.0
        anchor_yaw = _yaw_quaternion(current["body_quat_w"][root_body_index])
        root_positions = []
        root_orientations = []
        joint_positions = []
        robot_inv = _quat_conjugate(_quat_normalize(robot_root_quat))
        for frame in reference_frames:
            ref_pos = frame["body_pos_w"][root_body_index]
            ref_quat = frame["body_quat_w"][root_body_index]
            root_positions.append(_quat_rotate_inverse(anchor_yaw, ref_pos - anchor_pos))
            relative = _quat_multiply(robot_inv, ref_quat)
            root_orientations.append(_quat_to_matrix(relative)[:2].reshape(-1))
            joint_positions.append(frame["joint_pos"])
        command = np.concatenate(
            [
                np.concatenate(root_positions),
                np.concatenate(root_orientations),
                np.concatenate(joint_positions),
            ]
        )
        return command.astype(np.float32)[None, :]


def _metadata(path: Path) -> dict[str, str]:
    model = onnx.load(str(path))
    return {item.key: item.value for item in model.metadata_props}


def _session(path: Path, provider: str) -> ort.InferenceSession:
    available = ort.get_available_providers()
    if provider == "cuda":
        if "CUDAExecutionProvider" not in available:
            raise RuntimeError(f"CUDA provider unavailable; available={available}")
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    elif provider == "cpu":
        providers = ["CPUExecutionProvider"]
    else:
        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if "CUDAExecutionProvider" in available
            else ["CPUExecutionProvider"]
        )
    return ort.InferenceSession(str(path), providers=providers)


class MotionOnnx:
    def __init__(self, path: Path) -> None:
        metadata = _metadata(path)
        if metadata.get("artifact_type") != "mimic_lite_motion_reference":
            raise ValueError("The motion ONNX is not a MimicLite motion reference")
        self.fps = float(metadata["fps"])
        self.num_frames = int(metadata["num_frames"])
        self.joint_names = metadata["joint_names"].split(",")
        self.body_names = metadata["body_names"].split(",")
        self.session = _session(path, "cpu")
        inputs = self.session.get_inputs()
        if len(inputs) != 1 or inputs[0].name != "time_step":
            raise ValueError("motion ONNX must have one time_step input")
        available_outputs = {item.name for item in self.session.get_outputs()}
        missing = set(MOTION_OUTPUTS).difference(available_outputs)
        if missing:
            raise ValueError(f"motion ONNX missing outputs: {sorted(missing)}")

    def sample_index(self, index: int) -> dict[str, np.ndarray]:
        values = self.session.run(
            list(MOTION_OUTPUTS), {"time_step": np.array([[index]], np.float32)}
        )
        return {
            name: np.asarray(value[0], dtype=np.float64)
            for name, value in zip(MOTION_OUTPUTS, values, strict=True)
        }


def _expand_mapping(
    mapping: dict[str, Any], names: list[str], *, default: float | None = None
) -> np.ndarray:
    result = []
    for name in names:
        matches = [float(value) for pattern, value in mapping.items() if re.fullmatch(pattern, name)]
        if len(matches) > 1:
            raise ValueError(f"Multiple config patterns match joint {name}")
        if matches:
            result.append(matches[0])
        elif default is not None:
            result.append(default)
        else:
            raise KeyError(f"No config value matches joint {name}")
    return np.asarray(result, dtype=np.float64)


def _joint_addresses(
    model: mujoco.MjModel, names: list[str]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    qpos, qvel, actuator = [], [], []
    for name in names:
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if joint_id < 0:
            raise ValueError(f"Joint not found in sim2sim XML: {name}")
        qpos.append(model.jnt_qposadr[joint_id])
        qvel.append(model.jnt_dofadr[joint_id])
        ids = np.flatnonzero(model.actuator_trnid[:, 0] == joint_id)
        if len(ids) != 1:
            raise ValueError(f"Expected one actuator for {name}, got {len(ids)}")
        actuator.append(ids[0])
    return np.asarray(qpos), np.asarray(qvel), np.asarray(actuator)


def _root_addresses(model: mujoco.MjModel, body_name: str) -> tuple[int, int, int]:
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if body_id < 0:
        raise ValueError(f"Root body not found: {body_name}")
    joint_id = int(model.body_jntadr[body_id])
    if joint_id < 0 or model.jnt_type[joint_id] != mujoco.mjtJoint.mjJNT_FREE:
        raise ValueError(f"Body {body_name} must own a free joint")
    return int(model.jnt_qposadr[joint_id]), int(model.jnt_dofadr[joint_id]), body_id


def _load_config(
    policy_path: Path, joint_names: list[str], legacy_config: Path | None = None
) -> dict[str, Any]:
    if legacy_config is not None:
        import yaml

        with legacy_config.open(encoding="utf-8") as stream:
            cfg = yaml.safe_load(stream)
    else:
        metadata = _metadata(policy_path)
        if metadata.get("artifact_type") != "mimic_lite_policy":
            raise ValueError("Policy ONNX does not contain MimicLite deploy metadata; re-export it with play.py")
        cfg = json.loads(metadata["mimic_lite_deploy_config"])
    policy_names = list(cfg["policy_joint_names"])
    if policy_names != joint_names:
        raise ValueError("Policy and motion joint-name order differ")
    observation = cfg["observation"]
    policy_obs = observation["policy"]
    history = list(policy_obs["root_ang_vel_history"]["history_steps"])
    for key in ("projected_gravity_history", "joint_pos_history", "joint_vel_history"):
        if list(policy_obs[key]["history_steps"]) != history:
            raise ValueError("All native proprioception histories must use the same offsets")
    if int(policy_obs["prev_actions"]["steps"]) != 3:
        raise ValueError("This runner requires three previous actions")
    return {
        "raw": cfg,
        "history": history,
        "future": list(cfg["motion"]["future_steps"]),
        "root_body": cfg["motion"]["root_body_name"],
        "scale": np.asarray(cfg["action_scale"], dtype=np.float64),
        "offset": _expand_mapping(cfg.get("default_joint_pos", {}), joint_names, default=0.0),
        "kp": _expand_mapping(cfg["joint_kp"], joint_names),
        "kd": _expand_mapping(cfg["joint_kd"], joint_names),
        "control_dt": float(cfg.get("control_dt", 0.02)),
        "physics_dt": float(cfg.get("physics_dt", 0.002)),
    }


def _sample_range(rng: np.random.Generator, values: list[float]) -> float:
    return float(rng.uniform(float(values[0]), float(values[1])))


def _apply_randomization(
    model: mujoco.MjModel,
    cfg: dict[str, Any],
    joint_names: list[str],
    joint_qvel_ids: np.ndarray,
    root_body_id: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    raw = cfg["raw"]
    randomization = raw.get("randomization", {})
    report: dict[str, Any] = {}
    mass_cfg = randomization.get("perturb_body_mass", {})
    root_name = raw["motion"]["root_body_name"]
    for pattern, limits in mass_cfg.items():
        if re.fullmatch(pattern, root_name):
            factor = _sample_range(rng, limits)
            model.body_mass[root_body_id] *= factor
            report["root_mass_factor"] = factor
    com_cfg = randomization.get("perturb_body_com", {})
    for pattern, limits in com_cfg.items():
        if re.fullmatch(pattern, root_name):
            delta = rng.uniform(float(limits[0]), float(limits[1]), size=3)
            model.body_ipos[root_body_id] += delta
            report["root_com_delta"] = delta.tolist()
    material = randomization.get("perturb_body_materials", {})
    friction_range = material.get("static_friction_range")
    body_patterns = material.get("body_names", [".*"])
    if isinstance(body_patterns, str):
        body_patterns = [body_patterns]
    selected_geoms = []
    for geom_id in range(1, model.ngeom):
        body_name = mujoco.mj_id2name(
            model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[geom_id])
        ) or ""
        if any(re.fullmatch(pattern, body_name) for pattern in body_patterns):
            selected_geoms.append(geom_id)
    if friction_range and selected_geoms:
        friction = _sample_range(rng, friction_range)
        model.geom_friction[selected_geoms, 0] = friction
        report["static_friction"] = friction
    if selected_geoms and material.get("solref_time_constant_range"):
        value = _sample_range(rng, material["solref_time_constant_range"])
        model.geom_solref[selected_geoms, 0] = value
        report["solref_time_constant"] = value
    if selected_geoms and material.get("solref_dampratio_range"):
        low, high = map(float, material["solref_dampratio_range"])
        value = float(np.exp(rng.uniform(np.log(low), np.log(high))))
        model.geom_solref[selected_geoms, 1] = value
        report["solref_dampratio"] = value
    actuator_cfg = randomization.get("actuator_params", {})
    def sample_joint_values(mapping: dict[str, list[float]], default: float) -> np.ndarray:
        values = []
        for name in joint_names:
            matches = [limits for pattern, limits in mapping.items() if re.fullmatch(pattern, name)]
            if len(matches) > 1:
                raise ValueError(f"Multiple randomization patterns match joint {name}")
            values.append(_sample_range(rng, matches[0]) if matches else default)
        return np.asarray(values)

    kp_factor = sample_joint_values(actuator_cfg.get("stiffness_range", {}), 1.0)
    kd_factor = sample_joint_values(actuator_cfg.get("damping_range", {}), 1.0)
    cfg["kp"] *= kp_factor
    cfg["kd"] *= kd_factor
    report["kp_factor"] = kp_factor.tolist()
    report["kd_factor"] = kd_factor.tolist()
    armature_factor = sample_joint_values(actuator_cfg.get("armature_range", {}), 1.0)
    model.dof_armature[joint_qvel_ids] *= armature_factor
    joint_friction = sample_joint_values(actuator_cfg.get("friction_range", {}), 0.0)
    model.dof_frictionloss[joint_qvel_ids] = joint_friction
    report["armature_factor"] = armature_factor.tolist()
    report["joint_friction"] = joint_friction.tolist()
    joint_offset = sample_joint_values(randomization.get("random_joint_offset", {}), 0.0)
    cfg["offset"] += joint_offset
    report["joint_offset"] = joint_offset.tolist()
    return report


def run(args: argparse.Namespace) -> None:
    paths = [(args.policy, "policy"), (args.motion, "motion"), (args.model, "sim2sim XML")]
    if args.config is not None:
        paths.append((args.config, "legacy deploy config"))
    for path, label in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Missing {label}: {path}")
    motion = MotionOnnx(args.motion)
    cfg = _load_config(args.policy, motion.joint_names, args.config)
    model = mujoco.MjModel.from_xml_path(str(args.model))
    data = mujoco.MjData(model)
    reference_data = mujoco.MjData(model) if args.reference_ghost else None
    control_dt = cfg["control_dt"] if args.control_dt is None else args.control_dt
    model.opt.timestep = cfg["physics_dt"] if args.physics_dt is None else args.physics_dt
    steps_per_control = int(round(control_dt / model.opt.timestep))
    if steps_per_control <= 0 or not np.isclose(steps_per_control * model.opt.timestep, control_dt):
        raise ValueError("control_dt must be an integer multiple of physics timestep")
    qpos_ids, qvel_ids, actuator_ids = _joint_addresses(model, motion.joint_names)
    root_qpos, root_qvel, root_body_id = _root_addresses(model, cfg["root_body"])
    rng = np.random.default_rng(args.seed)
    if args.randomization:
        report = _apply_randomization(
            model, cfg, motion.joint_names, qvel_ids, root_body_id, rng
        )
        mujoco.mj_setConst(model, data)
        print("[randomization] " + json.dumps(report, separators=(",", ":")))
    if cfg["scale"].shape != (len(motion.joint_names),):
        raise ValueError("action_scale dimension does not match joints")
    effort = np.maximum(
        np.abs(model.actuator_forcerange[actuator_ids, 0]),
        np.abs(model.actuator_forcerange[actuator_ids, 1]),
    )
    policy = _session(args.policy, args.provider)
    input_names = [item.name for item in policy.get_inputs()]
    command_inputs = [name for name in input_names if name != "policy"]
    if "policy" not in input_names or len(command_inputs) != 1:
        raise ValueError(
            "Expected policy plus one command input, "
            f"got {input_names}"
        )
    command_input_name = command_inputs[0]
    output_names = [item.name for item in policy.get_outputs()]
    if "action" not in output_names:
        raise ValueError(f"Policy ONNX has no action output: {output_names}")
    input_shapes = {item.name: list(item.shape) for item in policy.get_inputs()}

    builder = NativeObservationBuilder(
        joint_count=len(motion.joint_names),
        history_steps=cfg["history"],
        future_steps=cfg["future"],
        default_joint_pos=cfg["offset"],
        noise_std=(
            {
                "root_ang_vel": float(cfg["raw"]["observation"]["policy"]["root_ang_vel_history"].get("noise_std", 0.0)),
                "projected_gravity": float(cfg["raw"]["observation"]["policy"]["projected_gravity_history"].get("noise_std", 0.0)),
                "joint_pos": float(cfg["raw"]["observation"]["policy"]["joint_pos_history"].get("noise_std", 0.0)),
                "joint_vel": float(cfg["raw"]["observation"]["policy"]["joint_vel_history"].get("noise_std", 0.0)),
            }
            if args.randomization
            else {}
        ),
        rng=rng,
    )
    initial = motion.sample_index(0)
    root_motion_index = motion.body_names.index(cfg["root_body"])
    data.qpos[root_qpos : root_qpos + 3] = initial["body_pos_w"][root_motion_index]
    data.qpos[root_qpos + 3 : root_qpos + 7] = initial["body_quat_w"][root_motion_index]
    data.qpos[qpos_ids] = initial["joint_pos"]
    data.qvel[root_qvel : root_qvel + 3] = initial["body_lin_vel_w"][root_motion_index]
    # MuJoCo stores the rotational part of a free-joint qvel in the body's
    # local frame, while MimicLite motion references store angular velocity in
    # world coordinates.
    data.qvel[root_qvel + 3 : root_qvel + 6] = _quat_rotate_inverse(
        initial["body_quat_w"][root_motion_index],
        initial["body_ang_vel_w"][root_motion_index],
    )
    data.qvel[qvel_ids] = initial["joint_vel"]
    if args.randomization:
        command_randomization = cfg["raw"].get("command_randomization", {})
        data.qpos[qpos_ids] += rng.uniform(
            -float(command_randomization.get("init_joint_pos_noise", 0.0)),
            float(command_randomization.get("init_joint_pos_noise", 0.0)),
            size=len(qpos_ids),
        )
        data.qvel[qvel_ids] += rng.uniform(
            -float(command_randomization.get("init_joint_vel_noise", 0.0)),
            float(command_randomization.get("init_joint_vel_noise", 0.0)),
            size=len(qvel_ids),
        )
    mujoco.mj_forward(model, data)
    target = data.qpos[qpos_ids].copy()
    previous_action = np.zeros(len(qpos_ids), dtype=np.float64)
    applied_action = previous_action.copy()
    control_index = 0
    start_wall = time.monotonic()
    root_vel_cfg = cfg["raw"].get("randomization", {}).get("perturb_root_vel", {})
    next_root_perturb_s = (
        _sample_range(rng, [root_vel_cfg.get("min_s", 4.0), root_vel_cfg.get("max_s", 6.0)])
        if args.randomization and root_vel_cfg
        else float("inf")
    )

    viewer = None
    ghost_option = None
    ghost_perturb = None
    if args.reference_ghost:
        ghost_option = mujoco.MjvOption()
        mujoco.mjv_defaultOption(ghost_option)
        ghost_perturb = mujoco.MjvPerturb()
        mujoco.mjv_defaultPerturb(ghost_perturb)
    if not args.headless:
        from mujoco import viewer as mujoco_viewer

        viewer = mujoco_viewer.launch_passive(model, data)
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = root_body_id
        viewer.cam.distance = 2.5
    try:
        while viewer is None or viewer.is_running():
            if args.duration > 0 and data.time >= args.duration:
                break
            if data.time >= next_root_perturb_s:
                axes = ("x", "y", "z", "roll", "pitch", "yaw")
                delta = np.asarray(
                    [_sample_range(rng, root_vel_cfg.get(axis, [0.0, 0.0])) for axis in axes]
                )
                data.qvel[root_qvel : root_qvel + 6] += delta
                next_root_perturb_s += _sample_range(
                    rng,
                    [root_vel_cfg.get("min_s", 4.0), root_vel_cfg.get("max_s", 6.0)],
                )
                print("[randomization] root_velocity_delta=" + json.dumps(delta.tolist()))
            root_quat = data.qpos[root_qpos + 3 : root_qpos + 7].copy()
            # The rotational free-joint qvel is already body-local in MuJoCo.
            root_ang_vel_b = data.qvel[root_qvel + 3 : root_qvel + 6].copy()
            gravity_b = _quat_rotate_inverse(root_quat, np.array([0.0, 0.0, -1.0]))
            builder.push_robot_state(
                root_ang_vel=root_ang_vel_b,
                projected_gravity=gravity_b,
                joint_pos=data.qpos[qpos_ids] - cfg["offset"],
                joint_vel=data.qvel[qvel_ids],
            )
            refs = [motion.sample_index(control_index + offset) for offset in cfg["future"]]
            policy_values = builder.policy_input()
            command_values = builder.command_input(
                    robot_root_pos=data.qpos[root_qpos : root_qpos + 3],
                    robot_root_quat=root_quat,
                    reference_frames=refs,
                    root_body_index=root_motion_index,
                )
            feed = {
                "policy": match_onnx_input_rank(policy_values, input_shapes["policy"]),
                command_input_name: match_onnx_input_rank(
                    command_values, input_shapes[command_input_name]
                ),
            }
            action = np.asarray(policy.run(["action"], feed)[0]).reshape(-1)
            if action.shape != (len(motion.joint_names),) or not np.all(np.isfinite(action)):
                raise RuntimeError(f"Invalid policy action shape/values: {action.shape}")
            builder.push_action(action)
            action_randomization = cfg["raw"].get("action_randomization", {})
            delay = (
                int(rng.integers(int(action_randomization.get("min_delay", 0)), int(action_randomization.get("max_delay", 0)) + 1))
                if args.randomization
                else 0
            )
            alpha_range = action_randomization.get("alpha_range", [1.0, 1.0])
            alpha = _sample_range(rng, alpha_range) if args.randomization else 1.0
            for substep in range(steps_per_control):
                delayed_action = previous_action if substep < delay else action
                applied_action += alpha * (delayed_action - applied_action)
                target = action_to_position_target(applied_action, cfg["scale"], cfg["offset"])
                torque = pd_torque(
                    target,
                    data.qpos[qpos_ids],
                    data.qvel[qvel_ids],
                    cfg["kp"],
                    cfg["kd"],
                    effort,
                )
                if args.tn_motor:
                    torque = clip_torque_by_speed(
                        torque, data.qvel[qvel_ids], motion.joint_names, effort
                    )
                data.ctrl[actuator_ids] = torque
                mujoco.mj_step(model, data)
            previous_action = action.copy()
            control_index += 1
            if viewer is not None:
                if args.reference_ghost:
                    ghost_ref = motion.sample_index(control_index)
                    reference_data.qpos[root_qpos : root_qpos + 3] = (
                        ghost_ref["body_pos_w"][root_motion_index]
                    )
                    reference_data.qpos[root_qpos + 3 : root_qpos + 7] = (
                        ghost_ref["body_quat_w"][root_motion_index]
                    )
                    reference_data.qpos[qpos_ids] = ghost_ref["joint_pos"]
                    mujoco.mj_forward(model, reference_data)
                    with viewer.lock():
                        viewer.user_scn.ngeom = 0
                        _append_reference_ghost(
                            model,
                            reference_data,
                            ghost_option,
                            ghost_perturb,
                            viewer.user_scn,
                            args.reference_ghost_color,
                        )
                viewer.sync()
            if args.realtime:
                deadline = start_wall + control_index * control_dt
                time.sleep(max(0.0, deadline - time.monotonic()))
    finally:
        if viewer is not None:
            if args.reference_ghost:
                with viewer.lock():
                    viewer.user_scn.ngeom = 0
                viewer.sync()
            viewer.close()
            # The passive viewer owns a render thread. Let it release the user
            # scene before reference_data and model leave scope.
            time.sleep(0.1)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True, help="Policy ONNX from play.py")
    parser.add_argument("--config", type=Path, help="Legacy deploy YAML; normally omitted because metadata is embedded in policy ONNX")
    parser.add_argument("--motion", type=Path, required=True, help="Motion ONNX")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--provider", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--control-dt", type=float)
    parser.add_argument("--physics-dt", type=float)
    parser.add_argument(
        "--tn-motor", action=argparse.BooleanOptionalAction, default=True,
        help="Apply the L0 V5 training torque-speed envelopes",
    )
    parser.add_argument("--duration", type=float, default=0.0, help="Seconds; 0 runs until viewer closes/motion continues clamped")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--realtime", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--randomization", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--reference-ghost",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Overlay the reference pose as a translucent second robot in the viewer",
    )
    parser.add_argument(
        "--reference-ghost-color",
        type=float,
        nargs=4,
        metavar=("R", "G", "B", "A"),
        default=(0.15, 0.75, 1.0, 0.35),
        help="RGBA color for the reference ghost",
    )
    parser.add_argument(
        "--seed",
        type=int,
        help="Random seed; omitted uses fresh entropy on every run.",
    )
    return parser


def main() -> None:
    run(_parser().parse_args())


if __name__ == "__main__":
    main()
