#!/usr/bin/env python3
"""Headless MuJoCo validation for the one-input ROS2 MimicLite policy."""

from __future__ import annotations

import argparse
from collections import deque
from datetime import datetime
from pathlib import Path
import runpy
import time

import imageio.v2 as imageio
import mujoco
import numpy as np
import onnxruntime as ort
import yaml

from run_l0_v2_mimic_lite_onnx_mujoco import (
    MotionOnnx,
    _joint_addresses,
    _quat_conjugate,
    _quat_multiply,
    _quat_normalize,
    _quat_rotate_inverse,
    _quat_to_matrix,
    _root_addresses,
    _yaw_quaternion,
    action_to_position_target,
    pd_torque,
)


HISTORY_STEPS = (0, 1, 2, 3, 4, 8, 16)

# Use the same V5 motor assignment and digitized TN curves as training.
_V5 = runpy.run_path(
    str(Path(__file__).resolve().parents[4] / "l0_v5_description/l0_constants.py")
)
TN_TABLES = {
    name: (curve["speed"], curve["torque"])
    for name, curve in _V5["MOTOR_TN_TABLES"].items()
}
JOINT_MOTORS = _V5["JOINT_MOTORS"]


def _motor_type(joint_name: str) -> str:
    try:
        return JOINT_MOTORS[joint_name]
    except KeyError as exc:
        raise ValueError(f"No L0 V5 TN motor table for joint: {joint_name}") from exc


def clip_torque_by_speed(
    torque: np.ndarray,
    joint_vel: np.ndarray,
    joint_names: list[str],
    effort_limit: np.ndarray,
) -> np.ndarray:
    """Apply the same mirrored TN envelope as TnMotorActuator in MJLab."""
    available = np.empty_like(torque)
    for index, joint_name in enumerate(joint_names):
        speeds, torques = TN_TABLES[_motor_type(joint_name)]
        available[index] = np.interp(
            abs(joint_vel[index]), speeds, torques, left=torques[0], right=0.0
        )
    available = np.minimum(available, np.abs(effort_limit))
    return np.clip(torque, -available, available)


def anchor_orientation_6d(
    robot_initial: np.ndarray,
    robot: np.ndarray,
    motion_initial: np.ndarray,
    motion: np.ndarray,
) -> np.ndarray:
    robot_no_yaw = _quat_multiply(_quat_conjugate(_yaw_quaternion(robot_initial)), robot)
    motion_no_yaw = _quat_multiply(_quat_conjugate(_yaw_quaternion(motion_initial)), motion)
    relative = _quat_multiply(_quat_conjugate(robot_no_yaw), motion_no_yaw)
    matrix = _quat_to_matrix(relative)
    return matrix[:, :2].reshape(-1).astype(np.float32)


def selected_history(history: deque[np.ndarray]) -> np.ndarray:
    newest = list(reversed(history))
    return np.concatenate([newest[index] for index in HISTORY_STEPS])[None].astype(np.float32)


def _required_mujoco_id(
    model: mujoco.MjModel, object_type: mujoco.mjtObj, name: str
) -> int:
    object_id = mujoco.mj_name2id(model, object_type, name)
    if object_id < 0:
        raise ValueError(f"MuJoCo model has no required object {name!r}")
    return object_id


def _append_reference_ghost(
    model: mujoco.MjModel,
    reference_data: mujoco.MjData,
    option: mujoco.MjvOption,
    perturb: mujoco.MjvPerturb,
    scene: mujoco.MjvScene,
    color: list[float] | tuple[float, float, float, float],
) -> None:
    """Append translucent reference geoms to a viewer or renderer scene."""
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


def run(args: argparse.Namespace) -> None:
    with args.config.open(encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream)["RobotCfg"]
    motion = MotionOnnx(args.reference_motion)
    joint_names = list(cfg["joint_order_isaac"])
    if motion.joint_names != joint_names:
        raise ValueError("Motion and rl_config joint order differ")
    model = mujoco.MjModel.from_xml_path(str(args.model))
    data = mujoco.MjData(model)
    reference_data = mujoco.MjData(model)
    model.opt.timestep = args.physics_dt
    control_dt = 1.0 / float(cfg["policy_frequency"])
    substeps = round(control_dt / model.opt.timestep)
    if not np.isclose(substeps * model.opt.timestep, control_dt):
        raise ValueError("control period must be divisible by physics timestep")
    qpos_ids, qvel_ids, actuator_ids = _joint_addresses(model, joint_names)
    root_qpos, root_qvel, root_body_id = _root_addresses(model, "base_link")
    head_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "neck_roll_link")
    hand_body_ids = np.asarray([
        mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, "left_elbow_roll_link"
        ),
        mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, "right_elbow_roll_link"
        ),
    ])
    hand_endpoint_offsets = np.stack(
        [
            model.geom_pos[
                _required_mujoco_id(
                    model,
                    mujoco.mjtObj.mjOBJ_GEOM,
                    f"{side}_elbow_roll_link_collision",
                )
            ].copy()
            for side in ("left", "right")
        ]
    )
    effort = np.maximum(
        np.abs(model.actuator_forcerange[actuator_ids, 0]),
        np.abs(model.actuator_forcerange[actuator_ids, 1]),
    )
    scale = np.asarray(cfg["action_scale"], dtype=np.float64)
    offset = np.asarray(cfg["default_joint_angles"], dtype=np.float64)
    kp = np.asarray(cfg["kps"], dtype=np.float64)
    kd = np.asarray(cfg["kds"], dtype=np.float64)

    initial = motion.sample_index(0)
    root_motion_index = motion.body_names.index("base_link")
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
    rng = np.random.default_rng(args.seed)
    if args.randomization:
        data.qpos[qpos_ids] += rng.uniform(-0.02, 0.02, len(qpos_ids))
        data.qvel[qvel_ids] += rng.uniform(-0.05, 0.05, len(qvel_ids))
        model.geom_friction[:, 0] *= rng.uniform(0.7, 1.3)
    mujoco.mj_forward(model, data)

    policy = ort.InferenceSession(str(args.policy), providers=["CPUExecutionProvider"])
    if [(item.name, item.shape) for item in policy.get_inputs()] != [("obs", [1, 560])]:
        raise ValueError("Expected monolithic policy input obs[1,560]")
    history = deque(
        (np.zeros(80, dtype=np.float32) for _ in range(max(HISTORY_STEPS) + 1)),
        maxlen=max(HISTORY_STEPS) + 1,
    )
    previous_action = np.zeros(21, dtype=np.float64)
    applied_action = np.zeros(21, dtype=np.float64)
    action_delay = args.action_delay
    action_alpha = args.action_alpha
    if args.randomization:
        action_delay = int(rng.integers(args.min_action_delay, args.max_action_delay + 1))
        action_alpha = float(rng.uniform(args.min_action_alpha, args.max_action_alpha))
    if not 0 <= action_delay < substeps:
        raise ValueError(f"action delay must be in [0, {substeps - 1}] physics substeps")
    if not 0.0 < action_alpha <= 1.0:
        raise ValueError("action alpha must be in (0, 1]")
    robot_initial_quat = _quat_normalize(data.qpos[root_qpos + 3 : root_qpos + 7].copy())
    motion_initial_quat = _quat_normalize(initial["body_quat_w"][root_motion_index])
    metrics = {
        "min_root_height": float("inf"),
        "max_tilt_deg": 0.0,
        "max_abs_action": 0.0,
        "max_abs_joint_pos": 0.0,
        "max_abs_joint_vel": 0.0,
        "max_joint_tracking_error": 0.0,
    }
    joint_squared_error_sum = np.zeros(len(joint_names), dtype=np.float64)
    joint_absolute_error_sum = np.zeros(len(joint_names), dtype=np.float64)
    head_angle_squared_error_sum = 0.0
    head_angle_absolute_error_sum = 0.0
    head_angle_max_error = 0.0
    hand_position_squared_error_sum = np.zeros(2, dtype=np.float64)
    hand_position_error_sum = np.zeros(2, dtype=np.float64)
    hand_position_max_error = np.zeros(2, dtype=np.float64)
    hand_orientation_squared_error_sum = np.zeros(2, dtype=np.float64)
    hand_orientation_absolute_error_sum = np.zeros(2, dtype=np.float64)
    hand_orientation_max_error = np.zeros(2, dtype=np.float64)
    hand_relative_position_squared_error_sum = np.zeros(2, dtype=np.float64)
    hand_relative_position_error_sum = np.zeros(2, dtype=np.float64)
    hand_relative_orientation_squared_error_sum = np.zeros(2, dtype=np.float64)
    hand_relative_orientation_absolute_error_sum = np.zeros(2, dtype=np.float64)
    root_position_squared_error_sum = 0.0
    root_position_error_sum = 0.0
    steps = int(np.ceil(args.duration / control_dt)) if args.duration > 0 else None
    viewer = None
    if not args.headless:
        from mujoco import viewer as mujoco_viewer

        viewer = mujoco_viewer.launch_passive(model, data)
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = root_body_id
        viewer.cam.distance = 2.5
        viewer.cam.azimuth = 135.0
        viewer.cam.elevation = -20.0
    video_path = None
    video_writer = None
    renderer = None
    record_camera = None
    ghost_option = None
    ghost_perturb = None
    if args.reference_ghost:
        ghost_option = mujoco.MjvOption()
        mujoco.mjv_defaultOption(ghost_option)
        ghost_perturb = mujoco.MjvPerturb()
        mujoco.mjv_defaultPerturb(ghost_perturb)
    if args.record:
        video_path = args.record_path
        if video_path is None:
            video_path = args.record_dir / f"sim2sim-{datetime.now():%Y%m%d-%H%M%S}.mp4"
        video_path = video_path.expanduser().resolve()
        video_path.parent.mkdir(parents=True, exist_ok=True)
        video_writer = imageio.get_writer(
            str(video_path), fps=round(1.0 / control_dt), codec="libx264"
        )
        renderer = mujoco.Renderer(model, height=args.record_height, width=args.record_width)
        record_camera = mujoco.MjvCamera()
        record_camera.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        record_camera.trackbodyid = root_body_id
        record_camera.distance = 2.5
        record_camera.azimuth = 135.0
        record_camera.elevation = -20.0
    control_index = 0
    start_wall = time.monotonic()
    while (steps is None or control_index < steps) and (
        viewer is None or viewer.is_running()
    ):
        ref = motion.sample_index(control_index)
        ref_quat = _quat_normalize(ref["body_quat_w"][root_motion_index])
        robot_quat = _quat_normalize(data.qpos[root_qpos + 3 : root_qpos + 7].copy())
        # The rotational free-joint qvel is already body-local in MuJoCo.
        root_ang_vel_b = data.qvel[root_qvel + 3 : root_qvel + 6].copy()
        frame = np.concatenate(
            (
                ref["body_pos_w"][root_motion_index],
                ref_quat,
                np.asarray([min(control_index, motion.num_frames - 1)]),
                anchor_orientation_6d(robot_initial_quat, robot_quat, motion_initial_quat, ref_quat),
                root_ang_vel_b,
                data.qpos[qpos_ids] - offset,
                data.qvel[qvel_ids],
                previous_action,
            )
        ).astype(np.float32)
        if frame.shape != (80,) or not np.all(np.isfinite(frame)):
            raise RuntimeError("Invalid deploy observation frame")
        history.append(frame)
        action = policy.run(["actions"], {"obs": selected_history(history)})[0].reshape(-1)
        if action.shape != (21,) or not np.all(np.isfinite(action)):
            raise RuntimeError("Policy produced invalid action")
        for substep in range(substeps):
            delayed_action = previous_action if substep < action_delay else action
            applied_action += action_alpha * (delayed_action - applied_action)
            target = action_to_position_target(applied_action, scale, offset)
            torque = pd_torque(
                target, data.qpos[qpos_ids], data.qvel[qvel_ids], kp, kd, effort
            )
            if args.tn_motor:
                torque = clip_torque_by_speed(
                    torque, data.qvel[qvel_ids], joint_names, effort
                )
            data.ctrl[actuator_ids] = torque
            mujoco.mj_step(model, data)
        if args.randomization and control_index == int(2.0 / control_dt):
            data.qvel[root_qvel : root_qvel + 6] += np.asarray([0.25, -0.15, 0.1, 0.15, -0.1, 0.1])
        previous_action = action.astype(np.float64)
        gravity = _quat_rotate_inverse(robot_quat, np.asarray([0.0, 0.0, -1.0]))
        tilt = np.degrees(np.arccos(np.clip(-gravity[2], -1.0, 1.0)))
        metrics["min_root_height"] = min(metrics["min_root_height"], float(data.qpos[root_qpos + 2]))
        metrics["max_tilt_deg"] = max(metrics["max_tilt_deg"], float(tilt))
        metrics["max_abs_action"] = max(metrics["max_abs_action"], float(np.max(np.abs(action))))
        metrics["max_abs_joint_pos"] = max(metrics["max_abs_joint_pos"], float(np.max(np.abs(data.qpos[qpos_ids]))))
        metrics["max_abs_joint_vel"] = max(metrics["max_abs_joint_vel"], float(np.max(np.abs(data.qvel[qvel_ids]))))
        metrics["max_joint_tracking_error"] = max(
            metrics["max_joint_tracking_error"], float(np.max(np.abs(data.qpos[qpos_ids] - ref["joint_pos"])))
        )
        joint_error = data.qpos[qpos_ids] - ref["joint_pos"]
        joint_squared_error_sum += np.square(joint_error)
        joint_absolute_error_sum += np.abs(joint_error)
        reference_data.qpos[root_qpos : root_qpos + 3] = ref["body_pos_w"][
            root_motion_index
        ]
        reference_data.qpos[root_qpos + 3 : root_qpos + 7] = ref_quat
        reference_data.qpos[qpos_ids] = ref["joint_pos"]
        mujoco.mj_forward(model, reference_data)
        target_head_quat = _quat_normalize(reference_data.xquat[head_body_id].copy())
        robot_head_quat = _quat_normalize(data.xquat[head_body_id].copy())
        head_angle_error = 2.0 * np.arccos(
            np.clip(abs(float(np.dot(target_head_quat, robot_head_quat))), 0.0, 1.0)
        )
        head_angle_squared_error_sum += head_angle_error * head_angle_error
        head_angle_absolute_error_sum += head_angle_error
        head_angle_max_error = max(head_angle_max_error, head_angle_error)
        robot_hand_positions = np.stack([
            data.xpos[body_id]
            + _quat_to_matrix(data.xquat[body_id]) @ endpoint_offset
            for body_id, endpoint_offset in zip(
                hand_body_ids, hand_endpoint_offsets
            )
        ])
        target_hand_positions = np.stack([
            reference_data.xpos[body_id]
            + _quat_to_matrix(reference_data.xquat[body_id]) @ endpoint_offset
            for body_id, endpoint_offset in zip(
                hand_body_ids, hand_endpoint_offsets
            )
        ])
        hand_position_error = np.linalg.norm(
            robot_hand_positions - target_hand_positions, axis=1
        )
        hand_orientation_error = np.asarray([
            2.0
            * np.arccos(
                np.clip(
                    abs(
                        float(
                            np.dot(
                                data.xquat[body_id],
                                reference_data.xquat[body_id],
                            )
                        )
                    ),
                    0.0,
                    1.0,
                )
            )
            for body_id in hand_body_ids
        ])
        robot_root_position = data.qpos[root_qpos : root_qpos + 3]
        target_root_position = ref["body_pos_w"][root_motion_index]
        metric_robot_quat = _quat_normalize(
            data.qpos[root_qpos + 3 : root_qpos + 7].copy()
        )
        robot_hand_positions_root = np.stack([
            _quat_rotate_inverse(
                metric_robot_quat, position - robot_root_position
            )
            for position in robot_hand_positions
        ])
        target_hand_positions_root = np.stack([
            _quat_rotate_inverse(ref_quat, position - target_root_position)
            for position in target_hand_positions
        ])
        hand_relative_position_error = np.linalg.norm(
            robot_hand_positions_root - target_hand_positions_root, axis=1
        )
        robot_hand_quats_root = [
            _quat_multiply(_quat_conjugate(metric_robot_quat), data.xquat[body_id])
            for body_id in hand_body_ids
        ]
        target_hand_quats_root = [
            _quat_multiply(
                _quat_conjugate(ref_quat), reference_data.xquat[body_id]
            )
            for body_id in hand_body_ids
        ]
        hand_relative_orientation_error = np.asarray([
            2.0 * np.arccos(np.clip(abs(float(np.dot(robot, target))), 0.0, 1.0))
            for robot, target in zip(
                robot_hand_quats_root, target_hand_quats_root
            )
        ])
        root_position_error = np.linalg.norm(
            robot_root_position - target_root_position
        )
        hand_position_squared_error_sum += np.square(hand_position_error)
        hand_position_error_sum += hand_position_error
        hand_position_max_error = np.maximum(
            hand_position_max_error, hand_position_error
        )
        hand_orientation_squared_error_sum += np.square(hand_orientation_error)
        hand_orientation_absolute_error_sum += hand_orientation_error
        hand_orientation_max_error = np.maximum(
            hand_orientation_max_error, hand_orientation_error
        )
        hand_relative_position_squared_error_sum += np.square(
            hand_relative_position_error
        )
        hand_relative_position_error_sum += hand_relative_position_error
        hand_relative_orientation_squared_error_sum += np.square(
            hand_relative_orientation_error
        )
        hand_relative_orientation_absolute_error_sum += (
            hand_relative_orientation_error
        )
        root_position_squared_error_sum += root_position_error * root_position_error
        root_position_error_sum += root_position_error
        if not np.all(np.isfinite(data.qpos)) or not np.all(np.isfinite(data.qvel)):
            raise RuntimeError(f"Simulation became non-finite at control step {control_index}")
        control_index += 1
        if viewer is not None:
            if args.reference_ghost:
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
        if video_writer is not None and renderer is not None and record_camera is not None:
            renderer.update_scene(data, camera=record_camera)
            if args.reference_ghost:
                _append_reference_ghost(
                    model,
                    reference_data,
                    ghost_option,
                    ghost_perturb,
                    renderer.scene,
                    args.reference_ghost_color,
                )
            video_writer.append_data(renderer.render())
    if viewer is not None:
        if args.reference_ghost:
            with viewer.lock():
                viewer.user_scn.ngeom = 0
            viewer.sync()
        viewer.close()
        # launch_passive owns a render thread; allow it to release the user
        # scene before reference_data and model leave scope.
        time.sleep(0.1)
    if video_writer is not None:
        video_writer.close()
    if renderer is not None:
        renderer.close()
    print("SIM2SIM_PASS")
    print(f"duration={data.time:.3f}s control_steps={control_index} randomization={args.randomization}")
    print(
        f"physics_dt={model.opt.timestep:g} action_delay={action_delay} "
        f"action_alpha={action_alpha:.6g} tn_motor={args.tn_motor}"
    )
    joint_rmse = np.sqrt(joint_squared_error_sum / control_index)
    joint_mae = joint_absolute_error_sum / control_index
    lower_count = 12
    metrics["lower_joint_tracking_rmse"] = float(
        np.sqrt(np.mean(joint_squared_error_sum[:lower_count]) / control_index)
    )
    metrics["upper_joint_tracking_rmse"] = float(
        np.sqrt(np.mean(joint_squared_error_sum[lower_count:]) / control_index)
    )
    metrics["lower_joint_tracking_mae"] = float(
        np.mean(joint_absolute_error_sum[:lower_count]) / control_index
    )
    metrics["upper_joint_tracking_mae"] = float(
        np.mean(joint_absolute_error_sum[lower_count:]) / control_index
    )
    metrics["head_orientation_rmse_deg"] = float(
        np.degrees(np.sqrt(head_angle_squared_error_sum / control_index))
    )
    metrics["head_orientation_mae_deg"] = float(
        np.degrees(head_angle_absolute_error_sum / control_index)
    )
    metrics["head_orientation_max_error_deg"] = float(
        np.degrees(head_angle_max_error)
    )
    metrics["hand_endpoint_position_rmse_m"] = float(
        np.sqrt(np.mean(hand_position_squared_error_sum) / control_index)
    )
    metrics["hand_endpoint_position_mean_error_m"] = float(
        np.mean(hand_position_error_sum) / control_index
    )
    metrics["hand_endpoint_position_max_error_m"] = float(
        np.max(hand_position_max_error)
    )
    metrics["hand_endpoint_orientation_rmse_deg"] = float(
        np.degrees(
            np.sqrt(np.mean(hand_orientation_squared_error_sum) / control_index)
        )
    )
    metrics["hand_endpoint_orientation_mae_deg"] = float(
        np.degrees(np.mean(hand_orientation_absolute_error_sum) / control_index)
    )
    metrics["hand_endpoint_orientation_max_error_deg"] = float(
        np.degrees(np.max(hand_orientation_max_error))
    )
    metrics["hand_endpoint_root_relative_position_rmse_m"] = float(
        np.sqrt(np.mean(hand_relative_position_squared_error_sum) / control_index)
    )
    metrics["hand_endpoint_root_relative_position_mean_error_m"] = float(
        np.mean(hand_relative_position_error_sum) / control_index
    )
    metrics["hand_endpoint_root_relative_orientation_rmse_deg"] = float(
        np.degrees(
            np.sqrt(
                np.mean(hand_relative_orientation_squared_error_sum)
                / control_index
            )
        )
    )
    metrics["hand_endpoint_root_relative_orientation_mae_deg"] = float(
        np.degrees(
            np.mean(hand_relative_orientation_absolute_error_sum) / control_index
        )
    )
    metrics["root_position_rmse_m"] = float(
        np.sqrt(root_position_squared_error_sum / control_index)
    )
    metrics["root_position_mean_error_m"] = float(
        root_position_error_sum / control_index
    )
    for name, value in metrics.items():
        print(f"{name}={value:.8g}")
    for name, rmse, mae in zip(joint_names, joint_rmse, joint_mae):
        print(f"joint_tracking_rmse/{name}={rmse:.8g}")
        print(f"joint_tracking_mae/{name}={mae:.8g}")
    if video_path is not None:
        print(f"video={video_path}")


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--reference-motion", type=Path, required=True)
    parser.add_argument(
        "--model",
        type=Path,
        default=root.parents[1] / "l0_v5_description/mjcf/l0.xml",
    )
    parser.add_argument("--duration", type=float, default=5.0)
    parser.add_argument(
        "--physics-dt", type=float, default=0.005,
        help="MuJoCo step; 0.005 matches native MimicLite/MJLab training",
    )
    parser.add_argument(
        "--action-delay", type=int, default=0,
        help="Fixed delay in physics substeps when randomization is disabled",
    )
    parser.add_argument(
        "--action-alpha", type=float, default=1.0,
        help="Fixed per-substep action LPF coefficient when randomization is disabled",
    )
    parser.add_argument("--min-action-delay", type=int, default=1)
    parser.add_argument("--max-action-delay", type=int, default=3)
    parser.add_argument("--min-action-alpha", type=float, default=0.8)
    parser.add_argument("--max-action-alpha", type=float, default=1.0)
    parser.add_argument(
        "--tn-motor", action=argparse.BooleanOptionalAction, default=True,
        help="Apply the L0 V5 training torque-speed envelopes",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--randomization", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--headless", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--realtime", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--record", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--record-path", type=Path)
    parser.add_argument("--record-dir", type=Path, default=root / "sim2sim_save")
    parser.add_argument("--record-width", type=int, default=1280)
    parser.add_argument("--record-height", type=int, default=720)
    parser.add_argument(
        "--reference-ghost",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Overlay the reference pose as a translucent second robot in the viewer and recordings",
    )
    parser.add_argument(
        "--reference-ghost-color",
        type=float,
        nargs=4,
        metavar=("R", "G", "B", "A"),
        default=(0.15, 0.75, 1.0, 0.35),
        help="RGBA color for the reference ghost",
    )
    run(parser.parse_args())


if __name__ == "__main__":
    main()
