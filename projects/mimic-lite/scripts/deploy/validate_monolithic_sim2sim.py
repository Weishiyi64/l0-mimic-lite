#!/usr/bin/env python3
"""Headless MuJoCo validation for the one-input ROS2 MimicLite policy."""

from __future__ import annotations

import argparse
from collections import deque
from datetime import datetime
from pathlib import Path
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


def run(args: argparse.Namespace) -> None:
    with args.config.open(encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream)["RobotCfg"]
    motion = MotionOnnx(args.reference_motion)
    joint_names = list(cfg["joint_order_isaac"])
    if motion.joint_names != joint_names:
        raise ValueError("Motion and rl_config joint order differ")
    model = mujoco.MjModel.from_xml_path(str(args.model))
    data = mujoco.MjData(model)
    model.opt.timestep = args.physics_dt
    control_dt = 1.0 / float(cfg["policy_frequency"])
    substeps = round(control_dt / model.opt.timestep)
    if not np.isclose(substeps * model.opt.timestep, control_dt):
        raise ValueError("control period must be divisible by physics timestep")
    qpos_ids, qvel_ids, actuator_ids = _joint_addresses(model, joint_names)
    root_qpos, root_qvel, root_body_id = _root_addresses(model, "base_link")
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
    data.qvel[root_qvel + 3 : root_qvel + 6] = initial["body_ang_vel_w"][root_motion_index]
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
        root_ang_vel_b = _quat_rotate_inverse(
            robot_quat, data.qvel[root_qvel + 3 : root_qvel + 6]
        )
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
        target = action_to_position_target(action, scale, offset)
        for _ in range(substeps):
            data.ctrl[actuator_ids] = pd_torque(
                target, data.qpos[qpos_ids], data.qvel[qvel_ids], kp, kd, effort
            )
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
        if not np.all(np.isfinite(data.qpos)) or not np.all(np.isfinite(data.qvel)):
            raise RuntimeError(f"Simulation became non-finite at control step {control_index}")
        control_index += 1
        if viewer is not None:
            viewer.sync()
            if args.realtime:
                deadline = start_wall + control_index * control_dt
                time.sleep(max(0.0, deadline - time.monotonic()))
        if video_writer is not None and renderer is not None and record_camera is not None:
            renderer.update_scene(data, camera=record_camera)
            video_writer.append_data(renderer.render())
    if viewer is not None:
        viewer.close()
    if video_writer is not None:
        video_writer.close()
    if renderer is not None:
        renderer.close()
    print("SIM2SIM_PASS")
    print(f"duration={data.time:.3f}s control_steps={control_index} randomization={args.randomization}")
    for name, value in metrics.items():
        print(f"{name}={value:.8g}")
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
        default=root / "mimic_lite/assets/l0_v2/xmls/l0_v2_sim2sim.xml",
    )
    parser.add_argument("--duration", type=float, default=5.0)
    parser.add_argument("--physics-dt", type=float, default=0.002)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--randomization", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--headless", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--realtime", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--record", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--record-path", type=Path)
    parser.add_argument("--record-dir", type=Path, default=root / "sim2sim_save")
    parser.add_argument("--record-width", type=int, default=1280)
    parser.add_argument("--record-height", type=int, default=720)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
