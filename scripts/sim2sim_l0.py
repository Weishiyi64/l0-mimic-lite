"""
Sim2Sim MuJoCo Simulation with ONNX Policy for L0 Robot

Usage:
    python sim2sim_l0.py
    python sim2sim_l0.py --record
    python sim2sim_l0.py --policy ./path/to/policy.onnx --record --record-dir ./my_recordings

Gamepad Controls (Xbox / 北通 / PS4 / PS5 手柄，自动识别):
    左摇杆 Y轴 (上下): 前进/后退速度 (vx)
    左摇杆 X轴 (左右): 左移/右移速度 (vy)
    右摇杆 X轴 (左右): 左转/右转 (dyaw)
    关闭窗口: 退出

Keyboard Controls (键盘):
    8/2: 前进/后退 (vx)
    4/6: 左移/右移 (vy)
    7/1: 左转 (dyaw)
    9/3: 右转 (dyaw)
    0: 归位（全部清零）
"""

import os
import sys
import time
import argparse
import json
import warnings
from collections import deque
from pathlib import Path
from datetime import datetime

REPO_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT_STR = str(REPO_ROOT)
if REPO_ROOT_STR in sys.path:
    sys.path.remove(REPO_ROOT_STR)
sys.path.insert(0, REPO_ROOT_STR)

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

from src.assets.robots.luvbotic_l0.l0_constants import (
    L0_MOTOR_TN_TABLES,
    L0_SIM2REAL_DELAY_LAG_RANGE,
)
L0_SIM2REAL_DELAY_LAG_RANGE = (2, 8)
from src.assets.robots.luvbotic_l0.v5_parameters import JOINT_MOTORS, MOTOR_SPECS

import numpy as np
import matplotlib.pyplot as plt

import mujoco
import mujoco.viewer
import onnx
import onnxruntime

try:
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    warnings.filterwarnings("ignore", message="pkg_resources is deprecated as an API.*")
    # GLFW owns the MuJoCo window. SDL is used only for controller input:
    # give its event pump a dummy display instead of another X11 connection.
    # This avoids SDL querying a GLFW window while it is being destroyed.
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS", "1")
    import pygame
    PYGAME_AVAILABLE = True
except ImportError:
    PYGAME_AVAILABLE = False
    print("[WARNING] pygame not installed. Install with: pip install pygame")

try:
    from pynput import keyboard as pynput_keyboard
    PYNPUT_AVAILABLE = True
except ImportError:
    PYNPUT_AVAILABLE = False
    print("[WARNING] pynput not installed. Install with: pip install pynput")

try:
    import imageio
    IMAGEIO_AVAILABLE = True
except ImportError:
    IMAGEIO_AVAILABLE = False


# --- Config ---

XML_PATH           = "./src/assets/robots/luvbotic_l0/xmls/l0_deploy_symmetric.xml"
SIMULATION_DT      = 0.001
CONTROL_DECIMATION = 20   # control_dt = SIMULATION_DT * CONTROL_DECIMATION = 0.02s (50 Hz)
TORQUE_FILTER_CUTOFF_HZ = 20.0
TORQUE_FILTER_TC   = 1.0 / (2.0 * np.pi * TORQUE_FILTER_CUTOFF_HZ)
NUM_LEG_JOINTS     = 12
TRAINING_PHYSICS_DT = 0.005
PROJECTED_GRAVITY_NOISE_RANGE = (-0.01, 0.01)

JOINT_ORDER_MJ = [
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

JOINT_ORDER_MJ = [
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

ARM_JOINT_NAMES = (
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_elbow_roll_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_elbow_roll_joint",
)
ARM_JOINT_STIFFNESS = 50.0
ARM_JOINT_DAMPING = 0.04

TN_TORQUE_SCALE = 1.0  # Keep aligned with training cfg.control.tn_torque_scale
# Single source of truth: derived from l0_constants.L0_MOTOR_TN_TABLES. Kept as plain
# dicts so the downstream tbl["speed"] / tbl["torque"] / tbl["max_speed"] accessors work.
MOTOR_TN_TABLES = {
    name: dict(speed=list(t.speed), torque=list(t.torque), max_speed=t.max_speed)
    for name, t in L0_MOTOR_TN_TABLES.items()
}



# --- Input handling ---

class Cmd:
    vx   = 0.0
    vy   = 0.0
    dyaw = 0.0

cmd = Cmd()   # applied command = kb + gamepad, recomputed each loop iteration
kb = Cmd()    # keyboard accumulator (independent of the gamepad sticks)

# Longitudinal command limits. The lower limit becomes 0.0 with
# --no-allow-backward; the upper limit applies to keyboard and gamepad input.
BACKWARD_MIN_VX = -1.0
FORWARD_MAX_VX = 1.6

_keyboard_listener = None


def _key_to_char(key):
    char = getattr(key, "char", None)
    if char is not None:
        return char
    vk = getattr(key, "vk", None)
    if isinstance(vk, int) and 96 <= vk <= 105:
        return str(vk - 96)
    return None


def on_press(key):
    # Keyboard maintains its OWN accumulator (kb). The applied command is
    # kb + gamepad (additive), summed each loop iteration.
    char = _key_to_char(key)
    if char is None:
        return
    if char == "8":
        kb.vx += 0.2
    elif char == "2":
        kb.vx -= 0.2
    elif char == "4":
        kb.vy += 0.1
    elif char == "6":
        kb.vy -= 0.1
    elif char in ("7", "1"):
        kb.dyaw += 0.1
    elif char in ("9", "3"):
        kb.dyaw -= 0.1
    elif char == "0":
        kb.vx = kb.vy = kb.dyaw = 0.0
    kb.vx = np.clip(kb.vx, BACKWARD_MIN_VX, FORWARD_MAX_VX)
    print(f"[kb] vx={kb.vx:.1f}, vy={kb.vy:.1f}, dyaw={kb.dyaw:.1f}")


def on_release(key):
    if key == pynput_keyboard.Key.esc:
        return False


# Axis profiles for different controller types
# Each profile: (AXIS_LEFT_X, AXIS_LEFT_Y, AXIS_RIGHT_X)
GAMEPAD_PROFILES = {
    "xbox":  (0, 1, 3),  # Xbox One/360: triggers occupy axis 2/5
    "betop": (0, 1, 2),  # 北通: right stick X is axis 2 (no trigger axes in between)
    "ps":    (0, 1, 2),  # PS4/PS5 DualShock/DualSense
}

# Keep controller handles alive for SDL's standardized, driver-specific mapping.
_SDL_GAMEPADS = {}


def _detect_gamepad_profile(name: str) -> str:
    """Infer axis profile from joystick name string."""
    name_lower = name.lower()
    if any(k in name_lower for k in ("xbox", "xinput", "045e")):
        return "xbox"
    if any(k in name_lower for k in ("sony", "dualshock", "dualsense", "ps4", "ps5", "054c")):
        return "ps"
    if any(k in name_lower for k in ("betop", "北通", "bt", "gamepad")):
        return "betop"
    return "xbox"


# Devices that expose a /dev/input/js* node but are not real game controllers
# (e.g. wireless keyboard/mouse dongles often appear as a 2-axis "System Multi Axis").
_GAMEPAD_NAME_BLOCKLIST = ("keyboard", "mouse", "dongle", "multi axis",
                           "consumer control", "system control")


def _looks_like_gamepad(joystick) -> bool:
    """Heuristic: a real gamepad has two analog sticks (>=4 axes) and several buttons."""
    name = joystick.get_name().lower()
    if any(k in name for k in _GAMEPAD_NAME_BLOCKLIST):
        return False
    return joystick.get_numaxes() >= 4 and joystick.get_numbuttons() >= 4


def init_gamepad():
    """Initialize gamepad. Returns (joystick, profile_name), or (None, None) to use keyboard.

    Non-controller devices that merely expose a joystick node (wireless keyboard/mouse
    dongles) are ignored, so they don't silently suppress keyboard control.
    """
    if not PYGAME_AVAILABLE:
        return None, None

    import os, glob as _glob
    # SDL2 on Linux needs an explicit device path to enumerate js nodes. Probe each
    # /dev/input/js* in turn and keep the first that actually looks like a gamepad.
    if "SDL_JOYSTICK_DEVICE" in os.environ:
        candidates = [os.environ["SDL_JOYSTICK_DEVICE"]]
    else:
        candidates = sorted(_glob.glob("/dev/input/js*")) or [None]

    for dev in candidates:
        if dev is not None:
            os.environ["SDL_JOYSTICK_DEVICE"] = dev
        pygame.joystick.quit()
        # Event pumping needs SDL's display subsystem, but no SDL window or
        # audio subsystem is needed for joystick input.
        pygame.display.init()
        pygame.joystick.init()
        if pygame.joystick.get_count() == 0:
            continue

        joystick = pygame.joystick.Joystick(0)
        joystick.init()
        if not _looks_like_gamepad(joystick):
            print(f"[INFO] 忽略非手柄设备 '{joystick.get_name()}' "
                  f"(axes={joystick.get_numaxes()}, buttons={joystick.get_numbuttons()})")
            joystick.quit()
            continue

        name = joystick.get_name()
        profile = _detect_gamepad_profile(name)
        try:
            from pygame._sdl2 import controller
            controller.init()
            if controller.is_controller(0):
                handle = controller.Controller(0)
                _SDL_GAMEPADS[joystick.get_instance_id()] = handle
        except (ImportError, pygame.error) as error:
            print(f"[INFO] SDL 手柄映射不可用，使用 '{profile}' 备用映射: {error}")
        handle = _SDL_GAMEPADS.get(joystick.get_instance_id())
        if handle is not None:
            mapping = handle.get_mapping()
            print(f"[INFO] 检测到手柄: {name} → SDL 标准映射")
            print(f"[INFO] 轴映射: LEFT_X={mapping.get('leftx')}, "
                  f"LEFT_Y={mapping.get('lefty')}, RIGHT_X={mapping.get('rightx')}")
        else:
            print(f"[INFO] 检测到手柄: {name} → '{profile}' 备用映射")
            print(f"[INFO] 轴映射: LEFT_X={GAMEPAD_PROFILES[profile][0]}, "
                  f"LEFT_Y={GAMEPAD_PROFILES[profile][1]}, "
                  f"RIGHT_X={GAMEPAD_PROFILES[profile][2]}")
        return joystick, profile

    print("[INFO] 未检测到有效手柄，使用键盘控制")
    return None, None


def read_gamepad_input(joystick, profile="betop", deadzone=0.15, right_stick_deadzone=0.1,
                       max_vx=FORWARD_MAX_VX, max_vy=0.0, max_dyaw=3.14, debug=False):
    """Read gamepad axes and return (vx, vy, dyaw).

    The longitudinal stick is asymmetric: full forward maps to ``max_vx``
    while full backward maps to ``BACKWARD_MIN_VX`` (normally -1.0 m/s).
    """
    if joystick is None:
        return 0.0, 0.0, 0.0

    pygame.event.pump()

    AXIS_LEFT_X, AXIS_LEFT_Y, AXIS_RIGHT_X = GAMEPAD_PROFILES.get(profile, GAMEPAD_PROFILES["betop"])

    def apply_deadzone(val, threshold):
        if abs(val) < threshold:
            return 0.0
        sign = 1.0 if val >= 0 else -1.0
        return sign * (abs(val) - threshold) / (1.0 - threshold)

    controller = _SDL_GAMEPADS.get(joystick.get_instance_id())
    if controller is not None:
        # SDL maps physical axes by device GUID, including USB/Bluetooth and
        # driver differences. Normalize signed 16-bit values to [-1, 1].
        def axis(index):
            value = controller.get_axis(index)
            return value / (32768.0 if value < 0 else 32767.0)
        left_x = axis(pygame.CONTROLLER_AXIS_LEFTX)
        left_y = -axis(pygame.CONTROLLER_AXIS_LEFTY)
        right_x = axis(pygame.CONTROLLER_AXIS_RIGHTX)
    else:
        left_x = joystick.get_axis(AXIS_LEFT_X)
        left_y = -joystick.get_axis(AXIS_LEFT_Y)
        right_x = joystick.get_axis(AXIS_RIGHT_X) if joystick.get_numaxes() > AXIS_RIGHT_X else 0.0

    vx_axis = apply_deadzone(left_y, deadzone)
    vx   = vx_axis * (max_vx if vx_axis >= 0.0 else abs(BACKWARD_MIN_VX))
    vy   = apply_deadzone(left_x,  deadzone)             * max_vy
    dyaw = apply_deadzone(right_x, right_stick_deadzone) * max_dyaw * -1.0

    # Clamp backward to BACKWARD_MIN_VX (0.0 = forward-only; --allow-backward sets it negative)
    vx = BACKWARD_MIN_VX if vx < BACKWARD_MIN_VX else vx

    if debug:
        source = "SDL RIGHT_X" if controller is not None else f"Axis {AXIS_RIGHT_X}"
        print(f"[DEBUG] {source}: {right_x:.2f} -> dyaw: {dyaw:.2f}")

    return vx, -vy, dyaw



# --- Math utilities ---

def quat_rotate_inverse_np(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate vector v by the inverse of quaternion q (w, x, y, z)."""
    q_w   = q[..., 0]
    q_vec = q[..., 1:]
    a   = v * np.expand_dims(2.0 * q_w**2 - 1.0, axis=-1)
    b   = np.cross(q_vec, v, axis=-1) * np.expand_dims(q_w, axis=-1) * 2.0
    dot = np.sum(q_vec * v, axis=-1, keepdims=True)
    c   = q_vec * dot * 2.0
    return a - b + c


def quaternion_conjugate(q):
    """Quaternion conjugate: [w, x, y, z] -> [w, -x, -y, -z]"""
    return np.array([q[0], -q[1], -q[2], -q[3]])


def quaternion_multiply(q1, q2):
    """Quaternion product q1 ⊗ q2."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ])


def euler_from_quaternion(q):
    """Convert quaternion [w, x, y, z] to (roll, pitch, yaw)."""
    w, x, y, z = q
    roll  = np.arctan2(2.0*(w*x + y*z), 1.0 - 2.0*(x*x + y*y))
    pitch = np.arcsin(np.clip(2.0*(w*y - z*x), -1.0, 1.0))
    yaw   = np.arctan2(2.0*(w*z + x*y), 1.0 - 2.0*(y*y + z*z))
    return roll, pitch, yaw


def yaw_quat_np(q):
    """Extract yaw-only quaternion [w,x,y,z] from full quaternion."""
    _, _, yaw = euler_from_quaternion(q)
    return quaternion_from_euler(0.0, 0.0, yaw)


def quaternion_from_euler(roll, pitch, yaw):
    """Convert (roll, pitch, yaw) to quaternion [w, x, y, z]."""
    cy, sy = np.cos(yaw*0.5),   np.sin(yaw*0.5)
    cp, sp = np.cos(pitch*0.5), np.sin(pitch*0.5)
    cr, sr = np.cos(roll*0.5),  np.sin(roll*0.5)
    return np.array([
        cr*cp*cy + sr*sp*sy,
        sr*cp*cy - cr*sp*sy,
        cr*sp*cy + sr*cp*sy,
        cr*cp*sy - sr*sp*cy,
    ])


def pd_control(target_q, q, kp, target_dq, dq, kd):
    """PD controller: returns torque from position and velocity commands."""
    return (target_q - q) * kp + (target_dq - dq) * kd


def get_motor_type_for_joint(joint_name: str):
    return JOINT_MOTORS[joint_name]


def build_motor_groups(joint_names):
    """Build joint index groups by motor type (order follows MOTOR_TN_TABLES)."""
    groups = []
    for motor_type in MOTOR_TN_TABLES.keys():
        idxs = [
            i for i, name in enumerate(joint_names)
            if get_motor_type_for_joint(name) == motor_type
        ]
        if idxs:
            groups.append((motor_type, idxs))
    return groups


def build_tn_groups(joint_names):
    """Build T-N limit groups in joint order."""
    groups = []
    for motor_type, idxs in build_motor_groups(joint_names):
        tbl = MOTOR_TN_TABLES[motor_type]
        groups.append((
            motor_type,
            np.asarray(idxs, dtype=np.int64),
            np.asarray(tbl["speed"], dtype=np.float64),
            np.asarray(tbl["torque"], dtype=np.float64) * TN_TORQUE_SCALE,
            float(tbl["max_speed"]),
        ))
    return groups


def apply_tn_limits_numpy(tau: np.ndarray, qvel: np.ndarray, tn_groups):
    """Apply speed-dependent T-N torque limits (same logic as training)."""
    if not tn_groups:
        return tau
    tau_out = tau.copy()
    for _, idxs, speed_tbl, torque_tbl, max_speed in tn_groups:
        speeds = np.clip(np.abs(qvel[idxs]), 0.0, max_speed)
        seg_idx = np.searchsorted(speed_tbl, speeds, side="right") - 1
        seg_idx = np.clip(seg_idx, 0, len(speed_tbl) - 2)
        s0 = speed_tbl[seg_idx]
        s1 = speed_tbl[seg_idx + 1]
        t0 = torque_tbl[seg_idx]
        t1 = torque_tbl[seg_idx + 1]
        alpha = np.clip((speeds - s0) / (s1 - s0 + 1e-8), 0.0, 1.0)
        t_limit = t0 + alpha * (t1 - t0)
        # Repeated terminal knots represent a vertical drop at the cutoff.
        t_limit = np.where(speeds >= speed_tbl[-1], 0.0, t_limit)
        tau_out[idxs] = np.sign(tau_out[idxs]) * np.minimum(np.abs(tau_out[idxs]), t_limit)
    return tau_out

# --- Joint reordering utilities ---

def isaac_to_mj(isaac_data, joint_isaac, joint_mj):
    return np.array([isaac_data[joint_isaac.index(j)] for j in joint_mj])


def mj_to_isaac(mj_data, joint_isaac, joint_mj):
    return np.array([mj_data[joint_mj.index(j)] for j in joint_isaac])


# --- Policy metadata loading ---

def load_policy_metadata(policy_path, joint_order_mj):
    """Load ONNX model and parse metadata properties into arrays."""
    model = onnx.load(policy_path)
    meta  = {prop.key: prop.value for prop in model.metadata_props}

    def parse_array(key):
        return np.array([float(x) for x in meta[key].split(",")])

    joint_order_isaac = meta["joint_names"].split(",")
    joint_pos_seq     = parse_array("default_joint_pos")
    joint_pos_mj      = isaac_to_mj(joint_pos_seq, joint_order_isaac, joint_order_mj)
    stiffness_seq     = parse_array("joint_stiffness")
    stiffness_mj      = isaac_to_mj(stiffness_seq, joint_order_isaac, joint_order_mj)
    damping_seq       = parse_array("joint_damping")
    damping_mj        = isaac_to_mj(damping_seq,   joint_order_isaac, joint_order_mj)

    # The arms are fixed at their default pose in deployment. Override legacy
    # ONNX metadata with the deployment arm gains selected here.
    for joint_name in ARM_JOINT_NAMES:
        joint_idx = joint_order_mj.index(joint_name)
        stiffness_mj[joint_idx] = ARM_JOINT_STIFFNESS
        damping_mj[joint_idx] = ARM_JOINT_DAMPING

    scales = {
        "action":   parse_array("action_scale"),
        "ang_vel":  parse_array("ang_vel_scale"),
        "commands": parse_array("commands_scale"),
        "dof_pos":  parse_array("dof_pos_scale"),
        "dof_vel":  parse_array("dof_vel_scale"),
    }

    history_length = int(meta.get("history_length", "1"))

    for key, value in meta.items():
        print(f"{key}: {value}")
    print(
        f"[INFO] Arm PD override: Kp={ARM_JOINT_STIFFNESS:g}, "
        f"Kd={ARM_JOINT_DAMPING:g}"
    )

    return joint_order_isaac, joint_pos_seq, joint_pos_mj, stiffness_mj, damping_mj, scales, history_length


def apply_training_startup_perturbation(model, data, seed=None, randomize_joints=True):
    """Apply training reset disturbances at the origin, before policy stepping.

    The training default branch and stop/go specialist clean starts are excluded:
    enabling startup perturbation explicitly requests a randomized initial state.
    Physics parameters and subsequent external pushes are left unchanged.
    """
    import re
    import src.tasks  # Register the same task used by train.py.
    from mjlab.tasks.registry import load_env_cfg

    cfg = load_env_cfg("l0_flat_amp")
    params = cfg.events["reset_robot_mixed"].params
    robot_cfg = cfg.scene.entities["robot"]
    initial = robot_cfg.init_state
    if seed is None:
        seed = int(np.random.SeedSequence().generate_state(1)[0])
    rng = np.random.default_rng(seed)
    mujoco.mj_resetData(model, data)

    def sample_ranges(ranges, keys):
        return np.array([rng.uniform(*ranges.get(k, (0., 0.))) for k in keys])

    pose_delta = sample_ranges(params["pose_range"], ("x", "y", "z", "roll", "pitch", "yaw"))
    # Keep startup x/y and heading fixed; retain the other random draws
    # so velocity and joint disturbances remain reproducible with existing seeds.
    pose_delta[[0, 1, 5]] = 0.0
    data.qpos[:3] = np.asarray(initial.pos) + pose_delta[:3]
    data.qpos[:2] = 0.0
    roll, pitch, yaw = pose_delta[3:]
    cr, cp, cy = np.cos(np.array([roll, pitch, yaw]) / 2)
    sr, sp, sy = np.sin(np.array([roll, pitch, yaw]) / 2)
    delta_quat = np.array([cr*cp*cy + sr*sp*sy, sr*cp*cy - cr*sp*sy,
                           cr*sp*cy + sr*cp*sy, cr*cp*sy - sr*sp*cy])
    mujoco.mju_mulQuat(data.qpos[3:7], np.asarray(initial.rot), delta_quat)
    velocity_w = np.r_[initial.lin_vel, initial.ang_vel] + sample_ranges(
        params["velocity_range"], ("x", "y", "z", "roll", "pitch", "yaw"))
    data.qvel[:3] = velocity_w[:3]
    # Training writes world-frame omega; MuJoCo free-joint omega is body-frame.
    data.qvel[3:6] = quat_rotate_inverse_np(data.qpos[3:7], velocity_w[3:])
    leg_names = JOINT_ORDER_MJ[:12]
    nominal = np.array([next(value for pattern, value in initial.joint_pos.items()
                             if re.fullmatch(pattern, name)) for name in leg_names])
    positions = nominal * rng.uniform(*params["position_range"], size=len(leg_names))
    factor = robot_cfg.articulation.soft_joint_pos_limit_factor
    for name, position in zip(leg_names, positions):
        joint = model.joint(name)
        lower, upper = model.jnt_range[joint.id]
        mid = .5 * (lower + upper)
        half = .5 * (upper - lower) * factor
        data.qpos[joint.qposadr[0]] = np.clip(position, mid - half, mid + half) if randomize_joints else 0.0
        data.qvel[joint.dofadr[0]] = next(
            value for pattern, value in initial.joint_vel.items() if re.fullmatch(pattern, name))
    mujoco.mj_forward(model, data)
    report = {"seed": seed, "randomize_joints": randomize_joints, "position": data.qpos[:3].tolist(),
              "yaw": float(yaw), "velocity_world": velocity_w.tolist(),
              "leg_joint_pos": [float(data.qpos[model.joint(n).qposadr[0]]) for n in leg_names]}
    return report


def build_policy_observation(
    data,
    joint_order,
    nominal,
    scales,
    command,
    previous_action,
    *,
    projected_gravity_noise_rng=None,
):
    """Use the same state layout before the first step and at every control tick."""
    n = len(joint_order)
    obs = np.zeros(9 + 3*n, dtype=np.float32)
    obs[:3] = scales["ang_vel"] * data.qvel[3:6]
    projected_gravity = quat_rotate_inverse_np(
        data.qpos[3:7], np.array([0.0, 0.0, -1.0])
    )
    if projected_gravity_noise_rng is not None:
        projected_gravity += projected_gravity_noise_rng.uniform(
            *PROJECTED_GRAVITY_NOISE_RANGE, size=3
        )
    obs[3:6] = projected_gravity
    obs[6:9] = scales["commands"] * np.asarray(command)
    obs[9:9+n] = scales["dof_pos"] * (mj_to_isaac(data.qpos[7:7+n], joint_order, JOINT_ORDER_MJ) - nominal)
    obs[9+n:9+2*n] = scales["dof_vel"] * mj_to_isaac(data.qvel[6:6+n], joint_order, JOINT_ORDER_MJ)
    obs[9+2*n:] = previous_action
    return obs


# --- Plotting ---


def plot_motor_power_usage(tau_log: np.ndarray, qvel_log: np.ndarray):
    """Plot signed torque-speed points against the four-quadrant T-N envelope."""
    tn_groups = build_tn_groups(JOINT_ORDER_MJ)
    if not tn_groups:
        print("[WARNING] No motor groups found for T-N scatter plot")
        return

    fig, axes = plt.subplots(1, len(tn_groups), figsize=(7 * len(tn_groups), 6))
    axes = np.atleast_1d(axes)

    for ax, (motor_type, idxs, speed_tbl, torque_tbl, max_speed) in zip(axes, tn_groups):
        stall_torque = float(np.max(torque_tbl))
        speed_lim = max(max_speed, float(np.max(np.abs(qvel_log[:, idxs])))) * 1.05
        torque_lim = max(stall_torque, float(np.max(np.abs(tau_log[:, idxs])))) * 1.10
        if speed_lim > speed_tbl[-1]:
            envelope_speed = np.concatenate((speed_tbl, np.array([speed_lim])))
            envelope_torque = np.concatenate((torque_tbl, np.array([torque_tbl[-1]])))
        else:
            envelope_speed = speed_tbl
            envelope_torque = torque_tbl

        neg_speed = -envelope_speed[:0:-1]
        speed_axis = np.concatenate((neg_speed, envelope_speed))
        hi_boundary = np.concatenate((
            np.full_like(neg_speed, stall_torque),
            envelope_torque,
        ))
        lo_boundary = np.concatenate((
            -envelope_torque[:0:-1],
            np.full_like(envelope_speed, -stall_torque),
        ))

        ax.plot(speed_axis, hi_boundary, "k-", linewidth=2.0, label="T-N envelope", zorder=5)
        ax.plot(speed_axis, lo_boundary, "k-", linewidth=2.0, zorder=5)
        ax.fill_between(speed_axis, lo_boundary, hi_boundary, alpha=0.08, color="gray")
        ax.axhline(0.0, color="gray", linestyle=":", linewidth=0.8)
        ax.axvline(0.0, color="gray", linestyle=":", linewidth=0.8)
        ax.axvline(max_speed, color="gray", linestyle="--", linewidth=0.8, alpha=0.6)
        ax.axvline(-max_speed, color="gray", linestyle="--", linewidth=0.8, alpha=0.6)

        colors = plt.cm.tab10(np.linspace(0, 1, len(idxs)))
        for i, color in zip(idxs, colors):
            w = qvel_log[:, i]
            T = tau_log[:, i]

            w_eff = np.clip(np.abs(w), 0.0, max_speed)
            seg_idx = np.searchsorted(speed_tbl, w_eff, side="right") - 1
            seg_idx = np.clip(seg_idx, 0, len(speed_tbl) - 2)
            s0 = speed_tbl[seg_idx]; s1 = speed_tbl[seg_idx + 1]
            t0 = torque_tbl[seg_idx]; t1 = torque_tbl[seg_idx + 1]
            alpha = np.clip((w_eff - s0) / (s1 - s0 + 1e-8), 0.0, 1.0)
            drive_limit = t0 + alpha * (t1 - t0)

            spinning_pos = w >= 0.0
            hi = np.where(spinning_pos, drive_limit, stall_torque)
            lo = np.where(spinning_pos, -stall_torque, -drive_limit)
            inside  = (T <= hi + 1.0e-6) & (T >= lo - 1.0e-6)
            outside = ~inside

            label = JOINT_ORDER_MJ[i]
            ax.scatter(w[inside],  T[inside],  s=4,  color=color, alpha=0.4, label=label)
            if outside.any():
                ax.scatter(w[outside], T[outside], s=18, color="red",
                           marker="x", linewidths=1.2, alpha=0.8,
                           label=f"{label} OVER ({outside.sum()})")

        ax.set_title(f"{motor_type}  Four-Quadrant T-N Scatter")
        ax.set_xlabel("Signed speed (rad/s)")
        ax.set_ylabel("Signed torque (Nm)")
        ax.legend(loc="upper right", ncol=1, fontsize=7)
        ax.set_xlim(-speed_lim, speed_lim)
        ax.set_ylim(-torque_lim, torque_lim)
        ax.grid(True)

    plt.tight_layout()
    plt.show()


def plot_motor_torque_and_speed(tau_log: np.ndarray, qvel_log: np.ndarray):
    """Plot motor torque and speed grouped by motor type."""
    tn_groups = build_tn_groups(JOINT_ORDER_MJ)
    if not tn_groups:
        print("[WARNING] No motor groups found for torque/speed plot")
        return
    timesteps = np.arange(tau_log.shape[0])

    # Torque plots
    fig_tau, axes_tau = plt.subplots(len(tn_groups), 1, figsize=(14, 3.3 * len(tn_groups)))
    axes_tau = np.atleast_1d(axes_tau)
    for ax, (motor_type, idxs, _speed_tbl, torque_tbl, _max_speed) in zip(axes_tau, tn_groups):
        for i in idxs:
            ax.plot(timesteps, np.abs(tau_log[:, i]), label=JOINT_ORDER_MJ[i])
        ax.axhline(float(np.max(torque_tbl)), color="r", linestyle="--",
                   linewidth=1.0, alpha=0.7, label="stall torque")
        ax.set_title(f"{motor_type} Torque (Nm)")
        ax.set_xlabel("Timestep")
        ax.set_ylabel("Torque (Nm)")
        ax.legend(loc="upper right", ncol=2, fontsize=8)
        ax.grid(True)
    fig_tau.tight_layout()

    # Speed plots
    fig_vel, axes_vel = plt.subplots(len(tn_groups), 1, figsize=(14, 3.3 * len(tn_groups)))
    axes_vel = np.atleast_1d(axes_vel)
    for ax, (motor_type, idxs, _speed_tbl, _torque_tbl, max_speed) in zip(axes_vel, tn_groups):
        for i in idxs:
            ax.plot(timesteps, np.abs(qvel_log[:, i]), label=JOINT_ORDER_MJ[i])
        ax.axhline(max_speed, color="b", linestyle="--",
                   linewidth=1.0, alpha=0.7, label="TN max speed")
        ax.set_title(f"{motor_type} Velocity (rad/s)")
        ax.set_xlabel("Timestep")
        ax.set_ylabel("Velocity (rad/s)")
        ax.legend(loc="upper right", ncol=2, fontsize=8)
        ax.grid(True)
    fig_vel.tight_layout()
    plt.show()


def summarize_leg_joint_velocity(qvel_log: np.ndarray, joint_names=None):
    """Print per-leg-joint velocity statistics for the complete sim2sim run.

    Values are taken from the same pre-step ``qvel`` samples used for the T-N
    plot.  This keeps the reported speed consistent with the torque limiting
    calculation instead of mixing post-step and pre-step states.
    """
    values = np.asarray(qvel_log, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] == 0:
        print("[LEG_VELOCITY_STATS] No leg velocity samples")
        return None
    names = list(joint_names or JOINT_ORDER_MJ[:12])
    if values.shape[1] < len(names):
        raise ValueError("Velocity log has fewer columns than the leg joint list")
    values = values[:, :len(names)]
    abs_values = np.abs(values)
    rms = np.sqrt(np.mean(np.square(values), axis=0))
    print(f"[LEG_VELOCITY_STATS] {len(values)} samples, signed units rad/s")
    print("joint                         mean       std       rms   mean_abs   peak_abs")
    for i, name in enumerate(names):
        print(f"{name:28s} {np.mean(values[:, i]):+9.4f} {np.std(values[:, i]):9.4f} "
              f"{rms[i]:9.4f} {np.mean(abs_values[:, i]):10.4f} {np.max(abs_values[:, i]):10.4f}")
    left = values[:, :6]
    right = values[:, 6:12]
    if left.shape[1] == right.shape[1]:
        print(f"[LEG_VELOCITY_STATS] left_mean_abs={np.mean(np.abs(left)):.4f} "
              f"right_mean_abs={np.mean(np.abs(right)):.4f} "
              f"L-R_mean_abs={abs(np.mean(np.abs(left)) - np.mean(np.abs(right))):.4f}")
    return {
        "joint_names": np.asarray(names),
        "mean_rad_s": np.mean(values, axis=0),
        "std_rad_s": np.std(values, axis=0),
        "rms_rad_s": rms,
        "mean_abs_rad_s": np.mean(abs_values, axis=0),
        "peak_abs_rad_s": np.max(abs_values, axis=0),
    }


def plot_leg_joint_velocity(qvel_log: np.ndarray, joint_names=None, dt: float = 0.02):
    """Plot all 12 leg-joint velocities, with left/right pairs sharing colors."""
    values = np.asarray(qvel_log, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] == 0:
        return
    names = list(joint_names or JOINT_ORDER_MJ[:12])
    values = values[:, :len(names)]
    time_arr = np.arange(len(values)) * dt
    fig, axes = plt.subplots(6, 1, figsize=(14, 13), sharex=True)
    for i, ax in enumerate(np.atleast_1d(axes)):
        left_i, right_i = i, i + 6
        ax.plot(time_arr, values[:, left_i], color="tab:blue", linewidth=1.0,
                label=names[left_i])
        ax.plot(time_arr, values[:, right_i], color="tab:orange", linewidth=1.0,
                label=names[right_i])
        ax.axhline(0.0, color="gray", linestyle=":", linewidth=0.7)
        ax.set_ylabel("rad/s")
        ax.set_title(names[left_i].replace("left_", "").replace("_joint", ""))
        ax.grid(True)
        ax.legend(loc="upper right", fontsize=8)
    axes[-1].set_xlabel("Simulation time (s)")
    fig.suptitle("L0 Leg Joint Velocities (Left / Right)")
    fig.tight_layout()
    plt.show()


def plot_leg(action_log: np.ndarray, qpos_log: np.ndarray,
             tau_log: np.ndarray, qvel_log: np.ndarray,
             joint_names: list, leg_name: str):
    """Plot one leg's target vs position, torque, and velocity."""
    if action_log.size == 0:
        print(f"[WARNING] No {leg_name.lower()} leg data to plot")
        return
    timesteps = np.arange(action_log.shape[0])

    # Action vs position
    fig, axes = plt.subplots(3, 2, figsize=(14, 10), sharex=True)
    for i, name in enumerate(joint_names):
        ax = axes.flat[i]
        ax.plot(timesteps, action_log[:, i], label="target")
        ax.plot(timesteps, qpos_log[:, i],   label="actual")
        ax.set_title(name)
        ax.set_ylabel("rad")
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(True)
    for ax in axes[-1]:
        ax.set_xlabel("Timestep")
    fig.suptitle(f"{leg_name} Leg: Target vs Actual Position")
    fig.tight_layout()

    # Torque
    fig_tau, axes_tau = plt.subplots(3, 2, figsize=(14, 10), sharex=True)
    for i, name in enumerate(joint_names):
        ax = axes_tau.flat[i]
        ax.plot(timesteps, tau_log[:, i], color="tab:red", label="torque")
        ax.set_title(name)
        ax.set_ylabel("Nm")
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(True)
    for ax in axes_tau[-1]:
        ax.set_xlabel("Timestep")
    fig_tau.suptitle(f"{leg_name} Leg Torque")
    fig_tau.tight_layout()

    # Velocity
    fig_vel, axes_vel = plt.subplots(3, 2, figsize=(14, 10), sharex=True)
    for i, name in enumerate(joint_names):
        ax = axes_vel.flat[i]
        ax.plot(timesteps, qvel_log[:, i], color="tab:blue", label="vel")
        ax.set_title(name)
        ax.set_ylabel("rad/s")
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(True)
    for ax in axes_vel[-1]:
        ax.set_xlabel("Timestep")
    fig_vel.suptitle(f"{leg_name} Leg Velocity")
    fig_vel.tight_layout()
    plt.show()


def plot_left_leg(action_log: np.ndarray, qpos_log: np.ndarray,
                  tau_log: np.ndarray, qvel_log: np.ndarray,
                  joint_names: list):
    """Plot left leg action vs position, torque, and velocity."""
    plot_leg(action_log, qpos_log, tau_log, qvel_log, joint_names, "Left")


def plot_right_leg(action_log: np.ndarray, qpos_log: np.ndarray,
                   tau_log: np.ndarray, qvel_log: np.ndarray,
                   joint_names: list):
    """Plot right leg action vs position, torque, and velocity."""
    plot_leg(action_log, qpos_log, tau_log, qvel_log, joint_names, "Right")


def plot_left_right_legs(
    left_action_log: np.ndarray,
    left_qpos_log: np.ndarray,
    left_tau_log: np.ndarray,
    left_qvel_log: np.ndarray,
    right_action_log: np.ndarray,
    right_qpos_log: np.ndarray,
    right_tau_log: np.ndarray,
    right_qvel_log: np.ndarray,
    left_joint_names: list,
    right_joint_names: list,
):
    """Plot left and right leg logs overlaid by joint type."""
    if left_action_log.size == 0 or right_action_log.size == 0:
        print("[WARNING] Missing left/right leg data to plot")
        return

    n = min(left_action_log.shape[0], right_action_log.shape[0])
    timesteps = np.arange(n)
    left_action_log = left_action_log[:n]
    left_qpos_log = left_qpos_log[:n]
    left_tau_log = left_tau_log[:n]
    left_qvel_log = left_qvel_log[:n]
    right_action_log = right_action_log[:n]
    right_qpos_log = right_qpos_log[:n]
    right_tau_log = right_tau_log[:n]
    right_qvel_log = right_qvel_log[:n]

    joint_titles = [
        name.replace("left_", "").replace("_joint", "")
        for name in left_joint_names
    ]

    fig, axes = plt.subplots(3, 2, figsize=(15, 10), sharex=True)
    for i, title in enumerate(joint_titles):
        ax = axes.flat[i]
        ax.plot(timesteps, left_action_log[:, i], color="tab:blue", linestyle="--", label="L target")
        ax.plot(timesteps, left_qpos_log[:, i], color="tab:blue", label="L actual")
        ax.plot(timesteps, right_action_log[:, i], color="tab:orange", linestyle="--", label="R target")
        ax.plot(timesteps, right_qpos_log[:, i], color="tab:orange", label="R actual")
        ax.set_title(f"{title} position")
        ax.set_ylabel("rad")
        ax.legend(loc="upper right", fontsize=7, ncol=2)
        ax.grid(True)
    for ax in axes[-1]:
        ax.set_xlabel("Timestep")
    fig.suptitle("Left vs Right Leg: Target vs Actual Position")
    fig.tight_layout()

    fig_tau, axes_tau = plt.subplots(3, 2, figsize=(15, 10), sharex=True)
    for i, title in enumerate(joint_titles):
        ax = axes_tau.flat[i]
        ax.plot(timesteps, left_tau_log[:, i], color="tab:blue", label="L torque")
        ax.plot(timesteps, right_tau_log[:, i], color="tab:orange", label="R torque")
        ax.set_title(f"{title} torque")
        ax.set_ylabel("Nm")
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(True)
    for ax in axes_tau[-1]:
        ax.set_xlabel("Timestep")
    fig_tau.suptitle("Left vs Right Leg Torque")
    fig_tau.tight_layout()

    fig_vel, axes_vel = plt.subplots(3, 2, figsize=(15, 10), sharex=True)
    for i, title in enumerate(joint_titles):
        ax = axes_vel.flat[i]
        ax.plot(timesteps, left_qvel_log[:, i], color="tab:blue", label="L vel")
        ax.plot(timesteps, right_qvel_log[:, i], color="tab:orange", label="R vel")
        ax.set_title(f"{title} velocity")
        ax.set_ylabel("rad/s")
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(True)
    for ax in axes_vel[-1]:
        ax.set_xlabel("Timestep")
    fig_vel.suptitle("Left vs Right Leg Velocity")
    fig_vel.tight_layout()
    plt.show()


def plot_ankle_y_distance(dist_log: np.ndarray, threshold: float = 0.16, dt: float = 0.02):
    """Plot ankle y-distance (base frame) over time."""
    time_arr = np.arange(len(dist_log)) * dt
    fig, ax = plt.subplots(figsize=(14, 3))
    ax.plot(time_arr, dist_log, color="tab:purple", linewidth=1.2, label="ankle y-dist (base frame)")
    ax.axhline(threshold, color="red", linestyle="--", linewidth=1.0, alpha=0.8, label=f"threshold={threshold}")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Distance (m)")
    ax.set_title("Ankle Lateral Distance in Base Frame (y-axis)")
    ax.legend(loc="upper right")
    ax.grid(True)
    fig.tight_layout()
    plt.show()


def plot_foot_contact_forces(contact_log: np.ndarray, dt: float = 0.02):
    """Plot left and right foot contact state (0/1) over time.

    Args:
        contact_log: (T, 2) array, columns = [left_contact, right_contact] (0 or 1).
        dt: control step time in seconds.
    """
    if contact_log.size == 0:
        print("[WARNING] No contact data to plot")
        return

    time_arr = np.arange(len(contact_log)) * dt

    fig, ax = plt.subplots(figsize=(14, 3))

    ax.step(time_arr, contact_log[:, 0], color="tab:blue",   linewidth=1.2, label="Left",  where="post", alpha=0.8)
    ax.step(time_arr, contact_log[:, 1], color="tab:orange", linewidth=1.2, label="Right", where="post", alpha=0.8)

    # 两脚同时腾空区域高亮
    airborne = (contact_log[:, 0] == 0) & (contact_log[:, 1] == 0)
    ax.fill_between(time_arr, 0, 1, where=airborne, step="post",
                    color="red", alpha=0.25, label="Both airborne")

    ax.set_yticks([0, 1])
    ax.set_yticklabels(["Swing", "Stance"])
    ax.set_xlabel("Time (s)")
    ax.set_ylim(-0.05, 1.15)
    ax.legend(loc="upper right")
    ax.grid(True, axis="x")

    fig.suptitle("Foot Contact State (0=Swing / 1=Stance)")
    fig.tight_layout()
    plt.show()


def summarize_swing_time_by_speed(
    contact_log: np.ndarray,
    cmd_log: np.ndarray,
    dt: float = 0.02,
    speed_bin: float = 0.1,
    min_speed: float = 0.05,
    plot: bool = True,
):
    """Estimate average single-foot swing duration during straight forwarding.

    A swing is a complete ``contact -> airborne -> contact`` transition.  Only
    samples with forward-only commands (vx >= ``min_speed``, |vy| and |wz|
    below 0.05) are used.  Runs touching the beginning/end of the recording,
    or missing either contact boundary, are discarded.
    """
    contacts = np.asarray(contact_log, dtype=np.int8)
    commands = np.asarray(cmd_log, dtype=np.float64)
    if contacts.ndim != 2 or contacts.shape[1] != 2 or commands.ndim != 2 or commands.shape[1] < 3:
        print("[SWING_STATS] Need contact log (T,2) and command log (T,3)")
        return None
    n = min(len(contacts), len(commands))
    if n < 2 or speed_bin <= 0:
        print("[SWING_STATS] Not enough samples or invalid speed bin")
        return None
    contacts, commands = contacts[:n], commands[:n]
    straight = (
        (commands[:, 0] >= min_speed)
        & (np.abs(commands[:, 1]) < 0.05)
        & (np.abs(commands[:, 2]) < 0.05)
    )
    # A contiguous run is only attributed to a speed when all its samples have
    # the same forward-only command class; this avoids crossing stop/turn edges.
    speed_samples = np.where(straight, commands[:, 0], np.nan)
    records = {0: [], 1: []}
    for foot in (0, 1):
        airborne = straight & (contacts[:, foot] == 0)
        start = None
        for i, active in enumerate(np.r_[airborne, False]):
            if active and start is None:
                start = i
            elif not active and start is not None:
                end = i
                bounded_by_contact = (
                    start > 0 and end < n
                    and contacts[start - 1, foot] > 0
                    and contacts[end, foot] > 0
                )
                if bounded_by_contact and end - start >= 2 and np.all(np.isfinite(speed_samples[start:end])):
                    # Exclude runs whose command changes materially inside the swing.
                    speeds = speed_samples[start:end]
                    if float(np.max(speeds) - np.min(speeds)) <= speed_bin:
                        speed = float(np.mean(speeds))
                        bin_center = round(speed / speed_bin) * speed_bin
                        records[foot].append((bin_center, (end - start) * dt))
                start = None
    all_bins = sorted({speed for foot_records in records.values() for speed, _ in foot_records})
    if not all_bins:
        print("[SWING_STATS] No complete forward swing segments found")
        return None
    rows = []
    for speed in all_bins:
        per_foot = []
        for foot in (0, 1):
            durations = [duration for b, duration in records[foot] if b == speed]
            per_foot.append(float(np.mean(durations)) if durations else np.nan)
        combined = [duration for foot in (0, 1) for b, duration in records[foot] if b == speed]
        rows.append((speed, per_foot[0], per_foot[1], float(np.mean(combined)), len(combined)))
    result = np.asarray(rows, dtype=np.float64)
    print("[SWING_STATS] Straight-forward command swing duration by speed")
    print("speed_m/s   left_s   right_s   mean_s   samples")
    for speed, left, right, mean, count in rows:
        print(f"{speed:8.3f} {left:8.3f} {right:9.3f} {mean:8.3f} {int(count):8d}")
    if plot:
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(result[:, 0], result[:, 1], "o-", color="tab:blue", label="Left foot")
        ax.plot(result[:, 0], result[:, 2], "o-", color="tab:orange", label="Right foot")
        ax.plot(result[:, 0], result[:, 3], "k--", linewidth=1.5, label="Mean")
        ax.set_xlabel("Forward command speed (m/s)")
        ax.set_ylabel("Average swing duration (s)")
        ax.set_title("Single-Foot Swing Duration vs Forward Speed")
        ax.grid(True)
        ax.legend()
        fig.tight_layout()
        plt.show()
    return {
        "speed_mps": result[:, 0],
        "left_mean_s": result[:, 1],
        "right_mean_s": result[:, 2],
        "mean_s": result[:, 3],
        "sample_count": result[:, 4],
    }


def roll_angle_stats(roll_deg):
    """Angle statistics in degrees; std measures variation around the mean."""
    values = np.asarray(roll_deg, dtype=np.float64)
    values = values[np.isfinite(values)]
    if not values.size:
        return {}
    return dict(mean_deg=float(values.mean()), std_deg=float(values.std()),
                rms_deg=float(np.sqrt(np.mean(values**2))),
                peak_to_peak_deg=float(np.ptp(values)),
                peak_abs_deg=float(np.max(np.abs(values))))


class HipJointPlots:
    """Live hip angles plus all 12 leg-joint velocity curves, redrawn at 10 Hz."""

    def __init__(self, window_s=10.0):
        self.window_s = window_s
        self.samples = deque()
        self.last_draw_time = -np.inf
        self.figures = []
        for axis in ("roll", "yaw"):
            figure = mujoco.MjvFigure()
            mujoco.mjv_defaultFigure(figure)
            figure.title = f"Hip {axis} (deg)"
            figure.xlabel = "Simulation time (s)"
            figure.flg_extend = 0
            figure.flg_legend = 1
            figure.gridsize[:] = [6, 5]
            figure.linewidth = 2
            figure.linergb[0] = [0.25, 0.7, 1.0]
            figure.linergb[1] = [1.0, 0.55, 0.15]
            figure.linergb[2] = [0.6, 0.6, 0.6]
            figure.linename[0] = f"Left hip {axis}"
            figure.linename[1] = f"Right hip {axis}"
            figure.linename[2] = "Zero"
            self.figures.append(figure)

        self.velocity_figures = []
        velocity_titles = ("hip pitch", "hip roll", "hip yaw", "knee", "ankle pitch", "ankle roll")
        for group in range(3):
            figure = mujoco.MjvFigure()
            mujoco.mjv_defaultFigure(figure)
            figure.title = " / ".join(velocity_titles[2 * group:2 * group + 2]) + " velocity (rad/s)"
            figure.xlabel = "Simulation time (s)"
            figure.flg_extend = 0
            figure.flg_legend = 1
            figure.gridsize[:] = [6, 5]
            figure.linewidth = 1.5
            for line, (side, color) in enumerate((("Left", [0.25, 0.7, 1.0]), ("Right", [1.0, 0.55, 0.15]))):
                for joint_offset in range(2):
                    line_id = 2 * joint_offset + (0 if side == "Left" else 1)
                    figure.linergb[line_id] = color
                    figure.linename[line_id] = f"{side} {velocity_titles[2 * group + joint_offset]}"
            self.velocity_figures.append(figure)

    def update(self, viewer, sim_time, hip_roll_rad, hip_yaw_rad, leg_qvel=None):
        if self.samples and sim_time <= self.samples[-1][0]:
            self.samples.clear()  # Native viewer reset rewinds simulation time.
            self.last_draw_time = -np.inf
        row = [sim_time, *np.degrees(hip_roll_rad), *np.degrees(hip_yaw_rad)]
        if leg_qvel is None:
            row.extend([0.0] * 12)
        else:
            row.extend(np.asarray(leg_qvel, dtype=np.float64).reshape(-1)[:12])
        self.samples.append(tuple(row))
        while self.samples and self.samples[0][0] < sim_time - self.window_s:
            self.samples.popleft()
        if sim_time - self.last_draw_time < 0.1 - 1e-9:
            return
        self.last_draw_time = sim_time
        samples = np.asarray(self.samples)
        stats = [roll_angle_stats(samples[:, i]) for i in (1, 2, 3, 4)]
        if not all(stats):
            return
        # MjvFigure has a fixed point capacity; statistics use every sample.
        capacity = self.figures[0].linedata.shape[1] // 2
        if len(samples) > capacity:
            samples = samples[np.linspace(0, len(samples) - 1, capacity, dtype=int)]
        end = max(self.window_s, sim_time)
        viewport = viewer.viewport
        if viewport is None or viewport.width <= 0 or viewport.height <= 0:
            return
        width = min(520, max(1, viewport.width // 2))
        height = min(240, max(1, viewport.height // 3))
        overlays, labels, values = [], [], []
        for axis_index, (axis, figure) in enumerate(zip(("roll", "yaw"), self.figures)):
            start = 2 * axis_index
            axis_stats = stats[start:start + 2]
            for side in range(2):
                figure.linepnt[side] = len(samples)
                figure.linedata[side, :2 * len(samples)] = samples[:, [0, start + side + 1]].ravel()
            figure.range[0] = [end - self.window_s, end]
            limit = max(5.0, 1.2 * max(s["peak_abs_deg"] for s in axis_stats))
            figure.range[1] = [-limit, limit]
            figure.linepnt[2] = 2
            figure.linedata[2, :4] = [end - self.window_s, 0, end, 0]
            left = viewport.left if axis_index == 0 else viewport.left + viewport.width - width
            overlays.append((mujoco.MjrRect(left, viewport.bottom, width, height), figure))
            labels.append(f"Hip {axis}\nCurrent\nMean\nStd\nRMS\nPeak-to-peak")
            values.append(
                "\n"
                f"{samples[-1, start + 1]:+.2f} / {samples[-1, start + 2]:+.2f}\n"
                f"{axis_stats[0]['mean_deg']:+.2f} / {axis_stats[1]['mean_deg']:+.2f}\n"
                f"{axis_stats[0]['std_deg']:.2f} / {axis_stats[1]['std_deg']:.2f}\n"
                f"{axis_stats[0]['rms_deg']:.2f} / {axis_stats[1]['rms_deg']:.2f}\n"
                f"{axis_stats[0]['peak_to_peak_deg']:.2f} / {axis_stats[1]['peak_to_peak_deg']:.2f}"
            )
        # Add three velocity panels, each containing two joint types and both sides.
        velocity_samples = samples[:, 5:17]
        for group, figure in enumerate(self.velocity_figures):
            start = 2 * group
            for joint_offset in range(2):
                for side_offset in range(2):
                    line_id = 2 * joint_offset + side_offset
                    column = 2 * side_offset * 3 + start + joint_offset
                    # side-major layout: left joints 0:6, right joints 6:12.
                    column = (start + joint_offset) + (6 if side_offset else 0)
                    figure.linepnt[line_id] = len(samples)
                    figure.linedata[line_id, :2 * len(samples)] = np.column_stack((
                        samples[:, 0], velocity_samples[:, column]
                    )).ravel()
            figure.range[0] = [end - self.window_s, end]
            pair_values = np.concatenate((
                velocity_samples[:, start:start + 2].ravel(),
                velocity_samples[:, 6 + start:8 + start].ravel(),
            ))
            vmax = max(1.0, 1.15 * float(np.max(np.abs(pair_values))))
            figure.range[1] = [-vmax, vmax]
            overlays.append((mujoco.MjrRect(viewport.left + (group * width), viewport.bottom + height, width, height), figure))

        # Send all overlays together: separate set_figures calls replace each other.
        viewer.set_figures(overlays)
        viewer.set_texts((
            mujoco.mjtFontScale.mjFONTSCALE_100, mujoco.mjtGridPos.mjGRID_TOPRIGHT,
            f"Last {self.window_s:g} s\n" + "\n\n".join(labels),
            "Left / Right (deg)\n" + "\n\n".join(values),
        ))


def plot_hip_joint(roll_log: np.ndarray, roll_vel_log: np.ndarray, dt: float = 0.02,
                   time_log=None, axis="roll"):
    """Plot actual left/right hip joint angles and joint velocities."""
    if roll_log.size == 0:
        print(f"[WARNING] No hip {axis} data to plot")
        return

    time_arr = np.asarray(time_log) if time_log is not None else np.arange(len(roll_log)) * dt
    roll_deg = np.degrees(roll_log)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 5), sharex=True)

    for i, (side, color) in enumerate((("Left", "tab:blue"), ("Right", "tab:orange"))):
        stats = roll_angle_stats(roll_deg[:, i])
        ax1.plot(time_arr, roll_deg[:, i], color=color, linewidth=1.2,
                 label=f"{side}: mean={stats['mean_deg']:+.2f}, std={stats['std_deg']:.2f} deg")
        ax2.plot(time_arr, roll_vel_log[:, i], color=color, linewidth=1.2, label=side)
    ax1.axhline(0, color="gray", linestyle="--", linewidth=0.8, alpha=0.6)
    ax1.set_ylabel("Joint angle (deg)")
    ax1.set_title(f"Hip {axis.title()} — Actual Joint Angles")
    ax1.legend()
    ax1.grid(True)

    ax2.axhline(0, color="gray", linestyle="--", linewidth=0.8, alpha=0.6)
    ax2.set_ylabel("Joint velocity (rad/s)")
    ax2.set_xlabel("Simulation time (s)")
    ax2.set_title(f"Hip {axis.title()} Joint Velocities")
    ax2.legend()
    ax2.grid(True)

    fig.tight_layout()
    plt.show()


def plot_velocity_tracking(
    cmd_log: np.ndarray,
    base_lin_vel_yaw_log: np.ndarray,
    base_yaw_log: np.ndarray,
    dt: float = 0.02,
):
    """Plot commanded vs actual base velocity tracking."""
    if cmd_log.size == 0 or base_lin_vel_yaw_log.size == 0 or base_yaw_log.size == 0:
        print("[WARNING] No velocity tracking data to plot")
        return

    n = min(len(cmd_log), len(base_lin_vel_yaw_log), len(base_yaw_log))
    if n < 2:
        print("[WARNING] Not enough velocity tracking data to plot")
        return

    cmd_log = cmd_log[:n]
    base_lin_vel_yaw_log = base_lin_vel_yaw_log[:n]
    yaw = np.unwrap(base_yaw_log[:n])
    yaw_rate = np.gradient(yaw, dt)
    time_arr = np.arange(n) * dt

    actual = np.column_stack((base_lin_vel_yaw_log[:, 0], base_lin_vel_yaw_log[:, 1], yaw_rate))
    labels = (("vx", "m/s"), ("vy", "m/s"), ("wz", "rad/s"))
    errors = actual - cmd_log
    rmse = np.sqrt(np.mean(np.square(errors), axis=0))

    fig, axes = plt.subplots(3, 1, figsize=(14, 8), sharex=True)
    for i, (ax, (name, unit)) in enumerate(zip(axes, labels)):
        ax.plot(time_arr, cmd_log[:, i], color="black", linestyle="--", linewidth=1.2, label="command")
        ax.plot(time_arr, actual[:, i], color=f"C{i}", linewidth=1.2, label="actual")
        ax.axhline(0.0, color="gray", linestyle=":", linewidth=0.8, alpha=0.6)
        ax.set_ylabel(f"{name} ({unit})")
        ax.set_title(f"{name} tracking  RMSE={rmse[i]:.3f} {unit}")
        ax.legend(loc="upper right")
        ax.grid(True)

    axes[-1].set_xlabel("Time (s)")
    fig.suptitle("Velocity Command Tracking")
    fig.tight_layout()
    plt.show()


def summarize_forward_xy(
    cmd_log: np.ndarray,
    base_xy_log: np.ndarray,
    base_lin_vel_yaw_log: np.ndarray,
    base_yaw_log: np.ndarray,
    dt: float = 0.02,
    plot: bool = True,
):
    """Plot x/y drift stats for samples with forward-only command."""
    if (
        cmd_log.size == 0
        or base_xy_log.size == 0
        or base_lin_vel_yaw_log.size == 0
        or base_yaw_log.size == 0
    ):
        return None

    n = min(len(cmd_log), len(base_xy_log), len(base_lin_vel_yaw_log), len(base_yaw_log))
    if n < 2:
        return None

    cmd_log = cmd_log[:n]
    base_xy_log = base_xy_log[:n]
    base_lin_vel_yaw_log = base_lin_vel_yaw_log[:n]
    yaw = np.unwrap(base_yaw_log[:n])
    time_arr = np.arange(n) * dt

    forward_only = (
        (cmd_log[:, 0] > 0.05)
        & (np.abs(cmd_log[:, 1]) < 0.05)
        & (np.abs(cmd_log[:, 2]) < 0.05)
    )
    idxs = np.flatnonzero(forward_only)
    if idxs.size < 2:
        return None

    first = int(idxs[0])
    last = int(idxs[-1])
    duration = (last - first) * dt
    xy0 = base_xy_log[first]
    xy1 = base_xy_log[last]
    dxy = xy1 - xy0
    dx = float(dxy[0])
    dy = float(dxy[1])
    path_xy = np.diff(base_xy_log[idxs], axis=0)
    path_len = float(np.sum(np.linalg.norm(path_xy, axis=1)))
    straight_len = float(np.linalg.norm(dxy))
    lateral_ratio = abs(dy) / max(abs(dx), 1.0e-6)

    vx_yaw = base_lin_vel_yaw_log[idxs, 0]
    vy_yaw = base_lin_vel_yaw_log[idxs, 1]
    yaw_delta = float(yaw[last] - yaw[first])

    stats = {
        "sample_count": float(idxs.size),
        "duration_s": float(duration),
        "dx_world_m": dx,
        "dy_world_m": dy,
        "abs_dy_over_abs_dx": float(lateral_ratio),
        "path_len_m": path_len,
        "straight_len_m": straight_len,
        "mean_cmd_vx_mps": float(np.mean(cmd_log[idxs, 0])),
        "mean_vx_yaw_mps": float(np.mean(vx_yaw)),
        "mean_vy_yaw_mps": float(np.mean(vy_yaw)),
        "mean_abs_vy_yaw_mps": float(np.mean(np.abs(vy_yaw))),
        "yaw_delta_deg": float(np.degrees(yaw_delta)),
        "mean_yaw_rate_radps": float(yaw_delta / max(duration, 1.0e-6)),
    }
    if not plot:
        return stats

    seg_t = time_arr[idxs] - time_arr[first]
    seg_xy = base_xy_log[idxs] - base_xy_log[first]
    seg_yaw_deg = np.degrees(yaw[idxs] - yaw[first])

    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    ax_xy, ax_pos, ax_vel, ax_yaw = axes.ravel()

    ax_xy.plot(seg_xy[:, 0], seg_xy[:, 1], color="tab:blue", linewidth=1.4)
    ax_xy.scatter(seg_xy[0, 0], seg_xy[0, 1], color="green", s=45, label="start", zorder=3)
    ax_xy.scatter(seg_xy[-1, 0], seg_xy[-1, 1], color="red", s=45, label="end", zorder=3)
    ax_xy.axhline(0.0, color="gray", linestyle=":", linewidth=0.8)
    ax_xy.axvline(0.0, color="gray", linestyle=":", linewidth=0.8)
    ax_xy.set_aspect("equal", adjustable="box")
    ax_xy.set_xlabel("World X displacement (m)")
    ax_xy.set_ylabel("World Y displacement (m)")
    ax_xy.set_title(f"X/Y Trajectory  dx={dx:+.3f}m  dy={dy:+.3f}m")
    ax_xy.legend(loc="best")
    ax_xy.grid(True)

    ax_pos.plot(seg_t, seg_xy[:, 0], label="x", linewidth=1.2)
    ax_pos.plot(seg_t, seg_xy[:, 1], label="y", linewidth=1.2)
    ax_pos.axhline(0.0, color="gray", linestyle=":", linewidth=0.8)
    ax_pos.set_xlabel("Time (s)")
    ax_pos.set_ylabel("Displacement (m)")
    ax_pos.set_title(f"Lateral ratio |dy/dx|={lateral_ratio:.3f}")
    ax_pos.legend(loc="best")
    ax_pos.grid(True)

    ax_vel.plot(seg_t, cmd_log[idxs, 0], color="black", linestyle="--", linewidth=1.0, label="cmd vx")
    ax_vel.plot(seg_t, base_lin_vel_yaw_log[idxs, 0], color="tab:blue", linewidth=1.2, label="actual vx")
    ax_vel.plot(seg_t, cmd_log[idxs, 1], color="gray", linestyle="--", linewidth=1.0, label="cmd vy")
    ax_vel.plot(seg_t, base_lin_vel_yaw_log[idxs, 1], color="tab:orange", linewidth=1.2, label="actual vy")
    ax_vel.axhline(0.0, color="gray", linestyle=":", linewidth=0.8)
    ax_vel.set_xlabel("Time (s)")
    ax_vel.set_ylabel("Yaw-frame velocity (m/s)")
    ax_vel.set_title(f"mean vy={stats['mean_vy_yaw_mps']:+.3f} m/s")
    ax_vel.legend(loc="best")
    ax_vel.grid(True)

    ax_yaw.plot(seg_t, seg_yaw_deg, color="tab:purple", linewidth=1.2)
    ax_yaw.axhline(0.0, color="gray", linestyle=":", linewidth=0.8)
    ax_yaw.set_xlabel("Time (s)")
    ax_yaw.set_ylabel("Yaw drift (deg)")
    ax_yaw.set_title(f"yaw drift={stats['yaw_delta_deg']:+.2f} deg")
    ax_yaw.grid(True)

    fig.suptitle(
        "Forward-only X/Y Drift  "
        f"duration={duration:.2f}s  path={path_len:.3f}m  straight={straight_len:.3f}m"
    )
    fig.tight_layout()
    plt.show()
    return stats


# --- Recording ---

def save_recording(record_dir, video_path, data_path, frames,
                   qpos_log, tau_log, qvel_log, powers_log,
                   obs_log, action_log, cmd_log,
                   base_xy_log, base_lin_vel_yaw_log, base_yaw_log,
                   joint_order_mj, joint_order_isaac,
                   left_leg_log=None, right_leg_log=None, xy_stats=None,
                   base_time_log=None, base_roll_log=None, base_roll_vel_log=None):
    """Save video frames and simulation data to disk."""
    if not frames:
        print("[WARNING] No frames recorded")
        return

    print(f"[INFO] Saving video with {len(frames)} frames...")
    saved = False
    if IMAGEIO_AVAILABLE:
        try:
            writer = imageio.get_writer(video_path, fps=50, codec="libx264")
            for frame in frames:
                writer.append_data(frame)
            writer.close()
            print(f"[INFO] Video saved to: {video_path}")
            saved = True
        except Exception as e:
            print(f"[ERROR] imageio writer failed: {e}")
            try:
                imageio.mimsave(video_path, frames, fps=50, codec="libx264")
                print(f"[INFO] Video saved to: {video_path}")
                saved = True
            except Exception as e2:
                print(f"[ERROR] mimsave also failed: {e2}")

    if not saved:
        print("[INFO] Saving frames as PNG images instead...")
        frames_dir = record_dir / "frames"
        frames_dir.mkdir(exist_ok=True)
        try:
            from PIL import Image
            for i, frame in enumerate(frames):
                Image.fromarray(frame).save(str(frames_dir / f"frame_{i:06d}.png"))
            print(f"[INFO] Frames saved to: {frames_dir}")
        except ImportError:
            print("[ERROR] PIL not installed. Install with: pip install Pillow")

    print("[INFO] Saving simulation data...")
    data = dict(
        qpos=np.array(qpos_log),
        tau=np.array(tau_log),
        qvel=np.array(qvel_log),
        powers=np.array(powers_log),
        obs=np.array(obs_log),
        actions=np.array(action_log),
        commands=np.array(cmd_log),
        base_xy=np.array(base_xy_log),
        base_lin_vel_yaw=np.array(base_lin_vel_yaw_log),
        base_yaw=np.array(base_yaw_log),
        joint_order_mj=joint_order_mj,
        joint_order_isaac=joint_order_isaac,
    )
    if xy_stats is not None:
        data["forward_xy_stats_names"] = np.array(list(xy_stats.keys()))
        data["forward_xy_stats_values"] = np.array(list(xy_stats.values()), dtype=np.float64)
    if base_time_log is not None:
        data["sim_time_s"] = np.asarray(base_time_log)
        data["base_roll_rad"] = np.asarray(base_roll_log)
        data["base_omega_x_body_rad_s"] = np.asarray(base_roll_vel_log)
    if left_leg_log is not None:
        for key, value in left_leg_log.items():
            data[f"left_leg_{key}"] = np.array(value)
    if right_leg_log is not None:
        for key, value in right_leg_log.items():
            data[f"right_leg_{key}"] = np.array(value)
    np.savez_compressed(
        data_path,
        **data,
    )
    print(f"[INFO] Data saved to: {data_path}")
    print(f"[INFO] Recording complete. Total duration: {len(frames) * 0.02:.2f}s")


# --- Main ---

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Sim2Sim MuJoCo simulation with ONNX policy for L0 robot"
    )
    parser.add_argument("--record", action="store_true",
                        help="Record video and save simulation data")
    parser.add_argument("--record-dir", type=str, default="./recordings",
                        help="Directory to save recordings (default: ./recordings)")
    parser.add_argument("--policy", type=str,
                        default="./logs/rsl_rl/l0_flat_amp/exported/amp_policy.onnx",
                        help="Path to ONNX policy file")
    parser.add_argument("--xml", type=str, default=XML_PATH,
                        help="MuJoCo model XML (defaults to the standard deployment model)")
    parser.add_argument("--startup-perturbation", action=argparse.BooleanOptionalAction,
                        default=True, help="Start with the training randomized reset distribution (default on).")
    parser.add_argument("--startup-joint-perturbation", action=argparse.BooleanOptionalAction,
                        default=False, help="Randomize initial leg pose (default off); otherwise use zero joint angles while retaining root disturbances.")
    parser.add_argument("--startup-seed", type=int, default=None,
                        help="Seed for a reproducible startup disturbance.")
    parser.add_argument("--allow-backward", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="Allow backward vx command down to -1.0 (default on; "
                             "--no-allow-backward forces forward-only)")
    parser.add_argument("--backward-max", type=float, default=-1.0,
                        help="Backward vx limit when --allow-backward (default -1.0)")
    parser.add_argument("--headless-steps", type=int, default=0,
                        help="Run this many control steps without opening the viewer, then print drift stats.")
    parser.add_argument("--cmd-vx", type=float, default=0.5,
                        help="Headless fixed forward command vx.")
    parser.add_argument("--cmd-vy", type=float, default=0.0,
                        help="Headless fixed lateral command vy.")
    parser.add_argument("--cmd-dyaw", type=float, default=0.0,
                        help="Headless fixed yaw-rate command.")
    parser.add_argument("--torque-filter-cutoff-hz", type=float,
                        default=TORQUE_FILTER_CUTOFF_HZ,
                        help="First-order torque low-pass cutoff for the 12 leg motors in Hz.")
    parser.add_argument("--joint-target-delay-lag", type=int,
                        help="Fix the synchronized joint-target delay lag in training physics steps; "
                             "default samples uniformly from the training range 0..8.")
    parser.add_argument("--joint-target-delay-seed", type=int,
                        help="Seed for random joint-target delay sampling; defaults to --startup-seed.")
    parser.add_argument("--projected-gravity-noise", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="Add the training U(-0.05, 0.05) projected-gravity noise (default on).")
    parser.add_argument("--projected-gravity-noise-seed", type=int,
                        help="Seed for projected-gravity noise; defaults to --startup-seed.")
    parser.add_argument("--roll-plot", action=argparse.BooleanOptionalAction, default=False,
                        help="Show live hip angles, leg velocities and statistics in the MuJoCo window (default off).")
    parser.add_argument("--roll-window", type=float, default=10.0,
                        help="Live hip plot/statistics window in simulation seconds (default 10).")
    parser.add_argument("--roll-csv", type=Path,
                        help="Save hip roll/yaw, base roll and velocity commands to this CSV on exit.")
    parser.add_argument("--leg-velocity-plot", action=argparse.BooleanOptionalAction, default=True,
                        help="Plot left/right velocity for all 12 leg joints on exit (default on).")
    parser.add_argument("--swing-speed-bin", type=float, default=0.1,
                        help="Forward-speed bin width for swing statistics (m/s).")
    parser.add_argument("--swing-min-speed", type=float, default=0.05,
                        help="Minimum forward command used for swing statistics (m/s).")
    parser.add_argument("--swing-plot", action=argparse.BooleanOptionalAction, default=True,
                        help="Plot swing duration versus forward speed on exit (default on).")
    args = parser.parse_args()
    if not np.isfinite(args.roll_window) or args.roll_window <= 0:
        parser.error("--roll-window must be a finite positive number")
    if not np.isfinite(args.torque_filter_cutoff_hz) or args.torque_filter_cutoff_hz <= 0:
        parser.error("--torque-filter-cutoff-hz must be a finite positive number")
    delay_lag_min, delay_lag_max = L0_SIM2REAL_DELAY_LAG_RANGE
    if args.joint_target_delay_lag is not None and not (
        delay_lag_min <= args.joint_target_delay_lag <= delay_lag_max
    ):
        parser.error(
            f"--joint-target-delay-lag must be in [{delay_lag_min}, {delay_lag_max}]"
        )

    BACKWARD_MIN_VX = args.backward_max if args.allow_backward else 0.0

    # Load policy metadata
    joint_order_isaac, joint_pos_seq, joint_pos_mj, stiffness_array, damping_array, scales, history_length = \
        load_policy_metadata(args.policy, JOINT_ORDER_MJ)

    action_scale   = scales["action"]
    ang_vel_scale  = scales["ang_vel"]
    commands_scale = scales["commands"]
    dof_pos_scale  = scales["dof_pos"]
    dof_vel_scale  = scales["dof_vel"]

    # N_ALL: total joints in joint_order_isaac (21 = 12 leg + 9 upper body)
    # ONNX input: history_length × obs_per_step_full (= 9 + N_ALL*3 = 72)
    N_ALL            = len(joint_order_isaac)
    NUM_OBS_PER_STEP = 9 + N_ALL * 3           # 72
    NUM_OBS          = NUM_OBS_PER_STEP * history_length  # 72 * 5 = 360
    NUM_ACTIONS      = N_ALL                    # 21 (ONNX output)
    print(f"[INFO] N_ALL={N_ALL}  history={history_length}  obs_input={NUM_OBS}")

    # Setup recording
    if args.record:
        if not IMAGEIO_AVAILABLE:
            print("[WARNING] imageio not installed. Install with: pip install imageio[ffmpeg]")
        timestamp  = datetime.now().strftime("%Y%m%d_%H%M%S")
        record_dir = Path(args.record_dir) / timestamp
        record_dir.mkdir(parents=True, exist_ok=True)
        video_path = str(record_dir / "simulation.mp4")
        data_path  = str(record_dir / "data.npz")
        print(f"[INFO] Recording to: {record_dir}")
        print(f"[INFO] Close the window to stop and save")
    else:
        record_dir = video_path = data_path = None

    # Initialize input
    headless = args.headless_steps > 0
    joystick = gamepad_profile = None
    if not headless:
        joystick, gamepad_profile = init_gamepad()
    if joystick is None and not headless:
        if PYNPUT_AVAILABLE:
            print("[INFO] 使用 pynput 键盘控制 (8/2 前后, 4/6 左右, 7/1 左转, 9/3 右转, 0 归位)")
        else:
            print("[INFO] 无输入设备，使用默认命令（全零）")
    if headless:
        print(
            f"[INFO] Headless run: steps={args.headless_steps}, "
            f"cmd=({args.cmd_vx:.2f}, {args.cmd_vy:.2f}, {args.cmd_dyaw:.2f})"
        )

    # Load ONNX policy
    policy = onnxruntime.InferenceSession(args.policy)

    # Load MuJoCo model
    m = mujoco.MjModel.from_xml_path(args.xml)
    d = mujoco.MjData(m)
    m.opt.timestep = SIMULATION_DT
    compiled_joints = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)
                       for j in range(m.njnt) if m.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE]
    if compiled_joints != JOINT_ORDER_MJ:
        raise ValueError("Deployment XML joint order differs from the policy mapping")
    if [compiled_joints[int(m.actuator_trnid[i, 0])-1] for i in range(m.nu)] != JOINT_ORDER_MJ:
        raise ValueError("Deployment actuator order differs from joint order")

    if args.startup_perturbation:
        startup = apply_training_startup_perturbation(m, d, args.startup_seed, args.startup_joint_perturbation)
        print(f"[STARTUP_PERTURBATION] {startup}")

    body_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base_link")
    if body_id == -1:
        raise ValueError("Body 'base_link' not found in model")

    left_foot_geom_ids = [
        mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"left_foot{i}_collision")
        for i in range(1, 5)
    ]
    right_foot_geom_ids = [
        mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"right_foot{i}_collision")
        for i in range(1, 5)
    ]
    left_foot_geom_ids = [i for i in left_foot_geom_ids if i >= 0]
    right_foot_geom_ids = [i for i in right_foot_geom_ids if i >= 0]
    if not left_foot_geom_ids or not right_foot_geom_ids:
        print("[WARNING] Foot geom not found; contact force logging disabled")
        left_foot_geom_ids = right_foot_geom_ids = None

    left_ankle_body_id  = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_pitch_link")
    right_ankle_body_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_pitch_link")
    if left_ankle_body_id == -1 or right_ankle_body_id == -1:
        print("[WARNING] Ankle pitch bodies not found; ankle y-distance logging disabled")
        left_ankle_body_id = right_ankle_body_id = None

    # Build speed-dependent motor torque limits in JOINT_ORDER_MJ order.
    tn_groups = build_tn_groups(JOINT_ORDER_MJ)

    # Torque low-pass filter for the 12 leg motors only. Upper-body motors use
    # their instantaneous PD torque, matching the separate deployment loops.
    torque_filter_tc = 1.0 / (2.0 * np.pi * args.torque_filter_cutoff_hz)
    _torque_filter_alpha = float(np.exp(-SIMULATION_DT / torque_filter_tc))
    tau_filtered = np.zeros(len(JOINT_ORDER_MJ), dtype=np.float64)
    print(
        f"[INFO] Leg torque low-pass: cutoff={args.torque_filter_cutoff_hz:g} Hz, "
        f"tau={torque_filter_tc * 1000.0:.3f} ms, alpha={_torque_filter_alpha:.6f}"
    )

    # State buffers
    action_buffer  = np.zeros(NUM_ACTIONS, dtype=np.float32)  # 21-dim ONNX output
    obs_history    = np.zeros(NUM_OBS,     dtype=np.float32)  # rolling full-body history
    history_initialized = False  # pre-fill all history slots with the first obs_step
    target_dof_pos = joint_pos_mj.copy()
    delay_seed = (
        args.joint_target_delay_seed
        if args.joint_target_delay_seed is not None
        else args.startup_seed
    )
    delay_rng = np.random.default_rng(delay_seed)
    joint_target_delay_lag = (
        args.joint_target_delay_lag
        if args.joint_target_delay_lag is not None
        else int(delay_rng.integers(delay_lag_min, delay_lag_max + 1))
    )
    joint_target_delay_s = joint_target_delay_lag * TRAINING_PHYSICS_DT
    joint_target_delay_steps = round(joint_target_delay_s / SIMULATION_DT)
    joint_target_delay_buffer = deque(
        [target_dof_pos.copy() for _ in range(joint_target_delay_steps + 1)],
        maxlen=joint_target_delay_steps + 1,
    )
    print(
        f"[INFO] Synchronized joint-target delay: lag={joint_target_delay_lag} "
        f"training steps, delay={joint_target_delay_s * 1000.0:.1f} ms, "
        f"sim_steps={joint_target_delay_steps}, seed={delay_seed}"
    )
    projected_gravity_noise_seed = (
        args.projected_gravity_noise_seed
        if args.projected_gravity_noise_seed is not None
        else args.startup_seed
    )
    projected_gravity_noise_rng = (
        np.random.default_rng(projected_gravity_noise_seed)
        if args.projected_gravity_noise
        else None
    )
    print(
        "[INFO] Projected-gravity observation noise: "
        + (
            f"uniform={PROJECTED_GRAVITY_NOISE_RANGE}, "
            f"seed={projected_gravity_noise_seed}"
            if args.projected_gravity_noise
            else "disabled"
        )
    )

    # Logging
    tau_log           = []
    qvel_log          = []
    powers_log        = []
    contact_force_log = []  # each entry: [left_contact, right_contact] (0/1)
    base_height_log   = []  # base link z position (m)
    base_roll_log     = []  # base roll angle (rad)
    base_roll_vel_log = []  # base roll angular velocity (rad/s)
    hip_roll_log      = []  # actual joint angles [left, right] (rad)
    hip_roll_vel_log  = []  # actual joint velocities [left, right] (rad/s)
    hip_yaw_log       = []  # actual joint angles [left, right] (rad)
    hip_yaw_vel_log   = []  # actual joint velocities [left, right] (rad/s)
    base_time_log     = []  # actual simulation timestamps (s)
    base_xy_log       = []  # base world position [x, y] (m)
    base_yaw_log      = []  # base yaw angle (rad)
    base_lin_vel_yaw_log = []  # base linear velocity in yaw-aligned frame [vx, vy]
    cmd_log           = []  # commanded [vx, vy, dyaw]
    ankle_y_dist_log  = []  # ankle lateral distance in base frame y-axis (m)
    arm_joint_idxs    = np.array([JOINT_ORDER_MJ.index(name) for name in ARM_JOINT_NAMES])
    arm_qpos_physics_log = []
    arm_qvel_physics_log = []
    arm_tau_physics_log = []

    left_leg_joints = [
        "left_hip_pitch_joint",
        "left_hip_roll_joint",
        "left_hip_yaw_joint",
        "left_knee_joint",
        "left_ankle_pitch_joint",
        "left_ankle_roll_joint",
    ]
    left_leg_idxs   = [JOINT_ORDER_MJ.index(n) for n in left_leg_joints]
    left_action_log = []
    left_qpos_log   = []
    left_tau_log    = []
    left_qvel_log   = []

    right_leg_joints = [
        "right_hip_pitch_joint",
        "right_hip_roll_joint",
        "right_hip_yaw_joint",
        "right_knee_joint",
        "right_ankle_pitch_joint",
        "right_ankle_roll_joint",
    ]
    right_leg_idxs   = [JOINT_ORDER_MJ.index(n) for n in right_leg_joints]
    right_action_log = []
    right_qpos_log   = []
    right_tau_log    = []
    right_qvel_log   = []

    # Resolve simulator addresses by name, independently of policy joint ordering.
    hip_roll_joints = [m.joint(f"{side}_hip_roll_joint") for side in ("left", "right")]
    hip_roll_qpos_ids = [int(j.qposadr[0]) for j in hip_roll_joints]
    hip_roll_dof_ids = [int(j.dofadr[0]) for j in hip_roll_joints]
    hip_yaw_joints = [m.joint(f"{side}_hip_yaw_joint") for side in ("left", "right")]
    hip_yaw_qpos_ids = [int(j.qposadr[0]) for j in hip_yaw_joints]
    hip_yaw_dof_ids = [int(j.dofadr[0]) for j in hip_yaw_joints]

    # Recording buffers
    if args.record:
        qpos_log = []; obs_log = []; action_log = []; frames = []
        frame_width, frame_height = 640, 480
        renderer = mujoco.Renderer(m, height=frame_height, width=frame_width)
        camera = mujoco.MjvCamera()
        camera.type      = mujoco.mjtCamera.mjCAMERA_FREE
        camera.distance  = 2.0
        camera.elevation = -15
        camera.azimuth   = 135
        print(f"[INFO] Renderer initialized at {frame_width}x{frame_height}")

    # Start keyboard listener whenever pynput is available, even with a gamepad
    # connected, so 8/2/4/6/7/1/9/3/0 keys always work. The gamepad only overrides
    # the command when its sticks are actually moved (see loop below).
    if PYNPUT_AVAILABLE and not headless:
        _keyboard_listener = pynput_keyboard.Listener(on_press=on_press, on_release=on_release)
        _keyboard_listener.daemon = True
        _keyboard_listener.start()
        print("[INFO] 键盘控制已启用 (8/2 前后, 4/6 左右, 7/1 左转, 9/3 右转, 0 归位)")

    debug_counter  = 0
    DEBUG_INTERVAL = 50  # Print roughly every ~1s

    control_dt = SIMULATION_DT * CONTROL_DECIMATION

    class _HeadlessViewer:
        def __init__(self, max_steps: int):
            self.max_steps = max_steps
            self.count = 0
            self.cam = type("_Cam", (), {"lookat": np.zeros(3, dtype=np.float64)})()

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def is_running(self):
            return self.count < self.max_steps

        def sync(self):
            self.count += 1

    viewer_context = _HeadlessViewer(args.headless_steps) if headless else mujoco.viewer.launch_passive(m, d)
    with viewer_context as viewer:
        roll_plot = None
        if args.roll_plot and not headless:
            if hasattr(viewer, "set_figures") and hasattr(viewer, "set_texts"):
                roll_plot = HipJointPlots(args.roll_window)
                print(f"[INFO] Left/right hip roll (bottom left) and yaw (bottom right): live {args.roll_window:g}s curves; statistics at top right.")
            else:
                print("[WARNING] This MuJoCo viewer lacks figure overlays; hip roll/yaw are still logged and plotted on exit.")
        next_step_time = time.perf_counter()  # init AFTER viewer is ready
        while viewer.is_running():
            debug_counter += 1
            do_debug = (debug_counter % DEBUG_INTERVAL == 0)

            # Read input. Keyboard (kb accumulator) and gamepad sticks are ADDITIVE:
            # applied command = kb + gamepad. An idle gamepad contributes 0, so keyboard
            # alone works; pushing a stick adds on top of the keyboard command.
            if headless:
                cmd.vx = float(np.clip(args.cmd_vx, BACKWARD_MIN_VX, 1e6))
                cmd.vy = args.cmd_vy
                cmd.dyaw = args.cmd_dyaw
            else:
                gvx = gvy = gdyaw = 0.0
                if joystick is not None:
                    gvx, gvy, gdyaw = read_gamepad_input(joystick, profile=gamepad_profile, debug=do_debug)
                cmd.vx = float(np.clip(kb.vx + gvx, BACKWARD_MIN_VX, FORWARD_MAX_VX))
                cmd.vy = kb.vy + gvy
                cmd.dyaw = kb.dyaw + gdyaw
            if do_debug:
                print(f"[CMD] vx={cmd.vx:.2f}, vy={cmd.vy:.2f}, dyaw={cmd.dyaw:.2f}")
                debug_counter = 0

            # Smooth camera lookat toward robot base
            alpha = 0.05
            target = d.qpos[0:3].copy()
            target[2] = 0.5
            viewer.cam.lookat[:] = alpha * target + (1 - alpha) * viewer.cam.lookat

            # Training chooses the reset state's first action BEFORE advancing physics.
            if not history_initialized:
                obs_step = build_policy_observation(
                    d, joint_order_isaac, joint_pos_seq, scales,
                    (cmd.vx, cmd.vy, cmd.dyaw), action_buffer,
                    projected_gravity_noise_rng=projected_gravity_noise_rng,
                )
                obs_history[:] = np.tile(obs_step, history_length)
                action_buffer = np.asarray(policy.run(["actions"], {"obs": obs_history[None]})[0]).reshape(-1)
                target_dof_pos = isaac_to_mj(
                    action_buffer * action_scale + joint_pos_seq, joint_order_isaac, JOINT_ORDER_MJ,
                )
                history_initialized = True

            # Physics step with PD control
            for _ in range(CONTROL_DECIMATION):
                joint_target_delay_buffer.append(target_dof_pos.copy())
                delayed_target_dof_pos = joint_target_delay_buffer[0]
                tau = pd_control(
                    delayed_target_dof_pos, d.qpos[7:],
                    stiffness_array, np.zeros_like(damping_array),
                    d.qvel[6:], damping_array,
                )
                tau = apply_tn_limits_numpy(tau, d.qvel[6:], tn_groups)
                tau_filtered[:NUM_LEG_JOINTS] = (
                    _torque_filter_alpha * tau_filtered[:NUM_LEG_JOINTS]
                    + (1.0 - _torque_filter_alpha) * tau[:NUM_LEG_JOINTS]
                )
                tau_filtered[NUM_LEG_JOINTS:] = tau[NUM_LEG_JOINTS:]
                d.ctrl[:] = tau_filtered
                qvel_before_step = d.qvel[6:].copy()  # capture before mj_step for consistent logging
                mujoco.mj_step(m, d)
                arm_qpos_physics_log.append(d.qpos[7:][arm_joint_idxs].copy())
                arm_qvel_physics_log.append(d.qvel[6:][arm_joint_idxs].copy())
                arm_tau_physics_log.append(tau_filtered[arm_joint_idxs].copy())

            # Log data — use qvel captured before the last mj_step to match the tau clip moment
            tau_log.append(tau.copy())
            qvel_log.append(qvel_before_step)
            powers_log.append((tau * qvel_before_step).copy())
            qpos_mj = d.qpos[7:]

            # Log base height
            base_height_log.append(d.qpos[2])

            # Log base roll angle and roll angular velocity
            roll, _, yaw = euler_from_quaternion(d.qpos[3:7])
            base_roll_log.append(roll)
            base_roll_vel_log.append(d.qvel[3])  # body omega_x, not Euler droll/dt
            base_time_log.append(float(d.time))
            hip_roll_log.append(d.qpos[hip_roll_qpos_ids].copy())
            hip_roll_vel_log.append(d.qvel[hip_roll_dof_ids].copy())
            hip_yaw_log.append(d.qpos[hip_yaw_qpos_ids].copy())
            hip_yaw_vel_log.append(d.qvel[hip_yaw_dof_ids].copy())
            if roll_plot is not None:
                roll_plot.update(
                    viewer, float(d.time), hip_roll_log[-1], hip_yaw_log[-1],
                    d.qvel[6:6 + 12],
                )
            base_xy_log.append(d.qpos[0:2].copy())
            base_yaw_log.append(yaw)

            # Log command tracking signals. Linear velocity follows the training reward:
            # world velocity rotated into the yaw-aligned base frame.
            base_lin_vel_yaw = quat_rotate_inverse_np(yaw_quat_np(d.qpos[3:7]), d.qvel[0:3])
            base_lin_vel_yaw_log.append(base_lin_vel_yaw[:2].copy())
            cmd_log.append(np.array([cmd.vx, cmd.vy, cmd.dyaw]))

            # Log ankle y-distance in base frame
            if left_ankle_body_id is not None:
                diff_w = d.xpos[left_ankle_body_id] - d.xpos[right_ankle_body_id]
                diff_b = quat_rotate_inverse_np(yaw_quat_np(d.qpos[3:7]), diff_w)
                ankle_y_dist_log.append(abs(diff_b[1]))

            # Log foot contact state (0/1)
            if left_foot_geom_ids is not None:
                left_contact = right_contact = 0
                for _ci in range(d.ncon):
                    _c = d.contact[_ci]
                    if _c.geom1 in left_foot_geom_ids or _c.geom2 in left_foot_geom_ids:
                        left_contact = 1
                    if _c.geom1 in right_foot_geom_ids or _c.geom2 in right_foot_geom_ids:
                        right_contact = 1
                contact_force_log.append([left_contact, right_contact])

            # Build current-step full-body observation (72-dim):
            # [0:3]              angular velocity
            # [3:6]              projected gravity
            # [6:9]              commands
            # [9 : 9+N_ALL]      joint positions  (all 21, leg-first order)
            # [9+N_ALL : 9+2*N_ALL]  joint velocities
            # [9+2*N_ALL : 9+3*N_ALL] last actions (leg: raw policy output; upper: 0)
            obs_step = build_policy_observation(
                d, joint_order_isaac, joint_pos_seq, scales,
                (cmd.vx, cmd.vy, cmd.dyaw), action_buffer,
                projected_gravity_noise_rng=projected_gravity_noise_rng,
            )

            # On the first step, pre-fill every history slot with this obs (the env's
            # CircularBuffer does the same). Otherwise the zero-initialized older slots
            # feed the policy gravity=[0,0,0] (never physical), which the empirical-norm
            # actor sees as wildly out-of-distribution and the action explodes before the
            # history fills. After init, shift left and append (oldest-first ordering).
            if not history_initialized:
                for _h in range(history_length):
                    obs_history[_h * NUM_OBS_PER_STEP:(_h + 1) * NUM_OBS_PER_STEP] = obs_step
                history_initialized = True
            else:
                obs_history[:-NUM_OBS_PER_STEP] = obs_history[NUM_OBS_PER_STEP:]
                obs_history[-NUM_OBS_PER_STEP:] = obs_step

            # Policy inference (ONNX internally slices leg obs, outputs 21-dim)
            action        = policy.run(["actions"], {"obs": obs_history[None]})[0]
            action        = np.asarray(action).reshape(-1)
            action_buffer = action.copy()   # 21-dim: leg actions + upper-body zeros
            target_dof_pos = isaac_to_mj(
                action * action_scale + joint_pos_seq, joint_order_isaac, JOINT_ORDER_MJ
            )

            # Log left leg data
            left_action_log.append(target_dof_pos[left_leg_idxs].copy())
            left_qpos_log.append(qpos_mj[left_leg_idxs].copy())
            left_tau_log.append(tau[left_leg_idxs].copy())
            left_qvel_log.append(d.qvel[6:][left_leg_idxs].copy())

            # Log right leg data
            right_action_log.append(target_dof_pos[right_leg_idxs].copy())
            right_qpos_log.append(qpos_mj[right_leg_idxs].copy())
            right_tau_log.append(tau[right_leg_idxs].copy())
            right_qvel_log.append(d.qvel[6:][right_leg_idxs].copy())

            # Capture recording frame
            if args.record:
                qpos_log.append(d.qpos.copy())
                obs_log.append(obs_history.copy())
                action_log.append(action.copy())
                camera.lookat[:] = d.qpos[0:3]
                renderer.update_scene(d, camera)
                frames.append(renderer.render())

            viewer.sync()
            if not headless:
                next_step_time += control_dt
                now = time.perf_counter()
                # Clamp: if we're more than 3 steps behind wall clock, resync to avoid runaway debt
                if next_step_time < now - 3 * control_dt:
                    next_step_time = now
                # Hybrid sleep: coarse sleep then busy-spin the last 1 ms for precision
                _SPIN_MARGIN = 0.001
                _remaining = next_step_time - time.perf_counter()
                if _remaining > _SPIN_MARGIN:
                    time.sleep(_remaining - _SPIN_MARGIN)
                while time.perf_counter() < next_step_time:
                    pass
            # time.sleep(0.05)

        cmd_arr = np.array(cmd_log)
        base_xy_arr = np.array(base_xy_log)
        base_lin_vel_yaw_arr = np.array(base_lin_vel_yaw_log)
        base_yaw_arr = np.array(base_yaw_log)
        xy_stats = summarize_forward_xy(
            cmd_arr,
            base_xy_arr,
            base_lin_vel_yaw_arr,
            base_yaw_arr,
            dt=SIMULATION_DT * CONTROL_DECIMATION,
            plot=False,
        )
        leg_velocity_stats = summarize_leg_joint_velocity(
            np.asarray(qvel_log), JOINT_ORDER_MJ[:12]
        )
        swing_stats = summarize_swing_time_by_speed(
            np.asarray(contact_force_log), np.asarray(cmd_log),
            dt=SIMULATION_DT * CONTROL_DECIMATION,
            speed_bin=args.swing_speed_bin,
            min_speed=args.swing_min_speed,
            plot=args.swing_plot,
        )

        # Post-simulation: save recording
        if args.record:
            renderer.close()
            save_recording(
                record_dir, video_path, data_path, frames,
                qpos_log, tau_log, qvel_log, powers_log,
                obs_log, action_log, cmd_log,
                base_xy_log, base_lin_vel_yaw_log, base_yaw_log,
                JOINT_ORDER_MJ, joint_order_isaac,
                left_leg_log={
                    "joint_names": left_leg_joints,
                    "target": left_action_log,
                    "qpos": left_qpos_log,
                    "tau": left_tau_log,
                    "qvel": left_qvel_log,
                },
                right_leg_log={
                    "joint_names": right_leg_joints,
                    "target": right_action_log,
                    "qpos": right_qpos_log,
                    "tau": right_tau_log,
                    "qvel": right_qvel_log,
                },
                xy_stats=xy_stats,
                base_time_log=base_time_log,
                base_roll_log=base_roll_log,
                base_roll_vel_log=base_roll_vel_log,
            )

        # Cleanup
        if PYGAME_AVAILABLE and joystick is not None:
            pygame.quit()
        if _keyboard_listener is not None:
            _keyboard_listener.stop()

        if base_roll_log:
            print(f"[BASE_ROLL_STATS] Full run ({len(base_roll_log)} samples): "
                  f"{roll_angle_stats(np.degrees(base_roll_log))}")
            hip_roll_deg = np.degrees(hip_roll_log)
            hip_yaw_deg = np.degrees(hip_yaw_log)
            for i, side in enumerate(("left", "right")):
                print(f"[HIP_ROLL_STATS] {side}, full run ({len(hip_roll_deg)} samples): "
                      f"{roll_angle_stats(hip_roll_deg[:, i])}")
                print(f"[HIP_YAW_STATS] {side}, full run ({len(hip_yaw_deg)} samples): "
                      f"{roll_angle_stats(hip_yaw_deg[:, i])}")
            if args.roll_csv is not None:
                args.roll_csv.parent.mkdir(parents=True, exist_ok=True)
                np.savetxt(args.roll_csv, np.column_stack((
                    base_time_log, np.degrees(base_roll_log), base_roll_vel_log, cmd_arr,
                    hip_roll_deg, hip_roll_vel_log,
                    hip_yaw_deg, hip_yaw_vel_log,
                )), delimiter=",", comments="",
                    header="sim_time_s,base_roll_deg,base_omega_x_body_rad_s,cmd_vx_m_s,cmd_vy_m_s,cmd_yaw_rad_s,"
                           "left_hip_roll_deg,right_hip_roll_deg,left_hip_roll_vel_rad_s,right_hip_roll_vel_rad_s,"
                           "left_hip_yaw_deg,right_hip_yaw_deg,left_hip_yaw_vel_rad_s,right_hip_yaw_vel_rad_s")
                print(f"[INFO] Hip roll/yaw and base roll traces saved to: {args.roll_csv}")

        if headless:
            arm_qpos_arr = np.asarray(arm_qpos_physics_log)
            arm_qvel_arr = np.asarray(arm_qvel_physics_log)
            arm_tau_arr = np.asarray(arm_tau_physics_log)
            settle_samples = min(round(2.0 / SIMULATION_DT), max(len(arm_qpos_arr) - 1, 0))
            arm_qpos_steady = arm_qpos_arr[settle_samples:]
            arm_qvel_steady = arm_qvel_arr[settle_samples:]
            arm_tau_steady = arm_tau_arr[settle_samples:]
            centered_qpos = arm_qpos_steady - arm_qpos_steady.mean(axis=0, keepdims=True)
            spectrum = np.abs(np.fft.rfft(centered_qpos, axis=0))
            frequencies = np.fft.rfftfreq(len(centered_qpos), d=SIMULATION_DT)
            if len(frequencies) > 1:
                dominant_hz = frequencies[1:][np.argmax(spectrum[1:], axis=0)]
            else:
                dominant_hz = np.zeros(len(ARM_JOINT_NAMES))
            arm_jitter_stats = {
                "leg_torque_filter_cutoff_hz": args.torque_filter_cutoff_hz,
                "steady_window_s": len(arm_qpos_steady) * SIMULATION_DT,
                "joint_names": list(ARM_JOINT_NAMES),
                "position_peak_to_peak_rad": np.ptp(arm_qpos_steady, axis=0).tolist(),
                "velocity_rms_rad_s": np.sqrt(np.mean(arm_qvel_steady**2, axis=0)).tolist(),
                "torque_rms_nm": np.sqrt(np.mean(arm_tau_steady**2, axis=0)).tolist(),
                "dominant_position_frequency_hz": dominant_hz.tolist(),
                "max_position_peak_to_peak_rad": float(np.max(np.ptp(arm_qpos_steady, axis=0))),
                "max_velocity_rms_rad_s": float(np.max(np.sqrt(np.mean(arm_qvel_steady**2, axis=0)))),
                "min_base_height_m": float(np.min(base_height_log)),
            }
            print(f"[ARM_JITTER_STATS] {json.dumps(arm_jitter_stats, sort_keys=True)}")
            print(f"[HEADLESS_STATS] {xy_stats}")
            sys.exit(0)

        tau_arr  = np.array(tau_log)
        qvel_arr = np.array(qvel_log)
        if hip_roll_log:
            plot_hip_joint(np.array(hip_roll_log), np.array(hip_roll_vel_log),
                           dt=control_dt, time_log=base_time_log, axis="roll")
            plot_hip_joint(np.array(hip_yaw_log), np.array(hip_yaw_vel_log),
                           dt=control_dt, time_log=base_time_log, axis="yaw")
        summarize_forward_xy(
            cmd_arr,
            base_xy_arr,
            base_lin_vel_yaw_arr,
            base_yaw_arr,
            dt=SIMULATION_DT * CONTROL_DECIMATION,
        )
        plot_velocity_tracking(
            cmd_arr,
            base_lin_vel_yaw_arr,
            base_yaw_arr,
            dt=SIMULATION_DT * CONTROL_DECIMATION,
        )
        plot_motor_power_usage(tau_arr, qvel_arr)
        # plot_motor_torque_and_speed(tau_arr, qvel_arr)
        if args.leg_velocity_plot:
            plot_leg_joint_velocity(qvel_arr, JOINT_ORDER_MJ[:12], dt=control_dt)
        if contact_force_log:
            plot_foot_contact_forces(np.array(contact_force_log),
                                       dt=SIMULATION_DT * CONTROL_DECIMATION)
        if ankle_y_dist_log:
            plot_ankle_y_distance(np.array(ankle_y_dist_log),
                                  threshold=0.16,
                                  dt=SIMULATION_DT * CONTROL_DECIMATION)
        # if base_height_log:
        #     _dt  = SIMULATION_DT * CONTROL_DECIMATION
        #     _t   = np.arange(len(base_height_log)) * _dt
        #     _fig, _ax = plt.subplots(figsize=(14, 3))
        #     _ax.plot(_t, base_height_log, color="tab:green", linewidth=1.0)
        #     _ax.set_xlabel("Time (s)")
        #     _ax.set_ylabel("Height (m)")
        #     _ax.set_title("Base Link Height")
        #     _ax.grid(True)
        #     _fig.tight_layout()
        #     plt.show()
        # plot_legs(
        #     np.array(left_action_log),
        #     np.array(left_qpos_log),
        #     np.array(left_tau_log),
        #     np.array(left_qvel_log),
        #     np.array(right_action_log),
        #     np.array(right_qpos_log),
        #     np.array(right_tau_log),
        #     np.array(right_qvel_log),
        #     left_leg_joints,
        #     right_leg_joints,
        # )
