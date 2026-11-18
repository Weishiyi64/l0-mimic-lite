# Pure-Python motor/joint constants for the L0 robot.
# No isaaclab dependency — safe to import from any script (e.g. export_onnx.py).
# Keep in sync with l0.py.

import math


# User-supplied V5 output-shaft specifications. Armature is already reflected
# to the output shaft: do NOT multiply by reduction ratio squared again.
MOTOR_SPECS = {
    'PA35-10-8': {"effort": 2.4, "rpm": 570, "velocity": 570 * 2.0 * math.pi / 60.0, "armature": 0.0005568},
    'RS06': {"effort": 36.0, "rpm": 480, "velocity": 480 * 2.0 * math.pi / 60.0, "armature": 0.012},
    '4310-10-40': {"effort": 24.5, "rpm": 82, "velocity": 82 * 2.0 * math.pi / 60.0, "armature": 0.02176},
    '4310-10-20.25': {"effort": 12.37, "rpm": 150, "velocity": 150 * 2.0 * math.pi / 60.0, "armature": 0.00345},
    'PJ2S-48XX22A': {"effort": 22.0, "rpm": 160, "velocity": 160 * 2.0 * math.pi / 60.0, "armature": 0.0078},
}

JOINT_MOTORS = {
    "neck_yaw_joint": "PJ2S-48XX22A",
    "neck_pitch_joint": "PJ2S-48XX22A",
    "neck_roll_joint": "PJ2S-48XX22A",
    "left_shoulder_pitch_joint": "PA35-10-8",
    "left_shoulder_roll_joint": "PA35-10-8",
    "left_elbow_roll_joint": "PA35-10-8",
    "right_shoulder_pitch_joint": "PA35-10-8",
    "right_shoulder_roll_joint": "PA35-10-8",
    "right_elbow_roll_joint": "PA35-10-8",
    "left_hip_pitch_joint": "RS06",
    "left_hip_roll_joint": "4310-10-40",
    "left_hip_yaw_joint": "4310-10-20.25",
    "left_knee_joint": "RS06",
    "left_ankle_pitch_joint": "4310-10-40",
    "left_ankle_roll_joint": "PJ2S-48XX22A",
    "right_hip_pitch_joint": "RS06",
    "right_hip_roll_joint": "4310-10-40",
    "right_hip_yaw_joint": "4310-10-20.25",
    "right_knee_joint": "RS06",
    "right_ankle_pitch_joint": "4310-10-40",
    "right_ankle_roll_joint": "PJ2S-48XX22A",
}

ARMATURE_HIP_PITCH = MOTOR_SPECS['RS06']["armature"]
ARMATURE_HIP_ROLL = MOTOR_SPECS['4310-10-40']["armature"]
ARMATURE_HIP_YAW = MOTOR_SPECS['4310-10-20.25']["armature"]
ARMATURE_KNEE = MOTOR_SPECS['RS06']["armature"]
ARMATURE_ANKLE_PITCH = MOTOR_SPECS['4310-10-40']["armature"]
ARMATURE_ANKLE_ROLL = MOTOR_SPECS['PJ2S-48XX22A']["armature"]
ARMATURE_NECK = MOTOR_SPECS['PJ2S-48XX22A']["armature"]
ARMATURE_ARM = MOTOR_SPECS['PA35-10-8']["armature"]

# Calculate PD using each joint's output-shaft armature. Calibrate frequency
# and damping ratio to match the upstream V5 leg gains.
# A common 5 Hz would raise hip-roll P by 81% and lower hip-yaw P by 71%.
NATURAL_FREQ = NATURAL_FREQUENCY = 5.0 * 2.0 * 3.1415926535
DAMPING_RATIO = 2.0
L0_PD_REFERENCE = {
    "hip_pitch": (11.843525280630205, 1.50796447368),
    "hip_roll": (11.843525280630205, 1.50796447368),
    "hip_yaw": (11.843525280630205, 1.50796447368),
    "knee": (11.843525280630205, 1.50796447368),
    "ankle_pitch": (21.476259175542776, 2.7344422456064),
    "ankle_roll": (5.448969111112345, 0.6937842950506944),
}
L0_PD_NATURAL_FREQUENCIES = {}
L0_PD_DAMPING_RATIOS = {}
for _kind, (_reference_p, _reference_d) in L0_PD_REFERENCE.items():
    _armature = globals()[f"ARMATURE_{_kind.upper()}"]
    _frequency = math.sqrt(_reference_p / _armature)
    _ratio = _reference_d / (2.0 * _armature * _frequency)
    L0_PD_NATURAL_FREQUENCIES[_kind] = _frequency  # rad/s
    L0_PD_DAMPING_RATIOS[_kind] = _ratio
    globals()[f"STIFFNESS_{_kind.upper()}"] = _armature * _frequency**2
    globals()[f"DAMPING_{_kind.upper()}"] = 2.0 * _ratio * _armature * _frequency

# Digitized from TN_curve/*.png (approximate raster readings, not raw measurements).
# Speeds here are rpm, torques N*m. Runtime tables convert rpm to rad/s.
# Endpoint projection: extend the first point horizontally to rpm=0; drop the
# final point vertically to torque=0 at the SAME rpm (duplicate final knot).
# PA4310-40: user clarified that 55 rpm is still 24.5 N*m;
# hold 24.5 N*m from 0 through 55 rpm, then follow the descending image points.
MOTOR_TN_RPM_TABLES = {
    'PA35-10-8': {
        "rpm": (0, 10, 260, 300, 310, 320, 330, 340, 350, 360, 370, 380, 390, 400, 410, 420, 429, 440, 450, 460, 470, 480, 490, 500, 510, 520, 530, 540, 550, 560, 570, 570),
        "torque": (3, 3, 3, 2.8, 2.7, 2.6, 2.5, 2.4, 2.4, 2.3, 2.2, 2.1, 2.1, 2, 1.9, 1.8, 1.7, 1.6, 1.5, 1.4, 1.3, 1.2, 1.1, 1, 0.9, 0.8, 0.7, 0.6, 0.4, 0.3, 0.2, 0),
    },
    'RS06': {
        "rpm": (0, 280, 290, 300, 310, 320, 330, 340, 350, 360, 370, 380, 390, 400, 410, 420, 425, 428, 429, 430, 430),
        "torque": (36, 36, 34.5, 33, 31.6, 30.1, 28.8, 27.3, 26, 24.7, 23.4, 21.8, 20.1, 18.1, 16, 13.2, 11.5, 10, 7.8, 5, 0),
    },
    '4310-10-40': {
        "rpm": (0, 55, 60, 65, 70, 75, 80, 81, 82),
        "torque": (24.5, 24.5, 20.7, 18.3, 16.4, 13.9, 8.5, 5, 0),
    },
    '4310-10-20.25': {
        "rpm": (0, 95, 100, 105, 110, 115, 120, 125, 130, 135, 140, 145, 150, 150),
        "torque": (12.4, 12.4, 11.2, 9.4, 8.8, 8.3, 7.4, 6.2, 5.8, 3.4, 3, 1.1, 0.2, 0),
    },
    'PJ2S-48XX22A': {
        "rpm": (0, 80, 90, 100, 110, 120, 130, 140, 150, 150),
        "torque": (22, 22, 22, 20.5, 18.9, 17.5, 16.1, 14.8, 13.5, 0),
    },
}
MOTOR_TN_TABLES = {
    model: {"speed": tuple(rpm * 2.0 * math.pi / 60.0 for rpm in curve["rpm"]),
            "torque": curve["torque"], "max_speed": MOTOR_SPECS[model]["velocity"]}
    for model, curve in MOTOR_TN_RPM_TABLES.items()
}

EFFORT_LIMIT_PA35 = MOTOR_SPECS['PA35-10-8']['effort']
VELOCITY_LIMIT_PA35 = MOTOR_SPECS['PA35-10-8']['velocity']
EFFORT_LIMIT_RS06 = MOTOR_SPECS['RS06']['effort']
VELOCITY_LIMIT_RS06 = MOTOR_SPECS['RS06']['velocity']
EFFORT_LIMIT_PA431040 = MOTOR_SPECS['4310-10-40']['effort']
VELOCITY_LIMIT_PA431040 = MOTOR_SPECS['4310-10-40']['velocity']
EFFORT_LIMIT_PA43102025 = MOTOR_SPECS['4310-10-20.25']['effort']
VELOCITY_LIMIT_PA43102025 = MOTOR_SPECS['4310-10-20.25']['velocity']
EFFORT_LIMIT_PJ2S48 = MOTOR_SPECS['PJ2S-48XX22A']['effort']
VELOCITY_LIMIT_PJ2S48 = MOTOR_SPECS['PJ2S-48XX22A']['velocity']

# Legacy import names refer to the newly installed V5 joint motors.
EFFORT_LIMIT_4340P = EFFORT_LIMIT_PA431040
VELOCITY_LIMIT_4340P = VELOCITY_LIMIT_PA431040
EFFORT_LIMIT_4310P = EFFORT_LIMIT_PA43102025
VELOCITY_LIMIT_4310P = VELOCITY_LIMIT_PA43102025
EFFORT_LIMIT_EC2806 = EFFORT_LIMIT_PJ2S48
VELOCITY_LIMIT_EC2806 = VELOCITY_LIMIT_PJ2S48

SIM2REAL_DELAY_LAG_RANGE = (0, 5)
SIM2REAL_TN_TORQUE_SCALE_RANGE = (0.8, 1.1)
SIM2REAL_MOTOR_STRENGTH_RANGE = (0.8, 1.2)

# Backward-compatible motor aliases. PA431040 replaces the old RS00 entry.
EFFORT_LIMIT_RS00 = EFFORT_LIMIT_PA431040
VELOCITY_LIMIT_RS00 = VELOCITY_LIMIT_PA431040

# ---------------------------------------------------------------------------
# Default joint positions (from l0.py init_state)
# ---------------------------------------------------------------------------
DEFAULT_L_HIP_PITCH   = -0.6
DEFAULT_L_HIP_ROLL    = 0.0
DEFAULT_L_HIP_YAW     = 0.0
DEFAULT_L_KNEE        = 1.0
DEFAULT_L_ANKLE_PITCH = -0.4
DEFAULT_L_ANKLE_ROLL  = 0.0

DEFAULT_R_HIP_PITCH   = -0.6
DEFAULT_R_HIP_ROLL    = 0.0
DEFAULT_R_HIP_YAW     = 0.0
DEFAULT_R_KNEE        = 1.0
DEFAULT_R_ANKLE_PITCH = -0.4
DEFAULT_R_ANKLE_ROLL  = 0.0

L0_LEG_JOINT_NAMES = (
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
)


def get_l0_leg_deploy_metadata(joint_names=L0_LEG_JOINT_NAMES):
    """Return nominal L0 deployment parameters in ``joint_names`` order."""
    effort_by_kind = {
        "HIP_PITCH": EFFORT_LIMIT_RS06,
        "HIP_ROLL": EFFORT_LIMIT_PA431040,
        "HIP_YAW": EFFORT_LIMIT_PA43102025,
        "KNEE": EFFORT_LIMIT_RS06,
        "ANKLE_PITCH": EFFORT_LIMIT_PA431040,
        "ANKLE_ROLL": EFFORT_LIMIT_PJ2S48,
    }
    result = {
        "default_joint_pos": [],
        "joint_stiffness": [],
        "joint_damping": [],
        "action_scale": [],
    }
    for name in joint_names:
        kind = next(
            (key for key in effort_by_kind if name.endswith(f"_{key.lower()}_joint")),
            None,
        )
        if kind is None:
            raise ValueError(f"Unsupported L0 leg joint: {name}")
        stiffness = float(globals()[f"STIFFNESS_{kind}"])
        damping = float(globals()[f"DAMPING_{kind}"])
        default_pos = {
            "HIP_PITCH": -0.6,
            "KNEE": 1.0,
            "ANKLE_PITCH": -0.4,
        }.get(kind, 0.0)
        result["default_joint_pos"].append(default_pos)
        result["joint_stiffness"].append(stiffness)
        result["joint_damping"].append(damping)
        result["action_scale"].append(
            0.25 * float(effort_by_kind[kind]) / stiffness
        )
    return result

# Compatibility names used by existing exporters and deployment scripts.
L0_NORMALIZED_ACTION_CLIP = 100.0
EFFORT_LIMIT_PA431025 = EFFORT_LIMIT_PA43102025
VELOCITY_LIMIT_PA431025 = VELOCITY_LIMIT_PA43102025
EFFORT_LIMIT_PJ2S_48XX22A = EFFORT_LIMIT_PJ2S48
VELOCITY_LIMIT_PJ2S_48XX22A = VELOCITY_LIMIT_PJ2S48
JOINT_MOTOR_TYPES = {kind: JOINT_MOTORS[f"left_{kind}_joint"] for kind in L0_PD_REFERENCE}
