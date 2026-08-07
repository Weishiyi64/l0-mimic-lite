from pathlib import Path
import active_adaptation.utils.symmetry as symmetry_utils

from active_adaptation.assets.asset_cfg import (
    AssetCfg,
    InitialStateCfg,
    ActuatorCfg,
    ContactSensorCfg,
)
from active_adaptation.registry import Registry

registry = Registry.instance()

FILE_DIR = Path(__file__).parent

ARMATURE_5020 = 0.003609725
ARMATURE_7520_14 = 0.010177520
ARMATURE_7520_22 = 0.025101925
ARMATURE_4010 = 0.00425

NATURAL_FREQ = 10 * 2.0 * 3.1415926535  # 10Hz
DAMPING_RATIO = 2.0

STIFFNESS_5020 = ARMATURE_5020 * NATURAL_FREQ**2
STIFFNESS_7520_14 = ARMATURE_7520_14 * NATURAL_FREQ**2
STIFFNESS_7520_22 = ARMATURE_7520_22 * NATURAL_FREQ**2
STIFFNESS_4010 = ARMATURE_4010 * NATURAL_FREQ**2

DAMPING_5020 = 2.0 * DAMPING_RATIO * ARMATURE_5020 * NATURAL_FREQ
DAMPING_7520_14 = 2.0 * DAMPING_RATIO * ARMATURE_7520_14 * NATURAL_FREQ
DAMPING_7520_22 = 2.0 * DAMPING_RATIO * ARMATURE_7520_22 * NATURAL_FREQ
DAMPING_4010 = 2.0 * DAMPING_RATIO * ARMATURE_4010 * NATURAL_FREQ


def _actuator(
    joint_names_expr: str,
    *,
    effort_limit: float,
    velocity_limit: float,
    stiffness: float,
    damping: float,
    armature: float,
) -> ActuatorCfg:
    """Build one scalar actuator group supported by every backend."""
    return ActuatorCfg(
        joint_names_expr=joint_names_expr,
        effort_limit=effort_limit,
        velocity_limit=velocity_limit,
        stiffness=stiffness,
        damping=damping,
        friction=0.01,
        armature=armature,
    )


G1_WAIST_UNLOCKED_CFG = AssetCfg( # no wrist pitch and yaw
    mjcf_path=FILE_DIR / "G1" / "mjcf" / "g1.xml",
    usd_path=FILE_DIR / "G1" / "waist_unlocked.usd",
    init_state=InitialStateCfg(
        pos=(0.0, 0.0, 0.85),
        joint_pos={
            ".*_hip_pitch_joint": -0.1,
            ".*_knee_joint": 0.3,
            ".*_ankle_pitch_joint": -0.2,
            # ".*_hip_pitch_joint": -0.28,
            # ".*_knee_joint": 0.669,
            # ".*_ankle_pitch_joint": -0.363,
            ".*_elbow_joint": 0.6,
            "left_shoulder_roll_joint": 0.2,
            "left_shoulder_pitch_joint": 0.2,
            "right_shoulder_roll_joint": -0.2,
            "right_shoulder_pitch_joint": 0.2,
            "waist_yaw_joint": 0.0,
            "waist_roll_joint": 0.0,
            "waist_pitch_joint": 0.0,
        },
        joint_vel={".*": 0.0},
    ),
    self_collisions=False,
    actuators={
        "hip_yaw": _actuator(
            ".*_hip_yaw_joint", effort_limit=88.0, velocity_limit=32.0,
            stiffness=STIFFNESS_7520_14 * 2.0, damping=DAMPING_7520_14,
            armature=ARMATURE_7520_14,
        ),
        "hip_roll": _actuator(
            ".*_hip_roll_joint", effort_limit=139.0, velocity_limit=20.0,
            stiffness=STIFFNESS_7520_22, damping=DAMPING_7520_22,
            armature=ARMATURE_7520_22,
        ),
        "hip_pitch": _actuator(
            ".*_hip_pitch_joint", effort_limit=88.0, velocity_limit=32.0,
            stiffness=STIFFNESS_7520_14 * 4.0, damping=DAMPING_7520_14,
            armature=ARMATURE_7520_14,
        ),
        "knee": _actuator(
            ".*_knee_joint", effort_limit=139.0, velocity_limit=20.0,
            stiffness=STIFFNESS_7520_22, damping=DAMPING_7520_22,
            armature=ARMATURE_7520_22,
        ),
        "ankle": _actuator(
            ".*_ankle_.*_joint", effort_limit=50.0, velocity_limit=37.0,
            stiffness=2.0 * STIFFNESS_5020, damping=2.0 * DAMPING_5020,
            armature=2.0 * ARMATURE_5020,
        ),
        "waist": _actuator(
            "waist_.*_joint", effort_limit=50.0, velocity_limit=37.0,
            stiffness=2.0 * STIFFNESS_5020, damping=2.0 * DAMPING_5020,
            armature=2.0 * ARMATURE_5020,
        ),
        "shoulder": _actuator(
            ".*_shoulder_.*_joint", effort_limit=25.0, velocity_limit=37.0,
            stiffness=STIFFNESS_5020, damping=DAMPING_5020,
            armature=ARMATURE_5020,
        ),
        "elbow": _actuator(
            ".*_elbow_joint", effort_limit=25.0, velocity_limit=37.0,
            stiffness=STIFFNESS_5020, damping=DAMPING_5020,
            armature=ARMATURE_5020,
        ),
        "wrist_roll": _actuator(
            ".*_wrist_roll_joint", effort_limit=25.0, velocity_limit=37.0,
            stiffness=STIFFNESS_5020, damping=DAMPING_5020,
            armature=ARMATURE_5020,
        ),
        "wrist_pitch_yaw": _actuator(
            ".*_wrist_(pitch|yaw)_joint", effort_limit=5.0, velocity_limit=22.0,
            stiffness=STIFFNESS_4010, damping=DAMPING_4010,
            armature=ARMATURE_4010,
        ),
    },
    joint_symmetry_mapping=symmetry_utils.mirrored({
        "left_hip_pitch_joint": (1, "right_hip_pitch_joint"),
        "left_hip_roll_joint": (-1, "right_hip_roll_joint"),
        "left_hip_yaw_joint": (-1, "right_hip_yaw_joint"),
        "left_knee_joint": (1, "right_knee_joint"),
        "left_ankle_pitch_joint": (1, "right_ankle_pitch_joint"),
        "left_ankle_roll_joint": (-1, "right_ankle_roll_joint"),
        "waist_yaw_joint": (-1, "waist_yaw_joint"),
        "waist_roll_joint": (-1, "waist_roll_joint"),
        "waist_pitch_joint": (1, "waist_pitch_joint"),
        "left_shoulder_pitch_joint": (1, "right_shoulder_pitch_joint"),
        "left_shoulder_roll_joint": (-1, "right_shoulder_roll_joint"),
        "left_shoulder_yaw_joint": (-1, "right_shoulder_yaw_joint"),
        "left_elbow_joint": (1, "right_elbow_joint"),
        "left_wrist_roll_joint": (-1, "right_wrist_roll_joint"),
        "left_wrist_pitch_joint": (1, "right_wrist_pitch_joint"),
        "left_wrist_yaw_joint": (-1, "right_wrist_yaw_joint")
    }),
    spatial_symmetry_mapping=symmetry_utils.mirrored({
        "left_hip_pitch_link": "right_hip_pitch_link",
        "left_hip_roll_link": "right_hip_roll_link",
        "left_hip_yaw_link": "right_hip_yaw_link",
        "left_knee_link": "right_knee_link",
        "left_ankle_pitch_link": "right_ankle_pitch_link",
        "left_ankle_roll_link": "right_ankle_roll_link",
        "pelvis": "pelvis",
        "torso_link": "torso_link",
        "waist_yaw_link": "waist_yaw_link",
        "waist_roll_link": "waist_roll_link",
        "left_shoulder_pitch_link": "right_shoulder_pitch_link",
        "left_shoulder_roll_link": "right_shoulder_roll_link",
        "left_shoulder_yaw_link": "right_shoulder_yaw_link",
        "left_elbow_link": "right_elbow_link",
        "left_wrist_roll_link": "right_wrist_roll_link",
        "left_wrist_yaw_link": "right_wrist_yaw_link",
        "left_wrist_pitch_link": "right_wrist_pitch_link"
    }),
    sensors_isaaclab=[
        ContactSensorCfg(
            name="contact_forces",
            primary=".*",
            secondary=[],
            track_air_time=True,
            history_length=3
        ),
    ],
    sensors_mjlab=[
        ContactSensorCfg(
            name="contact_forces",
            primary_contact_match_mode="body",
            primary_contact_match_pattern=".*",
            primary_contact_match_entity="robot",
            # secondary="terrain",
            secondary_contact_match_mode="body",
            secondary_contact_match_pattern="terrain",
            track_air_time=True,
            history_length=4,
            reduce="netforce",
        ),
    ],
    joint_names_simulation=[
        'left_hip_pitch_joint', 'right_hip_pitch_joint',
        'waist_yaw_joint',
        'left_hip_roll_joint', 'right_hip_roll_joint',
        'waist_roll_joint',
        'left_hip_yaw_joint', 'right_hip_yaw_joint',
        'waist_pitch_joint',
        'left_knee_joint', 'right_knee_joint',
        'left_shoulder_pitch_joint', 'right_shoulder_pitch_joint',
        'left_ankle_pitch_joint', 'right_ankle_pitch_joint',
        'left_shoulder_roll_joint', 'right_shoulder_roll_joint',
        'left_ankle_roll_joint', 'right_ankle_roll_joint',
        'left_shoulder_yaw_joint', 'right_shoulder_yaw_joint',
        'left_elbow_joint', 'right_elbow_joint',
        'left_wrist_roll_joint', 'right_wrist_roll_joint',
        'left_wrist_pitch_joint', 'right_wrist_pitch_joint',
        'left_wrist_yaw_joint', 'right_wrist_yaw_joint'
    ],
    body_names_simulation=[
        'pelvis',
        'left_hip_pitch_link', 'right_hip_pitch_link',
        'waist_yaw_link',
        'left_hip_roll_link','right_hip_roll_link',
        'waist_roll_link',
        'left_hip_yaw_link', 'right_hip_yaw_link',
        'torso_link',
        'left_knee_link', 'right_knee_link',
        'left_shoulder_pitch_link', 'right_shoulder_pitch_link',
        'left_ankle_pitch_link', 'right_ankle_pitch_link',
        'left_shoulder_roll_link', 'right_shoulder_roll_link',
        'left_ankle_roll_link', 'right_ankle_roll_link',
        'left_shoulder_yaw_link', 'right_shoulder_yaw_link',
        'left_elbow_link', 'right_elbow_link',
        'left_wrist_roll_link', 'right_wrist_roll_link',
        'left_wrist_pitch_link', 'right_wrist_pitch_link',
        'left_wrist_yaw_link', 'right_wrist_yaw_link'
    ],
)
registry.register("asset", "g1_waist_unlocked", G1_WAIST_UNLOCKED_CFG)
