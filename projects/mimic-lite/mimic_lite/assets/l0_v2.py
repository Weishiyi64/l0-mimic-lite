"""L0_V2 humanoid asset for the MJLab backend."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import active_adaptation.utils.symmetry as symmetry_utils
from active_adaptation.assets.asset_cfg import (
    ActuatorCfg,
    AssetCfg,
    ContactSensorCfg,
    InitialStateCfg,
    MjlabCollisionCfg,
)
from active_adaptation.registry import Registry


@dataclass(frozen=True)
class TnMotorTable:
    speed: tuple[float, ...]
    torque: tuple[float, ...]
    max_speed: float

    def __post_init__(self) -> None:
        if len(self.speed) != len(self.torque) or len(self.speed) < 2:
            raise ValueError("TN speed and torque samples must have the same length")
        if self.speed[0] != 0.0 or self.max_speed != self.speed[-1]:
            raise ValueError("TN speed samples must span from zero to max_speed")
        for index, (left, right) in enumerate(zip(self.speed, self.speed[1:])):
            terminal_drop = (
                index == len(self.speed) - 2
                and right == left
                and self.torque[-1] == 0.0
            )
            if right < left or (right == left and not terminal_drop):
                raise ValueError(
                    "TN speeds must increase; only a terminal zero-torque "
                    "vertical drop may repeat the final speed"
                )


FILE_DIR = Path(__file__).parent
L0_V2_MJCF = FILE_DIR / "l0_v2" / "xmls" / "l0_v2.xml"

NATURAL_FREQ = 5.0 * 2.0 * 3.1415926535
DAMPING_RATIO = 2.5
ANKLE_NATURAL_FREQ = 10.0 * 2.0 * 3.1415926535
ANKLE_DAMPING_RATIO = 3.0

MOTOR_TABLES = {
    "DM4340P": TnMotorTable((0.0, 3.768, 10.472), (27.0, 9.0, 0.0), 10.472),
    "DM4310P": TnMotorTable((0.0, 12.566, 47.124), (12.5, 12.5, 0.0), 47.124),
    "RS00": TnMotorTable((0.0, 4.712, 32.777), (14.0, 14.0, 0.0), 32.777),
    "PA431040": TnMotorTable(
        (
            0.0,
            5.235987755982989,
            5.759586531581287,
            6.283185307179586,
            6.806784082777885,
            7.330382858376184,
            7.853981633974483,
            8.377580409572781,
            8.482300164692441,
            8.587019919812102,
        ),
        (24.5, 24.5, 22.0, 20.3, 18.2, 16.3, 13.7, 8.4, 4.8, 0.0),
        8.587019919812102,
    ),
    "EC2806": TnMotorTable(
        (0.0, 0.31, 10.79, 15.5, 19.58, 21.666),
        (12.0, 12.0, 9.0, 6.0, 3.0, 0.0),
        21.666,
    ),
    "RS06": TnMotorTable((0.0, 26.18, 53.407), (36.0, 36.0, 0.0), 53.407),
    "RS05": TnMotorTable((0.0, 7.33, 50.265), (5.5, 5.5, 0.0), 50.265),
}


def _pd_gains(
    gain_armature: float, damping_ratio: float = DAMPING_RATIO
) -> tuple[float, float]:
    stiffness = gain_armature * NATURAL_FREQ**2
    damping = 2.0 * damping_ratio * gain_armature * NATURAL_FREQ
    return stiffness, damping


def _tn_factory(motor_type: str, table: TnMotorTable):
    def factory(cfg: ActuatorCfg):
        from mimic_lite.assets.tn_actuator import TnMotorActuatorCfg

        scalar_fields = (
            "effort_limit",
            "stiffness",
            "damping",
            "friction",
            "armature",
        )
        for field_name in scalar_fields:
            value = getattr(cfg, field_name)
            if not isinstance(value, (float, int)):
                raise TypeError(f"L0 TN actuator {field_name} must be scalar")
        target_names_expr = (
            tuple(cfg.joint_names_expr)
            if isinstance(cfg.joint_names_expr, list)
            else (cfg.joint_names_expr,)
        )
        return TnMotorActuatorCfg(
            target_names_expr=target_names_expr,
            effort_limit=float(cfg.effort_limit),
            stiffness=float(cfg.stiffness),
            damping=float(cfg.damping),
            frictionloss=float(cfg.friction),
            armature=float(cfg.armature),
            motor_type=motor_type,
            tn_table=table,
        )

    return factory


def _motor(
    joint_names_expr: str,
    *,
    motor_type: str,
    effort: float,
    armature: float,
    gain_armature: float | None = None,
    damping_ratio: float = DAMPING_RATIO,
) -> ActuatorCfg:
    stiffness, damping = _pd_gains(
        armature if gain_armature is None else gain_armature, damping_ratio
    )
    table = MOTOR_TABLES[motor_type]
    return ActuatorCfg(
        joint_names_expr=joint_names_expr,
        mode="explicit",
        effort_limit=effort,
        velocity_limit=table.max_speed,
        stiffness=stiffness,
        damping=damping,
        friction=0.01,
        armature=armature,
        mjlab_factory=_tn_factory(motor_type, table),
    )


L0_V2_JOINT_NAMES = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_elbow_roll_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_elbow_roll_joint",
    "neck_yaw_joint", "neck_pitch_joint", "neck_roll_joint",
]

L0_V2_BODY_NAMES = [
    "base_link",
    "left_hip_pitch_link", "left_hip_roll_link", "left_hip_yaw_link",
    "left_knee_link", "left_ankle_pitch_link", "left_ankle_roll_link",
    "right_hip_pitch_link", "right_hip_roll_link", "right_hip_yaw_link",
    "right_knee_link", "right_ankle_pitch_link", "right_ankle_roll_link",
    "left_shoulder_pitch_link", "left_shoulder_roll_link", "left_elbow_roll_link",
    "right_shoulder_pitch_link", "right_shoulder_roll_link", "right_elbow_roll_link",
    "neck_yaw_link", "neck_pitch_link", "neck_roll_link",
]

L0_V2_CFG = AssetCfg(
    mjcf_path=L0_V2_MJCF,
    # L0 currently targets MJLab only. AssetCfg still requires the cross-backend field.
    usd_path=L0_V2_MJCF,
    init_state=InitialStateCfg(
        pos=(0.0, 0.0, 0.342),
        joint_pos={".*": 0.0},
        joint_vel={".*": 0.0},
    ),
    self_collisions=True,
    actuators={
        "hip_pitch": _motor(".*_hip_pitch_joint", motor_type="RS06", effort=36.0, armature=0.012),
        "hip_roll": _motor(".*_hip_roll_joint", motor_type="DM4340P", effort=27.0, armature=0.032, gain_armature=0.012),
        "hip_yaw": _motor(".*_hip_yaw_joint", motor_type="DM4310P", effort=12.5, armature=0.0018, gain_armature=0.012),
        "knee": _motor(".*_knee_joint", motor_type="RS06", effort=36.0, armature=0.012),
        "ankle_pitch": _motor(".*_ankle_pitch_joint", motor_type="PA431040", effort=24.5, armature=0.02176, damping_ratio=ANKLE_DAMPING_RATIO),
        "ankle_roll": _motor(".*_ankle_roll_joint", motor_type="EC2806", effort=12.0, armature=0.00552096, damping_ratio=ANKLE_DAMPING_RATIO),
        "shoulder_pitch": _motor(".*_shoulder_pitch_joint", motor_type="RS05", effort=5.5, armature=0.0007),
        "shoulder_roll": _motor(".*_shoulder_roll_joint", motor_type="RS05", effort=5.5, armature=0.0007),
        "elbow_roll": _motor(".*_elbow_roll_joint", motor_type="RS05", effort=5.5, armature=0.0007),
        "neck_yaw": _motor("neck_yaw_joint", motor_type="EC2806", effort=12.0, armature=0.00552096),
        "neck_pitch": _motor("neck_pitch_joint", motor_type="EC2806", effort=12.0, armature=0.00552096),
        "neck_roll": _motor("neck_roll_joint", motor_type="EC2806", effort=12.0, armature=0.00552096),
    },
    sensors_mjlab=[
        ContactSensorCfg(
            name="contact_forces",
            primary_contact_match_mode="body",
            primary_contact_match_pattern=".*",
            primary_contact_match_entity="robot",
            secondary_contact_match_mode="body",
            secondary_contact_match_pattern="terrain",
            track_air_time=True,
            history_length=4,
            reduce="netforce",
        ),
        ContactSensorCfg(
            name="self_collision",
            primary_contact_match_mode="subtree",
            primary_contact_match_pattern="base_link",
            primary_contact_match_entity="robot",
            secondary_contact_match_mode="subtree",
            secondary_contact_match_pattern="base_link",
            secondary_contact_match_entity="robot",
            fields=("found", "force"),
            reduce="none",
            num_slots=1,
            history_length=4,
        ),
    ],
    mjlab_collisions=[
        MjlabCollisionCfg(
            geom_names_expr=(".*_collision.*",),
            condim={
                r"^(left|right)_foot[1-4]_collision$": 3,
                ".*_collision.*": 1,
            },
            priority={r"^(left|right)_foot[1-4]_collision$": 1},
            friction={r"^(left|right)_foot[1-4]_collision$": (0.6,)},
            disable_other_geoms=True,
        ),
    ],
    joint_names_simulation=L0_V2_JOINT_NAMES,
    body_names_simulation=L0_V2_BODY_NAMES,
    joint_symmetry_mapping=symmetry_utils.mirrored({
        "left_hip_pitch_joint": (1, "right_hip_pitch_joint"),
        "left_hip_roll_joint": (-1, "right_hip_roll_joint"),
        "left_hip_yaw_joint": (-1, "right_hip_yaw_joint"),
        "left_knee_joint": (1, "right_knee_joint"),
        "left_ankle_pitch_joint": (1, "right_ankle_pitch_joint"),
        "left_ankle_roll_joint": (-1, "right_ankle_roll_joint"),
        "left_shoulder_pitch_joint": (1, "right_shoulder_pitch_joint"),
        "left_shoulder_roll_joint": (-1, "right_shoulder_roll_joint"),
        "left_elbow_roll_joint": (1, "right_elbow_roll_joint"),
        "neck_yaw_joint": (-1, "neck_yaw_joint"),
        "neck_pitch_joint": (1, "neck_pitch_joint"),
        "neck_roll_joint": (-1, "neck_roll_joint"),
    }),
    spatial_symmetry_mapping=symmetry_utils.mirrored({
        "base_link": "base_link",
        "left_hip_pitch_link": "right_hip_pitch_link",
        "left_hip_roll_link": "right_hip_roll_link",
        "left_hip_yaw_link": "right_hip_yaw_link",
        "left_knee_link": "right_knee_link",
        "left_ankle_pitch_link": "right_ankle_pitch_link",
        "left_ankle_roll_link": "right_ankle_roll_link",
        "left_shoulder_pitch_link": "right_shoulder_pitch_link",
        "left_shoulder_roll_link": "right_shoulder_roll_link",
        "left_elbow_roll_link": "right_elbow_roll_link",
        "neck_yaw_link": "neck_yaw_link",
        "neck_pitch_link": "neck_pitch_link",
        "neck_roll_link": "neck_roll_link",
    }),
)

Registry.instance().register("asset", "l0_v2", L0_V2_CFG)
