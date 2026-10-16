# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
# Original code is licensed under BSD-3-Clause.
#
# Copyright (c) 2025-2026, The Legged Lab Project Developers.
# All rights reserved.
# Modifications are licensed under BSD-3-Clause.
#
# This file contains code derived from Isaac Lab Project (BSD-3-Clause license)
# with modifications by Legged Lab Project (BSD-3-Clause license).


"""Configuration for Luvbotics robots.

The following configurations are available:

* :obj:`L0_CFG`: V5 full-body motor limits and output-shaft armature

Reference: https://github.com/luvbotics/l0_v5_description.git
"""

import isaaclab.sim as sim_utils
from isaaclab.assets.articulation import ArticulationCfg

from legged_lab.assets import ISAAC_ASSET_DIR


from .l0_constants import (  # noqa: F401
    ARMATURE_HIP_PITCH, ARMATURE_HIP_ROLL, ARMATURE_HIP_YAW,
    ARMATURE_KNEE, ARMATURE_ANKLE_PITCH, ARMATURE_ANKLE_ROLL,
    STIFFNESS_HIP_PITCH, STIFFNESS_HIP_ROLL, STIFFNESS_HIP_YAW, STIFFNESS_KNEE,
    STIFFNESS_ANKLE_PITCH, STIFFNESS_ANKLE_ROLL,
    DAMPING_HIP_PITCH, DAMPING_HIP_ROLL, DAMPING_HIP_YAW, DAMPING_KNEE,
    DAMPING_ANKLE_PITCH, DAMPING_ANKLE_ROLL,
    WBC_STIFFNESS_ARM, WBC_DAMPING_ARM,
    WBC_STIFFNESS_NECK, WBC_DAMPING_NECK,
    EFFORT_LIMIT_PA431040, EFFORT_LIMIT_RS06, EFFORT_LIMIT_4340P, EFFORT_LIMIT_4310P, EFFORT_LIMIT_EC2806,
    VELOCITY_LIMIT_PA431040, VELOCITY_LIMIT_RS06, VELOCITY_LIMIT_4340P, VELOCITY_LIMIT_4310P, VELOCITY_LIMIT_EC2806,
    DEFAULT_L_HIP_PITCH, DEFAULT_L_HIP_ROLL, DEFAULT_L_HIP_YAW,
    DEFAULT_L_KNEE, DEFAULT_L_ANKLE_PITCH, DEFAULT_L_ANKLE_ROLL,
    DEFAULT_R_HIP_PITCH, DEFAULT_R_HIP_ROLL, DEFAULT_R_HIP_YAW,
    DEFAULT_R_KNEE, DEFAULT_R_ANKLE_PITCH, DEFAULT_R_ANKLE_ROLL,
    MOTOR_TN_TABLES, MOTOR_SPECS,
    SIM2REAL_DELAY_LAG_RANGE,
    SIM2REAL_TN_TORQUE_SCALE_RANGE,
    SIM2REAL_MOTOR_STRENGTH_RANGE,
)
from .tn_actuator import L0TnMotorActuatorCfg
from .urdf_spawn import spawn_l0_urdf


def _v5_motor(model, names, stiffness, damping):
    spec = MOTOR_SPECS[model]
    curve = MOTOR_TN_TABLES[model]
    return L0TnMotorActuatorCfg(
        joint_names_expr=names,
        effort_limit=spec["effort"], effort_limit_sim=spec["effort"],
        velocity_limit=spec["velocity"], velocity_limit_sim=spec["velocity"],
        armature=spec["armature"], stiffness=stiffness, damping=damping,
        min_delay=SIM2REAL_DELAY_LAG_RANGE[0], max_delay=SIM2REAL_DELAY_LAG_RANGE[1],
        tn_speed=curve["speed"], tn_torque=curve["torque"],
        tn_torque_scale_range=SIM2REAL_TN_TORQUE_SCALE_RANGE,
        motor_strength_range=SIM2REAL_MOTOR_STRENGTH_RANGE,
    )


def _make_l0_cfg(*, use_wbc_upper_body_pd: bool) -> ArticulationCfg:
    """Build V5 with either checkpoint-compatible or native-zero upper PD."""
    arm_stiffness = WBC_STIFFNESS_ARM if use_wbc_upper_body_pd else 0.0
    arm_damping = WBC_DAMPING_ARM if use_wbc_upper_body_pd else 0.0
    neck_stiffness = WBC_STIFFNESS_NECK if use_wbc_upper_body_pd else 0.0
    neck_damping = WBC_DAMPING_NECK if use_wbc_upper_body_pd else 0.0
    return ArticulationCfg(
      spawn=sim_utils.UrdfFileCfg(
        func=spawn_l0_urdf,
        fix_base=False,
        replace_cylinders_with_capsules=True,
        asset_path=f"{ISAAC_ASSET_DIR}/l0/urdf/l0.urdf",
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True, solver_position_iteration_count=4, solver_velocity_iteration_count=1
        ),
        joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
            gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0, damping=0)
        ),
      ),
      init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.34),
        joint_pos={
            "left_hip_pitch_joint":    DEFAULT_L_HIP_PITCH,
            "left_hip_roll_joint":     DEFAULT_L_HIP_ROLL,
            "left_hip_yaw_joint":      DEFAULT_L_HIP_YAW,
            "left_knee_joint":         DEFAULT_L_KNEE,
            "left_ankle_pitch_joint":  DEFAULT_L_ANKLE_PITCH,
            "left_ankle_roll_joint":   DEFAULT_L_ANKLE_ROLL,
            "right_hip_pitch_joint":   DEFAULT_R_HIP_PITCH,
            "right_hip_roll_joint":    DEFAULT_R_HIP_ROLL,
            "right_hip_yaw_joint":     DEFAULT_R_HIP_YAW,
            "right_knee_joint":        DEFAULT_R_KNEE,
            "right_ankle_pitch_joint": DEFAULT_R_ANKLE_PITCH,
            "right_ankle_roll_joint":  DEFAULT_R_ANKLE_ROLL,
        },
        joint_vel={".*": 0.0},
      ),
      soft_joint_pos_limit_factor=0.95,
      actuators={
        "hip_pitch": _v5_motor('RS06', [".*_hip_pitch_joint"], STIFFNESS_HIP_PITCH, DAMPING_HIP_PITCH),
        "hip_roll": _v5_motor('4310-10-40', [".*_hip_roll_joint"], STIFFNESS_HIP_ROLL, DAMPING_HIP_ROLL),
        "hip_yaw": _v5_motor('4310-10-20.25', [".*_hip_yaw_joint"], STIFFNESS_HIP_YAW, DAMPING_HIP_YAW),
        "knee": _v5_motor('RS06', [".*_knee_joint"], STIFFNESS_KNEE, DAMPING_KNEE),
        "ankle_pitch": _v5_motor('4310-10-40', [".*_ankle_pitch_joint"], STIFFNESS_ANKLE_PITCH, DAMPING_ANKLE_PITCH),
        "ankle_roll": _v5_motor('PJ2S-48XX22A', [".*_ankle_roll_joint"], STIFFNESS_ANKLE_ROLL, DAMPING_ANKLE_ROLL),
        "neck": _v5_motor("PJ2S-48XX22A", ["neck_.*_joint"], neck_stiffness, neck_damping),
        "arms": _v5_motor("PA35-10-8", [".*_shoulder_.*_joint", ".*_elbow_roll_joint"], arm_stiffness, arm_damping),
      },
    )


# Default for position-policy checkpoint transfer and all new V5 fine-tunes.
L0_CFG = _make_l0_cfg(use_wbc_upper_body_pd=True)
# Explicit rollback: V5 mechanics and limits are unchanged; only arm/neck PD
# returns to the description package's original feed-forward-only behavior.
L0_ZERO_UPPER_PD_CFG = _make_l0_cfg(use_wbc_upper_body_pd=False)


L0_ACTION_SCALE = {}
for a in L0_CFG.actuators.values():
    e = a.effort_limit
    s = a.stiffness
    names = a.joint_names_expr
    if not isinstance(e, dict):
        e = {n: e for n in names}
    if not isinstance(s, dict):
        s = {n: s for n in names}
    for n in names:
        if n in e and n in s and s[n]:
            L0_ACTION_SCALE[n] = 0.25 * e[n] / s[n]
