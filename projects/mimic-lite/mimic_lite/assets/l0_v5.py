"""L0 V5 asset with checkpoint-compatible upper-body position PD."""

from __future__ import annotations

from pathlib import Path
import runpy

from active_adaptation.assets.asset_cfg import ActuatorCfg, AssetCfg, InitialStateCfg
from active_adaptation.registry import Registry

from .l0_v2 import (
    L0_V2_BODY_NAMES,
    L0_V2_CFG,
    L0_V2_JOINT_NAMES,
    TnMotorTable,
    _tn_factory,
)


REPO_ROOT = Path(__file__).resolve().parents[4]
L0_V5_DESCRIPTION = REPO_ROOT / "l0_v5_description"
L0_V5_MJCF = L0_V5_DESCRIPTION / "mjcf" / "l0.xml"
L0_V5_URDF = L0_V5_DESCRIPTION / "urdf" / "l0.urdf"

if not L0_V5_MJCF.is_file() or not L0_V5_URDF.is_file():
    raise FileNotFoundError(
        "L0 V5 description is required at "
        f"{L0_V5_DESCRIPTION}; clone luvbotics/l0_v5_description there"
    )

# The downloaded description is the authority for V5 motor ratings, curves,
# and gains.  run_path avoids making the separately versioned description repo
# an installed Python dependency while still keeping a single source of truth.
_V5 = runpy.run_path(str(L0_V5_DESCRIPTION / "l0_constants.py"))
MOTOR_SPECS = _V5["MOTOR_SPECS"]
MOTOR_TABLES = {
    name: TnMotorTable(
        tuple(curve["speed"]),
        tuple(curve["torque"]),
        float(curve["speed"][-1]),
    )
    for name, curve in _V5["MOTOR_TN_TABLES"].items()
}


def _motor(
    joint_names_expr: str,
    *,
    motor_type: str,
    stiffness: float,
    damping: float,
) -> ActuatorCfg:
    spec = MOTOR_SPECS[motor_type]
    return ActuatorCfg(
        joint_names_expr=joint_names_expr,
        mode="explicit",
        effort_limit=float(spec["effort"]),
        velocity_limit=float(spec["velocity"]),
        stiffness=float(stiffness),
        damping=float(damping),
        friction=0.0,
        armature=float(spec["armature"]),
        mjlab_factory=_tn_factory(motor_type, MOTOR_TABLES[motor_type]),
    )


def _build_actuators(*, use_wbc_upper_body_pd: bool) -> dict[str, ActuatorCfg]:
    arm_kp = float(_V5["WBC_STIFFNESS_ARM"]) if use_wbc_upper_body_pd else 0.0
    arm_kd = float(_V5["WBC_DAMPING_ARM"]) if use_wbc_upper_body_pd else 0.0
    neck_kp = float(_V5["WBC_STIFFNESS_NECK"]) if use_wbc_upper_body_pd else 0.0
    neck_kd = float(_V5["WBC_DAMPING_NECK"]) if use_wbc_upper_body_pd else 0.0
    return {
        "hip_pitch": _motor(".*_hip_pitch_joint", motor_type="RS06", stiffness=_V5["STIFFNESS_HIP_PITCH"], damping=_V5["DAMPING_HIP_PITCH"]),
        "hip_roll": _motor(".*_hip_roll_joint", motor_type="4310-10-40", stiffness=_V5["STIFFNESS_HIP_ROLL"], damping=_V5["DAMPING_HIP_ROLL"]),
        "hip_yaw": _motor(".*_hip_yaw_joint", motor_type="4310-10-20.25", stiffness=_V5["STIFFNESS_HIP_YAW"], damping=_V5["DAMPING_HIP_YAW"]),
        "knee": _motor(".*_knee_joint", motor_type="RS06", stiffness=_V5["STIFFNESS_KNEE"], damping=_V5["DAMPING_KNEE"]),
        "ankle_pitch": _motor(".*_ankle_pitch_joint", motor_type="4310-10-40", stiffness=_V5["STIFFNESS_ANKLE_PITCH"], damping=_V5["DAMPING_ANKLE_PITCH"]),
        "ankle_roll": _motor(".*_ankle_roll_joint", motor_type="PJ2S-48XX22A", stiffness=_V5["STIFFNESS_ANKLE_ROLL"], damping=_V5["DAMPING_ANKLE_ROLL"]),
        "shoulder": _motor(".*_shoulder_.*_joint", motor_type="PA35-10-8", stiffness=arm_kp, damping=arm_kd),
        "elbow": _motor(".*_elbow_roll_joint", motor_type="PA35-10-8", stiffness=arm_kp, damping=arm_kd),
        "neck": _motor("neck_.*_joint", motor_type="PJ2S-48XX22A", stiffness=neck_kp, damping=neck_kd),
    }


def _asset(*, use_wbc_upper_body_pd: bool) -> AssetCfg:
    return AssetCfg(
        mjcf_path=L0_V5_MJCF,
        usd_path=L0_V5_URDF,
        # Keep the checkpoint's zero-centered position-target ABI.  Motion
        # reset logic supplies the actual pose at episode start.
        init_state=InitialStateCfg(
            pos=(0.0, 0.0, 0.34),
            joint_pos={".*": 0.0},
            joint_vel={".*": 0.0},
        ),
        self_collisions=True,
        actuators=_build_actuators(
            use_wbc_upper_body_pd=use_wbc_upper_body_pd
        ),
        sensors_mjlab=list(L0_V2_CFG.sensors_mjlab),
        mjlab_collisions=list(L0_V2_CFG.mjlab_collisions),
        joint_names_simulation=list(L0_V2_JOINT_NAMES),
        body_names_simulation=list(L0_V2_BODY_NAMES),
        joint_symmetry_mapping=dict(L0_V2_CFG.joint_symmetry_mapping),
        spatial_symmetry_mapping=dict(L0_V2_CFG.spatial_symmetry_mapping),
    )


L0_V5_WBC_PD_CFG = _asset(use_wbc_upper_body_pd=True)
L0_V5_ZERO_UPPER_PD_CFG = _asset(use_wbc_upper_body_pd=False)

registry = Registry.instance()
registry.register("asset", "l0_v5_wbc_pd", L0_V5_WBC_PD_CFG)
registry.register("asset", "l0_v5_zero_upper_pd", L0_V5_ZERO_UPPER_PD_CFG)
