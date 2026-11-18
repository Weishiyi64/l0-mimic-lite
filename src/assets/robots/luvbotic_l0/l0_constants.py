"""Luvbotic L0 V5 constants -- 12-DoF legs-only.

The arm/neck joints are welded in the training MJCF, so the active articulation
is exactly the 12 leg DoFs. Leg actuators use explicit PD torque, per-motor TN
curves, a fixed per-episode position-command delay, torque-scale DR, and a
shared per-episode 33--42 V speed-axis randomization of the nominal 48 V curve.
"""

from dataclasses import replace
import math
from pathlib import Path

import mujoco

from mjlab.actuator import DelayedActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.os import update_assets
from mjlab.utils.spec_config import CollisionCfg

from src import SRC_PATH
from . import v5_parameters as v5
from src.assets.robots.luvbotic_l0.tn_actuator import (
  L0TnMotorActuatorCfg,
  TnMotorTable,
)


##
# MJCF and assets.
##

L0_XML: Path = SRC_PATH / "assets" / "robots" / "luvbotic_l0" / "xmls" / "l0.xml"
assert L0_XML.exists()

# 21-DoF sim2sim deployment model: 12 leg + 6 arm + 3 neck, un-welded. Training
# uses the welded 12-DoF L0_XML. Only scripts/sim2sim_l0.py consumes this.
L0_DEPLOY_XML: Path = SRC_PATH / "assets" / "robots" / "luvbotic_l0" / "xmls" / "l0_deploy.xml"
assert L0_DEPLOY_XML.exists()


def get_assets(meshdir: str) -> dict[str, bytes]:
  assets: dict[str, bytes] = {}
  update_assets(assets, L0_XML.parent.parent / "meshes", meshdir)
  return assets


def get_spec() -> mujoco.MjSpec:
  spec = mujoco.MjSpec.from_file(str(L0_XML))
  spec.assets = get_assets(spec.meshdir)
  return spec


def get_symmetric_spec() -> mujoco.MjSpec:
  """Same training articulation with mirrored geometry and inertial parameters."""
  path = L0_XML.with_name("l0_symmetric.xml")
  spec = mujoco.MjSpec.from_file(str(path))
  assets: dict[str, bytes] = {}
  update_assets(assets, path.parent.parent / "meshes" / "symmetric", spec.meshdir)
  update_assets(
    assets, path.parent.parent / "meshes" / "symmetric" / "collision_v5",
    f"{spec.meshdir}/collision_v5",
  )
  spec.assets = assets
  return spec


##
# Motor TN tables.
##

L0_MOTOR_TN_TABLES: dict[str, TnMotorTable] = {
  name: TnMotorTable(tuple(table["speed"]), tuple(table["torque"]), table["max_speed"])
  for name, table in v5.MOTOR_TN_TABLES.items()
}

# V5 motor hardware; task randomization ranges remain the mjlab defaults.
ARMATURE_HIP_PITCH = v5.ARMATURE_HIP_PITCH
ARMATURE_HIP_ROLL = v5.ARMATURE_HIP_ROLL
ARMATURE_HIP_YAW = v5.ARMATURE_HIP_YAW
ARMATURE_KNEE = v5.ARMATURE_KNEE
ARMATURE_ANKLE_PITCH = v5.ARMATURE_ANKLE_PITCH
ARMATURE_ANKLE_ROLL = v5.ARMATURE_ANKLE_ROLL
NATURAL_FREQ = v5.NATURAL_FREQ
DAMPING_RATIO = v5.DAMPING_RATIO
STIFFNESS_HIP_PITCH = v5.STIFFNESS_HIP_PITCH
STIFFNESS_HIP_ROLL = v5.STIFFNESS_HIP_ROLL
STIFFNESS_HIP_YAW = v5.STIFFNESS_HIP_YAW
STIFFNESS_KNEE = v5.STIFFNESS_KNEE
STIFFNESS_ANKLE_PITCH = v5.STIFFNESS_ANKLE_PITCH
STIFFNESS_ANKLE_ROLL = v5.STIFFNESS_ANKLE_ROLL
DAMPING_HIP_PITCH = v5.DAMPING_HIP_PITCH
DAMPING_HIP_ROLL = v5.DAMPING_HIP_ROLL
DAMPING_HIP_YAW = v5.DAMPING_HIP_YAW
DAMPING_KNEE = v5.DAMPING_KNEE
DAMPING_ANKLE_PITCH = v5.DAMPING_ANKLE_PITCH
DAMPING_ANKLE_ROLL = v5.DAMPING_ANKLE_ROLL
EFFORT_LIMIT_PA431040 = v5.EFFORT_LIMIT_PA431040
EFFORT_LIMIT_RS06 = v5.EFFORT_LIMIT_RS06
EFFORT_LIMIT_4340P = v5.EFFORT_LIMIT_4340P
EFFORT_LIMIT_4310P = v5.EFFORT_LIMIT_4310P
EFFORT_LIMIT_EC2806 = v5.EFFORT_LIMIT_EC2806

DEFAULT_HIP_PITCH = -0.6
DEFAULT_KNEE = 1.0
DEFAULT_ANKLE_PITCH = -0.4


##
# Leg actuators.
##

def _make_tn_actuator(
  joint_expr: str,
  *,
  stiffness: float,
  damping: float,
  effort_limit: float,
  armature: float,
  motor_type: str,
) -> L0TnMotorActuatorCfg:
  return L0TnMotorActuatorCfg(
    target_names_expr=(joint_expr,),
    stiffness=stiffness,
    damping=damping,
    effort_limit=effort_limit,
    armature=armature,
    motor_type=motor_type,
    tn_table=L0_MOTOR_TN_TABLES[motor_type],
  )


L0_ACTUATOR_HIP_PITCH = _make_tn_actuator(
  ".*_hip_pitch_joint",
  stiffness=STIFFNESS_HIP_PITCH,
  damping=DAMPING_HIP_PITCH,
  effort_limit=EFFORT_LIMIT_RS06,
  armature=ARMATURE_HIP_PITCH,
  motor_type="RS06",
)
L0_ACTUATOR_HIP_ROLL = _make_tn_actuator(
  ".*_hip_roll_joint",
  stiffness=STIFFNESS_HIP_ROLL,
  damping=DAMPING_HIP_ROLL,
  effort_limit=EFFORT_LIMIT_4340P,
  armature=ARMATURE_HIP_ROLL,
  motor_type="4310-10-40",
)
L0_ACTUATOR_HIP_YAW = _make_tn_actuator(
  ".*_hip_yaw_joint",
  stiffness=STIFFNESS_HIP_YAW,
  damping=DAMPING_HIP_YAW,
  effort_limit=EFFORT_LIMIT_4310P,
  armature=ARMATURE_HIP_YAW,
  motor_type="4310-10-20.25",
)
L0_ACTUATOR_KNEE = _make_tn_actuator(
  ".*_knee_joint",
  stiffness=STIFFNESS_KNEE,
  damping=DAMPING_KNEE,
  effort_limit=EFFORT_LIMIT_RS06,
  armature=ARMATURE_KNEE,
  motor_type="RS06",
)
L0_ACTUATOR_ANKLE_PITCH = _make_tn_actuator(
  ".*_ankle_pitch_joint",
  stiffness=STIFFNESS_ANKLE_PITCH,
  damping=DAMPING_ANKLE_PITCH,
  effort_limit=EFFORT_LIMIT_PA431040,
  armature=ARMATURE_ANKLE_PITCH,
  motor_type="4310-10-40",
)
L0_ACTUATOR_ANKLE_ROLL = _make_tn_actuator(
  ".*_ankle_roll_joint",
  stiffness=STIFFNESS_ANKLE_ROLL,
  damping=DAMPING_ANKLE_ROLL,
  effort_limit=EFFORT_LIMIT_EC2806,
  armature=ARMATURE_ANKLE_ROLL,
  motor_type="PJ2S-48XX22A",
)

_L0_BASE_ACTUATORS = (
  L0_ACTUATOR_HIP_PITCH,
  L0_ACTUATOR_HIP_ROLL,
  L0_ACTUATOR_HIP_YAW,
  L0_ACTUATOR_KNEE,
  L0_ACTUATOR_ANKLE_PITCH,
  L0_ACTUATOR_ANKLE_ROLL,
)


##
# Initial state and collisions.
##

HOME_KEYFRAME = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, 0.4533577082),
  joint_pos={
    ".*_hip_pitch_joint": DEFAULT_HIP_PITCH,
    ".*_hip_roll_joint": 0.0,
    ".*_hip_yaw_joint": 0.0,
    ".*_knee_joint": DEFAULT_KNEE,
    ".*_ankle_pitch_joint": DEFAULT_ANKLE_PITCH,
    ".*_ankle_roll_joint": 0.0,
  },
  joint_vel={".*": 0.0},
)

_foot_regex = r"^(left|right)_foot[1-4]_collision$"
_FOOT_TORSIONAL_FRICTION = 1.0e-2

FULL_COLLISION = CollisionCfg(
  geom_names_expr=(".*_collision.*",),
  condim={_foot_regex: 4, ".*_collision.*": 1},
  priority={_foot_regex: 1},
  friction={_foot_regex: (0.6, _FOOT_TORSIONAL_FRICTION)},
)

FEET_ONLY_COLLISION = CollisionCfg(
  geom_names_expr=(_foot_regex,),
  contype=0,
  conaffinity=1,
  condim=4,
  priority=1,
  friction=(0.6, _FOOT_TORSIONAL_FRICTION),
)


##
# Articulation and exported action metadata.
##

L0_SIM2REAL_DELAY_LAG_RANGE = (2, 8)
L0_SIM2REAL_TN_TORQUE_SCALE_RANGE = (0.9, 1.1)
L0_SIM2REAL_MOTOR_STRENGTH_RANGE = (0.8, 1.2)
# The installed 48 V TN curves keep their torque values and scale only along
# the speed axis at the robot's actual 33--42 V battery voltage.
L0_TN_NOMINAL_VOLTAGE = 48.0
L0_SIM2REAL_SUPPLY_VOLTAGE_RANGE = (33.0, 42.0)


def _wrap_l0_tn_actuator_with_delay(
  actuator: L0TnMotorActuatorCfg,
) -> DelayedActuatorCfg:
  return DelayedActuatorCfg(
    base_cfg=replace(
      actuator,
      tn_torque_scale_range=L0_SIM2REAL_TN_TORQUE_SCALE_RANGE,
      motor_strength_range=L0_SIM2REAL_MOTOR_STRENGTH_RANGE,
    ),
    delay_target="position",
    delay_min_lag=L0_SIM2REAL_DELAY_LAG_RANGE[0],
    delay_max_lag=L0_SIM2REAL_DELAY_LAG_RANGE[1],
    delay_hold_prob=1.0,
    delay_update_period=1_000_000_000,
    delay_per_env_phase=False,
  )


L0_ARTICULATION = EntityArticulationInfoCfg(
  actuators=tuple(
    _wrap_l0_tn_actuator_with_delay(base)
    for base in _L0_BASE_ACTUATORS
  ),
  soft_joint_pos_limit_factor=0.95,
)


def get_l0_robot_cfg() -> EntityCfg:
  """Get a fresh Luvbotic L0 12-DoF legs robot configuration."""
  return EntityCfg(
    init_state=HOME_KEYFRAME,
    collisions=(FULL_COLLISION,),
    spec_fn=get_spec,
    articulation=L0_ARTICULATION,
  )


def _iter_l0_action_entries():
  for actuator in _L0_BASE_ACTUATORS:
    assert isinstance(actuator, L0TnMotorActuatorCfg)
    yield actuator


def _build_action_scale() -> dict[str, float]:
  action_scale: dict[str, float] = {}
  for actuator in _iter_l0_action_entries():
    effort = actuator.effort_limit
    stiffness = actuator.stiffness
    assert effort is not None
    if not stiffness:
      continue
    for name in actuator.target_names_expr:
      action_scale[name] = 0.25 * effort / stiffness
  return action_scale


def _build_action_effort_limit() -> dict[str, float]:
  effort_limits: dict[str, float] = {}
  for actuator in _iter_l0_action_entries():
    effort = actuator.effort_limit
    assert effort is not None
    for name in actuator.target_names_expr:
      effort_limits[name] = effort
  return effort_limits


def _build_action_velocity_limit() -> dict[str, float]:
  velocity_limits: dict[str, float] = {}
  for actuator in _iter_l0_action_entries():
    for name in actuator.target_names_expr:
      velocity_limits[name] = actuator.tn_table.max_speed
  return velocity_limits


L0_ACTION_SCALE = _build_action_scale()
L0_ACTION_EFFORT_LIMIT = _build_action_effort_limit()
L0_ACTION_VELOCITY_LIMIT = _build_action_velocity_limit()


if __name__ == "__main__":
  import mujoco.viewer as viewer

  from mjlab.entity.entity import Entity

  robot = Entity(get_l0_robot_cfg())
  viewer.launch(robot.spec.compile())
