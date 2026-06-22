"""L0_V2 humanoid constants."""

import math
from dataclasses import replace
from pathlib import Path

import mujoco

from src import SRC_PATH
from mjlab.actuator import DelayedActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.os import update_assets
from mjlab.utils.spec_config import CollisionCfg

from src.assets.robots.l0_v2.tn_actuator import L0V2TnMotorActuatorCfg
from src.assets.robots.l0_v2.tn_actuator import TnMotorTable

##
# MJCF and assets.
##

L0_V2_XML: Path = SRC_PATH / "assets" / "robots" / "l0_v2" / "xmls" / "l0_v2.xml"
assert L0_V2_XML.exists()


def get_assets(meshdir: str) -> dict[str, bytes]:
  assets: dict[str, bytes] = {}
  update_assets(assets, L0_V2_XML.parent.parent / "meshes", meshdir)
  return assets


def get_spec() -> mujoco.MjSpec:
  spec = mujoco.MjSpec.from_file(str(L0_V2_XML))
  spec.assets = get_assets(spec.meshdir)
  return spec


##
# Actuator config.
##

# Armature values from the L0_V2 MJCF.
ARMATURE_HIP_PITCH = 0.012
ARMATURE_HIP_ROLL = 0.032
ARMATURE_HIP_YAW = 0.0018
ARMATURE_KNEE = 0.012
ARMATURE_ANKLE_PITCH = 0.02176
ARMATURE_ANKLE_ROLL = 0.00552096
ARMATURE_SHOULDER_PITCH = 0.0007
ARMATURE_SHOULDER_ROLL = 0.0007
ARMATURE_ELBOW_ROLL = 0.0007
ARMATURE_NECK_YAW = 0.00552096
ARMATURE_NECK_PITCH = 0.00552096
ARMATURE_NECK_ROLL = 0.00552096

NATURAL_FREQ = 5 * 2.0 * 3.1415926535
DAMPING_RATIO = 2.5

STIFFNESS_HIP_PITCH = ARMATURE_HIP_PITCH * NATURAL_FREQ**2
STIFFNESS_HIP_ROLL = ARMATURE_HIP_PITCH * NATURAL_FREQ**2
STIFFNESS_HIP_YAW = ARMATURE_HIP_PITCH * NATURAL_FREQ**2
STIFFNESS_KNEE = ARMATURE_KNEE * NATURAL_FREQ**2
STIFFNESS_SHOULDER_PITCH = ARMATURE_SHOULDER_PITCH * NATURAL_FREQ**2
STIFFNESS_SHOULDER_ROLL = ARMATURE_SHOULDER_ROLL * NATURAL_FREQ**2
STIFFNESS_ELBOW_ROLL = ARMATURE_ELBOW_ROLL * NATURAL_FREQ**2
STIFFNESS_NECK_YAW = ARMATURE_NECK_YAW * NATURAL_FREQ**2
STIFFNESS_NECK_PITCH = ARMATURE_NECK_PITCH * NATURAL_FREQ**2
STIFFNESS_NECK_ROLL = ARMATURE_NECK_ROLL * NATURAL_FREQ**2

DAMPING_HIP_PITCH = 2.0 * DAMPING_RATIO * ARMATURE_HIP_PITCH * NATURAL_FREQ
DAMPING_HIP_ROLL = 2.0 * DAMPING_RATIO * ARMATURE_HIP_PITCH * NATURAL_FREQ
DAMPING_HIP_YAW = 2.0 * DAMPING_RATIO * ARMATURE_HIP_PITCH * NATURAL_FREQ
DAMPING_KNEE = 2.0 * DAMPING_RATIO * ARMATURE_KNEE * NATURAL_FREQ
DAMPING_SHOULDER_PITCH = 2.0 * DAMPING_RATIO * ARMATURE_SHOULDER_PITCH * NATURAL_FREQ
DAMPING_SHOULDER_ROLL = 2.0 * DAMPING_RATIO * ARMATURE_SHOULDER_ROLL * NATURAL_FREQ
DAMPING_ELBOW_ROLL = 2.0 * DAMPING_RATIO * ARMATURE_ELBOW_ROLL * NATURAL_FREQ
DAMPING_NECK_YAW = 2.0 * DAMPING_RATIO * ARMATURE_NECK_YAW * NATURAL_FREQ
DAMPING_NECK_PITCH = 2.0 * DAMPING_RATIO * ARMATURE_NECK_PITCH * NATURAL_FREQ
DAMPING_NECK_ROLL = 2.0 * DAMPING_RATIO * ARMATURE_NECK_ROLL * NATURAL_FREQ

# Keep the current ankle armatures and TN tables, but use the legacy ankle PD
# gain convention for both ankle axes. Action scale is still derived from each
# actuator's current effort limit and these stiffness values below.
ANKLE_PD_GAIN_ARMATURE = 0.001
ANKLE_NATURAL_FREQ = 10 * 2.0 * 3.1415926535
ANKLE_DAMPING_RATIO = 3.0
STIFFNESS_ANKLE_PITCH = ANKLE_PD_GAIN_ARMATURE * ANKLE_NATURAL_FREQ**2 * 2
STIFFNESS_ANKLE_ROLL = ANKLE_PD_GAIN_ARMATURE * ANKLE_NATURAL_FREQ**2 * 2
DAMPING_ANKLE_PITCH = 2.0 * ANKLE_DAMPING_RATIO * ANKLE_PD_GAIN_ARMATURE * ANKLE_NATURAL_FREQ * 2
DAMPING_ANKLE_ROLL = 2.0 * ANKLE_DAMPING_RATIO * ANKLE_PD_GAIN_ARMATURE * ANKLE_NATURAL_FREQ * 2

EFFORT_LIMIT_PA431040 = 24.5
EFFORT_LIMIT_RS05 = 5.5
EFFORT_LIMIT_RS06 = 36
EFFORT_LIMIT_4340P = 27
EFFORT_LIMIT_4310P = 12.5
EFFORT_LIMIT_EC2806 = 12

L0_V2_JOINT_TORQUE_LIMITS: dict[str, float] = {
  "left_hip_pitch_joint": 36.0,
  "left_hip_roll_joint": 27.0,
  "left_hip_yaw_joint": 12.5,
  "left_knee_joint": 36.0,
  "left_ankle_pitch_joint": 24.5,
  "left_ankle_roll_joint": 12.0,
  "right_hip_pitch_joint": 36.0,
  "right_hip_roll_joint": 27.0,
  "right_hip_yaw_joint": 12.5,
  "right_knee_joint": 36.0,
  "right_ankle_pitch_joint": 24.5,
  "right_ankle_roll_joint": 12.0,
  "left_shoulder_pitch_joint": 5.5,
  "left_shoulder_roll_joint": 5.5,
  "left_elbow_roll_joint": 5.5,
  "right_shoulder_pitch_joint": 5.5,
  "right_shoulder_roll_joint": 5.5,
  "right_elbow_roll_joint": 5.5,
  "neck_yaw_joint": 12.0,
  "neck_pitch_joint": 12.0,
  "neck_roll_joint": 12.0,
}

def rpm_to_rad_per_sec(rpm: float) -> float:
  return rpm * 2.0 * math.pi / 60.0


L0_V2_MOTOR_TN_TABLES: dict[str, TnMotorTable] = {
  "DM4340P": TnMotorTable(
    speed=(0.0, 3.768, 10.472),
    torque=(27.0, 9.0, 0.0),
    max_speed=10.472,
  ),
  "DM4310P": TnMotorTable(
    # DM-J4310P-2EC @48V: 拐点(额定)120rpm=12.566rad/s, 空载最大450rpm=47.124rad/s
    speed=(0.0, 12.566, 47.124),
    torque=(12.5, 12.5, 0.0),
    max_speed=47.124,
  ),
  "PA431040": TnMotorTable(
    speed=(
      0.0,
      rpm_to_rad_per_sec(50.0),
      rpm_to_rad_per_sec(55.0),
      rpm_to_rad_per_sec(60.0),
      rpm_to_rad_per_sec(65.0),
      rpm_to_rad_per_sec(70.0),
      rpm_to_rad_per_sec(75.0),
      rpm_to_rad_per_sec(80.0),
      rpm_to_rad_per_sec(81.0),
      rpm_to_rad_per_sec(82.0),
    ),
    torque=(24.5, 24.5, 22.0, 20.3, 18.2, 16.3, 13.7, 8.4, 4.8, 0.0),
    max_speed=rpm_to_rad_per_sec(82.0),
  ),
  "EC2806": TnMotorTable(
    speed=(0.00, 0.31, 10.79, 15.50, 19.58, 21.666),
    torque=(12.0, 12.0, 9.0, 6.0, 3.0, 0.0),
    max_speed=21.666,
  ),
  "RS06": TnMotorTable(
    speed=(0.0, 26.180, 53.407),
    torque=(36.0, 36.0, 0.0),
    max_speed=53.407,
  ),
  "RS05": TnMotorTable(
    speed=(0.0, 7.330, 50.265),
    torque=(5.5, 5.5, 0.0),
    max_speed=50.265,
  ),
}

L0_V2_JOINT_MOTOR_TYPES: dict[str, str] = {
  "hip_roll": "DM4340P",
  "hip_yaw": "DM4310P",
  "ankle_pitch": "PA431040",
  "ankle_roll": "EC2806",
  "hip_pitch": "RS06",
  "knee": "RS06",
  "shoulder_pitch": "RS05",
  "shoulder_roll": "RS05",
  "elbow_roll": "RS05",
  "neck_yaw": "EC2806",
  "neck_pitch": "EC2806",
  "neck_roll": "EC2806",
}


def l0_v2_motor_type_for_joint(joint_name: str) -> str:
  matches = [
    motor_type
    for joint_key, motor_type in L0_V2_JOINT_MOTOR_TYPES.items()
    if joint_key in joint_name
  ]
  if len(matches) != 1:
    raise ValueError(f"Expected one L0_V2 motor type for {joint_name}, got {matches}")
  return matches[0]


L0_V2_ACTUATOR_HIP_PITCH = L0V2TnMotorActuatorCfg(
  target_names_expr=(".*_hip_pitch_joint",),
  stiffness=STIFFNESS_HIP_PITCH,
  damping=DAMPING_HIP_PITCH,
  effort_limit=EFFORT_LIMIT_RS06,
  armature=ARMATURE_HIP_PITCH,
  motor_type="RS06",
  tn_table=L0_V2_MOTOR_TN_TABLES["RS06"],
)
L0_V2_ACTUATOR_HIP_ROLL = L0V2TnMotorActuatorCfg(
  target_names_expr=(".*_hip_roll_joint",),
  stiffness=STIFFNESS_HIP_ROLL,
  damping=DAMPING_HIP_ROLL,
  effort_limit=EFFORT_LIMIT_4340P,
  armature=ARMATURE_HIP_ROLL,
  motor_type="DM4340P",
  tn_table=L0_V2_MOTOR_TN_TABLES["DM4340P"],
)
L0_V2_ACTUATOR_HIP_YAW = L0V2TnMotorActuatorCfg(
  target_names_expr=(".*_hip_yaw_joint",),
  stiffness=STIFFNESS_HIP_YAW,
  damping=DAMPING_HIP_YAW,
  effort_limit=EFFORT_LIMIT_4310P,
  armature=ARMATURE_HIP_YAW,
  motor_type="DM4310P",
  tn_table=L0_V2_MOTOR_TN_TABLES["DM4310P"],
)
L0_V2_ACTUATOR_KNEE = L0V2TnMotorActuatorCfg(
  target_names_expr=(".*_knee_joint",),
  stiffness=STIFFNESS_KNEE,
  damping=DAMPING_KNEE,
  effort_limit=EFFORT_LIMIT_RS06,
  armature=ARMATURE_KNEE,
  motor_type="RS06",
  tn_table=L0_V2_MOTOR_TN_TABLES["RS06"],
)
L0_V2_ACTUATOR_ANKLE_PITCH = L0V2TnMotorActuatorCfg(
  target_names_expr=(".*_ankle_pitch_joint",),
  stiffness=STIFFNESS_ANKLE_PITCH,
  damping=DAMPING_ANKLE_PITCH,
  effort_limit=EFFORT_LIMIT_PA431040,
  armature=ARMATURE_ANKLE_PITCH,
  motor_type="PA431040",
  tn_table=L0_V2_MOTOR_TN_TABLES["PA431040"],
)
L0_V2_ACTUATOR_ANKLE_ROLL = L0V2TnMotorActuatorCfg(
  target_names_expr=(".*_ankle_roll_joint",),
  stiffness=STIFFNESS_ANKLE_ROLL,
  damping=DAMPING_ANKLE_ROLL,
  effort_limit=EFFORT_LIMIT_EC2806,
  armature=ARMATURE_ANKLE_ROLL,
  motor_type="EC2806",
  tn_table=L0_V2_MOTOR_TN_TABLES["EC2806"],
)
L0_V2_ACTUATOR_SHOULDER_PITCH = L0V2TnMotorActuatorCfg(
  target_names_expr=(".*_shoulder_pitch_joint",),
  stiffness=STIFFNESS_SHOULDER_PITCH,
  damping=DAMPING_SHOULDER_PITCH,
  effort_limit=EFFORT_LIMIT_RS05,
  armature=ARMATURE_SHOULDER_PITCH,
  motor_type="RS05",
  tn_table=L0_V2_MOTOR_TN_TABLES["RS05"],
)
L0_V2_ACTUATOR_SHOULDER_ROLL = L0V2TnMotorActuatorCfg(
  target_names_expr=(".*_shoulder_roll_joint",),
  stiffness=STIFFNESS_SHOULDER_ROLL,
  damping=DAMPING_SHOULDER_ROLL,
  effort_limit=EFFORT_LIMIT_RS05,
  armature=ARMATURE_SHOULDER_ROLL,
  motor_type="RS05",
  tn_table=L0_V2_MOTOR_TN_TABLES["RS05"],
)
L0_V2_ACTUATOR_ELBOW_ROLL = L0V2TnMotorActuatorCfg(
  target_names_expr=(".*_elbow_roll_joint",),
  stiffness=STIFFNESS_ELBOW_ROLL,
  damping=DAMPING_ELBOW_ROLL,
  effort_limit=EFFORT_LIMIT_RS05,
  armature=ARMATURE_ELBOW_ROLL,
  motor_type="RS05",
  tn_table=L0_V2_MOTOR_TN_TABLES["RS05"],
)
L0_V2_ACTUATOR_NECK_YAW = L0V2TnMotorActuatorCfg(
  target_names_expr=("neck_yaw_joint",),
  stiffness=STIFFNESS_NECK_YAW,
  damping=DAMPING_NECK_YAW,
  effort_limit=EFFORT_LIMIT_EC2806,
  armature=ARMATURE_NECK_YAW,
  motor_type="EC2806",
  tn_table=L0_V2_MOTOR_TN_TABLES["EC2806"],
)
L0_V2_ACTUATOR_NECK_PITCH = L0V2TnMotorActuatorCfg(
  target_names_expr=("neck_pitch_joint",),
  stiffness=STIFFNESS_NECK_PITCH,
  damping=DAMPING_NECK_PITCH,
  effort_limit=EFFORT_LIMIT_EC2806,
  armature=ARMATURE_NECK_PITCH,
  motor_type="EC2806",
  tn_table=L0_V2_MOTOR_TN_TABLES["EC2806"],
)
L0_V2_ACTUATOR_NECK_ROLL = L0V2TnMotorActuatorCfg(
  target_names_expr=("neck_roll_joint",),
  stiffness=STIFFNESS_NECK_ROLL,
  damping=DAMPING_NECK_ROLL,
  effort_limit=EFFORT_LIMIT_EC2806,
  armature=ARMATURE_NECK_ROLL,
  motor_type="EC2806",
  tn_table=L0_V2_MOTOR_TN_TABLES["EC2806"],
)

##
# Keyframes.
##

HOME_KEYFRAME = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, 0.342),
  joint_pos={".*": 0.0},
  joint_vel={".*": 0.0},
)

##
# Collision config.
##

_foot_regex = r"^(left|right)_ankle_roll_link_collision$"

FULL_COLLISION = CollisionCfg(
  geom_names_expr=(".*_collision.*",),
  condim={_foot_regex: 3, ".*_collision.*": 1},
  priority={_foot_regex: 1},
  friction={_foot_regex: (0.6,)},
)

FEET_ONLY_COLLISION = CollisionCfg(
  geom_names_expr=(_foot_regex,),
  contype=0,
  conaffinity=1,
  condim=3,
  priority=1,
  friction=(0.6,),
)

##
# Final config.
##

L0_V2_ARTICULATION = EntityArticulationInfoCfg(
  actuators=(
    L0_V2_ACTUATOR_HIP_PITCH,
    L0_V2_ACTUATOR_HIP_ROLL,
    L0_V2_ACTUATOR_HIP_YAW,
    L0_V2_ACTUATOR_KNEE,
    L0_V2_ACTUATOR_ANKLE_PITCH,
    L0_V2_ACTUATOR_ANKLE_ROLL,
    L0_V2_ACTUATOR_SHOULDER_PITCH,
    L0_V2_ACTUATOR_SHOULDER_ROLL,
    L0_V2_ACTUATOR_ELBOW_ROLL,
    L0_V2_ACTUATOR_NECK_YAW,
    L0_V2_ACTUATOR_NECK_PITCH,
    L0_V2_ACTUATOR_NECK_ROLL,
  ),
  soft_joint_pos_limit_factor=0.9,
)

L0_V2_SIM2REAL_DELAY_LAG_RANGE = (0, 5)
L0_V2_SIM2REAL_PD_GAIN_RANGE = (0.95, 1.05)
L0_V2_SIM2REAL_TN_TORQUE_SCALE_RANGE = (0.95, 1.05)
L0_V2_STAGE_III_SIM2REAL_DELAY_LAG_RANGE = (0, 8)
L0_V2_STAGE_III_SIM2REAL_PD_GAIN_RANGE = (0.90, 1.10)
L0_V2_STAGE_III_SIM2REAL_TN_TORQUE_SCALE_RANGE = (0.90, 1.10)


def _make_l0_v2_sim2real_actuator(
  actuator: L0V2TnMotorActuatorCfg,
  *,
  delay_lag_range: tuple[int, int] = L0_V2_SIM2REAL_DELAY_LAG_RANGE,
  tn_torque_scale_range: tuple[float, float] = L0_V2_SIM2REAL_TN_TORQUE_SCALE_RANGE,
) -> DelayedActuatorCfg:
  return DelayedActuatorCfg(
    base_cfg=replace(
      actuator,
      tn_torque_scale_range=tn_torque_scale_range,
    ),
    delay_target=("position", "velocity", "effort"),
    delay_min_lag=delay_lag_range[0],
    delay_max_lag=delay_lag_range[1],
  )


def make_l0_v2_sim2real_articulation(
  *,
  delay_lag_range: tuple[int, int] = L0_V2_SIM2REAL_DELAY_LAG_RANGE,
  tn_torque_scale_range: tuple[float, float] = L0_V2_SIM2REAL_TN_TORQUE_SCALE_RANGE,
) -> EntityArticulationInfoCfg:
  return EntityArticulationInfoCfg(
    actuators=tuple(
      _make_l0_v2_sim2real_actuator(
        actuator,
        delay_lag_range=delay_lag_range,
        tn_torque_scale_range=tn_torque_scale_range,
      )
      for actuator in L0_V2_ARTICULATION.actuators
    ),
    soft_joint_pos_limit_factor=0.9,
  )


L0_V2_SIM2REAL_ARTICULATION = make_l0_v2_sim2real_articulation()


def get_l0_v2_robot_cfg() -> EntityCfg:
  """Get a fresh L0_V2 robot configuration instance."""
  return EntityCfg(
    init_state=HOME_KEYFRAME,
    collisions=(FULL_COLLISION,),
    spec_fn=get_spec,
    articulation=L0_V2_ARTICULATION,
  )


def get_l0_v2_sim2real_robot_cfg() -> EntityCfg:
  """Get an L0_V2 robot config with training-time sim2real actuator robustness."""
  return EntityCfg(
    init_state=HOME_KEYFRAME,
    collisions=(FULL_COLLISION,),
    spec_fn=get_spec,
    articulation=L0_V2_SIM2REAL_ARTICULATION,
  )


def get_l0_v2_stronger_sim2real_robot_cfg() -> EntityCfg:
  """Get an L0_V2 robot config with Stage-III stronger sim2real robustness."""
  return EntityCfg(
    init_state=HOME_KEYFRAME,
    collisions=(FULL_COLLISION,),
    spec_fn=get_spec,
    articulation=make_l0_v2_sim2real_articulation(
      delay_lag_range=L0_V2_STAGE_III_SIM2REAL_DELAY_LAG_RANGE,
      tn_torque_scale_range=L0_V2_STAGE_III_SIM2REAL_TN_TORQUE_SCALE_RANGE,
    ),
  )


L0_V2_ACTION_SCALE: dict[str, float] = {}
for actuator in L0_V2_ARTICULATION.actuators:
  assert isinstance(actuator, L0V2TnMotorActuatorCfg)
  effort = actuator.effort_limit
  stiffness = actuator.stiffness
  names = actuator.target_names_expr
  for name in names:
    if stiffness:
      L0_V2_ACTION_SCALE[name] = 0.25 * effort / stiffness

L0_V2_ACTION_EFFORT_LIMIT: dict[str, float] = {
  ".*_hip_pitch_joint": EFFORT_LIMIT_RS06,
  ".*_hip_roll_joint": EFFORT_LIMIT_4340P,
  ".*_hip_yaw_joint": EFFORT_LIMIT_4310P,
  ".*_knee_joint": EFFORT_LIMIT_RS06,
  ".*_ankle_pitch_joint": EFFORT_LIMIT_PA431040,
  ".*_ankle_roll_joint": EFFORT_LIMIT_EC2806,
  ".*_shoulder_pitch_joint": EFFORT_LIMIT_RS05,
  ".*_shoulder_roll_joint": EFFORT_LIMIT_RS05,
  ".*_elbow_roll_joint": EFFORT_LIMIT_RS05,
  "neck_yaw_joint": EFFORT_LIMIT_EC2806,
  "neck_pitch_joint": EFFORT_LIMIT_EC2806,
  "neck_roll_joint": EFFORT_LIMIT_EC2806,
}

L0_V2_ACTION_VELOCITY_LIMIT: dict[str, float] = {
  ".*_hip_pitch_joint": L0_V2_MOTOR_TN_TABLES["RS06"].max_speed,
  ".*_hip_roll_joint": L0_V2_MOTOR_TN_TABLES["DM4340P"].max_speed,
  ".*_hip_yaw_joint": L0_V2_MOTOR_TN_TABLES["DM4310P"].max_speed,
  ".*_knee_joint": L0_V2_MOTOR_TN_TABLES["RS06"].max_speed,
  ".*_ankle_pitch_joint": L0_V2_MOTOR_TN_TABLES["PA431040"].max_speed,
  ".*_ankle_roll_joint": L0_V2_MOTOR_TN_TABLES["EC2806"].max_speed,
  ".*_shoulder_pitch_joint": L0_V2_MOTOR_TN_TABLES["RS05"].max_speed,
  ".*_shoulder_roll_joint": L0_V2_MOTOR_TN_TABLES["RS05"].max_speed,
  ".*_elbow_roll_joint": L0_V2_MOTOR_TN_TABLES["RS05"].max_speed,
  "neck_yaw_joint": L0_V2_MOTOR_TN_TABLES["EC2806"].max_speed,
  "neck_pitch_joint": L0_V2_MOTOR_TN_TABLES["EC2806"].max_speed,
  "neck_roll_joint": L0_V2_MOTOR_TN_TABLES["EC2806"].max_speed,
}


if __name__ == "__main__":
  import mujoco.viewer as viewer

  from mjlab.entity.entity import Entity

  robot = Entity(get_l0_v2_robot_cfg())
  viewer.launch(robot.spec.compile())
