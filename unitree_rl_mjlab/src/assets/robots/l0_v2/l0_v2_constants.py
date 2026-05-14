"""L0_V2 humanoid constants."""

from pathlib import Path

import mujoco

from src import SRC_PATH
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.os import update_assets
from mjlab.utils.spec_config import CollisionCfg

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
ARMATURE_ANKLE_PITCH = 0.001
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

NATURAL_FREQ = 10 * 2.0 * 3.1415926535
DAMPING_RATIO = 3.0
STIFFNESS_ANKLE_PITCH = ARMATURE_ANKLE_PITCH * NATURAL_FREQ**2 * 2
STIFFNESS_ANKLE_ROLL = ARMATURE_ANKLE_PITCH * NATURAL_FREQ**2 * 2
DAMPING_ANKLE_PITCH = 2.0 * DAMPING_RATIO * ARMATURE_ANKLE_PITCH * NATURAL_FREQ * 2
DAMPING_ANKLE_ROLL = 2.0 * DAMPING_RATIO * ARMATURE_ANKLE_PITCH * NATURAL_FREQ * 2

EFFORT_LIMIT_RS00 = 14
EFFORT_LIMIT_RS05 = 5.5
EFFORT_LIMIT_RS06 = 36
EFFORT_LIMIT_4340P = 27
EFFORT_LIMIT_4310P = 12.5
EFFORT_LIMIT_EC2806 = 12

# Joint velocity limits from the L0_V2 URDF.
VELOCITY_LIMIT_RS00 = 27.0
VELOCITY_LIMIT_RS05 = 10.46
VELOCITY_LIMIT_RS06 = 10.46
VELOCITY_LIMIT_4340P = 3.768
VELOCITY_LIMIT_4310P = 12.56
VELOCITY_LIMIT_EC2806 = 21.0


L0_V2_ACTUATOR_HIP_PITCH = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_hip_pitch_joint",),
  stiffness=STIFFNESS_HIP_PITCH,
  damping=DAMPING_HIP_PITCH,
  effort_limit=EFFORT_LIMIT_RS06,
  armature=ARMATURE_HIP_PITCH,
)
L0_V2_ACTUATOR_HIP_ROLL = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_hip_roll_joint",),
  stiffness=STIFFNESS_HIP_ROLL,
  damping=DAMPING_HIP_ROLL,
  effort_limit=EFFORT_LIMIT_4340P,
  armature=ARMATURE_HIP_ROLL,
)
L0_V2_ACTUATOR_HIP_YAW = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_hip_yaw_joint",),
  stiffness=STIFFNESS_HIP_YAW,
  damping=DAMPING_HIP_YAW,
  effort_limit=EFFORT_LIMIT_4310P,
  armature=ARMATURE_HIP_YAW,
)
L0_V2_ACTUATOR_KNEE = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_knee_joint",),
  stiffness=STIFFNESS_KNEE,
  damping=DAMPING_KNEE,
  effort_limit=EFFORT_LIMIT_RS06,
  armature=ARMATURE_KNEE,
)
L0_V2_ACTUATOR_ANKLE_PITCH = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_ankle_pitch_joint",),
  stiffness=STIFFNESS_ANKLE_PITCH,
  damping=DAMPING_ANKLE_PITCH,
  effort_limit=EFFORT_LIMIT_RS00,
  armature=ARMATURE_ANKLE_PITCH,
)
L0_V2_ACTUATOR_ANKLE_ROLL = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_ankle_roll_joint",),
  stiffness=STIFFNESS_ANKLE_ROLL,
  damping=DAMPING_ANKLE_ROLL,
  effort_limit=EFFORT_LIMIT_EC2806,
  armature=ARMATURE_ANKLE_ROLL,
)
L0_V2_ACTUATOR_SHOULDER_PITCH = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_shoulder_pitch_joint",),
  stiffness=STIFFNESS_SHOULDER_PITCH,
  damping=DAMPING_SHOULDER_PITCH,
  effort_limit=EFFORT_LIMIT_RS05,
  armature=ARMATURE_SHOULDER_PITCH,
)
L0_V2_ACTUATOR_SHOULDER_ROLL = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_shoulder_roll_joint",),
  stiffness=STIFFNESS_SHOULDER_ROLL,
  damping=DAMPING_SHOULDER_ROLL,
  effort_limit=EFFORT_LIMIT_RS05,
  armature=ARMATURE_SHOULDER_ROLL,
)
L0_V2_ACTUATOR_ELBOW_ROLL = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_elbow_roll_joint",),
  stiffness=STIFFNESS_ELBOW_ROLL,
  damping=DAMPING_ELBOW_ROLL,
  effort_limit=EFFORT_LIMIT_RS05,
  armature=ARMATURE_ELBOW_ROLL,
)
L0_V2_ACTUATOR_NECK_YAW = BuiltinPositionActuatorCfg(
  target_names_expr=("neck_yaw_joint",),
  stiffness=STIFFNESS_NECK_YAW,
  damping=DAMPING_NECK_YAW,
  effort_limit=EFFORT_LIMIT_EC2806,
  armature=ARMATURE_NECK_YAW,
)
L0_V2_ACTUATOR_NECK_PITCH = BuiltinPositionActuatorCfg(
  target_names_expr=("neck_pitch_joint",),
  stiffness=STIFFNESS_NECK_PITCH,
  damping=DAMPING_NECK_PITCH,
  effort_limit=EFFORT_LIMIT_EC2806,
  armature=ARMATURE_NECK_PITCH,
)
L0_V2_ACTUATOR_NECK_ROLL = BuiltinPositionActuatorCfg(
  target_names_expr=("neck_roll_joint",),
  stiffness=STIFFNESS_NECK_ROLL,
  damping=DAMPING_NECK_ROLL,
  effort_limit=EFFORT_LIMIT_EC2806,
  armature=ARMATURE_NECK_ROLL,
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


def get_l0_v2_robot_cfg() -> EntityCfg:
  """Get a fresh L0_V2 robot configuration instance."""
  return EntityCfg(
    init_state=HOME_KEYFRAME,
    collisions=(FULL_COLLISION,),
    spec_fn=get_spec,
    articulation=L0_V2_ARTICULATION,
  )


L0_V2_ACTION_SCALE: dict[str, float] = {}
for actuator in L0_V2_ARTICULATION.actuators:
  assert isinstance(actuator, BuiltinPositionActuatorCfg)
  effort = actuator.effort_limit
  stiffness = actuator.stiffness
  names = actuator.target_names_expr
  assert effort is not None
  for name in names:
    if stiffness:
      L0_V2_ACTION_SCALE[name] = 0.25 * effort / stiffness

L0_V2_ACTION_EFFORT_LIMIT: dict[str, float] = {
  ".*_hip_pitch_joint": EFFORT_LIMIT_RS06,
  ".*_hip_roll_joint": EFFORT_LIMIT_4340P,
  ".*_hip_yaw_joint": EFFORT_LIMIT_4310P,
  ".*_knee_joint": EFFORT_LIMIT_RS06,
  ".*_ankle_pitch_joint": EFFORT_LIMIT_RS00,
  ".*_ankle_roll_joint": EFFORT_LIMIT_EC2806,
  ".*_shoulder_pitch_joint": EFFORT_LIMIT_RS05,
  ".*_shoulder_roll_joint": EFFORT_LIMIT_RS05,
  ".*_elbow_roll_joint": EFFORT_LIMIT_RS05,
  "neck_yaw_joint": EFFORT_LIMIT_EC2806,
  "neck_pitch_joint": EFFORT_LIMIT_EC2806,
  "neck_roll_joint": EFFORT_LIMIT_EC2806,
}

L0_V2_ACTION_VELOCITY_LIMIT: dict[str, float] = {
  ".*_hip_pitch_joint": VELOCITY_LIMIT_RS06,
  ".*_hip_roll_joint": VELOCITY_LIMIT_4340P,
  ".*_hip_yaw_joint": VELOCITY_LIMIT_4310P,
  ".*_knee_joint": VELOCITY_LIMIT_RS06,
  ".*_ankle_pitch_joint": VELOCITY_LIMIT_RS00,
  ".*_ankle_roll_joint": VELOCITY_LIMIT_EC2806,
  ".*_shoulder_pitch_joint": VELOCITY_LIMIT_RS05,
  ".*_shoulder_roll_joint": VELOCITY_LIMIT_RS05,
  ".*_elbow_roll_joint": VELOCITY_LIMIT_RS05,
  "neck_yaw_joint": VELOCITY_LIMIT_EC2806,
  "neck_pitch_joint": VELOCITY_LIMIT_EC2806,
  "neck_roll_joint": VELOCITY_LIMIT_EC2806,
}


if __name__ == "__main__":
  import mujoco.viewer as viewer

  from mjlab.entity.entity import Entity

  robot = Entity(get_l0_v2_robot_cfg())
  viewer.launch(robot.spec.compile())
