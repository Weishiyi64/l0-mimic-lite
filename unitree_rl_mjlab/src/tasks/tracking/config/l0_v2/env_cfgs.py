"""L0_V2 flat tracking and fall-recovery environment configurations."""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.observation_manager import ObservationGroupCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.tracking.mdp import MotionCommandCfg
from src.assets.robots import (
  L0_V2_ACTION_EFFORT_LIMIT,
  L0_V2_ACTION_SCALE,
  L0_V2_ACTION_VELOCITY_LIMIT,
  get_l0_v2_robot_cfg,
)
from src.tasks.tracking import mdp
from src.tasks.tracking.mdp.actions import RateLimitedJointPositionActionCfg
from src.tasks.tracking.mdp import MotionStandingCommandCfg
from src.tasks.tracking.tracking_env_cfg import make_tracking_env_cfg
from src.tasks.tracking.tracking_standing_env_cfg import (
  make_tracking_standing_env_cfg,
  make_tracking_standing_env_cfg_1307_stage_II,
  make_tracking_standing_env_cfg_l0_v2_stage_I,
)


ANCHOR_BODY_NAME = "base_link"
ROOT_BODY_NAMES = ("base_link",)
SHOULDER_BODY_NAMES = ("left_shoulder_roll_link", "right_shoulder_roll_link")
FEET_BODY_NAMES = ("left_ankle_roll_link", "right_ankle_roll_link")
EE_BODY_NAMES = (
  "left_ankle_roll_link",
  "right_ankle_roll_link",
  "left_elbow_roll_link",
  "right_elbow_roll_link",
)
TRACKED_BODY_NAMES = (
  "base_link",
  "left_hip_roll_link",
  "left_knee_link",
  "left_ankle_roll_link",
  "right_hip_roll_link",
  "right_knee_link",
  "right_ankle_roll_link",
  "left_shoulder_roll_link",
  "left_elbow_roll_link",
  "right_shoulder_roll_link",
  "right_elbow_roll_link",
  "neck_roll_link",
)
FOOT_GEOM_REGEX = r"^(left|right)_ankle_roll_link_collision$"
INIT_STATE_FILE = "src/assets/motions/l0_v2/robot_init_states_8192.pth"


def _apply_common_l0_v2_overrides(
  cfg: ManagerBasedRlEnvCfg,
  has_state_estimation: bool,
  play: bool,
) -> ManagerBasedRlEnvCfg:
  cfg.scene.entities = {"robot": get_l0_v2_robot_cfg()}

  self_collision_cfg = ContactSensorCfg(
    name="self_collision",
    primary=ContactMatch(mode="subtree", pattern=ANCHOR_BODY_NAME, entity="robot"),
    secondary=ContactMatch(mode="subtree", pattern=ANCHOR_BODY_NAME, entity="robot"),
    fields=("found", "force"),
    reduce="none",
    num_slots=1,
    history_length=4,
  )
  cfg.scene.sensors = (self_collision_cfg,)

  joint_pos_action = cfg.actions["joint_pos"]
  assert isinstance(joint_pos_action, JointPositionActionCfg)
  cfg.actions["joint_pos"] = RateLimitedJointPositionActionCfg(
    entity_name=joint_pos_action.entity_name,
    actuator_names=joint_pos_action.actuator_names,
    scale=L0_V2_ACTION_SCALE,
    offset=joint_pos_action.offset,
    preserve_order=joint_pos_action.preserve_order,
    clip=joint_pos_action.clip,
    use_default_offset=joint_pos_action.use_default_offset,
    velocity_limit=L0_V2_ACTION_VELOCITY_LIMIT,
  )
  cfg.rewards["active_hip_roll_overspeed"] = RewardTermCfg(
    func=mdp.penalty_active_motor_overspeed,
    weight=-5.0,
    params={
      "asset_cfg": SceneEntityCfg("robot", joint_names=(".*_hip_roll_joint",)),
      "velocity_limit": L0_V2_ACTION_VELOCITY_LIMIT,
      "effort_limit": L0_V2_ACTION_EFFORT_LIMIT,
      "velocity_margin": 1.0,
    },
  )

  cfg.events["foot_friction"].params["asset_cfg"].geom_names = FOOT_GEOM_REGEX
  cfg.events["base_com"].params["asset_cfg"].body_names = (ANCHOR_BODY_NAME,)
  cfg.viewer.body_name = ANCHOR_BODY_NAME

  if not has_state_estimation:
    new_actor_terms = {
      k: v
      for k, v in cfg.observations["actor"].terms.items()
      if k not in ["motion_anchor_pos_b", "base_lin_vel"]
    }
    cfg.observations["actor"] = ObservationGroupCfg(
      terms=new_actor_terms,
      concatenate_terms=True,
      enable_corruption=True,
    )

  if play:
    cfg.episode_length_s = int(1e9)
    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("push_robot", None)

  return cfg


def _remove_actor_anchor_pos_and_lin_vel(
  cfg: ManagerBasedRlEnvCfg,
  play: bool,
) -> None:
  actor_terms = {
    k: v
    for k, v in cfg.observations["actor"].terms.items()
    if k not in ("motion_anchor_pos_b", "base_lin_vel")
  }
  cfg.observations["actor"] = ObservationGroupCfg(
    terms=actor_terms,
    concatenate_terms=True,
    enable_corruption=not play,
  )


def _set_tracking_command(cfg: ManagerBasedRlEnvCfg) -> MotionCommandCfg:
  motion_cmd = cfg.commands["motion"]
  assert isinstance(motion_cmd, MotionCommandCfg)
  motion_cmd.anchor_body_name = ANCHOR_BODY_NAME
  motion_cmd.body_names = TRACKED_BODY_NAMES
  return motion_cmd


def _set_standing_command(cfg: ManagerBasedRlEnvCfg) -> MotionStandingCommandCfg:
  motion_cmd = cfg.commands["motion"]
  assert isinstance(motion_cmd, MotionStandingCommandCfg)
  motion_cmd.init_pos_file = INIT_STATE_FILE
  motion_cmd.anchor_body_name = ANCHOR_BODY_NAME
  motion_cmd.root_body_name = ROOT_BODY_NAMES
  motion_cmd.shoulders_body_names = SHOULDER_BODY_NAMES
  motion_cmd.feet_body_names = FEET_BODY_NAMES
  motion_cmd.body_names = TRACKED_BODY_NAMES
  return motion_cmd


def _set_ee_body_termination(cfg: ManagerBasedRlEnvCfg) -> None:
  if "ee_body_pos" in cfg.terminations:
    cfg.terminations["ee_body_pos"].params["body_names"] = EE_BODY_NAMES
    return
  if "tracking_failure" not in cfg.terminations:
    return
  for name, _func, params in cfg.terminations["tracking_failure"].func.terms:
    if name == "ee_body_pos_z":
      params["body_names"] = EE_BODY_NAMES
      return


def l0_v2_flat_tracking_env_cfg(
  has_state_estimation: bool = True,
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Create L0_V2 flat-terrain motion tracking configuration."""
  cfg = make_tracking_env_cfg()
  motion_cmd = _set_tracking_command(cfg)
  _set_ee_body_termination(cfg)
  cfg = _apply_common_l0_v2_overrides(cfg, has_state_estimation, play)

  if play:
    motion_cmd.pose_range = {}
    motion_cmd.velocity_range = {}
    motion_cmd.sampling_mode = "start"

  return cfg


def l0_v2_flat_tracking_standing_env_cfg(
  has_state_estimation: bool = True,
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  cfg = make_tracking_standing_env_cfg()
  motion_cmd = _set_standing_command(cfg)
  _set_ee_body_termination(cfg)
  cfg = _apply_common_l0_v2_overrides(cfg, has_state_estimation, play)

  if play:
    cfg.terminations.pop("tracking_failure", None)
    motion_cmd.tracking_standing_weight = (1.0, 0.0)
    motion_cmd.pose_range = {}
    motion_cmd.velocity_range = {}
    motion_cmd.sampling_mode = "start"

  return cfg


def l0_v2_flat_tracking_standing_env_cfg_stage_I(
  has_state_estimation: bool = True,
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  cfg = make_tracking_standing_env_cfg_l0_v2_stage_I()
  motion_cmd = _set_standing_command(cfg)
  _set_ee_body_termination(cfg)
  cfg = _apply_common_l0_v2_overrides(cfg, has_state_estimation, play)

  if play:
    cfg.terminations.pop("tracking_failure", None)
    motion_cmd.tracking_standing_weight = (0.0, 1.0)
    motion_cmd.pose_range = {}
    motion_cmd.velocity_range = {}
    motion_cmd.sampling_mode = "start"

  return cfg


def l0_v2_flat_tracking_standing_env_cfg_stage_II(
  has_state_estimation: bool = True,
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  cfg = make_tracking_standing_env_cfg_1307_stage_II()
  motion_cmd = _set_standing_command(cfg)
  _set_ee_body_termination(cfg)
  cfg = _apply_common_l0_v2_overrides(cfg, has_state_estimation, play)

  if play:
    cfg.terminations.pop("tracking_failure", None)
    motion_cmd.tracking_standing_weight = (1.0, 0.0)
    motion_cmd.pose_range = {}
    motion_cmd.velocity_range = {}
    motion_cmd.sampling_mode = "start"

  return cfg


def l0_v2_flat_tracking_standing_env_cfg_stage_III(
  has_state_estimation: bool = True,
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  del has_state_estimation
  cfg = make_tracking_standing_env_cfg_1307_stage_II()
  motion_cmd = _set_standing_command(cfg)
  _set_ee_body_termination(cfg)
  cfg = _apply_common_l0_v2_overrides(cfg, True, play)
  _remove_actor_anchor_pos_and_lin_vel(cfg, play)

  if play:
    cfg.terminations.pop("tracking_failure", None)
    motion_cmd.tracking_standing_weight = (1.0, 0.0)
    motion_cmd.pose_range = {}
    motion_cmd.velocity_range = {}
    motion_cmd.sampling_mode = "start"

  return cfg


def l0_v2_flat_tracking_standing_env_cfg_stage_III_novel_actor(
  has_state_estimation: bool = True,
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  return l0_v2_flat_tracking_standing_env_cfg_stage_III(
    has_state_estimation=has_state_estimation,
    play=play,
  )


def l0_v2_flat_tracking_standing_env_cfg_stage_III_wo_estimation(
  has_state_estimation: bool = True,
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  return l0_v2_flat_tracking_standing_env_cfg_stage_III(
    has_state_estimation=has_state_estimation,
    play=play,
  )


_DISTILL_STUDENT_DROPPED_TERMS = ("motion_anchor_pos_b", "base_lin_vel")


def l0_v2_flat_tracking_standing_env_cfg_stage_III_distill(
  has_state_estimation: bool = True,
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Stage III distillation env.

  Exposes two actor-side obs groups:
    - ``actor``: 114d student obs (drops motion_anchor_pos_b + base_lin_vel).
    - ``teacher_actor``: 120d teacher obs (full stage II actor obs). Train-only;
      removed when ``play=True``.
  """
  del has_state_estimation
  cfg = make_tracking_standing_env_cfg_1307_stage_II()
  motion_cmd = _set_standing_command(cfg)
  _set_ee_body_termination(cfg)
  cfg = _apply_common_l0_v2_overrides(cfg, True, play)

  full_terms = dict(cfg.observations["actor"].terms)
  missing = [t for t in _DISTILL_STUDENT_DROPPED_TERMS if t not in full_terms]
  if missing:
    raise ValueError(
      "Distill env-cfg expected actor obs terms "
      f"{_DISTILL_STUDENT_DROPPED_TERMS!r} but missing: {missing!r}"
    )

  student_terms = {
    k: v for k, v in full_terms.items() if k not in _DISTILL_STUDENT_DROPPED_TERMS
  }
  cfg.observations["actor"] = ObservationGroupCfg(
    terms=student_terms,
    concatenate_terms=True,
    enable_corruption=not play,
  )
  if not play:
    cfg.observations["teacher_actor"] = ObservationGroupCfg(
      terms=full_terms,
      concatenate_terms=True,
      enable_corruption=True,
    )

  if play:
    cfg.terminations.pop("tracking_failure", None)
    motion_cmd.tracking_standing_weight = (1.0, 0.0)
    motion_cmd.pose_range = {}
    motion_cmd.velocity_range = {}
    motion_cmd.sampling_mode = "start"

  return cfg
