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
STAGE_III_LEG_SPEED_JOINT_NAMES = (
  "right_knee_joint",
  "left_knee_joint",
  "left_hip_roll_joint",
  "right_hip_roll_joint",
  "left_hip_pitch_joint",
)
STAGE_III_CRITICAL_SPEED_JOINT_NAMES = (
  "right_knee_joint",
  "right_hip_roll_joint",
  "left_hip_roll_joint",
  "left_hip_pitch_joint",
  "right_hip_pitch_joint",
  "left_knee_joint",
)
STAGE_III_SHOULDER_SPEED_JOINT_NAMES = (
  "right_shoulder_pitch_joint",
  "left_shoulder_pitch_joint",
  "left_shoulder_roll_joint",
  "right_shoulder_roll_joint",
)
STAGE_III_FINETUNE_GLOBAL_SPIKE_JOINT_NAMES = (
  "left_hip_roll_joint",
  "right_hip_roll_joint",
  "left_hip_pitch_joint",
  "right_hip_pitch_joint",
  "right_knee_joint",
  "left_knee_joint",
  "left_shoulder_pitch_joint",
  "right_shoulder_pitch_joint",
  "left_shoulder_roll_joint",
  "right_shoulder_roll_joint",
  "left_elbow_roll_joint",
  "right_elbow_roll_joint",
)
STAGE_III_FINETUNE_LEG_POLISH_JOINT_NAMES = (
  "left_hip_roll_joint",
  "right_hip_roll_joint",
  "left_hip_pitch_joint",
  "right_hip_pitch_joint",
  "right_knee_joint",
  "left_knee_joint",
)
STAGE_III_FINETUNE_ARM_POLISH_JOINT_NAMES = (
  "left_shoulder_pitch_joint",
  "right_shoulder_pitch_joint",
  "left_shoulder_roll_joint",
  "right_shoulder_roll_joint",
  "left_elbow_roll_joint",
  "right_elbow_roll_joint",
)
STAGE_III_SPEED_CURRICULUM_START_SCALE = 0.05
STAGE_III_SPEED_CURRICULUM_END_SCALE = 1.0
STAGE_III_SPEED_CURRICULUM_SUCCESS_THRESHOLD = 0.9
STAGE_III_SPEED_CURRICULUM_EMA_ALPHA = 0.001
STAGE_III_SPEED_CURRICULUM_WARMUP_STEPS = 240000
STAGE_III_SPEED_CURRICULUM_START_STEP_NAME = "_stage_iii_speed_curriculum_start_step"
STAGE_III_POLISH_CURRICULUM_START_SCALE = 0.25
STAGE_III_POLISH_CURRICULUM_WARMUP_STEPS = 48000
STAGE_III_POLISH_CURRICULUM_START_STEP_NAME = "_stage_iii_polish_curriculum_start_step"
STAGE_III_FINETUNE_SPEED_CURRICULUM_START_SCALE = 0.85
STAGE_III_FINETUNE_SPEED_CURRICULUM_START_STEP_NAME = (
  "_stage_iii_finetune_speed_curriculum_start_step"
)
STAGE_III_FINETUNE_CORE_SPIKE_CURRICULUM_START_STEP_NAME = (
  "_stage_iii_finetune_core_spike_curriculum_start_step"
)
STAGE_III_FINETUNE_GLOBAL_SPIKE_CURRICULUM_START_STEP_NAME = (
  "_stage_iii_finetune_global_spike_curriculum_start_step"
)
STAGE_I_ACTION_VELOCITY_LIMIT: dict[str, float] = {
  joint_pattern: limit * 2.0
  for joint_pattern, limit in L0_V2_ACTION_VELOCITY_LIMIT.items()
}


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
    velocity_limit=None,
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


def _set_training_stage_velocity_hard_constraint(
  cfg: ManagerBasedRlEnvCfg,
  velocity_limit: dict[str, float] = L0_V2_ACTION_VELOCITY_LIMIT,
) -> None:
  joint_pos_action = cfg.actions["joint_pos"]
  assert isinstance(joint_pos_action, RateLimitedJointPositionActionCfg)
  joint_pos_action.velocity_limit = velocity_limit
  joint_pos_action.velocity_limit_curriculum_start_multiplier = None
  joint_pos_action.velocity_limit_curriculum_end_multiplier = None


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
  motion_cmd.upper_body_height_body_names = (
    "neck_roll_link",
    "left_shoulder_roll_link",
    "right_shoulder_roll_link",
  )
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


def _add_soft_motor_speed_penalty(cfg: ManagerBasedRlEnvCfg) -> None:
  motion_cmd = cfg.commands["motion"]
  assert isinstance(motion_cmd, MotionStandingCommandCfg)
  cfg.rewards["soft_active_motor_overspeed"] = RewardTermCfg(
    func=mdp.penalty_active_motor_overspeed_with_success_curriculum,
    weight=-0.2,
    params={
      "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
      "velocity_limit": L0_V2_ACTION_VELOCITY_LIMIT,
      "effort_limit": L0_V2_ACTION_EFFORT_LIMIT,
      "command_name": "motion",
      "body_names": motion_cmd.upper_body_height_body_names,
      "velocity_margin": 1.0,
      "power_deadband_w": 0.0,
      "start_scale": 0.0,
      "end_scale": 1.0,
      "success_threshold": 0.8,
      "ema_alpha": 0.02,
    },
  )


def _add_stage_iii_speed_refinement_rewards(cfg: ManagerBasedRlEnvCfg) -> None:
  motion_cmd = cfg.commands["motion"]
  assert isinstance(motion_cmd, MotionStandingCommandCfg)
  cfg.rewards["soft_active_motor_overspeed"] = RewardTermCfg(
    func=mdp.penalty_active_motor_overspeed_with_success_curriculum,
    weight=-0.2,
    params={
      "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
      "velocity_limit": L0_V2_ACTION_VELOCITY_LIMIT,
      "effort_limit": L0_V2_ACTION_EFFORT_LIMIT,
      "command_name": "motion",
      "body_names": motion_cmd.upper_body_height_body_names,
      "velocity_margin": 1.0,
      "power_deadband_w": 0.0,
      "start_scale": STAGE_III_SPEED_CURRICULUM_START_SCALE,
      "end_scale": STAGE_III_SPEED_CURRICULUM_END_SCALE,
      "success_threshold": STAGE_III_SPEED_CURRICULUM_SUCCESS_THRESHOLD,
      "ema_alpha": STAGE_III_SPEED_CURRICULUM_EMA_ALPHA,
      "warmup_steps": STAGE_III_SPEED_CURRICULUM_WARMUP_STEPS,
      "curriculum_start_step_name": STAGE_III_SPEED_CURRICULUM_START_STEP_NAME,
      "recovery_only": True,
    },
  )
  cfg.rewards["soft_leg_motor_overspeed"] = RewardTermCfg(
    func=mdp.penalty_active_motor_overspeed_with_success_curriculum,
    weight=-0.7,
    params={
      "asset_cfg": SceneEntityCfg(
        "robot",
        joint_names=STAGE_III_LEG_SPEED_JOINT_NAMES,
      ),
      "velocity_limit": L0_V2_ACTION_VELOCITY_LIMIT,
      "effort_limit": L0_V2_ACTION_EFFORT_LIMIT,
      "command_name": "motion",
      "body_names": motion_cmd.upper_body_height_body_names,
      "velocity_margin": 1.0,
      "power_deadband_w": 0.0,
      "start_scale": STAGE_III_SPEED_CURRICULUM_START_SCALE,
      "end_scale": STAGE_III_SPEED_CURRICULUM_END_SCALE,
      "success_threshold": STAGE_III_SPEED_CURRICULUM_SUCCESS_THRESHOLD,
      "ema_alpha": STAGE_III_SPEED_CURRICULUM_EMA_ALPHA,
      "warmup_steps": STAGE_III_SPEED_CURRICULUM_WARMUP_STEPS,
      "curriculum_state_name": "_soft_leg_speed_success_ema",
      "curriculum_start_step_name": STAGE_III_SPEED_CURRICULUM_START_STEP_NAME,
      "log_prefix": "soft_leg_speed",
      "recovery_only": True,
    },
  )
  cfg.rewards["soft_shoulder_motor_overspeed"] = RewardTermCfg(
    func=mdp.penalty_active_motor_overspeed_with_success_curriculum,
    weight=-0.2,
    params={
      "asset_cfg": SceneEntityCfg(
        "robot",
        joint_names=STAGE_III_SHOULDER_SPEED_JOINT_NAMES,
      ),
      "velocity_limit": L0_V2_ACTION_VELOCITY_LIMIT,
      "effort_limit": L0_V2_ACTION_EFFORT_LIMIT,
      "command_name": "motion",
      "body_names": motion_cmd.upper_body_height_body_names,
      "velocity_margin": 1.0,
      "power_deadband_w": 0.0,
      "start_scale": STAGE_III_SPEED_CURRICULUM_START_SCALE,
      "end_scale": STAGE_III_SPEED_CURRICULUM_END_SCALE,
      "success_threshold": STAGE_III_SPEED_CURRICULUM_SUCCESS_THRESHOLD,
      "ema_alpha": STAGE_III_SPEED_CURRICULUM_EMA_ALPHA,
      "warmup_steps": STAGE_III_SPEED_CURRICULUM_WARMUP_STEPS,
      "curriculum_state_name": "_soft_shoulder_speed_success_ema",
      "curriculum_start_step_name": STAGE_III_SPEED_CURRICULUM_START_STEP_NAME,
      "log_prefix": "soft_shoulder_speed",
      "recovery_only": True,
    },
  )
  cfg.rewards["soft_target_rate_overspeed"] = RewardTermCfg(
    func=mdp.penalty_action_target_rate_overspeed,
    weight=-0.02,
    params={
      "action_name": "joint_pos",
      "joint_names": (".*",),
      "velocity_limit": L0_V2_ACTION_VELOCITY_LIMIT,
      "command_name": "motion",
      "body_names": motion_cmd.upper_body_height_body_names,
      "velocity_margin": 1.0,
      "excess_cap": 3.0,
      "recovery_only": True,
      "start_scale": STAGE_III_SPEED_CURRICULUM_START_SCALE,
      "end_scale": STAGE_III_SPEED_CURRICULUM_END_SCALE,
      "success_threshold": STAGE_III_SPEED_CURRICULUM_SUCCESS_THRESHOLD,
      "ema_alpha": STAGE_III_SPEED_CURRICULUM_EMA_ALPHA,
      "warmup_steps": STAGE_III_SPEED_CURRICULUM_WARMUP_STEPS,
      "curriculum_state_name": "_soft_target_rate_success_ema",
      "curriculum_start_step_name": STAGE_III_SPEED_CURRICULUM_START_STEP_NAME,
      "log_prefix": "action_target_rate_overspeed",
    },
  )
  cfg.rewards["soft_leg_target_rate_overspeed"] = RewardTermCfg(
    func=mdp.penalty_action_target_rate_overspeed,
    weight=-0.04,
    params={
      "action_name": "joint_pos",
      "joint_names": STAGE_III_LEG_SPEED_JOINT_NAMES,
      "velocity_limit": L0_V2_ACTION_VELOCITY_LIMIT,
      "command_name": "motion",
      "body_names": motion_cmd.upper_body_height_body_names,
      "velocity_margin": 1.0,
      "excess_cap": 3.0,
      "recovery_only": True,
      "start_scale": STAGE_III_SPEED_CURRICULUM_START_SCALE,
      "end_scale": STAGE_III_SPEED_CURRICULUM_END_SCALE,
      "success_threshold": STAGE_III_SPEED_CURRICULUM_SUCCESS_THRESHOLD,
      "ema_alpha": STAGE_III_SPEED_CURRICULUM_EMA_ALPHA,
      "warmup_steps": STAGE_III_SPEED_CURRICULUM_WARMUP_STEPS,
      "curriculum_state_name": "_soft_leg_target_rate_success_ema",
      "curriculum_start_step_name": STAGE_III_SPEED_CURRICULUM_START_STEP_NAME,
      "log_prefix": "leg_action_target_rate_overspeed",
    },
  )
  cfg.rewards["soft_shoulder_target_rate_overspeed"] = RewardTermCfg(
    func=mdp.penalty_action_target_rate_overspeed,
    weight=-0.02,
    params={
      "action_name": "joint_pos",
      "joint_names": STAGE_III_SHOULDER_SPEED_JOINT_NAMES,
      "velocity_limit": L0_V2_ACTION_VELOCITY_LIMIT,
      "command_name": "motion",
      "body_names": motion_cmd.upper_body_height_body_names,
      "velocity_margin": 1.0,
      "excess_cap": 3.0,
      "recovery_only": True,
      "start_scale": STAGE_III_SPEED_CURRICULUM_START_SCALE,
      "end_scale": STAGE_III_SPEED_CURRICULUM_END_SCALE,
      "success_threshold": STAGE_III_SPEED_CURRICULUM_SUCCESS_THRESHOLD,
      "ema_alpha": STAGE_III_SPEED_CURRICULUM_EMA_ALPHA,
      "warmup_steps": STAGE_III_SPEED_CURRICULUM_WARMUP_STEPS,
      "curriculum_state_name": "_soft_shoulder_target_rate_success_ema",
      "curriculum_start_step_name": STAGE_III_SPEED_CURRICULUM_START_STEP_NAME,
      "log_prefix": "shoulder_action_target_rate_overspeed",
    },
  )
  cfg.rewards["soft_critical_joint_velocity_overspeed"] = RewardTermCfg(
    func=mdp.penalty_joint_velocity_overspeed_with_success_curriculum,
    weight=-1.2,
    params={
      "asset_cfg": SceneEntityCfg(
        "robot",
        joint_names=STAGE_III_CRITICAL_SPEED_JOINT_NAMES,
      ),
      "velocity_limit": L0_V2_ACTION_VELOCITY_LIMIT,
      "command_name": "motion",
      "body_names": motion_cmd.upper_body_height_body_names,
      "velocity_margin": 1.0,
      "excess_cap": 4.0,
      "recovery_only": True,
      "start_scale": STAGE_III_POLISH_CURRICULUM_START_SCALE,
      "end_scale": STAGE_III_SPEED_CURRICULUM_END_SCALE,
      "success_threshold": 0.85,
      "ema_alpha": 0.002,
      "warmup_steps": STAGE_III_POLISH_CURRICULUM_WARMUP_STEPS,
      "curriculum_state_name": "_soft_critical_joint_velocity_success_ema",
      "curriculum_start_step_name": STAGE_III_POLISH_CURRICULUM_START_STEP_NAME,
      "log_prefix": "critical_joint_velocity_overspeed",
    },
  )
  cfg.rewards["soft_critical_target_rate_overspeed"] = RewardTermCfg(
    func=mdp.penalty_action_target_rate_overspeed,
    weight=-0.08,
    params={
      "action_name": "joint_pos",
      "joint_names": STAGE_III_CRITICAL_SPEED_JOINT_NAMES,
      "velocity_limit": L0_V2_ACTION_VELOCITY_LIMIT,
      "command_name": "motion",
      "body_names": motion_cmd.upper_body_height_body_names,
      "velocity_margin": 1.0,
      "excess_cap": 2.0,
      "recovery_only": True,
      "start_scale": STAGE_III_POLISH_CURRICULUM_START_SCALE,
      "end_scale": STAGE_III_SPEED_CURRICULUM_END_SCALE,
      "success_threshold": 0.85,
      "ema_alpha": 0.002,
      "warmup_steps": STAGE_III_POLISH_CURRICULUM_WARMUP_STEPS,
      "curriculum_state_name": "_soft_critical_target_rate_success_ema",
      "curriculum_start_step_name": STAGE_III_POLISH_CURRICULUM_START_STEP_NAME,
      "log_prefix": "critical_target_rate_overspeed",
    },
  )


def _add_simple_getup_support_rewards(cfg: ManagerBasedRlEnvCfg) -> None:
  motion_cmd = cfg.commands["motion"]
  assert isinstance(motion_cmd, MotionStandingCommandCfg)
  motion_cmd.tracking_standing_weight = (0.2, 0.8)
  motion_cmd.tracking_standing_weight_initial = (0.5, 0.5)
  motion_cmd.tracking_curriculum_body_pos_threshold = 0.25
  motion_cmd.tracking_curriculum_anchor_pos_threshold = 0.4
  motion_cmd.tracking_curriculum_weight_step = 5.0e-6
  cfg.rewards.update({
    "reward_recovery_upper_body_height_progress": RewardTermCfg(
      func=mdp.reward_recovery_upper_body_height_progress,
      weight=8.0,
      params={
        "command_name": "motion",
        "body_names": motion_cmd.upper_body_height_body_names,
        "margin": 0.002,
        "scale": 0.06,
      },
    ),
    "reward_recovery_standing_success": RewardTermCfg(
      func=mdp.reward_recovery_standing_success,
      weight=6.0,
      params={
        "command_name": "motion",
        "body_names": motion_cmd.upper_body_height_body_names,
        "height_ratio_threshold": 0.8,
      },
    ),
  })


def _set_stage_iii_finetune_speed_polish_curriculum(
  cfg: ManagerBasedRlEnvCfg,
) -> None:
  for reward_name in (
    "soft_active_motor_overspeed",
    "soft_leg_motor_overspeed",
    "soft_shoulder_motor_overspeed",
    "soft_target_rate_overspeed",
    "soft_leg_target_rate_overspeed",
    "soft_shoulder_target_rate_overspeed",
  ):
    params = cfg.rewards[reward_name].params
    params["start_scale"] = STAGE_III_FINETUNE_SPEED_CURRICULUM_START_SCALE
    params["success_threshold"] = 0.85
    params["ema_alpha"] = 0.002
    params["warmup_steps"] = 0
    params["curriculum_start_step_name"] = (
      STAGE_III_FINETUNE_SPEED_CURRICULUM_START_STEP_NAME
    )


def _add_stage_iii_finetune_core_spike_rewards(
  cfg: ManagerBasedRlEnvCfg,
) -> None:
  motion_cmd = cfg.commands["motion"]
  assert isinstance(motion_cmd, MotionStandingCommandCfg)
  cfg.rewards["soft_critical_topk_joint_velocity_overspeed"] = RewardTermCfg(
    func=mdp.penalty_joint_velocity_overspeed_with_success_curriculum,
    weight=-1.8,
    params={
      "asset_cfg": SceneEntityCfg(
        "robot",
        joint_names=STAGE_III_CRITICAL_SPEED_JOINT_NAMES,
      ),
      "velocity_limit": L0_V2_ACTION_VELOCITY_LIMIT,
      "command_name": "motion",
      "body_names": motion_cmd.upper_body_height_body_names,
      "velocity_margin": 0.95,
      "excess_cap": 4.0,
      "aggregation": "topk_mean",
      "top_k": 2,
      "recovery_only": True,
      "start_scale": 0.7,
      "end_scale": 1.0,
      "success_threshold": 0.85,
      "ema_alpha": 0.002,
      "warmup_steps": 0,
      "curriculum_state_name": "_soft_critical_topk_velocity_success_ema",
      "curriculum_start_step_name": (
        STAGE_III_FINETUNE_CORE_SPIKE_CURRICULUM_START_STEP_NAME
      ),
      "log_prefix": "critical_topk_joint_velocity_overspeed",
    },
  )


def _add_stage_iii_finetune_global_spike_rewards(
  cfg: ManagerBasedRlEnvCfg,
) -> None:
  motion_cmd = cfg.commands["motion"]
  assert isinstance(motion_cmd, MotionStandingCommandCfg)
  motion_cmd.tracking_standing_weight = (0.2, 0.8)
  motion_cmd.tracking_standing_weight_initial = (0.2, 0.8)
  motion_cmd.tracking_curriculum_weight_step = 0.0
  cfg.rewards["soft_remaining_spike_max_velocity_overspeed"] = RewardTermCfg(
    func=mdp.penalty_joint_velocity_overspeed_with_success_curriculum,
    weight=-3.2,
    params={
      "asset_cfg": SceneEntityCfg(
        "robot",
        joint_names=STAGE_III_FINETUNE_GLOBAL_SPIKE_JOINT_NAMES,
      ),
      "velocity_limit": L0_V2_ACTION_VELOCITY_LIMIT,
      "command_name": "motion",
      "body_names": motion_cmd.upper_body_height_body_names,
      "velocity_margin": 0.9,
      "excess_cap": 4.0,
      "aggregation": "max",
      "recovery_only": True,
      "start_scale": 0.9,
      "end_scale": 1.0,
      "success_threshold": 0.85,
      "ema_alpha": 0.002,
      "warmup_steps": 0,
      "curriculum_state_name": "_soft_remaining_spike_velocity_success_ema",
      "curriculum_start_step_name": (
        STAGE_III_FINETUNE_GLOBAL_SPIKE_CURRICULUM_START_STEP_NAME
      ),
      "log_prefix": "remaining_spike_velocity_overspeed",
    },
  )
  cfg.rewards["soft_global_topk_joint_velocity_overspeed"] = RewardTermCfg(
    func=mdp.penalty_joint_velocity_overspeed_with_success_curriculum,
    weight=-2.4,
    params={
      "asset_cfg": SceneEntityCfg(
        "robot",
        joint_names=STAGE_III_FINETUNE_GLOBAL_SPIKE_JOINT_NAMES,
      ),
      "velocity_limit": L0_V2_ACTION_VELOCITY_LIMIT,
      "command_name": "motion",
      "body_names": motion_cmd.upper_body_height_body_names,
      "velocity_margin": 0.9,
      "excess_cap": 4.0,
      "aggregation": "topk_mean",
      "top_k": 3,
      "recovery_only": True,
      "start_scale": 0.85,
      "end_scale": 1.0,
      "success_threshold": 0.85,
      "ema_alpha": 0.002,
      "warmup_steps": 0,
      "curriculum_state_name": "_soft_global_topk_velocity_success_ema",
      "curriculum_start_step_name": (
        STAGE_III_FINETUNE_GLOBAL_SPIKE_CURRICULUM_START_STEP_NAME
      ),
      "log_prefix": "global_topk_joint_velocity_overspeed",
    },
  )
  cfg.rewards["soft_remaining_spike_target_jerk_overspeed"] = RewardTermCfg(
    func=mdp.penalty_action_target_jerk_overspeed,
    weight=-0.08,
    params={
      "action_name": "joint_pos",
      "joint_names": STAGE_III_FINETUNE_GLOBAL_SPIKE_JOINT_NAMES,
      "velocity_limit": L0_V2_ACTION_VELOCITY_LIMIT,
      "command_name": "motion",
      "body_names": motion_cmd.upper_body_height_body_names,
      "jerk_margin": 0.75,
      "excess_cap": 3.0,
      "aggregation": "topk_mean",
      "top_k": 3,
      "recovery_only": True,
      "start_scale": 0.85,
      "end_scale": 1.0,
      "success_threshold": 0.85,
      "ema_alpha": 0.002,
      "warmup_steps": 0,
      "curriculum_state_name": "_soft_remaining_spike_target_jerk_success_ema",
      "curriculum_start_step_name": (
        STAGE_III_FINETUNE_GLOBAL_SPIKE_CURRICULUM_START_STEP_NAME
      ),
      "log_prefix": "remaining_spike_target_jerk_overspeed",
    },
  )


def _add_stage_iii_finetune_velocity_polish_rewards(
  cfg: ManagerBasedRlEnvCfg,
) -> None:
  motion_cmd = cfg.commands["motion"]
  assert isinstance(motion_cmd, MotionStandingCommandCfg)
  motion_cmd.tracking_standing_weight = (0.2, 0.8)
  motion_cmd.tracking_standing_weight_initial = (0.2, 0.8)
  motion_cmd.tracking_curriculum_weight_step = 0.0

  cfg.rewards["soft_stage_iii_finetune_leg_max_velocity_overspeed"] = RewardTermCfg(
    func=mdp.penalty_joint_velocity_overspeed_with_success_curriculum,
    weight=-4.0,
    params={
      "asset_cfg": SceneEntityCfg(
        "robot",
        joint_names=STAGE_III_FINETUNE_LEG_POLISH_JOINT_NAMES,
      ),
      "velocity_limit": L0_V2_ACTION_VELOCITY_LIMIT,
      "command_name": "motion",
      "body_names": motion_cmd.upper_body_height_body_names,
      "velocity_margin": 0.85,
      "excess_cap": 4.0,
      "aggregation": "max",
      "recovery_only": True,
      "start_scale": 0.95,
      "end_scale": 1.0,
      "success_threshold": 0.85,
      "ema_alpha": 0.002,
      "warmup_steps": 0,
      "curriculum_state_name": "_stage_iii_finetune_leg_velocity_success_ema",
      "curriculum_start_step_name": (
        STAGE_III_FINETUNE_SPEED_CURRICULUM_START_STEP_NAME
      ),
      "log_prefix": "stage_iii_finetune_leg_velocity_overspeed",
    },
  )
  cfg.rewards["soft_stage_iii_finetune_leg_topk_velocity_overspeed"] = RewardTermCfg(
    func=mdp.penalty_joint_velocity_overspeed_with_success_curriculum,
    weight=-2.8,
    params={
      "asset_cfg": SceneEntityCfg(
        "robot",
        joint_names=STAGE_III_FINETUNE_LEG_POLISH_JOINT_NAMES,
      ),
      "velocity_limit": L0_V2_ACTION_VELOCITY_LIMIT,
      "command_name": "motion",
      "body_names": motion_cmd.upper_body_height_body_names,
      "velocity_margin": 0.9,
      "excess_cap": 4.0,
      "aggregation": "topk_mean",
      "top_k": 3,
      "recovery_only": True,
      "start_scale": 0.9,
      "end_scale": 1.0,
      "success_threshold": 0.85,
      "ema_alpha": 0.002,
      "warmup_steps": 0,
      "curriculum_state_name": "_stage_iii_finetune_leg_topk_velocity_success_ema",
      "curriculum_start_step_name": (
        STAGE_III_FINETUNE_SPEED_CURRICULUM_START_STEP_NAME
      ),
      "log_prefix": "stage_iii_finetune_leg_topk_velocity_overspeed",
    },
  )
  cfg.rewards["soft_stage_iii_finetune_arm_max_velocity_overspeed"] = RewardTermCfg(
    func=mdp.penalty_joint_velocity_overspeed_with_success_curriculum,
    weight=-5.0,
    params={
      "asset_cfg": SceneEntityCfg(
        "robot",
        joint_names=STAGE_III_FINETUNE_ARM_POLISH_JOINT_NAMES,
      ),
      "velocity_limit": L0_V2_ACTION_VELOCITY_LIMIT,
      "command_name": "motion",
      "body_names": motion_cmd.upper_body_height_body_names,
      "velocity_margin": 0.55,
      "excess_cap": 4.0,
      "aggregation": "max",
      "recovery_only": True,
      "start_scale": 0.8,
      "end_scale": 1.0,
      "success_threshold": 0.85,
      "ema_alpha": 0.002,
      "warmup_steps": 0,
      "curriculum_state_name": "_stage_iii_finetune_arm_velocity_success_ema",
      "curriculum_start_step_name": (
        STAGE_III_FINETUNE_SPEED_CURRICULUM_START_STEP_NAME
      ),
      "log_prefix": "stage_iii_finetune_arm_velocity_overspeed",
    },
  )
  cfg.rewards["soft_stage_iii_finetune_arm_topk_velocity_overspeed"] = RewardTermCfg(
    func=mdp.penalty_joint_velocity_overspeed_with_success_curriculum,
    weight=-3.6,
    params={
      "asset_cfg": SceneEntityCfg(
        "robot",
        joint_names=STAGE_III_FINETUNE_ARM_POLISH_JOINT_NAMES,
      ),
      "velocity_limit": L0_V2_ACTION_VELOCITY_LIMIT,
      "command_name": "motion",
      "body_names": motion_cmd.upper_body_height_body_names,
      "velocity_margin": 0.6,
      "excess_cap": 4.0,
      "aggregation": "topk_mean",
      "top_k": 3,
      "recovery_only": True,
      "start_scale": 0.75,
      "end_scale": 1.0,
      "success_threshold": 0.85,
      "ema_alpha": 0.002,
      "warmup_steps": 0,
      "curriculum_state_name": "_stage_iii_finetune_arm_topk_velocity_success_ema",
      "curriculum_start_step_name": (
        STAGE_III_FINETUNE_SPEED_CURRICULUM_START_STEP_NAME
      ),
      "log_prefix": "stage_iii_finetune_arm_topk_velocity_overspeed",
    },
  )
  cfg.rewards["soft_stage_iii_finetune_arm_target_jerk_overspeed"] = RewardTermCfg(
    func=mdp.penalty_action_target_jerk_overspeed,
    weight=-0.12,
    params={
      "action_name": "joint_pos",
      "joint_names": STAGE_III_FINETUNE_ARM_POLISH_JOINT_NAMES,
      "velocity_limit": L0_V2_ACTION_VELOCITY_LIMIT,
      "command_name": "motion",
      "body_names": motion_cmd.upper_body_height_body_names,
      "jerk_margin": 0.55,
      "excess_cap": 3.0,
      "aggregation": "topk_mean",
      "top_k": 3,
      "recovery_only": True,
      "start_scale": 0.75,
      "end_scale": 1.0,
      "success_threshold": 0.85,
      "ema_alpha": 0.002,
      "warmup_steps": 0,
      "curriculum_state_name": "_stage_iii_finetune_arm_target_jerk_success_ema",
      "curriculum_start_step_name": (
        STAGE_III_FINETUNE_SPEED_CURRICULUM_START_STEP_NAME
      ),
      "log_prefix": "stage_iii_finetune_arm_target_jerk_overspeed",
    },
  )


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
  enable_velocity_hard_constraint: bool = True,
) -> ManagerBasedRlEnvCfg:
  cfg = make_tracking_standing_env_cfg_l0_v2_stage_I()
  motion_cmd = _set_standing_command(cfg)
  _set_ee_body_termination(cfg)
  cfg = _apply_common_l0_v2_overrides(cfg, has_state_estimation, play)
  if enable_velocity_hard_constraint:
    _set_training_stage_velocity_hard_constraint(
      cfg,
      velocity_limit=STAGE_I_ACTION_VELOCITY_LIMIT,
    )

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
  _set_training_stage_velocity_hard_constraint(cfg)
  _add_simple_getup_support_rewards(cfg)
  _add_soft_motor_speed_penalty(cfg)

  if play:
    cfg.terminations.pop("tracking_failure", None)
    motion_cmd.tracking_standing_weight = (1.0, 0.0)
    motion_cmd.pose_range = {}
    motion_cmd.velocity_range = {}
    motion_cmd.sampling_mode = "start"

  return cfg


def l0_v2_flat_tracking_standing_env_cfg_stage_II_sequential(
  has_state_estimation: bool = True,
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Stage-II variant that trains recovery episodes to hand off into tracking."""
  cfg = l0_v2_flat_tracking_standing_env_cfg_stage_II(
    has_state_estimation=has_state_estimation,
    play=play,
  )
  if play:
    return cfg

  motion_cmd = cfg.commands["motion"]
  assert isinstance(motion_cmd, MotionStandingCommandCfg)
  motion_cmd.tracking_standing_weight = (0.5, 0.5)
  motion_cmd.tracking_standing_weight_initial = None
  motion_cmd.tracking_curriculum_body_pos_threshold = None
  motion_cmd.tracking_curriculum_anchor_pos_threshold = None
  motion_cmd.sequential_handoff_enabled = True
  motion_cmd.sequential_handoff_height_ratio_threshold = 0.8
  motion_cmd.sequential_handoff_stable_steps = 25
  motion_cmd.sequential_handoff_reset_time_steps = True
  _set_training_stage_velocity_hard_constraint(
    cfg,
    velocity_limit=STAGE_I_ACTION_VELOCITY_LIMIT,
  )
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
  _set_training_stage_velocity_hard_constraint(cfg)
  _remove_actor_anchor_pos_and_lin_vel(cfg, play)
  _add_simple_getup_support_rewards(cfg)
  _add_stage_iii_speed_refinement_rewards(cfg)
  _set_stage_iii_finetune_speed_polish_curriculum(cfg)
  _add_stage_iii_finetune_core_spike_rewards(cfg)
  _add_stage_iii_finetune_global_spike_rewards(cfg)
  _add_stage_iii_finetune_velocity_polish_rewards(cfg)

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
