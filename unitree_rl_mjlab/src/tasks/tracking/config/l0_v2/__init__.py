import math
from dataclasses import replace

from mjlab.envs.mdp import dr
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.registry import register_mjlab_task
from src.tasks.tracking.rl import MotionDistillRunner, MotionTrackingOnPolicyRunner

from .env_cfgs import *
from .env_cfgs import (
  _add_l0_v2_right_swing_foot_contact_penalty,
  _add_l0_v2_right_swing_foot_height_reward,
  _add_l0_v2_squat_base_height_reward,
)
from .rl_cfg import l0_v2_tracking_ppo_runner_cfg


_L0_V2_MIMIC_WO_ESTIMATION_LEG_ACTUATOR_IDS = [0, 1, 2, 3, 4, 5]
_L0_V2_MIMIC_WO_ESTIMATION_LEG_PD_GAIN_RANGE = (0.8, 1.2)
_L0_V2_MIMIC_WO_ESTIMATION_LEG_TN_TORQUE_SCALE_RANGE = (0.8, 1.0)
_L0_V2_MIMIC_WO_ESTIMATION_LEG_TN_SPEED_SCALE_RANGE = (0.8, 1.0)
_L0_V2_MIMIC_WO_ESTIMATION_BASE_COM_RANGE = (-0.05, 0.025)
_L0_V2_MIMIC_WO_ESTIMATION_BASE_MASS_SCALE_RANGE = (0.8, 1.2)
_L0_V2_MIMIC_WO_ESTIMATION_BASE_MASS_ALPHA_RANGE = tuple(
  0.5 * math.log(scale)
  for scale in _L0_V2_MIMIC_WO_ESTIMATION_BASE_MASS_SCALE_RANGE
)
_L0_V2_MIMIC_WO_ESTIMATION_LEG_JOINT_FRICTION_RANGE = (0.01, 0.3)
_L0_V2_MIMIC_WO_ESTIMATION_LEG_ARMATURE_RANGE = (0.8, 1.2)
_L0_V2_MIMIC_WO_ESTIMATION_STANCE_FOOT_XY_VEL_WEIGHT = -0.05
_L0_V2_MIMIC_WO_ESTIMATION_STANCE_FOOT_REF_VEL_THRESHOLD = 0.05
_L0_V2_MIMIC_WO_ESTIMATION_STANCE_FOOT_ROBOT_VEL_DEADBAND = 0.08
_L0_V2_MIMIC_WO_ESTIMATION_STANCE_FOOT_BIG_STEP_VEL_THRESHOLD = 0.35


def _apply_l0_v2_mimic_wo_estimation_leg_tn_randomization(cfg):
  robot_cfg = cfg.scene.entities["robot"]
  articulation = robot_cfg.articulation
  actuators = list(articulation.actuators)
  for actuator_id in _L0_V2_MIMIC_WO_ESTIMATION_LEG_ACTUATOR_IDS:
    actuator = actuators[actuator_id]
    actuators[actuator_id] = replace(
      actuator,
      base_cfg=replace(
        actuator.base_cfg,
        tn_torque_scale_range=_L0_V2_MIMIC_WO_ESTIMATION_LEG_TN_TORQUE_SCALE_RANGE,
        tn_speed_scale_range=_L0_V2_MIMIC_WO_ESTIMATION_LEG_TN_SPEED_SCALE_RANGE,
      ),
    )
  cfg.scene.entities["robot"] = replace(
    robot_cfg,
    articulation=replace(articulation, actuators=tuple(actuators)),
  )


L0_V2_MIMIC_WO_ESTIMATION_ENV_CFG = l0_v2_flat_pure_mimic_env_cfg(
  has_state_estimation=False,
  enable_sim2real_robustness=True,
)
# LieDown ablation: the COM-to-feet support penalty conflicts with intentionally
# moving the center of mass outside the standing support region.关闭com惩罚
L0_V2_MIMIC_WO_ESTIMATION_ENV_CFG.rewards.pop(
  "penalty_com_to_foot_center_line_distance",
  None,
)
_add_l0_v2_right_swing_foot_contact_penalty(
  L0_V2_MIMIC_WO_ESTIMATION_ENV_CFG
)
_add_l0_v2_right_swing_foot_height_reward(
  L0_V2_MIMIC_WO_ESTIMATION_ENV_CFG
)
_add_l0_v2_squat_base_height_reward(
  L0_V2_MIMIC_WO_ESTIMATION_ENV_CFG
)
L0_V2_MIMIC_WO_ESTIMATION_ENV_CFG.commands[
  "motion"
].right_swing_phase_sampling_ratio = L0_V2_RIGHT_SWING_PHASE_SAMPLING_RATIO
L0_V2_MIMIC_WO_ESTIMATION_ENV_CFG.commands[
  "motion"
].right_swing_phase_sampling_reduced_ratio = (
  L0_V2_RIGHT_SWING_PHASE_SAMPLING_REDUCED_RATIO
)
_apply_l0_v2_mimic_wo_estimation_leg_tn_randomization(
  L0_V2_MIMIC_WO_ESTIMATION_ENV_CFG
)
L0_V2_MIMIC_WO_ESTIMATION_ENV_CFG.events["base_com"].params["ranges"][
  0
] = _L0_V2_MIMIC_WO_ESTIMATION_BASE_COM_RANGE
L0_V2_MIMIC_WO_ESTIMATION_ENV_CFG.events["base_mass"] = EventTermCfg(
  func=dr.pseudo_inertia,
  mode="startup",
  params={
    "asset_cfg": SceneEntityCfg("robot", body_names=(ANCHOR_BODY_NAME,)),
    "alpha_range": _L0_V2_MIMIC_WO_ESTIMATION_BASE_MASS_ALPHA_RANGE,
  },
)
L0_V2_MIMIC_WO_ESTIMATION_ENV_CFG.events["push_robot"].params[
  "velocity_range"
]["x"] = (-1.0, 0.5)
L0_V2_MIMIC_WO_ESTIMATION_ENV_CFG.events["push_robot"].params[
  "velocity_range"
]["z"] = (-0.4, 0.2)
L0_V2_MIMIC_WO_ESTIMATION_ENV_CFG.events["push_robot"].params[
  "velocity_range"
]["pitch"] = (-1.04, 0.52)
_L0_V2_MIMIC_WO_ESTIMATION_LEG_ACTUATOR_CFG = SceneEntityCfg(
  "robot",
  actuator_ids=_L0_V2_MIMIC_WO_ESTIMATION_LEG_ACTUATOR_IDS,
)
_L0_V2_MIMIC_WO_ESTIMATION_LEG_JOINT_CFG = SceneEntityCfg(
  "robot",
  joint_names=(
    ".*_hip_pitch_joint",
    ".*_hip_roll_joint",
    ".*_hip_yaw_joint",
    ".*_knee_joint",
    ".*_ankle_pitch_joint",
    ".*_ankle_roll_joint",
  ),
)
L0_V2_MIMIC_WO_ESTIMATION_ENV_CFG.events["actuator_pd_gains_leg"] = EventTermCfg(
  func=dr.pd_gains,
  mode="reset",
  params={
    "asset_cfg": _L0_V2_MIMIC_WO_ESTIMATION_LEG_ACTUATOR_CFG,
    "kp_range": _L0_V2_MIMIC_WO_ESTIMATION_LEG_PD_GAIN_RANGE,
    "kd_range": _L0_V2_MIMIC_WO_ESTIMATION_LEG_PD_GAIN_RANGE,
    "operation": "scale",
  },
)
L0_V2_MIMIC_WO_ESTIMATION_ENV_CFG.events["actuator_delay_leg"] = EventTermCfg(
  func=dr.sync_actuator_delays,
  mode="reset",
  params={
    "asset_cfg": _L0_V2_MIMIC_WO_ESTIMATION_LEG_ACTUATOR_CFG,
    "lag_range": (0, 8),
  },
)
L0_V2_MIMIC_WO_ESTIMATION_ENV_CFG.events["encoder_bias_leg"] = EventTermCfg(
  func=dr.encoder_bias,
  mode="reset",
  params={
    "asset_cfg": _L0_V2_MIMIC_WO_ESTIMATION_LEG_JOINT_CFG,
    "bias_range": (-0.05, 0.05),
  },
)
L0_V2_MIMIC_WO_ESTIMATION_ENV_CFG.events["joint_friction_leg"] = EventTermCfg(
  func=dr.joint_friction,
  mode="reset",
  params={
    "asset_cfg": _L0_V2_MIMIC_WO_ESTIMATION_LEG_JOINT_CFG,
    "ranges": _L0_V2_MIMIC_WO_ESTIMATION_LEG_JOINT_FRICTION_RANGE,
    "operation": "abs",
  },
)
L0_V2_MIMIC_WO_ESTIMATION_ENV_CFG.events["joint_armature_leg"] = EventTermCfg(
  func=dr.joint_armature,
  mode="reset",
  params={
    "asset_cfg": _L0_V2_MIMIC_WO_ESTIMATION_LEG_JOINT_CFG,
    "ranges": _L0_V2_MIMIC_WO_ESTIMATION_LEG_ARMATURE_RANGE,
    "operation": "scale",
  },
)
L0_V2_MIMIC_WO_ESTIMATION_PLAY_ENV_CFG = l0_v2_flat_pure_mimic_env_cfg(
  has_state_estimation=False,
  play=True,
  enable_sim2real_robustness=True,
)
#播放设置关闭com惩罚
L0_V2_MIMIC_WO_ESTIMATION_PLAY_ENV_CFG.rewards.pop(
  "penalty_com_to_foot_center_line_distance",
  None,
)
_add_l0_v2_right_swing_foot_contact_penalty(
  L0_V2_MIMIC_WO_ESTIMATION_PLAY_ENV_CFG
)
_add_l0_v2_right_swing_foot_height_reward(
  L0_V2_MIMIC_WO_ESTIMATION_PLAY_ENV_CFG
)
_add_l0_v2_squat_base_height_reward(
  L0_V2_MIMIC_WO_ESTIMATION_PLAY_ENV_CFG
)


# Canonical L0_V2 task set (see docs/adr/0002-canonical-l0-v2-task-set.md).
# Two mimic tasks, three stages each in a full and a wo_estimation actor variant,
# plus the Stage III distillation task and a checkpoint/debug entry.
for task_id, env_cfg, play_env_cfg, runner_cls in (
  (
    "L0_V2_mimic",
    l0_v2_flat_pure_mimic_env_cfg(),
    l0_v2_flat_pure_mimic_env_cfg(play=True),
    MotionTrackingOnPolicyRunner,
  ),
  (
    "L0_V2_mimic_wo_estimation",
    L0_V2_MIMIC_WO_ESTIMATION_ENV_CFG,
    L0_V2_MIMIC_WO_ESTIMATION_PLAY_ENV_CFG,
    MotionTrackingOnPolicyRunner,
  ),
  (
    "L0_V2-Stage-I",
    l0_v2_flat_tracking_standing_env_cfg_stage_I(),
    l0_v2_flat_tracking_standing_env_cfg_stage_I(play=True),
    MotionTrackingOnPolicyRunner,
  ),
  (
    "L0_V2-Stage-I-wo_estimation",
    l0_v2_flat_tracking_standing_env_cfg_stage_I(has_state_estimation=False),
    l0_v2_flat_tracking_standing_env_cfg_stage_I(
      has_state_estimation=False,
      play=True,
    ),
    MotionTrackingOnPolicyRunner,
  ),
  (
    "L0_V2-Stage-II",
    l0_v2_flat_tracking_standing_env_cfg_stage_II_canonical(),
    l0_v2_flat_tracking_standing_env_cfg_stage_II_canonical(play=True),
    MotionTrackingOnPolicyRunner,
  ),
  (
    "L0_V2-Stage-II-wo_estimation",
    l0_v2_flat_tracking_standing_env_cfg_stage_II_canonical(
      has_state_estimation=False,
    ),
    l0_v2_flat_tracking_standing_env_cfg_stage_II_canonical(
      has_state_estimation=False,
      play=True,
    ),
    MotionTrackingOnPolicyRunner,
  ),
  (
    "L0_V2-Stage-III",
    l0_v2_flat_tracking_standing_env_cfg_stage_III_stabilize(),
    l0_v2_flat_tracking_standing_env_cfg_stage_III_stabilize(play=True),
    MotionTrackingOnPolicyRunner,
  ),
  (
    "L0_V2-Stage-III-wo_estimation",
    l0_v2_flat_tracking_standing_env_cfg_stage_III_stabilize(
      has_state_estimation=False,
    ),
    l0_v2_flat_tracking_standing_env_cfg_stage_III_stabilize(
      has_state_estimation=False,
      play=True,
    ),
    MotionTrackingOnPolicyRunner,
  ),
  (
    "L0_V2-Stage-III-Distill",
    l0_v2_flat_tracking_standing_env_cfg_stage_III_distill(),
    l0_v2_flat_tracking_standing_env_cfg_stage_III_distill(play=True),
    MotionDistillRunner,
  ),
  (
    "L0_V2-Checkpoint",
    l0_v2_flat_tracking_standing_env_cfg_stage_I(
      has_state_estimation=False,
      enable_velocity_hard_constraint=False,
      enable_sim2real_robustness=False,
    ),
    l0_v2_flat_tracking_standing_env_cfg_stage_I(
      has_state_estimation=False,
      play=True,
      enable_velocity_hard_constraint=False,
      enable_sim2real_robustness=False,
    ),
    MotionTrackingOnPolicyRunner,
  ),
):
  register_mjlab_task(
    task_id=task_id,
    env_cfg=env_cfg,
    play_env_cfg=play_env_cfg,
    rl_cfg=l0_v2_tracking_ppo_runner_cfg(),
    runner_cls=runner_cls,
  )
