from mjlab.tasks.registry import register_mjlab_task
from src.tasks.tracking.rl import MotionDistillRunner, MotionTrackingOnPolicyRunner

from .env_cfgs import *
from .rl_cfg import l0_v2_tracking_ppo_runner_cfg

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
    l0_v2_flat_pure_mimic_env_cfg(
      has_state_estimation=False,
      enable_sim2real_robustness=True,
    ),
    l0_v2_flat_pure_mimic_env_cfg(
      has_state_estimation=False,
      play=True,
      enable_sim2real_robustness=True,
    ),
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
