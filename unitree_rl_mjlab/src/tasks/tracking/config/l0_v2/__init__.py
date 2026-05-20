from mjlab.tasks.registry import register_mjlab_task
from src.tasks.tracking.rl import MotionDistillRunner, MotionTrackingOnPolicyRunner

from .env_cfgs import *
from .rl_cfg import l0_v2_tracking_ppo_runner_cfg

register_mjlab_task(
  task_id="L0_V2-Tracking",
  env_cfg=l0_v2_flat_tracking_env_cfg(),
  play_env_cfg=l0_v2_flat_tracking_env_cfg(play=True),
  rl_cfg=l0_v2_tracking_ppo_runner_cfg(),
  runner_cls=MotionTrackingOnPolicyRunner,
)

register_mjlab_task(
  task_id="L0_V2-Tracking-No-State-Estimation",
  env_cfg=l0_v2_flat_tracking_env_cfg(has_state_estimation=False),
  play_env_cfg=l0_v2_flat_tracking_env_cfg(has_state_estimation=False, play=True),
  rl_cfg=l0_v2_tracking_ppo_runner_cfg(),
  runner_cls=MotionTrackingOnPolicyRunner,
)

register_mjlab_task(
  task_id="L0_V2-Tracking-Standing",
  env_cfg=l0_v2_flat_tracking_standing_env_cfg(),
  play_env_cfg=l0_v2_flat_tracking_standing_env_cfg(play=True),
  rl_cfg=l0_v2_tracking_ppo_runner_cfg(),
  runner_cls=MotionTrackingOnPolicyRunner,
)

register_mjlab_task(
  task_id="L0_V2-Stage-I",
  env_cfg=l0_v2_flat_tracking_standing_env_cfg_stage_I(),
  play_env_cfg=l0_v2_flat_tracking_standing_env_cfg_stage_I(play=True),
  rl_cfg=l0_v2_tracking_ppo_runner_cfg(),
  runner_cls=MotionTrackingOnPolicyRunner,
)

register_mjlab_task(
  task_id="L0_V2-Stage-I-wo_estimation",
  env_cfg=l0_v2_flat_tracking_standing_env_cfg_stage_I(
    has_state_estimation=False,
  ),
  play_env_cfg=l0_v2_flat_tracking_standing_env_cfg_stage_I(
    has_state_estimation=False,
    play=True,
  ),
  rl_cfg=l0_v2_tracking_ppo_runner_cfg(),
  runner_cls=MotionTrackingOnPolicyRunner,
)

register_mjlab_task(
  task_id="L0_V2-Stage-II",
  env_cfg=l0_v2_flat_tracking_standing_env_cfg_stage_II(),
  play_env_cfg=l0_v2_flat_tracking_standing_env_cfg_stage_II(play=True),
  rl_cfg=l0_v2_tracking_ppo_runner_cfg(),
  runner_cls=MotionTrackingOnPolicyRunner,
)

register_mjlab_task(
  task_id="L0_V2-Stage-II-wo_estimation",
  env_cfg=l0_v2_flat_tracking_standing_env_cfg_stage_II(
    has_state_estimation=False,
  ),
  play_env_cfg=l0_v2_flat_tracking_standing_env_cfg_stage_II(
    has_state_estimation=False,
    play=True,
  ),
  rl_cfg=l0_v2_tracking_ppo_runner_cfg(),
  runner_cls=MotionTrackingOnPolicyRunner,
)

register_mjlab_task(
  task_id="L0_V2-Stage-III",
  env_cfg=l0_v2_flat_tracking_standing_env_cfg_stage_III(),
  play_env_cfg=l0_v2_flat_tracking_standing_env_cfg_stage_III(play=True),
  rl_cfg=l0_v2_tracking_ppo_runner_cfg(),
  runner_cls=MotionTrackingOnPolicyRunner,
)

register_mjlab_task(
  task_id="L0_V2-Stage-III-NoAnchorPosLinVelActor",
  env_cfg=l0_v2_flat_tracking_standing_env_cfg_stage_III_novel_actor(),
  play_env_cfg=l0_v2_flat_tracking_standing_env_cfg_stage_III_novel_actor(play=True),
  rl_cfg=l0_v2_tracking_ppo_runner_cfg(),
  runner_cls=MotionTrackingOnPolicyRunner,
)

register_mjlab_task(
  task_id="L0_V2-Stage-III-wo_estimation",
  env_cfg=l0_v2_flat_tracking_standing_env_cfg_stage_III_wo_estimation(),
  play_env_cfg=l0_v2_flat_tracking_standing_env_cfg_stage_III_wo_estimation(
    play=True,
  ),
  rl_cfg=l0_v2_tracking_ppo_runner_cfg(),
  runner_cls=MotionTrackingOnPolicyRunner,
)

register_mjlab_task(
  task_id="L0_V2-Stage-III-Distill",
  env_cfg=l0_v2_flat_tracking_standing_env_cfg_stage_III_distill(),
  play_env_cfg=l0_v2_flat_tracking_standing_env_cfg_stage_III_distill(play=True),
  rl_cfg=l0_v2_tracking_ppo_runner_cfg(),
  runner_cls=MotionDistillRunner,
)

register_mjlab_task(
  task_id="L0_V2-Checkpoint",
  env_cfg=l0_v2_flat_tracking_standing_env_cfg_stage_I(
    has_state_estimation=False,
    enable_velocity_hard_constraint=False,
  ),
  play_env_cfg=l0_v2_flat_tracking_standing_env_cfg_stage_I(
    has_state_estimation=False,
    play=True,
    enable_velocity_hard_constraint=False,
  ),
  rl_cfg=l0_v2_tracking_ppo_runner_cfg(),
  runner_cls=MotionTrackingOnPolicyRunner,
)
