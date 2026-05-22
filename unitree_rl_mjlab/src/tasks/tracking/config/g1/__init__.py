from mjlab.tasks.registry import register_mjlab_task
from src.tasks.tracking.rl import MotionTrackingOnPolicyRunner

from .env_cfgs import *
from .rl_cfg import unitree_g1_tracking_ppo_runner_cfg

for task_id, env_cfg, play_env_cfg in (
  (
    "Unitree-G1-Tracking",
    unitree_g1_flat_tracking_env_cfg(),
    unitree_g1_flat_tracking_env_cfg(play=True),
  ),
  (
    "Unitree-G1-Tracking-No-State-Estimation",
    unitree_g1_flat_tracking_env_cfg(has_state_estimation=False),
    unitree_g1_flat_tracking_env_cfg(has_state_estimation=False, play=True),
  ),
  (
    "Unitree-G1-Tracking-Standing",
    unitree_g1_flat_tracking_standing_env_cfg(),
    unitree_g1_flat_tracking_standing_env_cfg(play=True),
  ),
  (
    "Unitree-G1-1307-Stage-I",
    unitree_g1_flat_tracking_standing_env_cfg_1307_stage_I(),
    unitree_g1_flat_tracking_standing_env_cfg_1307_stage_I(play=True),
  ),
  (
    "Unitree-G1-1307-Stage-II",
    unitree_g1_flat_tracking_standing_env_cfg_1307_stage_II(),
    unitree_g1_flat_tracking_standing_env_cfg_1307_stage_II(play=True),
  ),
  (
    "Unitree-G1-1307-Stage-III",
    unitree_g1_flat_tracking_standing_env_cfg_1307_stage_III(),
    unitree_g1_flat_tracking_standing_env_cfg_1307_stage_III(play=True),
  ),
  (
    "Unitree-G1-1307-Checkpoint",
    unitree_g1_flat_tracking_standing_env_cfg_1307_stage_I(
      has_state_estimation=False,
    ),
    unitree_g1_flat_tracking_standing_env_cfg_1307_stage_I(
      has_state_estimation=False,
      play=True,
    ),
  ),
):
  register_mjlab_task(
    task_id=task_id,
    env_cfg=env_cfg,
    play_env_cfg=play_env_cfg,
    rl_cfg=unitree_g1_tracking_ppo_runner_cfg(),
    runner_cls=MotionTrackingOnPolicyRunner,
  )
