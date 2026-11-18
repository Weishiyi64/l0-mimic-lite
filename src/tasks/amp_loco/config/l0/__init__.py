from mjlab.tasks.registry import register_mjlab_task
from src.tasks.amp_loco.rl import AMPOnPolicyRunner

from .env_cfgs import (
  l0_amp_flat_env_cfg,
  l0_amp_flat_gap_env_cfg,
  l0_amp_rough_env_cfg,
)
from .rl_cfg import l0_amp_ppo_runner_cfg, l0_flat_amp_gap_runner_cfg, l0_flat_amp_runner_cfg

register_mjlab_task(
  task_id="Luvbotic-L0-AMP-Rough",
  env_cfg=l0_amp_rough_env_cfg(),
  play_env_cfg=l0_amp_rough_env_cfg(play=True),
  rl_cfg=l0_amp_ppo_runner_cfg(),
  runner_cls=AMPOnPolicyRunner,
)

register_mjlab_task(
  task_id="l0_flat_amp",
  env_cfg=l0_amp_flat_env_cfg(),
  play_env_cfg=l0_amp_flat_env_cfg(play=True),
  rl_cfg=l0_flat_amp_runner_cfg(),
  runner_cls=AMPOnPolicyRunner,
)

register_mjlab_task(
  task_id="l0_flat_amp_gap2x",
  env_cfg=l0_amp_flat_gap_env_cfg(),
  play_env_cfg=l0_amp_flat_gap_env_cfg(play=True),
  rl_cfg=l0_flat_amp_gap_runner_cfg(),
  runner_cls=AMPOnPolicyRunner,
)
