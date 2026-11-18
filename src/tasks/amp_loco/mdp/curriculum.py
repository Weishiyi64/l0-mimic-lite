"""LeggedLab-parity curriculum terms (mjlab-native).

Two families, both gated on the locomotion tracking reward:
  - ``modify_penalty_weight_through_tracking_reward``: slowly grow a penalty's
    magnitude once tracking is good (down to ``weight_min``).
  - ``modify_command_{lin_vel_x,ang_vel_z}_range``: slowly widen the velocity
    command ranges once tracking is good (up to the configured bounds).
  - ``modify_reward_std_through_tracking_reward``: slowly tighten a tracking
    reward's exponential std once tracking is good.

mjlab's RewardManager reads ``term_cfg.weight`` live every step and exposes
``_episode_sums`` / ``get_term_cfg``; the command ranges live on the command
term cfg and are re-read by ``UniformVelocityCommand`` on each resample.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def _tracking_is_good(
  env: ManagerBasedRlEnv,
  env_ids: Sequence[int] | slice,
  tracking_term_name: str,
  episode_sums_threshold: float,
) -> bool:
  rm = env.reward_manager
  tracking_cfg = rm.get_term_cfg(tracking_term_name)
  mean_track = torch.mean(rm._episode_sums[tracking_term_name][env_ids]) / env.max_episode_length_s
  return bool(mean_track > episode_sums_threshold * tracking_cfg.weight)


def modify_penalty_weight_through_tracking_reward(
  env: ManagerBasedRlEnv,
  env_ids: Sequence[int] | slice,
  penalty_term_name: str,
  tracking_term_name: str,
  episode_sums_threshold: float = 0.8,
  soft_curriculum_degree: float = 0.0000025,
  weight_min: float = -1.0,
) -> float:
  """Grow a penalty weight's magnitude (toward ``weight_min``) when tracking is good.

  Geometric approach matching LeggedLab: each qualifying step closes a fixed
  *fraction* ``soft_curriculum_degree`` of the remaining gap to ``weight_min``,
  i.e. ``w <- w - (w - weight_min) * degree`` clipped to ``[weight_min, 0]``.
  (Not a fixed absolute decrement — that would ramp large-gap penalties like
  ``flat_orientation_l2`` orders of magnitude too slowly.)
  """
  rm = env.reward_manager
  if _tracking_is_good(env, env_ids, tracking_term_name, episode_sums_threshold):
    penalty_cfg = rm.get_term_cfg(penalty_term_name)
    weight = penalty_cfg.weight
    new_weight = weight_min - (weight_min - weight) * (1.0 - soft_curriculum_degree)
    penalty_cfg.weight = float(np.clip(new_weight, weight_min, 0.0))
  return rm.get_term_cfg(penalty_term_name).weight


def modify_reward_std_through_tracking_reward(
  env: ManagerBasedRlEnv,
  env_ids: Sequence[int] | slice,
  reward_term_name: str,
  tracking_term_name: str,
  episode_sums_threshold: float = 0.85,
  step: float = 0.005,
  std_min: float = 0.25,
  std_slow_step_scale: float = 0.5,
  std_slow_min: float | None = None,
) -> float:
  """Reduce a reward term's ``std`` and optional ``std_slow`` when tracking is good."""
  rm = env.reward_manager
  reward_cfg = rm.get_term_cfg(reward_term_name)
  if _tracking_is_good(env, env_ids, tracking_term_name, episode_sums_threshold):
    std = float(reward_cfg.params["std"])
    reward_cfg.params["std"] = float(np.clip(std - step, std_min, std))
    if "std_slow" in reward_cfg.params and reward_cfg.params["std_slow"] is not None:
      slow_min = std_min if std_slow_min is None else std_slow_min
      std_slow = float(reward_cfg.params["std_slow"])
      reward_cfg.params["std_slow"] = float(
        np.clip(std_slow - step * std_slow_step_scale, slow_min, std_slow)
      )
  return float(reward_cfg.params["std"])


def modify_command_lin_vel_x_range(
  env: ManagerBasedRlEnv,
  env_ids: Sequence[int] | slice,
  tracking_term_name: str,
  command_name: str = "twist",
  episode_sums_threshold: float = 0.80,
  step: float = 0.05,
  max_neg: float = -0.0,
  max_pos: float = 1.2,
) -> float:
  """Widen lin_vel_x command range once tracking is good; returns the upper bound."""
  ranges = env.command_manager.get_term(command_name).cfg.ranges
  if _tracking_is_good(env, env_ids, tracking_term_name, episode_sums_threshold):
    lo, hi = ranges.lin_vel_x
    ranges.lin_vel_x = (
      float(np.clip(lo - step, max_neg, 0.0)),
      float(np.clip(hi + step, 0.0, max_pos)),
    )
  return ranges.lin_vel_x[1]


def modify_command_ang_vel_z_range(
  env: ManagerBasedRlEnv,
  env_ids: Sequence[int] | slice,
  tracking_term_name: str,
  command_name: str = "twist",
  episode_sums_threshold: float = 0.85,
  step: float = 0.05,
  max_neg: float = -3.14,
  max_pos: float = 3.14,
) -> float:
  """Widen ang_vel_z command range once tracking is good; returns the upper bound."""
  ranges = env.command_manager.get_term(command_name).cfg.ranges
  if _tracking_is_good(env, env_ids, tracking_term_name, episode_sums_threshold):
    lo, hi = ranges.ang_vel_z
    ranges.ang_vel_z = (
      float(np.clip(lo - step, max_neg, 0.0)),
      float(np.clip(hi + step, 0.0, max_pos)),
    )
  return ranges.ang_vel_z[1]
