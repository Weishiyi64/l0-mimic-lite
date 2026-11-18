"""Left-right symmetry data augmentation for L0 (mjlab-native port of LeggedLab).

mjlab actor obs frame layout (matches LeggedLab offsets):
  base_ang_vel(3) | projected_gravity(3) | command(3)
  | joint_pos(12) | joint_vel(12) | actions(12)   = 45
critic frame = actor(45) + base_lin_vel(3) + feet_contact(2)            = 50
Both groups use history_length frames concatenated time-major.

Mirror rule: swap each (left_X, right_X) joint pair, negating hip_roll / hip_yaw
/ ankle_roll. Joint pairs are found by name, so the joint ordering does not
matter. Used by AMPPPO for data augmentation + mirror loss.
"""

from __future__ import annotations

import torch

_NUM_JOINTS = 12
_ACTOR_FRAME_DIM = 3 + 3 + 3 + _NUM_JOINTS * 3  # = 45
_CRITIC_EXTRA_DIM = 3 + 2  # base_lin_vel + feet_contact
_FLIP_KEYWORDS = ("hip_roll", "hip_yaw", "ankle_roll")


def _build_symmetry_indices(joint_names, device):
  left_idx, right_idx, signs = [], [], []
  for i, name in enumerate(joint_names):
    if name.startswith("left_"):
      right_name = "right_" + name[len("left_"):]
      j = joint_names.index(right_name)
      sign = -1.0 if any(kw in name for kw in _FLIP_KEYWORDS) else 1.0
      left_idx.append(i)
      right_idx.append(j)
      signs.append(sign)
  return (
    torch.tensor(left_idx, dtype=torch.long, device=device),
    torch.tensor(right_idx, dtype=torch.long, device=device),
    torch.tensor(signs, dtype=torch.float32, device=device),
  )


def _get_symmetry_indices(env):
  unwrapped = getattr(env, "unwrapped", env)
  if not hasattr(unwrapped, "_l0_sym_indices"):
    joint_names = tuple(unwrapped.scene["robot"].joint_names)
    unwrapped._l0_sym_indices = _build_symmetry_indices(joint_names, unwrapped.device)
  return unwrapped._l0_sym_indices


def _mirror_joints(joints, left_idx, right_idx, signs):
  o = joints.clone()
  o[..., left_idx] = joints[..., right_idx] * signs
  o[..., right_idx] = joints[..., left_idx] * signs
  return o


def _mirror_actor_frame(frame, left_idx, right_idx, signs):
  o = frame.clone()
  # base_ang_vel: negate wx(0), wz(2)
  o[:, [0, 2]] *= -1.0
  # projected_gravity: negate gy(4)
  o[:, 4] *= -1.0
  # command [vx, vy, wz]: negate vy(7), wz(8)
  o[:, [7, 8]] *= -1.0
  # joint_pos / joint_vel / action blocks of 12
  for start in (9, 9 + _NUM_JOINTS, 9 + 2 * _NUM_JOINTS):
    block = frame[:, start:start + _NUM_JOINTS]
    o[:, start:start + _NUM_JOINTS] = _mirror_joints(block, left_idx, right_idx, signs)
  return o


def _mirror_critic_frame(frame, left_idx, right_idx, signs):
  o = frame.clone()
  o[:, :_ACTOR_FRAME_DIM] = _mirror_actor_frame(
    frame[:, :_ACTOR_FRAME_DIM], left_idx, right_idx, signs
  )
  # base_lin_vel: negate vy
  o[:, _ACTOR_FRAME_DIM + 1] *= -1.0
  # feet_contact: swap L <-> R
  fc = _ACTOR_FRAME_DIM + 3
  left_fc = frame[:, fc].clone()
  right_fc = frame[:, fc + 1].clone()
  o[:, fc] = right_fc
  o[:, fc + 1] = left_fc
  return o


def _history_length(env, group: str, default: int = 5) -> int:
  unwrapped = getattr(env, "unwrapped", env)
  try:
    return int(unwrapped.cfg.observations[group].history_length)
  except Exception:
    return default


def l0_data_augmentation(env, obs=None, actions=None, obs_type="policy"):
  """Return [original; mirrored] concatenated along the batch dim."""
  left_idx, right_idx, signs = _get_symmetry_indices(env)
  aug_obs = None
  aug_action = None

  if obs is not None:
    if obs_type == "policy":
      frame_dim = _ACTOR_FRAME_DIM
      group = "actor"
      mirror_fn = _mirror_actor_frame
    else:
      frame_dim = _ACTOR_FRAME_DIM + _CRITIC_EXTRA_DIM
      group = "critic"
      mirror_fn = _mirror_critic_frame
    history_len = _history_length(env, group)

    mirrored_frames = []
    for i in range(history_len):
      start = i * frame_dim
      mirrored_frames.append(
        mirror_fn(obs[:, start:start + frame_dim], left_idx, right_idx, signs)
      )
    mirrored_obs = torch.cat(mirrored_frames, dim=-1)
    aug_obs = torch.cat([obs, mirrored_obs], dim=0)

  if actions is not None:
    mirrored_actions = _mirror_joints(actions, left_idx, right_idx, signs)
    aug_action = torch.cat([actions, mirrored_actions], dim=0)

  return aug_obs, aug_action
