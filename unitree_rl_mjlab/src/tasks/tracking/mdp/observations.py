from __future__ import annotations

import re
from typing import TYPE_CHECKING, cast

import torch
from mjlab.envs.mdp.observations import joint_pos_rel as _builtin_joint_pos_rel
from mjlab.envs.mdp.observations import joint_vel_rel as _builtin_joint_vel_rel
from mjlab.managers.scene_entity_config import SceneEntityCfg

from mjlab.utils.lab_api.math import (
  matrix_from_quat,
  subtract_frame_transforms,
)

from .commands import MotionCommand

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def _selected_joint_names(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg) -> list[str]:
  asset = env.scene[asset_cfg.name]
  joint_ids = asset_cfg.joint_ids
  if isinstance(joint_ids, slice):
    ids = list(range(asset.num_joints))[joint_ids]
  elif isinstance(joint_ids, int):
    ids = [joint_ids]
  else:
    ids = list(joint_ids)
  return [asset.joint_names[i] for i in ids]


def _add_selected_joint_noise(
  values: torch.Tensor,
  joint_names: list[str],
  *,
  default_range: tuple[float, float],
  selected_range: tuple[float, float],
  selected_joint_pattern: str,
) -> torch.Tensor:
  lower = torch.full(
    (values.shape[1],),
    default_range[0],
    device=values.device,
    dtype=values.dtype,
  )
  upper = torch.full_like(lower, default_range[1])
  for i, joint_name in enumerate(joint_names):
    if re.fullmatch(selected_joint_pattern, joint_name):
      lower[i] = selected_range[0]
      upper[i] = selected_range[1]
  noise = torch.rand_like(values) * (upper - lower).unsqueeze(0) + lower.unsqueeze(0)
  return values + noise


def joint_pos_rel_with_selected_noise(
  env: ManagerBasedRlEnv,
  biased: bool = False,
  asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
  default_noise_range: tuple[float, float] = (-0.01, 0.01),
  selected_noise_range: tuple[float, float] = (-0.03, 0.03),
  selected_joint_pattern: str = r".*_ankle_pitch_joint",
) -> torch.Tensor:
  values = _builtin_joint_pos_rel(env, biased=biased, asset_cfg=asset_cfg)
  return _add_selected_joint_noise(
    values,
    _selected_joint_names(env, asset_cfg),
    default_range=default_noise_range,
    selected_range=selected_noise_range,
    selected_joint_pattern=selected_joint_pattern,
  )


def joint_vel_rel_with_selected_noise(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
  default_noise_range: tuple[float, float] = (-0.5, 0.5),
  selected_noise_range: tuple[float, float] = (-1.5, 1.5),
  selected_joint_pattern: str = r".*_ankle_pitch_joint",
) -> torch.Tensor:
  values = _builtin_joint_vel_rel(env, asset_cfg=asset_cfg)
  return _add_selected_joint_noise(
    values,
    _selected_joint_names(env, asset_cfg),
    default_range=default_noise_range,
    selected_range=selected_noise_range,
    selected_joint_pattern=selected_joint_pattern,
  )


def motion_anchor_pos_b(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  command = cast(MotionCommand, env.command_manager.get_term(command_name))

  pos, _ = subtract_frame_transforms(
    command.robot_anchor_pos_w,
    command.robot_anchor_quat_w,
    command.anchor_pos_w,
    command.anchor_quat_w,
  )

  return pos.view(env.num_envs, -1)


def motion_anchor_ori_b(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  command = cast(MotionCommand, env.command_manager.get_term(command_name))

  _, ori = subtract_frame_transforms(
    command.robot_anchor_pos_w,
    command.robot_anchor_quat_w,
    command.anchor_pos_w,
    command.anchor_quat_w,
  )
  mat = matrix_from_quat(ori)
  return mat[..., :2].reshape(mat.shape[0], -1)


def robot_body_pos_b(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  command = cast(MotionCommand, env.command_manager.get_term(command_name))

  num_bodies = len(command.cfg.body_names)
  pos_b, _ = subtract_frame_transforms(
    command.robot_anchor_pos_w[:, None, :].repeat(1, num_bodies, 1),
    command.robot_anchor_quat_w[:, None, :].repeat(1, num_bodies, 1),
    command.robot_body_pos_w,
    command.robot_body_quat_w,
  )

  return pos_b.view(env.num_envs, -1)


def robot_body_ori_b(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  command = cast(MotionCommand, env.command_manager.get_term(command_name))

  num_bodies = len(command.cfg.body_names)
  _, ori_b = subtract_frame_transforms(
    command.robot_anchor_pos_w[:, None, :].repeat(1, num_bodies, 1),
    command.robot_anchor_quat_w[:, None, :].repeat(1, num_bodies, 1),
    command.robot_body_pos_w,
    command.robot_body_quat_w,
  )
  mat = matrix_from_quat(ori_b)
  return mat[..., :2].reshape(mat.shape[0], -1)
