from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor

from mjlab.utils.lab_api.math import subtract_frame_transforms

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


# ---------------------------------------------------------------------------
# LeggedLab-parity AMP observations (joint + foot-anchor layout).
#
# The "amp" observation group must concatenate, in this exact order, to match
# the AMPLoader per-step layout (48-d):
#   amp_joint_pos(12) | amp_anchor_posture_b(2*7=14) | amp_root_lin_vel_b(3)
#   | amp_root_ang_vel_b(3) | amp_joint_vel(12) | projected_gravity(3)
#   | amp_base_height(1)
# Joint / anchor selection uses preserve_order=True so columns align with the
# loader's joint_names / anchor_names ordering.
# ---------------------------------------------------------------------------


def amp_joint_pos(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Raw (absolute) joint positions, ordered by asset_cfg.joint_ids."""
    asset: Entity = env.scene[asset_cfg.name]
    return asset.data.joint_pos[:, asset_cfg.joint_ids]


def amp_joint_vel(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Raw joint velocities, ordered by asset_cfg.joint_ids."""
    asset: Entity = env.scene[asset_cfg.name]
    return asset.data.joint_vel[:, asset_cfg.joint_ids]


def amp_root_lin_vel_b(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    return env.scene[asset_cfg.name].data.root_link_lin_vel_b


def amp_root_ang_vel_b(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    return env.scene[asset_cfg.name].data.root_link_ang_vel_b


def amp_anchor_posture_b(
    env: ManagerBasedRlEnv,
    anchor_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=()),
) -> torch.Tensor:
    """Anchor poses in the root/base frame: [pos(3), quat_xyzw(4)] per anchor.

    Quaternion is converted WXYZ -> XYZW to match the expert motion layout.
    """
    asset: Entity = env.scene[anchor_cfg.name]
    root_pos = asset.data.root_link_pos_w
    root_quat = asset.data.root_link_quat_w
    anchor_pos_w = asset.data.body_link_pos_w[:, anchor_cfg.body_ids]
    anchor_quat_w = asset.data.body_link_quat_w[:, anchor_cfg.body_ids]
    num_anchors = anchor_pos_w.shape[1]
    pos_b, quat_b = subtract_frame_transforms(
        root_pos[:, None, :].expand(-1, num_anchors, -1),
        root_quat[:, None, :].expand(-1, num_anchors, -1),
        anchor_pos_w,
        anchor_quat_w,
    )
    quat_b_xyzw = quat_b[:, :, [1, 2, 3, 0]]
    return torch.cat([pos_b, quat_b_xyzw], dim=-1).reshape(env.num_envs, -1)


def amp_base_height(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Root height above the local terrain origin, clamped at 0 (1-d)."""
    asset: Entity = env.scene[asset_cfg.name]
    terrain_h = env.scene.env_origins[:, 2]
    return torch.clamp(asset.data.root_link_pos_w[:, 2] - terrain_h, min=0.0).unsqueeze(-1)


def feet_contact(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
    """Per-foot binary contact flag for the critic (LeggedLab parity), shape (n, num_feet)."""
    sensor: ContactSensor = env.scene[sensor_name]
    assert sensor.data.found is not None
    return (sensor.data.found > 0).float()
