"""Exact reward calculations used by the 2026-10-26 19:18 MLP experiment.

These intentionally retain its actuator-index and contact-history behavior.
Only the original Luvbotic-L0-AMP-Flat selects them; C2 tasks use rewards.py.
"""

import torch

from mjlab.managers.scene_entity_config import SceneEntityCfg


def torque_l2(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
  asset = env.scene[asset_cfg.name]
  return torch.sum(torch.square(asset.data.actuator_force[:, asset_cfg.joint_ids]), dim=1)


def contact_collision_cost(env, sensor_name: str, force_threshold: float = 1.0):
  data = env.scene[sensor_name].data
  if data.force_history is not None:
    force_mag = torch.norm(data.force_history, dim=-1)
    hit = (force_mag > force_threshold).any(dim=1)
    return hit.sum(dim=-1).float()
  if data.force is not None:
    force_mag = torch.norm(data.force, dim=-1)
    return (force_mag > force_threshold).sum(dim=1).float()
  assert data.found is not None
  return (data.found > 0).sum(dim=1).float()
