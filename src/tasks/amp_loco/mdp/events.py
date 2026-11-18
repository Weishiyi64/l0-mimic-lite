from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_from_euler_xyz, quat_mul, sample_uniform

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def randomize_tn_supply_voltage(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    voltage_range: tuple[float, float],
    nominal_voltage: float,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> None:
    """Scale every motor's TN speed axis using one battery voltage per world.

    Torque remains current-limited and unchanged. For sampled voltage ``V``,
    the nominal curve is queried at ``speed * nominal_voltage / V``.
    """
    low, high = voltage_range
    if not (0.0 < low <= high <= nominal_voltage):
        raise ValueError(
            "voltage_range must be positive, ordered, and no greater than "
            f"nominal_voltage; got {voltage_range} at {nominal_voltage} V"
        )

    asset: Entity = env.scene[asset_cfg.name]
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
    else:
        env_ids = env_ids.to(device=env.device, dtype=torch.long)

    voltage = torch.empty(len(env_ids), device=env.device).uniform_(low, high)
    speed_scale = voltage / nominal_voltage
    configured = 0
    for wrapper in asset.actuators:
        actuator = getattr(wrapper, "base_actuator", wrapper)
        setter = getattr(actuator, "set_tn_speed_scale", None)
        if setter is not None:
            setter(env_ids, speed_scale)
            configured += 1
    if configured == 0:
        raise TypeError(f"Entity {asset_cfg.name!r} has no TN-curve actuators")


def reset_robot_mixed(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    pose_range: dict[str, tuple[float, float]],
    velocity_range: dict[str, tuple[float, float]],
    position_range: tuple[float, float],
    default_ratio: float = 0.2,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> None:
    """LeggedLab-parity mixed reset (one combined root+joint reset).

    A ``default_ratio`` fraction of envs reset to ``joint_pos = 0`` + default root
    pose with zero velocity; the rest get uniform randomization on root pose/vel
    and ``joint_pos = default_joint_pos * U(position_range)`` (multiplicative,
    clamped to soft limits).
    """
    asset: Entity = env.scene[asset_cfg.name]
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)

    num_envs = len(env_ids)
    num_default = int(num_envs * default_ratio)
    perm = torch.randperm(num_envs, device=env.device)
    default_ids = env_ids[perm[:num_default]]
    rand_ids = env_ids[perm[num_default:]]

    default_root_state = asset.data.default_root_state
    default_joint_pos = asset.data.default_joint_pos
    default_joint_vel = asset.data.default_joint_vel
    soft_joint_pos_limits = asset.data.soft_joint_pos_limits

    # ---- Randomized group ----
    if len(rand_ids) > 0:
        root_states = default_root_state[rand_ids].clone()
        range_list = [pose_range.get(k, (0.0, 0.0)) for k in ("x", "y", "z", "roll", "pitch", "yaw")]
        ranges = torch.tensor(range_list, device=env.device)
        rand_samples = sample_uniform(ranges[:, 0], ranges[:, 1], (len(rand_ids), 6), device=env.device)
        positions = root_states[:, 0:3] + env.scene.env_origins[rand_ids] + rand_samples[:, 0:3]
        orientations_delta = quat_from_euler_xyz(rand_samples[:, 3], rand_samples[:, 4], rand_samples[:, 5])
        orientations = quat_mul(root_states[:, 3:7], orientations_delta)

        range_list = [velocity_range.get(k, (0.0, 0.0)) for k in ("x", "y", "z", "roll", "pitch", "yaw")]
        ranges = torch.tensor(range_list, device=env.device)
        vel_samples = sample_uniform(ranges[:, 0], ranges[:, 1], (len(rand_ids), 6), device=env.device)
        velocities = root_states[:, 7:13] + vel_samples

        asset.write_root_link_pose_to_sim(torch.cat([positions, orientations], dim=-1), env_ids=rand_ids)
        asset.write_root_link_velocity_to_sim(velocities, env_ids=rand_ids)

        joint_pos = default_joint_pos[rand_ids].clone()
        joint_vel = default_joint_vel[rand_ids].clone()
        joint_pos *= sample_uniform(position_range[0], position_range[1], joint_pos.shape, device=env.device)
        limits = soft_joint_pos_limits[rand_ids]
        joint_pos = joint_pos.clamp_(limits[..., 0], limits[..., 1])
        asset.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=rand_ids)

    # ---- Default group: zero joints, default root pose, zero velocity ----
    if len(default_ids) > 0:
        root_states = default_root_state[default_ids].clone()
        positions = root_states[:, 0:3] + env.scene.env_origins[default_ids]
        orientations = root_states[:, 3:7]
        velocities = torch.zeros(len(default_ids), 6, device=env.device)
        asset.write_root_link_pose_to_sim(torch.cat([positions, orientations], dim=-1), env_ids=default_ids)
        asset.write_root_link_velocity_to_sim(velocities, env_ids=default_ids)
        joint_pos = torch.zeros_like(default_joint_pos[default_ids])
        joint_vel = torch.zeros_like(default_joint_vel[default_ids])
        asset.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=default_ids)
