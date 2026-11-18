from types import SimpleNamespace as NS

import torch

import src.tasks  # noqa: F401 - registers tasks
from mjlab.tasks.registry import load_env_cfg
from src.tasks.amp_loco.mdp.legacy_stationary import (
  configure_contact_gated_stationary_rewards,
  configure_contact_gated_body_yaw_only_reward,
  configure_contact_gated_yaw_fore_aft_only_rewards,
  configure_contact_gated_stop_alignment_rewards,
  remove_legacy_stationary_rewards,
  stationary_feet_to_base_yaw_alignment_l2,
  stationary_joint_velocity_contact_gated_l2,
)


def _yaw_quat(yaw):
  yaw = torch.as_tensor(yaw)
  quat = torch.zeros((*yaw.shape, 4))
  quat[..., 0] = torch.cos(yaw / 2)
  quat[..., 3] = torch.sin(yaw / 2)
  return quat


def test_remove_four_removes_only_named_stationary_terms():
  cfg = load_env_cfg("l0_flat_amp")
  before = set(cfg.rewards)
  remove_legacy_stationary_rewards(cfg)
  removed = {
    "stationary_reference_pose", "stationary_joint_velocity",
    "stationary_base_velocity", "stationary_foot_fore_aft_distance",
    "stationary_foot_yaw_alignment",
  }
  assert set(cfg.rewards) == before - removed
  assert not any(name in cfg.rewards for name in (
    "stationary_joint_velocity", "stationary_base_velocity",
    "stationary_foot_fore_aft_distance", "stationary_foot_yaw_alignment",
  ))


def test_body_relative_yaw_penalizes_each_foot_not_just_foot_difference():
  command = torch.zeros(2, 3)
  robot = NS(data=NS(
    root_link_quat_w=_yaw_quat([0.0, 0.5]),
    body_link_quat_w=_yaw_quat([[0.3, 0.3], [0.5, 0.5]]),
  ))
  env = NS(
    scene={"robot": robot},
    command_manager=NS(get_command=lambda _: command),
  )
  asset_cfg = NS(name="robot", body_ids=[0, 1])
  value = stationary_feet_to_base_yaw_alignment_l2(env, asset_cfg)
  torch.testing.assert_close(value, torch.tensor([0.18, 0.0]), atol=1e-6, rtol=0)


def test_joint_velocity_waits_for_six_individual_capsule_contacts():
  command = torch.zeros(3, 3)
  found = torch.tensor([
    [1, 1, 1, 1, 1, 0, 0, 0],
    [1, 1, 1, 1, 1, 1, 0, 0],
    [1, 1, 1, 1, 1, 1, 1, 1],
  ])
  env = NS(
    scene={
      "robot": NS(data=NS(joint_vel=torch.ones(3, 12))),
      "sole_capsule_ground_contact": NS(data=NS(found=found)),
    },
    command_manager=NS(get_command=lambda _: command),
  )
  torch.testing.assert_close(
    stationary_joint_velocity_contact_gated_l2(env),
    torch.tensor([0.0, 12.0, 12.0]),
  )


def test_contact_gated_recipe_has_eight_geom_sensor_and_requested_weights():
  cfg = load_env_cfg("l0_flat_amp")
  configure_contact_gated_stationary_rewards(
    cfg, joint_velocity_weight=-2.0, fore_aft_weight=-5.0,
    yaw_alignment_weight=-5.0,
  )
  sensor = next(s for s in cfg.scene.sensors if s.name == "sole_capsule_ground_contact")
  assert sensor.primary.mode == "geom"
  assert sensor.primary.pattern == r"^(left|right)_foot[1-4]_collision$"
  assert cfg.rewards["stationary_joint_velocity"].weight == -2.0
  assert cfg.rewards["stationary_joint_velocity"].params["min_contacts"] == 6
  assert cfg.rewards["stationary_base_velocity"].params["min_contacts"] == 6
  assert cfg.rewards["stationary_foot_fore_aft_distance"].weight == -5.0
  assert cfg.rewards["stationary_foot_yaw_alignment"].weight == -5.0


def test_body_yaw_only_recipe_removes_other_terms_and_gates_on_contacts():
  cfg = load_env_cfg("l0_flat_amp")
  configure_contact_gated_body_yaw_only_reward(
    cfg, yaw_alignment_weight=-20.0,
  )
  assert not any(name in cfg.rewards for name in (
    "stationary_joint_velocity", "stationary_base_velocity",
    "stationary_foot_fore_aft_distance", "stationary_reference_pose",
  ))
  reward = cfg.rewards["stationary_foot_yaw_alignment"]
  assert reward.func.__name__ == "stationary_feet_to_base_yaw_contact_gated_l2"
  assert reward.weight == -20.0
  assert reward.params["min_contacts"] == 6
  assert reward.params["sensor_name"] == "sole_capsule_ground_contact"


def test_yaw_fore_aft_only_recipe_uses_identical_zero_and_contact_gates():
  cfg = load_env_cfg("l0_flat_amp")
  configure_contact_gated_yaw_fore_aft_only_rewards(cfg)
  assert "stationary_joint_velocity" not in cfg.rewards
  assert "stationary_base_velocity" not in cfg.rewards
  fore_aft = cfg.rewards["stationary_foot_fore_aft_distance"]
  yaw = cfg.rewards["stationary_foot_yaw_alignment"]
  assert fore_aft.weight == yaw.weight == -10.0
  assert fore_aft.params["command_threshold"] == yaw.params["command_threshold"] == 0.05
  assert fore_aft.params["sensor_name"] == yaw.params["sensor_name"]
  assert fore_aft.params["min_contacts"] == yaw.params["min_contacts"] == 6
  assert fore_aft.params["deadzone_m"] == 0.008
  assert fore_aft.func.__name__ == "stationary_foot_fore_aft_contact_gated_l2"
  assert yaw.func.__name__ == "stationary_feet_to_base_yaw_contact_gated_l2"


def test_stop_alignment_recipe_preserves_yaw_gate_and_adds_only_stop_terms():
  cfg = load_env_cfg("l0_flat_amp")
  configure_contact_gated_stop_alignment_rewards(cfg)

  assert cfg.rewards["stationary_foot_fore_aft_distance"].weight == -10.0
  assert cfg.rewards["stationary_joint_velocity"].weight == -0.2
  assert cfg.rewards["stationary_base_velocity"].weight == -1.0
  for name in ("stationary_joint_velocity", "stationary_base_velocity"):
    assert cfg.rewards[name].params["min_contacts"] == 6
    assert cfg.rewards[name].params["sensor_name"] == "sole_capsule_ground_contact"

  yaw = cfg.rewards["stationary_foot_yaw_alignment"]
  assert yaw.func.__name__ == "stationary_feet_to_base_yaw_contact_gated_l2"
  assert yaw.weight == -10.0
  assert yaw.params["min_contacts"] == 6
