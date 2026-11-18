from types import SimpleNamespace as NS

import torch
import src.tasks
from mjlab.tasks.registry import load_env_cfg
from src.tasks.amp_loco.mdp.stop_latch import (
  LatchedStationaryVelocityPenalty, configure_stop_latch_experiment,
  configure_universal_stop_alignment_rewards,
  scheduled_stationary_body_yaw,
)


def make_env():
  command = torch.zeros(2, 3)
  found = torch.zeros(2, 8)
  names = [f"{side}_foot{i}_collision" for side in ("right", "left") for i in range(1, 5)]
  robot = NS(data=NS(joint_vel=torch.ones(2, 12),
    root_link_lin_vel_b=torch.ones(2, 3), root_link_ang_vel_b=torch.ones(2, 3)))
  elapsed = torch.zeros(2)
  env = NS(num_envs=2, device="cpu", step_dt=0.02,
    scene={"robot": robot, "sole_capsule_ground_contact": NS(
      data=NS(found=found), _slots=[NS(primary_name=n, field_name="found") for n in names])},
    command_manager=NS(get_command=lambda _: command,
      get_term=lambda _: NS(stationary_time=elapsed)))
  return env, command, found


def test_contact_holds_latches_and_resets_on_command_or_episode():
  env, command, found = make_env()
  reward = LatchedStationaryVelocityPenalty(None, env)
  found[0] = 1
  # Six contacts on one full foot + only two on the other are insufficient.
  found[1, :6] = 1
  for _ in range(3):
    assert reward(env, kind="joint").tolist() == [0, 0]
  assert reward(env, kind="joint").tolist() == [12, 0]
  found.zero_()
  assert reward(env, kind="joint").tolist() == [12, 0]
  command[0, 2] = 1
  assert reward(env, kind="joint")[0] == 0
  command.zero_()
  assert reward(env, kind="joint")[0] == 0
  reward.active[:] = True
  reward.reset(torch.tensor([0]))
  assert reward.active.tolist() == [False, True]


def test_timeout_cannot_be_avoided_by_stepping():
  env, _, _ = make_env()
  reward = LatchedStationaryVelocityPenalty(None, env)
  for _ in range(49):
    assert not reward(env, kind="base").any()
  torch.testing.assert_close(reward(env, kind="base"), torch.full((2,), 6.0))


def test_linear_joint_coefficient_and_yaw_schedule():
  env, _, found = make_env()
  reward = LatchedStationaryVelocityPenalty(None, env)
  reward.active[:] = True
  found[:] = 1
  reward.elapsed[:] = 0.48
  value = reward(env, kind="joint", ramp_start_scale=0.05)
  torch.testing.assert_close(value, torch.full((2,), 12 * 0.525))
  q = torch.zeros(2, 4)
  q[:, 0] = 1
  feet = torch.zeros(2, 2, 4)
  feet[..., 0] = torch.cos(torch.tensor(0.2 / 2))
  feet[..., 3] = torch.sin(torch.tensor(0.2 / 2))
  env.scene["robot"].data.root_link_quat_w = q
  env.scene["robot"].data.body_link_quat_w = feet
  asset = NS(name="robot", body_ids=[0, 1])
  time = env.command_manager.get_term("twist").stationary_time
  time[:] = torch.tensor([0.5, 1.0])
  torch.testing.assert_close(
    scheduled_stationary_body_yaw(env, asset, ramp_start_scale=0.5),
    torch.tensor([0.08 * 0.75, 0.08]),
  )
  torch.testing.assert_close(
    scheduled_stationary_body_yaw(env, asset, activation_delay_s=1.0),
    torch.tensor([0.0, 0.08]),
  )


def test_four_configs_preserve_other_rewards():
  for recipe, expected in (("latch-w1", -1), ("latch-w005", -0.05),
    ("latch-w005-yaw-delay1", -0.05), ("latch-linear", -1)):
    cfg = load_env_cfg("l0_flat_amp")
    configure_stop_latch_experiment(cfg, recipe)
    assert cfg.rewards["stationary_joint_velocity"].weight == expected
    assert cfg.rewards["stationary_base_velocity"].weight == -1
    assert cfg.rewards["stationary_foot_fore_aft_distance"].weight == -10
    assert cfg.rewards["stationary_foot_yaw_alignment"].weight == -10
    assert cfg.rewards["stationary_base_velocity"].params["timeout_s"] == 1.0


def test_universal_stop_alignment_uses_deadzone_contact_gate_without_velocity_damping():
  cfg = load_env_cfg("l0_flat_amp")
  configure_universal_stop_alignment_rewards(cfg)
  fore_aft = cfg.rewards["stationary_foot_fore_aft_distance"]
  assert fore_aft.func.__name__ == "stationary_foot_fore_aft_contact_gated_l2"
  assert fore_aft.weight == -10.0
  assert fore_aft.params["deadzone_m"] == 0.008
  assert fore_aft.params["min_contacts"] == 6
  assert "stationary_joint_velocity" not in cfg.rewards
  assert "stationary_base_velocity" not in cfg.rewards
  yaw = cfg.rewards["stationary_foot_yaw_alignment"]
  assert yaw.func.__name__ == "stationary_feet_to_base_yaw_contact_gated_l2"
  assert yaw.weight == -10.0
