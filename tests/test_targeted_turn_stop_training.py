from types import SimpleNamespace as NS

import torch

import src.tasks
from mjlab.tasks.registry import load_env_cfg
from src.tasks.amp_loco.mdp.refinement import (
  PhaseBalancedTurnStopVelocityCommand,
  TurnStopLandingEventPenalty,
  configure_high_risk_phase_touchdown_training,
  configure_universal_stop_touchdown_training,
)


def command_test_env(num_envs=600):
  robot = NS(data=NS(
    root_link_lin_vel_b=torch.zeros(num_envs, 3),
    root_link_ang_vel_b=torch.zeros(num_envs, 3),
  ))
  sensor = NS(data=NS(
    current_contact_time=torch.ones(num_envs, 2),
    current_air_time=torch.zeros(num_envs, 2),
  ))
  return NS(
    num_envs=num_envs,
    device="cpu",
    step_dt=0.02,
    scene={"robot": robot, "feet_ground_contact": sensor},
  )


def test_targeted_configuration_has_no_support_anchor():
  cfg = load_env_cfg("l0_flat_amp")
  configure_high_risk_phase_touchdown_training(cfg)
  command = cfg.commands["twist"]
  assert command.turn_stop_fraction == 0.3
  assert command.high_risk_fraction == 0.75
  assert command.high_risk_rate_range == (2.0, 3.14)
  assert command.phase_wait_timeout_s == 0.5
  assert "turn_stop_landing_event" in cfg.rewards
  assert not any("anchor" in name for name in cfg.rewards)


def test_fast_rates_and_all_three_stop_phases_are_exercised():
  cfg = load_env_cfg("l0_flat_amp")
  configure_high_risk_phase_touchdown_training(cfg)
  env = command_test_env()
  command = cfg.commands["twist"].build(env)
  assert isinstance(command, PhaseBalancedTurnStopVelocityCommand)
  ids = torch.arange(env.num_envs)
  command.reset(ids)
  targeted = ids[command.turn_stop_env]
  assert len(targeted) == 180
  assert (command.command[targeted] == 0.0).all()

  # Start a turn and verify that the configured mixture emphasizes fast yaw.
  command._resample_angular(targeted)
  rates = command.command[targeted, 2].abs()
  high_fraction = (rates >= 2.0).float().mean().item()
  assert 0.65 <= high_fraction <= 0.85
  assert ((rates >= 0.4) & (rates <= 3.14)).all()

  # Request a stop. Double-support targets stop now; single-support targets
  # remain pending until their requested phase is supplied below.
  command._resample_angular(targeted)
  phases = command.stop_phase[targeted]
  assert all((phases == phase).any() for phase in range(3))
  pending = targeted[command.stop_pending[targeted]]
  for env_id in pending.tolist():
    phase = int(command.stop_phase[env_id])
    if phase == 1:
      env.scene["feet_ground_contact"].data.current_contact_time[env_id] = torch.tensor([0.1, 0.0])
      env.scene["feet_ground_contact"].data.current_air_time[env_id] = torch.tensor([0.0, 0.1])
    elif phase == 2:
      env.scene["feet_ground_contact"].data.current_contact_time[env_id] = torch.tensor([0.0, 0.1])
      env.scene["feet_ground_contact"].data.current_air_time[env_id] = torch.tensor([0.1, 0.0])
  command._resample_angular(pending)
  assert not command.stop_pending[targeted].any()
  assert (command.command[targeted, 2] == 0.0).all()
  assert command.just_stopped[targeted].all()


class RewardScene(dict):
  env_origins = torch.zeros(1, 3)


def yaw_quat(angle):
  return torch.tensor([torch.cos(angle / 2), 0.0, 0.0, torch.sin(angle / 2)])


def test_landing_reward_penalizes_yaw_and_an_extra_stomp():
  first_contact = torch.tensor([[False, True]])
  sensor = NS(
    data=NS(current_air_time=torch.zeros(1, 2)),
    compute_first_contact=lambda _dt: first_contact.clone(),
  )
  robot = NS(
    find_bodies=lambda _names, preserve_order: (
      [0, 1], ["left_ankle_roll_link", "right_ankle_roll_link"]
    ),
    data=NS(
      body_link_quat_w=torch.stack((yaw_quat(torch.tensor(0.0)), yaw_quat(torch.tensor(0.5)))).unsqueeze(0),
      root_link_quat_w=yaw_quat(torch.tensor(0.0)).unsqueeze(0),
      body_link_ang_vel_w=torch.zeros(1, 2, 3),
      body_link_lin_vel_w=torch.zeros(1, 2, 3),
    ),
  )
  term = NS(
    just_stopped=torch.tensor([True]),
    stop_airborne=torch.tensor([[False, True]]),
  )
  manager = NS(
    get_term=lambda _name: term,
    get_command=lambda _name: torch.zeros(1, 3),
  )
  env = NS(
    num_envs=1,
    device="cpu",
    step_dt=0.02,
    scene=RewardScene(robot=robot, feet_ground_contact=sensor),
    command_manager=manager,
  )
  reward = TurnStopLandingEventPenalty(NS(), env)
  yaw_cost = reward(env)
  assert yaw_cost.item() > 0.0

  # The initially airborne right foot used the one unavoidable landing. A
  # subsequent left-foot landing is therefore an extra corrective stomp.
  term.just_stopped[:] = False
  first_contact[:] = torch.tensor([[True, False]])
  robot.data.body_link_quat_w[:] = yaw_quat(torch.tensor(0.0))
  extra_cost = reward(env)
  assert extra_cost.item() >= 2.0

  # Each independent coefficient changes only the cost of a newly counted
  # excess landing, rather than scaling the yaw/impact terms.
  for weight in (4.0, 6.0, 8.0, 10.0):
    reward.reset()
    term.just_stopped[:] = True
    first_contact[:] = torch.tensor([[False, True]])
    assert reward(env, extra_touchdown_weight=weight).item() == 0.0
    term.just_stopped[:] = False
    first_contact[:] = torch.tensor([[True, False]])
    assert reward(env, extra_touchdown_weight=weight).item() == weight


def test_universal_recipe_uses_all_motion_stop_event_and_fore_aft_shaping():
  cfg = load_env_cfg("l0_flat_amp")
  configure_universal_stop_touchdown_training(cfg)
  params = cfg.rewards["turn_stop_landing_event"].params
  assert params["stop_event_attr"] == "motion_just_stopped"
  assert params["stop_airborne_attr"] == "motion_stop_airborne"
  assert params["fore_aft_tolerance_m"] == 0.008
  assert params["touchdown_fore_aft_weight"] == 10.0
  assert params["pre_touchdown_fore_aft_weight"] == 2.0
  assert params["allow_double_support_correction"] is True


def test_forward_backward_transition_sets_universal_but_not_turn_only_stop_event():
  cfg = load_env_cfg("l0_flat_amp")
  configure_universal_stop_touchdown_training(cfg)
  env = command_test_env()
  command = cfg.commands["twist"].build(env)
  ids = torch.arange(env.num_envs)
  command.reset(ids)
  transition = ids[command.transition_env]

  # Force the next linear resample to change a forward command to zero.
  command.moving_phase[transition] = True
  command.vel_command_b[transition, 0] = 1.0
  command.linear_time_left[transition] = 0.0
  command.angular_time_left[transition] = 100.0
  command.compute(0.02)

  assert command.motion_just_stopped[transition].all()
  assert not command.just_stopped[transition].any()
  assert (command.command[transition] == 0.0).all()


def test_universal_landing_reward_penalizes_fore_aft_touchdown_outside_deadzone():
  first_contact = torch.tensor([[False, True]])
  sensor = NS(
    data=NS(current_air_time=torch.zeros(1, 2)),
    compute_first_contact=lambda _dt: first_contact.clone(),
  )
  robot = NS(
    find_bodies=lambda _names, preserve_order: (
      [0, 1], ["left_ankle_roll_link", "right_ankle_roll_link"]
    ),
    data=NS(
      body_link_quat_w=torch.stack((yaw_quat(torch.tensor(0.0)), yaw_quat(torch.tensor(0.0)))).unsqueeze(0),
      root_link_quat_w=yaw_quat(torch.tensor(0.0)).unsqueeze(0),
      body_link_pos_w=torch.tensor([[[0.0, 0.1, 0.0], [0.058, -0.1, 0.0]]]),
      body_link_ang_vel_w=torch.zeros(1, 2, 3),
      body_link_lin_vel_w=torch.zeros(1, 2, 3),
    ),
  )
  term = NS(
    motion_just_stopped=torch.tensor([True]),
    motion_stop_airborne=torch.tensor([[False, True]]),
  )
  env = NS(
    num_envs=1, device="cpu", step_dt=0.02,
    scene=RewardScene(robot=robot, feet_ground_contact=sensor),
    command_manager=NS(
      get_term=lambda _name: term,
      get_command=lambda _name: torch.zeros(1, 3),
    ),
  )
  reward = TurnStopLandingEventPenalty(NS(), env)
  cost = reward(
    env,
    stop_event_attr="motion_just_stopped",
    stop_airborne_attr="motion_stop_airborne",
    fore_aft_tolerance_m=0.008,
    touchdown_fore_aft_weight=10.0,
    pre_touchdown_fore_aft_weight=2.0,
  )
  # 58 mm separation with an 8 mm deadzone gives 50 mm excess at touchdown.
  torch.testing.assert_close(cost, torch.tensor([10.0 * 0.05 ** 2]))
