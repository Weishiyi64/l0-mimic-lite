"""Check fixed-foot selection, lifecycle, reward frames and command integration."""
from copy import deepcopy
from dataclasses import asdict
from types import SimpleNamespace as NS
import math
import re

import torch
import src.tasks  # noqa: F401
from mjlab.tasks.registry import load_env_cfg

from src.tasks.amp_loco.mdp.stationary_pose_ablation import configure_stationary_pose_experiment
from src.tasks.amp_loco.mdp.support_anchor import (
  StopSupportAnchor, configure_support_anchor_training, heading,
  support_anchor_cost, support_anchor_touchdown_cost, unanchored_stationary_cost, support_ready_stationary_velocity_cost,
)


def quat(yaw):
  yaw = torch.as_tensor(yaw, dtype=torch.float32)
  q = torch.zeros(*yaw.shape, 4)
  q[..., 0] = torch.cos(yaw / 2)
  q[..., 3] = torch.sin(yaw / 2)
  return q


def test_selects_left_for_positive_yaw_and_right_for_negative_once():
  anchor = StopSupportAnchor(2, 'cpu')
  turn = torch.tensor([[0., 0., 1.], [0., 0., -1.]])
  zero = torch.zeros(2, 3)
  pos = torch.tensor([[[1., .1, 0.], [1., -.1, 0.]]] * 2)
  yaw = torch.tensor([[.4, -.3], [-.4, .3]])
  anchor.update(turn, zero, pos, yaw, torch.ones_like(yaw, dtype=torch.bool), .02)
  assert anchor.active.all() and anchor.foot.tolist() == [0, 1]
  saved_pos, saved_yaw = anchor.position.clone(), anchor.yaw.clone()
  anchor.update(zero, zero, pos + .1, yaw + .2, torch.zeros_like(yaw, dtype=torch.bool), .02)
  torch.testing.assert_close(anchor.position, saved_pos)
  torch.testing.assert_close(anchor.yaw, saved_yaw)
  assert anchor.foot.tolist() == [0, 1]
  anchor.update(zero, turn, pos, yaw, torch.ones_like(yaw, dtype=torch.bool), .02)
  assert not anchor.active.any()


def test_snapshots_immediately_and_reset_does_not_inherit_a_target():
  anchor = StopSupportAnchor(3, 'cpu')
  turn = torch.tensor([[0., 0., 1.]] * 3)
  zero = torch.zeros(3, 3)
  pos, yaw = torch.zeros(3, 2, 3), torch.zeros(3, 2)
  anchor.update(turn, zero, pos, yaw, torch.ones_like(yaw, dtype=torch.bool), .02)
  assert anchor.active.all()
  pos[:, 0, 0] = 2
  anchor.update(zero, zero, pos, yaw, torch.ones_like(yaw, dtype=torch.bool), .02)
  assert anchor.foot.tolist() == [0, 0, 0]
  torch.testing.assert_close(anchor.position[:, 0], torch.zeros(3))
  anchor.reset(torch.tensor([1]))
  assert anchor.active.tolist() == [True, False, True]
  anchor.update(zero, zero, pos, yaw, torch.ones_like(yaw, dtype=torch.bool), .02)
  assert not anchor.active[1]  # initial zero command cannot acquire an old target
  anchor.reset()
  forward = torch.tensor([[1.6, 0., 0.]] * 3)
  anchor.update(forward, zero, pos, yaw, torch.ones_like(yaw, dtype=torch.bool), .02)
  assert not anchor.active.any()


def test_selection_reflects_with_turn_direction():
  anchor = StopSupportAnchor(2, 'cpu')
  turn = torch.tensor([[0., 0., 1.], [0., 0., -1.]])
  anchor.update(turn, torch.zeros(2, 3), torch.zeros(2, 2, 3), torch.zeros(2, 2), torch.ones(2, 2, dtype=torch.bool), .02)
  assert anchor.foot.tolist() == [0, 1]


def test_four_direction_and_airborne_cases_capture_only_designated_landing():
  anchor = StopSupportAnchor(4, 'cpu')
  previous = torch.tensor([[0., 0., 1.], [0., 0., 1.], [0., 0., -1.], [0., 0., -1.]])
  zero = torch.zeros(4, 3)
  pos = torch.zeros(4, 2, 3)
  yaw = torch.tensor([[.1, -.1]] * 4)
  contact = torch.tensor([[True, False], [False, True], [False, True], [True, False]])
  anchor.update(previous, zero, pos, yaw, contact, .02)
  assert anchor.foot.tolist() == [0, 0, 1, 1]
  assert anchor.active.tolist() == [True, False, True, False]
  assert anchor.pending.tolist() == [False, True, False, True]
  # Waiting can last over the alignment deadline without starting its clock.
  anchor.update(zero, zero, pos, yaw, contact, .5)
  torch.testing.assert_close(anchor.elapsed[[1, 3]], torch.zeros(2))
  pos[1, 0, 0], yaw[1, 0] = 2., .7
  pos[3, 1, 0], yaw[3, 1] = 3., -.8
  contact[:] = True
  anchor.update(zero, zero, pos, yaw, contact, .02)
  assert anchor.active.all() and not anchor.pending.any()
  torch.testing.assert_close(anchor.yaw, torch.tensor([.1, .7, -.1, -.8]))
  torch.testing.assert_close(anchor.position[:, 0], torch.tensor([0., 2., 0., 3.]))
  torch.testing.assert_close(anchor.elapsed[[1, 3]], torch.zeros(2))
  assert not anchor.touchdown_armed[[1, 3]].any()


def test_pending_wait_is_canceled_by_motion_and_cleared_by_subset_reset():
  anchor = StopSupportAnchor(2, 'cpu')
  turn, zero = torch.tensor([[0., 0., 1.]] * 2), torch.zeros(2, 3)
  pos, yaw, contact = torch.zeros(2, 2, 3), torch.zeros(2, 2), torch.zeros(2, 2, dtype=torch.bool)
  anchor.update(turn, zero, pos, yaw, contact, .02)
  assert anchor.pending.all()
  anchor.reset(torch.tensor([0]))
  assert anchor.pending.tolist() == [False, True]
  anchor.update(zero, turn, pos, yaw, torch.ones_like(contact), .02)
  assert not anchor.pending.any() and not anchor.active.any()


class Robot:
  body_names = ['left_ankle_roll_link', 'right_ankle_roll_link']

  def __init__(self, n):
    self.data = NS(
      body_link_pos_w=torch.tensor([[[0., .1, .03], [0., -.1, .03]]] * n),
      body_link_quat_w=quat(torch.tensor([[.4, -.3]] * n)),
      body_link_lin_vel_w=torch.zeros(n, 2, 3), body_link_ang_vel_w=torch.zeros(n, 2, 3),
      root_link_quat_w=quat(torch.zeros(n)), root_link_lin_vel_b=torch.zeros(n, 3),
      root_link_ang_vel_b=torch.zeros(n, 3),
    )

  def find_bodies(self, patterns, preserve_order=False):
    if isinstance(patterns, str): patterns = [patterns]
    names = [name for pattern in patterns for name in self.body_names if re.fullmatch(pattern, name)]
    return [self.body_names.index(name) for name in names], names


def make_env(n=2):
  cfg = load_env_cfg('l0_flat_amp')
  configure_support_anchor_training(cfg)
  robot = Robot(n)
  sensor_cfg = next(s for s in cfg.scene.sensors if s.name == 'feet_ground_contact')
  sensor = NS(cfg=sensor_cfg, data=NS(force=torch.tensor([[[0., 0., 0.], [0., 0., 100.]]] * n)))
  env = NS(num_envs=n, device='cpu', step_dt=.02, scene={'robot': robot, 'feet_ground_contact': sensor})
  command = cfg.commands['twist'].build(env)
  env.command_manager = NS(get_term=lambda _: command, get_command=lambda _: command.command)
  command.reset(torch.arange(n))
  command.vel_command_b[:] = torch.tensor([0., 0., -1.])
  command.linear_time_left[:] = 10
  command.angular_time_left[:] = .01

  def stop(ids):
    command.vel_command_b[ids] = 0
    command.angular_time_left[ids] = 10
  command._resample_angular = stop
  return env, command, cfg


def test_command_waits_for_designated_foot_then_latches_its_landing_pose():
  env, term, _ = make_env()
  # Right turn must select right even when the left foot carries all the load.
  env.scene['feet_ground_contact'].data.force[:, 0, 2] = 100
  env.scene['feet_ground_contact'].data.force[:, 1, 2] = 0
  term.compute(.02)
  assert term.anchor.pending.all() and not term.anchor.active.any()
  assert term.anchor.foot.tolist() == [1, 1]
  env.scene['robot'].data.body_link_quat_w[:, 1] = quat(torch.full((2,), -.6))
  env.scene['feet_ground_contact'].data.force[:, 1, 2] = 2
  term.compute(.02)
  assert term.anchor.active.all() and not term.anchor.pending.any()
  torch.testing.assert_close(term.anchor.yaw, torch.full((2,), -.6))
  torch.testing.assert_close(term.anchor.elapsed, torch.zeros(2))
  term.compute(.02)
  torch.testing.assert_close(term.anchor.elapsed, torch.full((2,), .02))
  term.reset(torch.tensor([0]))
  assert term.anchor.active.tolist() == [False, True]


def test_pending_wait_disables_anchor_and_old_pose_costs_and_restarts_velocity_grace():
  env, term, cfg = make_env()
  env.scene['feet_ground_contact'].data.force[:, 0, 2] = 100
  env.scene['feet_ground_contact'].data.force[:, 1, 2] = 0
  term.compute(.02)
  term.stationary_time[:] = 2  # even a long wait cannot start the new costs
  term.compute(.02)
  for name, reward in cfg.rewards.items():
    if name.startswith('stop_anchor_'):
      torch.testing.assert_close(reward.func(env, **reward.params), torch.zeros(2))
  def original(env, command_name, **kwargs): return torch.ones(2)
  torch.testing.assert_close(unanchored_stationary_cost(env, original), torch.zeros(2))
  torch.testing.assert_close(support_ready_stationary_velocity_cost(env, original), torch.zeros(2))
  env.scene['feet_ground_contact'].data.force[:, 1, 2] = 2
  term.compute(.02)
  assert term.anchor.active.all()
  torch.testing.assert_close(support_ready_stationary_velocity_cost(env, original), torch.zeros(2))
  term.anchor.elapsed[:] = 1.01
  torch.testing.assert_close(support_ready_stationary_velocity_cost(env, original), torch.ones(2))


def test_pose_alignment_is_to_fixed_support_not_current_other_foot_or_base():
  env, term, cfg = make_env()
  term.compute(.02)
  term.anchor.elapsed[:] = .2
  body = support_anchor_cost(env, 'body_heading')
  other = support_anchor_cost(env, 'other_heading')
  torch.testing.assert_close(body, torch.full((2,), .09))
  torch.testing.assert_close(other, torch.full((2,), .49))
  # Whole-body translation/yaw rotation cannot change any physical pose error.
  saved = {c: support_anchor_cost(env, c).clone() for c in ('position', 'yaw', 'body_heading', 'other_heading', 'fore_aft')}
  theta = 1.1
  rot = torch.tensor([[math.cos(theta), -math.sin(theta), 0.], [math.sin(theta), math.cos(theta), 0.], [0., 0., 1.]])
  robot = env.scene['robot'].data
  shift = torch.tensor([10., -3., .2])
  robot.body_link_pos_w = robot.body_link_pos_w @ rot.T + shift
  term.anchor.position = term.anchor.position @ rot.T + shift
  robot.body_link_quat_w = quat(heading(robot.body_link_quat_w) + theta)
  robot.root_link_quat_w = quat(heading(robot.root_link_quat_w) + theta)
  term.anchor.yaw += theta
  for c, expected in saved.items():
    torch.testing.assert_close(support_anchor_cost(env, c), expected, atol=1e-6, rtol=1e-5)
  # Drift the chosen foot while unloaded: target stays fixed; costs cannot vanish.
  robot.body_link_pos_w[:, 1, 0] += .03
  robot.body_link_lin_vel_w[:, 1, 0] = .5
  robot.body_link_ang_vel_w[:, 1, 2] = 4.
  env.scene['feet_ground_contact'].data.force[:] = 0
  assert (support_anchor_cost(env, 'position') > 0).all()
  assert (support_anchor_cost(env, 'velocity') > 0).all()
  assert (support_anchor_cost(env, 'yaw_speed') > 0).all()
  torch.testing.assert_close(support_anchor_cost(env, 'contact'), torch.ones(2))
  term.anchor.active[:] = False
  for name, reward in cfg.rewards.items():
    if name.startswith('stop_anchor_'):
      torch.testing.assert_close(reward.func(env, **reward.params), torch.zeros(2))


def test_immediate_alignment_angle_wrap_optional_ramp_and_legacy_gating():
  env, term, _ = make_env()
  term.compute(.02)
  term.anchor.yaw[:] = math.pi - .01
  env.scene['robot'].data.root_link_quat_w = quat(torch.full((2,), -math.pi + .01))
  torch.testing.assert_close(support_anchor_cost(env, 'body_heading'), torch.full((2,), .0004), atol=1e-7, rtol=1e-4)
  torch.testing.assert_close(support_anchor_cost(env, 'body_heading', alignment_ramp_s=.2), torch.zeros(2))
  term.anchor.active[1] = False
  def original(env, command_name, value): return torch.full((2,), value)
  torch.testing.assert_close(unanchored_stationary_cost(env, original, value=2.), torch.tensor([0., 2.]))


def test_config_preserves_original_baseline_and_actor_interface():
  baseline = load_env_cfg('l0_flat_amp')
  configure_stationary_pose_experiment(baseline, 'hip-yaw-zero')
  cfg = load_env_cfg('l0_flat_amp')
  configure_support_anchor_training(cfg)
  assert cfg.scene.num_envs == 4096
  assert cfg.commands['twist'].turn_stop_fraction == .1
  assert asdict(cfg.observations['actor']) == asdict(baseline.observations['actor'])
  assert asdict(cfg.observations['critic']) == asdict(baseline.observations['critic'])
  modified = {'stationary_foot_yaw_alignment', 'stationary_foot_fore_aft_distance', 'stationary_hip_yaw_zero'}
  velocities = {'stationary_joint_velocity', 'stationary_base_velocity'}
  for name, reward in baseline.rewards.items():
    actual = deepcopy(cfg.rewards[name])
    if name in modified | velocities:
      assert actual.func is (unanchored_stationary_cost if name in modified else support_ready_stationary_velocity_cost)
      actual.func = actual.params.pop('original_func')
    assert asdict(actual) == asdict(reward)
  assert len(set(cfg.rewards) - set(baseline.rewards)) == 11
  assert cfg.rewards['stop_anchor_body_heading'].params['alignment_ramp_s'] == 0


def test_pre_touchdown_and_overdue_penalties_without_contact():
  env, term, _ = make_env()
  term.compute(.02)
  # Left is the other foot, currently airborne and still misaligned.
  assert (support_anchor_cost(env, 'pre_touchdown') > 0).all()
  before = support_anchor_cost(env, 'pre_touchdown')
  env.scene['robot'].data.body_link_lin_vel_w[:, 0, 2] = -.3
  assert (support_anchor_cost(env, 'pre_touchdown') > before).all()
  torch.testing.assert_close(support_anchor_cost(env, 'landing_overdue'), torch.zeros(2))
  term.anchor.elapsed[:] = .5
  assert (support_anchor_cost(env, 'landing_overdue') > 0).all()
  # Aligning the three yaw angles removes the pre-contact angular penalty.
  env.scene['robot'].data.body_link_quat_w = quat(torch.full((2, 2), -.3))
  env.scene['robot'].data.root_link_quat_w = quat(torch.full((2,), -.3))
  torch.testing.assert_close(support_anchor_cost(env, 'pre_touchdown'), torch.zeros(2), atol=1e-7, rtol=0)


def test_first_touchdown_records_missed_deadline_once_and_rearms_on_next_stop():
  env, term, _ = make_env()
  term.compute(.02)
  torch.testing.assert_close(support_anchor_touchdown_cost(env), torch.zeros(2))
  # A light 2 N touchdown is already a landing, below the 5 N support threshold.
  env.scene['feet_ground_contact'].data.force[:, 0, 2] = 2
  penalty = support_anchor_touchdown_cost(env)
  assert (penalty > 1).all() and term.anchor.touchdown_done.all()
  # Repeated contact cannot produce a repeated event penalty.
  torch.testing.assert_close(support_anchor_touchdown_cost(env), torch.zeros(2))
  term.anchor.reset()
  env.scene['feet_ground_contact'].data.force[:, 0, 2] = 0
  term.vel_command_b[:] = torch.tensor([0., 0., -1.])
  term.angular_time_left[:] = .01
  term.compute(.02)
  assert not term.anchor.touchdown_done.any()
  # Even with body and other foot aligned, support yaw drift violates alignment.
  data = env.scene['robot'].data
  data.root_link_quat_w = quat(term.anchor.yaw)
  data.body_link_quat_w = quat(torch.stack((term.anchor.yaw, term.anchor.yaw + .1), dim=1))
  env.scene['feet_ground_contact'].data.force[:, 0, 2] = 2
  assert (support_anchor_touchdown_cost(env) > 1).all()


def test_aligned_touchdown_is_free_and_initial_double_support_is_not_a_new_event():
  env, term, _ = make_env()
  term.compute(.02)
  data = env.scene['robot'].data
  data.root_link_quat_w = quat(term.anchor.yaw)
  data.body_link_quat_w = quat(term.anchor.yaw[:, None].expand(-1, 2))
  env.scene['feet_ground_contact'].data.force[:, 0, 2] = 50
  torch.testing.assert_close(support_anchor_touchdown_cost(env), torch.zeros(2))
  assert term.anchor.touchdown_done.all()
  # If the other foot is already grounded at activation, do not retroactively
  # penalize a contact that happened before the alignment penalties started.
  env, term, _ = make_env()
  env.scene['feet_ground_contact'].data.force[:, 0, 2] = 50
  term.compute(.02)
  torch.testing.assert_close(support_anchor_touchdown_cost(env), torch.zeros(2))
  assert not term.anchor.touchdown_done.any()
  env.scene['feet_ground_contact'].data.force[:, 0, 2] = 0
  support_anchor_touchdown_cost(env)
  env.scene['feet_ground_contact'].data.force[:, 0, 2] = 2
  assert (support_anchor_touchdown_cost(env) > 1).all()
