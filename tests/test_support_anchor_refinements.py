"""Validate pitch isolation and the timing/frames of smooth turn-stop goals."""
from dataclasses import asdict
from types import SimpleNamespace as NS
import math

import torch
import src.tasks  # noqa: F401
from mjlab.tasks.registry import load_env_cfg
from src.tasks.amp_loco.mdp.support_anchor import (
  StopSupportAnchor, alignment_heading_targets, alignment_hip_heading_targets, alignment_landing_deadline,
  configure_support_anchor_training, continuous_stop_yaw_cost, quintic_progress, support_anchor_cost,
  support_anchor_touchdown_cost, support_ready_stationary_velocity_cost, wrap_angle,
)
from src.tasks.amp_loco.mdp.refinement import speed_scaled_feet_air_time_excess
from test_support_anchor import make_env, quat


def smooth_env():
  env, term, cfg = make_env()
  term.cfg.anchor_smooth_heading = True
  env.scene['feet_ground_contact'].data.current_air_time = torch.tensor([[.18, 0.]] * env.num_envs)
  term.compute(.02)
  return env, term, cfg


def test_three_variants_are_controlled_additions_to_the_existing_anchor_recipe():
  base = load_env_cfg('l0_flat_amp')
  configure_support_anchor_training(base)
  for variant in ('pitch', 'smooth', 'both'):
    cfg = load_env_cfg('l0_flat_amp')
    configure_support_anchor_training(cfg, refinement=variant)
    pitch = variant in ('pitch', 'both')
    smooth = variant in ('smooth', 'both')
    assert ('stop_anchor_pitch' in cfg.rewards) == pitch
    assert cfg.commands['twist'].anchor_smooth_heading == smooth
    assert cfg.rewards['stop_anchor_position'].weight == -2000
    assert cfg.rewards['feet_air_time_excess'].params.get('stop_alignment_air_time', False) == smooth
    if pitch:
      assert cfg.rewards['stop_anchor_pitch'].weight == -10
      assert abs(cfg.rewards['stop_anchor_pitch'].params['reference_gravity_x'] - .011159576257815966) < 1e-12
    for name, original in base.rewards.items():
      actual = asdict(cfg.rewards[name])
      if name == 'feet_air_time_excess' and smooth:
        assert actual['params'].pop('stop_alignment_air_time') is True
      assert actual == asdict(original)
    assert {k: asdict(v) for k, v in cfg.observations.items()} == {
      k: asdict(v) for k, v in base.observations.items()
    }


def test_pitch_is_zero_at_reference_and_remains_active_for_a_settled_lean():
  env, term, _ = make_env()
  term.compute(.02)
  target = .011159576257815966
  env.scene['robot'].data.projected_gravity_b = torch.tensor([[target, 0., -1.], [-.5, 0., -math.sqrt(.75)]])
  term.anchor.elapsed[:] = 3.  # still penalize an already stationary posture
  cost = support_anchor_cost(env, 'pitch', reference_gravity_x=target)
  torch.testing.assert_close(cost, torch.tensor([0., (.5 + target)**2]))
  term.anchor.active[:] = False
  term.anchor.pending[:] = True
  torch.testing.assert_close(support_anchor_cost(env, 'pitch', reference_gravity_x=target), torch.zeros(2))


def test_pos10_deadzone10_variant_changes_only_requested_anchor_terms():
  cfg = load_env_cfg('l0_flat_amp')
  configure_support_anchor_training(cfg, refinement='pitch-pos10-deadzone10')
  assert cfg.rewards['stop_anchor_position'].weight == -10
  pitch = cfg.rewards['stop_anchor_pitch']
  assert pitch.weight == -10
  assert math.isclose(pitch.params['pitch_deadzone_rad'], math.radians(10))
  assert cfg.commands['twist'].anchor_smooth_heading is False


def test_pos10_smooth_no_turn_push_preserves_baseline_except_requested_settings():
  from copy import deepcopy
  from src.tasks.amp_loco.mdp.stationary_pose_ablation import add_stationary_reference_pose
  base = load_env_cfg('l0_flat_amp')
  configure_support_anchor_training(base, 'pitch-pos10-deadzone10')
  cfg = load_env_cfg('l0_flat_amp')
  configure_support_anchor_training(cfg, 'pitch-pos10-deadzone10-smooth-no-turn-push')
  expected = deepcopy(base)
  expected.commands['twist'].anchor_smooth_heading = True
  expected.commands['twist'].anchor_smooth_fore_aft = True
  expected.rewards['feet_air_time_excess'].params['stop_alignment_air_time'] = True
  expected.events['push_robot'].params['exclude_turn_env'] = True
  expected.rewards['stop_anchor_fore_aft'].weight = -20
  add_stationary_reference_pose(expected)
  assert asdict(cfg) == asdict(expected)
  assert cfg.rewards['stop_anchor_fore_aft'].weight == -20


def test_pos10_smooth_no_turn_push_reference_pose_matches_archived_training():
  from pathlib import Path
  import yaml
  from src.tasks.amp_loco.mdp.stationary_pose_ablation import configure_turn_stop_experiment
  cfg = load_env_cfg('l0_flat_amp')
  configure_support_anchor_training(cfg, 'pitch-pos10-deadzone10-smooth-no-turn-push')
  actual = cfg.rewards['stationary_reference_pose']
  historical = load_env_cfg('l0_flat_amp')
  configure_turn_stop_experiment(historical, 'reference-pose')
  assert asdict(actual) == asdict(historical.rewards['stationary_reference_pose'])
  archive = Path(__file__).resolve().parents[1] / (
    'logs/rsl_rl/l0_flat_amp/'
    '2026-11-05_15-49-14_v5_c2_turnstop10_yaw5_reference-pose_4096_restart_fresh/'
    'params/env.yaml'
  )
  if not archive.exists():
    return
  saved = yaml.load(archive.read_text(), Loader=yaml.BaseLoader)['rewards']['stationary_reference_pose']
  assert actual.weight == float(saved['weight'])
  for name in ('reference_joint_pos', 'reference_projected_gravity'):
    assert actual.params[name] == tuple(map(float, saved['params'][name]))
  for name in (
    'reference_base_height', 'command_threshold', 'activation_delay_s',
    'orientation_weight', 'height_weight',
  ):
    assert actual.params[name] == float(saved['params'][name])
  assert actual.params['asset_cfg'].joint_names == tuple(saved['params']['asset_cfg']['joint_names'])


def test_immediate_reference_and_continuous_yaw_variants_are_isolated_additions():
  immediate = load_env_cfg('l0_flat_amp')
  configure_support_anchor_training(
    immediate, 'pitch-pos10-deadzone10-smooth-no-turn-push-refpose-immediate',
  )
  assert immediate.rewards['stationary_reference_pose'].params['activation_delay_s'] == 0.0
  assert 'stop_continuous_hip_yaw_zero' not in immediate.rewards
  assert 'stop_continuous_foot_yaw_alignment' not in immediate.rewards

  yaw = load_env_cfg('l0_flat_amp')
  configure_support_anchor_training(
    yaw, 'pitch-pos10-deadzone10-smooth-no-turn-push-refpose-immediate-continuous-yaw',
  )
  assert yaw.rewards['stationary_reference_pose'].params['activation_delay_s'] == 0.0
  assert yaw.rewards['stop_continuous_hip_yaw_zero'].weight == -1.0
  assert yaw.rewards['stop_continuous_foot_yaw_alignment'].weight == -5.0
  for key, reward in immediate.rewards.items():
    assert asdict(yaw.rewards[key]) == asdict(reward)


def test_continuous_yaw_cost_covers_pending_and_active_double_support():
  anchor = StopSupportAnchor(3, 'cpu')
  anchor.pending[0] = True
  anchor.active[1] = True
  term = NS(anchor=anchor)
  robot = NS(data=NS(
    joint_pos=torch.tensor([[.2, -.1], [.3, .4], [.5, .6]]),
    body_link_quat_w=quat(torch.tensor([[.3, -.2], [.4, .1], [.7, -.8]])),
  ))
  env = NS(
    scene={'robot': robot},
    command_manager=NS(get_term=lambda _: term),
  )
  hip_cfg = NS(name='robot', joint_ids=[0, 1])
  foot_cfg = NS(name='robot', body_ids=[0, 1])
  torch.testing.assert_close(
    continuous_stop_yaw_cost(env, hip_cfg, 'hip_yaw'),
    torch.tensor([.05, .25, 0.]),
  )
  torch.testing.assert_close(
    continuous_stop_yaw_cost(env, foot_cfg, 'foot_yaw_alignment'),
    torch.tensor([.25, .09, 0.]),
  )


def test_hip_yaw_smooth_variant_adds_only_quintic_task_space_heading_goal():
  base = load_env_cfg('l0_flat_amp')
  configure_support_anchor_training(base, 'pitch-pos10-deadzone10-smooth-no-turn-push')
  cfg = load_env_cfg('l0_flat_amp')
  configure_support_anchor_training(
    cfg, 'pitch-pos10-deadzone10-smooth-no-turn-push-hip-yaw-smooth',
  )
  assert cfg.commands['twist'].anchor_smooth_hip_heading is True
  assert cfg.rewards['stop_anchor_hip_heading'].weight == -5.0
  assert cfg.rewards['stop_anchor_hip_heading'].params == {
    'component': 'hip_heading', 'command_name': 'twist',
  }
  for key, reward in base.rewards.items():
    assert asdict(cfg.rewards[key]) == asdict(reward)


def test_hip_heading_target_uses_same_quintic_progress_and_extends_duration():
  anchor = StopSupportAnchor(1, 'cpu')
  previous = torch.tensor([[0., 0., 1.]])
  zero = torch.zeros(1, 3)
  foot_pos = torch.zeros(1, 2, 3)
  foot_yaw = torch.tensor([[.2, -.1]])
  hip_yaw = torch.tensor([[-.8, .6]])
  anchor.update(
    previous, zero, foot_pos, foot_yaw, torch.ones(1, 2, dtype=torch.bool), .02,
    body_yaw=torch.tensor([.1]), hip_yaws=hip_yaw, current_air_time=torch.zeros(1, 2),
    smooth_heading=True, smooth_hip_heading=True,
  )
  # Left foot is the +yaw anchor. Its 1 rad hip-heading error sets duration.
  assert math.isclose(float(anchor.alignment_duration[0]), 1.875 / 3.0, rel_tol=1e-6)
  term = NS(anchor=anchor)
  torch.testing.assert_close(alignment_hip_heading_targets(term), hip_yaw)
  anchor.elapsed[:] = anchor.alignment_duration / 2
  torch.testing.assert_close(
    alignment_hip_heading_targets(term), torch.tensor([[-.3, .4]]), atol=1e-6, rtol=0,
  )
  anchor.elapsed[:] = anchor.alignment_duration
  torch.testing.assert_close(
    alignment_hip_heading_targets(term), torch.tensor([[.2, .2]]), atol=1e-6, rtol=0,
  )


def test_no_turn_push_filters_specialists_but_keeps_regular_pushes(monkeypatch):
  from src.tasks.amp_loco.mdp import refinement
  term = NS(turn_env=torch.tensor([True, False, False, False]),
            transition_env=torch.tensor([False, True, False, False]),
            turn_stop_env=torch.tensor([False, False, True, False]))
  env = NS(command_manager=NS(get_term=lambda _: term))
  calls = []
  monkeypatch.setattr(refinement, 'push_by_setting_velocity',
                      lambda env, ids, **kwargs: calls.append((ids.clone(), kwargs)))
  # Use shuffled subsets to catch accidental global/local mask indexing.
  refinement.push_refinement_robot(env, torch.tensor([3, 0, 2]),
                                   exclude_turn_env=True, velocity_range={'x': (-1, 1)})
  assert calls[0][0].tolist() == [3]
  assert calls[0][1] == {'velocity_range': {'x': (-1, 1)}}
  refinement.push_refinement_robot(env, torch.tensor([0, 1, 2]), exclude_turn_env=True)
  assert len(calls) == 1
  refinement.push_refinement_robot(env, torch.arange(4))
  assert calls[-1][0].tolist() == [0, 3]


def test_pitch_deadzone_uses_angular_error_from_reference():
  env, term, _ = make_env()
  term.compute(.02)
  reference_pitch = math.asin(.011159576257815966)
  pitches = torch.tensor([reference_pitch + math.radians(9), reference_pitch - math.radians(12)])
  env.scene['robot'].data.projected_gravity_b = torch.stack(
    (pitches.sin(), torch.zeros_like(pitches), -pitches.cos()), dim=1
  )
  cost = support_anchor_cost(
    env, 'pitch', reference_gravity_x=.011159576257815966,
    pitch_deadzone_rad=math.radians(10),
  )
  torch.testing.assert_close(cost, torch.tensor([0., math.radians(2) ** 2]), atol=1e-7, rtol=0)


def test_quintic_reference_is_monotone_and_has_smooth_endpoints():
  time = torch.linspace(-.1, 1.1, 12001, dtype=torch.float64)
  progress = quintic_progress(time, torch.ones_like(time))
  speed = torch.gradient(progress, spacing=(time,))[0]
  accel = torch.gradient(speed, spacing=(time,))[0]
  assert (progress[1:] >= progress[:-1]).all()
  assert progress.min() == 0 and progress.max() == 1
  for endpoint in (0., 1.):
    i = torch.argmin(abs(time - endpoint))
    assert abs(speed[i]) < 1e-5
    assert abs(accel[i]) < .02


def test_fore_aft_target_uses_same_quintic_alignment_progress():
  env, term, _ = make_env()
  term.cfg.anchor_smooth_heading = True
  term.cfg.anchor_smooth_fore_aft = True
  env.scene['feet_ground_contact'].data.current_air_time = torch.zeros(env.num_envs, 2)
  robot = env.scene['robot'].data
  robot.body_link_pos_w[:, 0] = torch.tensor([.12, 0., .03])
  robot.body_link_pos_w[:, 1] = torch.tensor([0., 0., .03])
  robot.body_link_quat_w[:] = quat(torch.zeros(env.num_envs, 2))
  robot.root_link_quat_w[:] = quat(torch.zeros(env.num_envs))
  term.compute(.02)
  torch.testing.assert_close(term.anchor.other_start_fore_aft, torch.full((2,), .12))
  torch.testing.assert_close(support_anchor_cost(env, 'fore_aft'), torch.zeros(2))
  term.anchor.elapsed[:] = term.anchor.alignment_duration / 2
  torch.testing.assert_close(
    support_anchor_cost(env, 'fore_aft'), torch.full((2,), .06 ** 2), atol=1e-7, rtol=0,
  )
  term.anchor.elapsed[:] = term.anchor.alignment_duration
  torch.testing.assert_close(
    support_anchor_cost(env, 'fore_aft'), torch.full((2,), .12 ** 2), atol=1e-7, rtol=0,
  )


def test_duration_respects_three_radian_reference_speed_for_large_angle_and_wraps_shortest():
  env, term, _ = smooth_env()
  anchor = term.anchor
  # Reference from +170 to -170 degrees must travel +20 degrees, not -340.
  anchor.body_start_yaw[:] = math.radians(170)
  anchor.other_start_yaw[:] = math.radians(110)
  anchor.yaw[:] = math.radians(-170)
  angle = math.radians(80)
  anchor.alignment_duration[:] = 1.875 * angle / 3
  duration = float(anchor.alignment_duration[0])
  assert duration > .85
  values=[]
  for time in torch.linspace(0, duration, 1001):
    anchor.elapsed[:] = time
    body, other = alignment_heading_targets(term)
    values.append([body[0].item(), other[0].item()])
  values=torch.tensor(values)
  speed=torch.diff(values,dim=0)/(duration/1000)
  assert speed.abs().max() <= 3.001
  torch.testing.assert_close(wrap_angle(values[-1]), torch.full((2,), math.radians(-170)), atol=1e-6, rtol=0)
  assert abs(values[-1, 0] - values[0, 0] - math.radians(20)) < 1e-6


def test_smooth_capture_occurs_at_designated_landing_and_partial_reset_clears_plan():
  anchor=StopSupportAnchor(2, 'cpu')
  previous=torch.tensor([[0.,0.,1.],[0.,0.,-1.]])
  zero=torch.zeros(2,3);pos=torch.zeros(2,2,3);yaw=torch.zeros(2,2)
  contacts=torch.tensor([[False,True],[True,False]])
  kwargs=dict(smooth_heading=True,body_yaw=torch.zeros(2),current_air_time=torch.zeros(2,2))
  anchor.update(previous,zero,pos,yaw,contacts,.02,**kwargs)
  assert anchor.pending.all() and (anchor.alignment_duration==0).all()
  yaw[0]=torch.tensor([.2,-1.]);yaw[1]=torch.tensor([1.,-.2])
  kwargs['body_yaw']=torch.tensor([.1,-.1]);kwargs['current_air_time']=torch.tensor([[0.,.3],[.4,0.]])
  anchor.update(zero,zero,pos,yaw,torch.ones_like(contacts),.02,**kwargs)
  torch.testing.assert_close(anchor.body_start_yaw, torch.tensor([.1,-.1]))
  torch.testing.assert_close(anchor.other_start_yaw, torch.tensor([-1.,1.]))
  torch.testing.assert_close(anchor.other_airtime_at_start, torch.tensor([.3,.4]))
  assert (anchor.alignment_duration >= .75).all()
  anchor.reset(torch.tensor([0]))
  assert anchor.alignment_duration[0] == 0 and anchor.other_airtime_at_start[0] == 0
  assert anchor.alignment_duration[1] > 0


def test_intermediate_target_avoids_early_final_heading_pull_but_landing_checks_final_goal():
  env, term, _ = smooth_env()
  # At activation, body/other foot are at their own start poses.
  for name in ('body_heading','other_heading','pre_touchdown'):
    torch.testing.assert_close(support_anchor_cost(env,name),torch.zeros(2),atol=1e-7,rtol=0)
  # Premature actual touchdown must still be evaluated against the final goal.
  env.scene['feet_ground_contact'].data.force[:,0,2]=50
  assert (support_anchor_touchdown_cost(env)>1).all()
  term.anchor.elapsed[:] = term.anchor.alignment_duration
  body, other=alignment_heading_targets(term)
  torch.testing.assert_close(wrap_angle(body-term.anchor.yaw),torch.zeros(2),atol=1e-7,rtol=0)
  torch.testing.assert_close(wrap_angle(other-term.anchor.yaw),torch.zeros(2),atol=1e-7,rtol=0)


def test_deadline_and_velocity_grace_wait_for_long_alignment():
  env,term,_=smooth_env()
  term.anchor.alignment_duration[:]=1.5
  deadline=alignment_landing_deadline(term,.35)
  torch.testing.assert_close(deadline,torch.full((2,),1.65))
  def original(env,command_name,**kwargs):return torch.ones(2)
  term.anchor.elapsed[:]=1.2
  torch.testing.assert_close(support_anchor_cost(env,'landing_overdue'),torch.zeros(2))
  torch.testing.assert_close(support_ready_stationary_velocity_cost(env,original),torch.zeros(2))
  term.anchor.elapsed[:]=1.7
  assert (support_anchor_cost(env,'landing_overdue')>0).all()
  torch.testing.assert_close(support_ready_stationary_velocity_cost(env,original),torch.ones(2))


def test_airtime_extension_only_for_unlanded_other_foot_of_active_stop():
  command=torch.tensor([[0.,0.,0.],[1.6,0.,0.],[0.,0.,0.],[0.,0.,0.]])
  anchor=StopSupportAnchor(4,'cpu');anchor.active[:]=torch.tensor([True,False,False,True])
  anchor.pending[2]=True;anchor.touchdown_done[3]=True
  anchor.alignment_duration[:]=.85;anchor.other_airtime_at_start[:]=.2
  term=NS(anchor=anchor,foot_sensor_ids=[0,1],cfg=NS(anchor_smooth_heading=True,anchor_landing_margin_s=.15))
  env=NS(scene={'feet':NS(data=NS(current_air_time=torch.tensor([[.3,.7]]*4)))},command_manager=NS(get_command=lambda _:command,get_term=lambda _:term))
  ordinary=speed_scaled_feet_air_time_excess(env,'feet')
  extended=speed_scaled_feet_air_time_excess(env,'feet',stop_alignment_air_time=True)
  torch.testing.assert_close(extended,torch.tensor([.08,.64,.56,.56]),atol=1e-6,rtol=0)
  torch.testing.assert_close(extended[1:],ordinary[1:])
  term.foot_sensor_ids = [1,0]
  env.scene['feet'].data.current_air_time = env.scene['feet'].data.current_air_time[:,[1,0]]
  reordered=speed_scaled_feet_air_time_excess(env,'feet',stop_alignment_air_time=True)
  torch.testing.assert_close(reordered,extended)


def test_smooth_targets_are_yaw_rotation_and_reflection_equivariant():
  env,term,_=smooth_env();a=term.anchor
  a.elapsed[:]=a.alignment_duration*.35
  body,other=alignment_heading_targets(term)
  original=(body.clone(),other.clone())
  a.body_start_yaw+=2.;a.other_start_yaw+=2.;a.yaw+=2.
  for x,y in zip(alignment_heading_targets(term),original):
    torch.testing.assert_close(wrap_angle(x-y),torch.full((2,),2.),atol=1e-6,rtol=0)
  a.body_start_yaw*=-1;a.other_start_yaw*=-1;a.yaw*=-1
  for x,y in zip(alignment_heading_targets(term),original):
    torch.testing.assert_close(wrap_angle(x+y+2),torch.zeros(2),atol=1e-6,rtol=0)


def test_reference_variant_preserves_both_and_matches_archived_pose_settings():
  from pathlib import Path
  import yaml
  from src.tasks.amp_loco.mdp.stationary_pose_ablation import configure_turn_stop_experiment
  base = load_env_cfg('l0_flat_amp')
  configure_support_anchor_training(base, 'both')
  cfg = load_env_cfg('l0_flat_amp')
  configure_support_anchor_training(cfg, 'both-reference')
  assert set(cfg.rewards) == set(base.rewards) | {'stationary_reference_pose'}
  for key, reward in base.rewards.items():
    assert asdict(cfg.rewards[key]) == asdict(reward)
  assert asdict(cfg.commands['twist']) == asdict(base.commands['twist'])
  assert asdict(cfg.observations['actor']) == asdict(base.observations['actor'])
  historical = load_env_cfg('l0_flat_amp')
  configure_turn_stop_experiment(historical, 'reference-pose')
  actual = cfg.rewards['stationary_reference_pose']
  assert asdict(actual) == asdict(historical.rewards['stationary_reference_pose'])
  archive = Path(__file__).resolve().parents[1] / 'logs/rsl_rl/l0_flat_amp/2026-11-05_15-49-14_v5_c2_turnstop10_yaw5_reference-pose_4096_restart_fresh/params/env.yaml'
  if archive.exists():
    saved = yaml.load(archive.read_text(), Loader=yaml.BaseLoader)['rewards']['stationary_reference_pose']
    assert actual.weight == float(saved['weight'])
    for name in ('reference_joint_pos', 'reference_projected_gravity'):
      assert actual.params[name] == tuple(map(float, saved['params'][name]))
    for name in ('reference_base_height', 'command_threshold', 'activation_delay_s', 'orientation_weight', 'height_weight'):
      assert actual.params[name] == float(saved['params'][name])
    assert actual.params['asset_cfg'].joint_names == tuple(saved['params']['asset_cfg']['joint_names'])
