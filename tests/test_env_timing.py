"""Regressions for physics-state rewards and reset-safe actuator delays."""

from types import SimpleNamespace

import torch

from mjlab.utils.buffers import DelayBuffer
from src.tasks.amp_loco.amp_env import (
  AmpManagerBasedRlEnv,
  CorrectedManagerBasedRlEnv,
  _seed_delay_buffer_rows,
  amp_env_class,
)


class _ActionManager:
  def __init__(self, events):
    self.events = events

  def process_action(self, action):
    self.events.append("process")

  def apply_action(self):
    self.events.append("apply")


class _Simulation:
  def __init__(self, events):
    self.events = events
    self.forward_count = 0
    self.device = "cpu"

  def step(self):
    self.events.append("step")

  def forward(self):
    self.forward_count += 1
    self.events.append("forward")

  def sense(self):
    self.events.append("sense")


class _Scene:
  def __init__(self, events):
    self.events = events
    self.write_count = 0

  def write_data_to_sim(self):
    self.write_count += 1
    self.events.append("write")

  def update(self, dt):
    self.events.append("update")


def _make_env(reset_buf):
  events = []
  env = object.__new__(CorrectedManagerBasedRlEnv)
  env.cfg = SimpleNamespace(
    decimation=4,
    sim=SimpleNamespace(mujoco=SimpleNamespace(timestep=0.005)),
  )
  env.action_manager = _ActionManager(events)
  env.scene = _Scene(events)
  env.sim = _Simulation(events)
  env.termination_manager = SimpleNamespace(
    compute=lambda: events.append("termination") or reset_buf,
    terminated=torch.zeros_like(reset_buf),
    time_outs=torch.zeros_like(reset_buf),
  )
  env.reward_manager = SimpleNamespace(
    compute=lambda dt: events.append("reward") or torch.zeros(len(reset_buf))
  )
  env.metrics_manager = SimpleNamespace(compute=lambda: events.append("metrics"))
  env.command_manager = SimpleNamespace(compute=lambda dt: events.append("command"))
  env.event_manager = SimpleNamespace(available_modes=())
  env.observation_manager = SimpleNamespace(
    compute=lambda update_history: events.append("observation") or {"policy": torch.zeros(1)}
  )
  env._sim_step_counter = 0
  env.common_step_counter = 0
  env.episode_length_buf = torch.zeros(len(reset_buf), dtype=torch.long)
  env.extras = {}
  return env, events


def test_all_amp_variants_use_corrected_environment_timing():
  env_cfg = SimpleNamespace(observations={"amp": object()})
  normal = SimpleNamespace(amp_training_variant="c2")
  pre_reset = SimpleNamespace(amp_training_variant="c2_amp_fixed")

  assert amp_env_class(env_cfg, normal) is CorrectedManagerBasedRlEnv
  assert amp_env_class(env_cfg, pre_reset) is AmpManagerBasedRlEnv


def test_reward_runs_after_four_post_integration_forwards():
  env, events = _make_env(torch.tensor([False, False]))

  env.step(torch.zeros(2, 1))

  assert env.scene.write_count == 4
  assert env.sim.forward_count == 4
  assert events.count("update") == 4
  assert events.index("termination") > max(i for i, event in enumerate(events) if event == "forward")
  assert events.index("reward") > events.index("termination")


def test_episode_reset_does_not_write_or_advance_controls_again():
  env, events = _make_env(torch.tensor([False, True]))
  reset_ids = []
  env._reset_idx = lambda ids: reset_ids.extend(ids.tolist())

  env.step(torch.zeros(2, 1))

  assert reset_ids == [1]
  assert env.scene.write_count == 4
  assert env.sim.forward_count == 5  # Four physical states plus refreshed reset state.
  assert events[events.index("termination") :].count("write") == 0


def test_seed_delay_rows_does_not_advance_other_environments():
  delay = DelayBuffer(
    min_lag=2,
    max_lag=8,
    batch_size=3,
    device="cpu",
    hold_prob=1.0,
    update_period=1_000_000_000,
    per_env_phase=False,
  )
  for value in range(4):
    delay.append(torch.full((3, 1), float(value + 1)))
    delay.compute()

  before = delay._buffer._buffer.clone()
  before_steps = delay._step_count.clone()
  reset_ids = torch.tensor([1])
  delay.reset(reset_ids)
  delay.set_lags(torch.tensor([4]), reset_ids)
  _seed_delay_buffer_rows(
    delay,
    torch.tensor([[100.0], [200.0], [300.0]]),
    reset_ids,
  )

  assert torch.equal(delay._buffer._buffer[:, 0], before[:, 0])
  assert torch.equal(delay._buffer._buffer[:, 2], before[:, 2])
  assert torch.all(delay._buffer._buffer[:, 1] == 200.0)
  assert delay._buffer.current_length.tolist() == [4, 9, 4]
  assert delay._step_count.tolist() == [before_steps[0].item(), 0, before_steps[2].item()]

  delay.append(torch.tensor([[101.0], [201.0], [301.0]]))
  output = delay.compute()
  assert output[1].item() == 200.0
