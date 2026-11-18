"""Environment timing fixes and terminal AMP transition handling."""

from copy import deepcopy

import torch

from mjlab.actuator import DelayedActuator
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.observation_manager import ObservationManager
from rsl_rl.runners.amp_variants import amp_training_semantics


def amp_env_class(env_cfg, agent_cfg):
  """Select reset/AMP ordering consistently for training and play."""
  semantics = amp_training_semantics(getattr(agent_cfg, "amp_training_variant", "c2_amp_fixed"))
  if "amp" in env_cfg.observations and semantics.pre_reset_transitions:
    return AmpManagerBasedRlEnv
  return CorrectedManagerBasedRlEnv


def _seed_delay_buffer_rows(delay_buffer, values, env_ids):
  """Fill selected delay histories without advancing the shared buffer clock."""
  circular = delay_buffer._buffer
  if circular._buffer is None:
    circular._pointer = 0
    circular._buffer = torch.zeros(
      (circular.max_length, *values.shape),
      dtype=values.dtype,
      device=values.device,
    )
  circular._buffer[:, env_ids] = values[env_ids]
  circular._num_pushes[env_ids] = circular.max_length
  delay_buffer._step_count[env_ids] = 0


def _seed_reset_actuator_delays(env, env_ids):
  """Start reset rows from a hold command and leave all other rows untouched."""
  for entity in env.scene.entities.values():
    for actuator in entity.actuators:
      if not isinstance(actuator, DelayedActuator):
        continue
      command = actuator.get_command(entity.data)
      initial_targets = {
        "position": command.pos,
        "velocity": torch.zeros_like(command.vel),
        "effort": torch.zeros_like(command.effort_target),
      }
      for target, delay_buffer in actuator._delay_buffers.items():
        _seed_delay_buffer_rows(delay_buffer, initial_targets[target], env_ids)


class CorrectedManagerBasedRlEnv(ManagerBasedRlEnv):
  """Keep physics-derived rewards and actuator delay clocks on physical time."""

  def reset(self, *, seed=None, env_ids=None, options=None):
    del options
    if env_ids is None:
      env_ids = torch.arange(self.num_envs, dtype=torch.int64, device=self.device)
    if seed is not None:
      self.seed(seed)
    self._reset_idx(env_ids)
    # Reset state is already in simulator memory.  Writing controls here would
    # append a fictitious, non-physical sample to every delayed actuator.
    self.sim.forward()
    self.sim.sense()
    self.obs_buf = self.observation_manager.compute(update_history=True)
    return self.obs_buf, self.extras

  def step(self, action):
    self.action_manager.process_action(action.to(self.device))

    for _ in range(self.cfg.decimation):
      self._sim_step_counter += 1
      self.action_manager.apply_action()
      self.scene.write_data_to_sim()
      self.sim.step()
      # mj_step integrates qpos/qvel after its internal forward pass.  Refresh
      # derived poses, velocities and sensor data before recording this substep.
      self.sim.forward()
      self.scene.update(dt=self.physics_dt)

    self.episode_length_buf += 1
    self.common_step_counter += 1

    self.reset_buf = self.termination_manager.compute()
    self.reset_terminated = self.termination_manager.terminated
    self.reset_time_outs = self.termination_manager.time_outs
    self.reward_buf = self.reward_manager.compute(dt=self.step_dt)
    self.metrics_manager.compute()

    reset_env_ids = self.reset_buf.nonzero(as_tuple=False).squeeze(-1)
    if len(reset_env_ids) > 0:
      self._reset_idx(reset_env_ids)
      # Refresh reset rows for observations without evaluating actuators.  The
      # latter would advance every environment's delay queue without a sim step.
      self.sim.forward()

    self.command_manager.compute(dt=self.step_dt)
    if "step" in self.event_manager.available_modes:
      self.event_manager.apply(mode="step", dt=self.step_dt)
    if "interval" in self.event_manager.available_modes:
      self.event_manager.apply(mode="interval", dt=self.step_dt)

    self.sim.sense()
    self.obs_buf = self.observation_manager.compute(update_history=True)
    return (
      self.obs_buf,
      self.reward_buf,
      self.reset_terminated,
      self.reset_time_outs,
      self.extras,
    )

  def _reset_idx(self, env_ids=None):
    super()._reset_idx(env_ids)
    if env_ids is None:
      env_ids = torch.arange(self.num_envs, dtype=torch.int64, device=self.device)
    _seed_reset_actuator_delays(self, env_ids)


class AmpManagerBasedRlEnv(CorrectedManagerBasedRlEnv):
  """Preserve terminal AMP histories while returning reset observations to PPO.

  The upstream environment resets before computing observations. Its returned
  AMP history therefore describes the next episode on done rows. Capture only
  those rows in the pre-reset hook, without pushing any observation histories
  twice or duplicating the simulator's step implementation.
  """

  def __init__(self, *args, **kwargs):
    self._amp_step_active = False
    super().__init__(*args, **kwargs)
    group = self.cfg.observations["amp"]
    if not group.concatenate_terms or group.history_ordering != "time":
      raise ValueError("AMP transitions require concatenated, time-major history.")
    if not group.history_length or group.history_length < 1:
      raise ValueError("AMP transitions require a positive group history length.")
    if group.enable_corruption or any(t.delay_max_lag > 0 for t in group.terms.values()):
      raise ValueError("AMP physical observations must not have noise or delay.")
    self._amp_history_length = group.history_length
    # A separate, history-free manager shares the exact observation definitions
    # (including clip/scale), but never advances the policy/AMP history buffers.
    frame_group = deepcopy(group)
    frame_group.history_length = 0
    self._amp_frame_manager = ObservationManager({"amp": frame_group}, self)

  def step(self, action):
    self._amp_previous_obs = self.obs_buf["amp"]
    self._amp_terminal_ids = None
    self._amp_terminal_obs = None
    self._amp_step_active = True
    try:
      obs, reward, terminated, truncated, extras = super().step(action)
    finally:
      self._amp_step_active = False
    transition = obs["amp"]
    if self._amp_terminal_ids is not None:
      transition = transition.clone()
      transition[self._amp_terminal_ids] = self._amp_terminal_obs
    extras["amp_transition_obs"] = transition
    return obs, reward, terminated, truncated, extras

  def _reset_idx(self, env_ids=None):
    if self._amp_step_active:
      current = self._amp_frame_manager.compute_group("amp")
      previous = self._amp_previous_obs.reshape(
        self.num_envs, self._amp_history_length, -1
      )
      self._amp_terminal_ids = env_ids.clone()
      self._amp_terminal_obs = torch.cat(
        (previous[env_ids, 1:], current[env_ids, None]), dim=1
      ).flatten(1)
    super()._reset_idx(env_ids)
