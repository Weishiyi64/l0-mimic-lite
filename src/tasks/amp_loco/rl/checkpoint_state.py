"""Nominal deployment parameters and curriculum state for AMP checkpoints."""

from copy import deepcopy
from dataclasses import asdict

import torch

from mjlab.actuator import DelayedActuator, IdealPdActuator
from mjlab.rl.exporter_utils import get_base_metadata


def deployment_metadata(env, run_path="local"):
  metadata = get_base_metadata(env, run_path)
  names = metadata["joint_names"]
  for wrapped in env.scene["robot"].actuators:
    actuator = wrapped.base_actuator if isinstance(wrapped, DelayedActuator) else wrapped
    if isinstance(actuator, IdealPdActuator):
      # MuJoCo's torque motor has gain 1/bias 0. PD is computed in Python;
      # export nominal gains, not engine gains or one randomized environment.
      for name in actuator.target_names:
        i = names.index(name)
        metadata["joint_stiffness"][i] = float(actuator.cfg.stiffness)
        metadata["joint_damping"][i] = float(actuator.cfg.damping)
  metadata["deployment_metadata_version"] = 1
  return metadata


def training_state(env):
  """Capture mutable curriculum parameters; simulation trajectories are not saved."""
  rewards = {}
  for name in env.reward_manager.active_terms:
    term = env.reward_manager.get_term_cfg(name)
    rewards[name] = {
      "weight": term.weight,
      "scalar_params": {k: v for k, v in term.params.items()
                        if isinstance(v, (bool, int, float)) or v is None},
    }
  commands = {}
  for name in env.command_manager.active_terms:
    term = env.command_manager.get_term(name)
    if hasattr(term.cfg, "ranges"):
      commands[name] = asdict(term.cfg.ranges)
  return {
    "version": 1, "rewards": rewards, "command_ranges": commands,
    "common_step_counter": env.common_step_counter,
    "sim_step_counter": env._sim_step_counter,
  }


def restore_training_state(env, state):
  if state["version"] != 1:
    raise ValueError("Unsupported AMP environment checkpoint state version")
  for name, saved in state["rewards"].items():
    term = env.reward_manager.get_term_cfg(name)
    term.weight = saved["weight"]
    term.params.update(deepcopy(saved["scalar_params"]))
  for name, saved in state["command_ranges"].items():
    ranges = env.command_manager.get_term(name).cfg.ranges
    for key, value in saved.items():
      if not hasattr(ranges, key):
        raise ValueError(f"Unknown saved command range: {name}/{key}")
      setattr(ranges, key, deepcopy(value))
  env.common_step_counter = state["common_step_counter"]
  env._sim_step_counter = state["sim_step_counter"]
  # The wrapper already reset the fresh environment before runner.load().
  # Resample so its first actions use the restored command ranges as well.
  env.command_manager.reset(torch.arange(env.num_envs, device=env.device))
  env.observation_manager.reset()
  env.obs_buf = env.observation_manager.compute(update_history=True)


def onnx_metadata(metadata):
  # The upstream helper rounds lists to three decimals. Keep the complete
  # nominal action scales and PD parameters in the deployment contract.
  return {key: ",".join(str(x) for x in value) if isinstance(value, list) else value
          for key, value in metadata.items()}
