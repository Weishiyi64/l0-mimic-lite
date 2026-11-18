import pytest

import src.tasks  # noqa: F401
from mjlab.actuator import DelayedActuatorCfg
from mjlab.tasks.registry import load_env_cfg

from scripts.train import configure_hip_roll_yaw_kd


def _nominal_damping_by_pattern(cfg):
  values = {}
  for wrapped in cfg.scene.entities["robot"].articulation.actuators:
    actuator = wrapped.base_cfg if isinstance(wrapped, DelayedActuatorCfg) else wrapped
    values[tuple(actuator.target_names_expr)] = actuator.damping
  return values


def test_hip_roll_yaw_kd_override_changes_only_requested_actuators():
  cfg = load_env_cfg("l0_flat_amp")
  before = _nominal_damping_by_pattern(cfg)
  configure_hip_roll_yaw_kd(cfg, 1.0)
  after = _nominal_damping_by_pattern(cfg)

  changed = {
    pattern for pattern in before
    if after[pattern] != before[pattern]
  }
  assert changed == {
    (".*_hip_roll_joint",),
    (".*_hip_yaw_joint",),
  }
  assert after[(".*_hip_roll_joint",)] == 1.0
  assert after[(".*_hip_yaw_joint",)] == 1.0


@pytest.mark.parametrize("value", [-1.0, float("inf"), float("nan")])
def test_hip_roll_yaw_kd_override_rejects_invalid_value(value):
  with pytest.raises(ValueError):
    configure_hip_roll_yaw_kd(load_env_cfg("l0_flat_amp"), value)
