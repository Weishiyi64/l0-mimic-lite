# Explicit TN Motor Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace L0_V2's builtin position actuator route with explicit motor torque computation clipped by the provided exact multi-point TN curves.

**Architecture:** Add one L0_V2-specific actuator cfg/class that reuses `mjlab.actuator.IdealPdActuator`'s explicit MuJoCo `<motor>` route and only replaces effort clipping with symmetric piecewise-linear TN clipping. Update L0_V2 constants to use that actuator by default on this branch, remove training action target-rate hard constraints, keep actual joint overspeed rewards using TN `max_speed`, and remove target-rate/target-jerk overspeed rewards.

**Tech Stack:** Python dataclasses, PyTorch tensors, MuJoCo/mjlab actuator API, `unittest`/pytest-style regression tests, existing `src.assets.robots.l0_v2` and `src.tasks.tracking.config.l0_v2` modules.

---

## File Structure

- Create `unitree_rl_mjlab/src/assets/robots/l0_v2/tn_actuator.py`
  - Owns the L0_V2 explicit TN actuator implementation.
  - Exposes `TnMotorTable`, `L0V2TnMotorActuatorCfg`, `L0V2TnMotorActuator`, and `interpolate_tn_torque`.
  - Keeps the implementation concrete to L0_V2 rather than adding a general motor framework.

- Modify `unitree_rl_mjlab/src/assets/robots/l0_v2/l0_v2_constants.py`
  - Stores the provided joint torque limits, motor TN tables, and joint motor type mapping.
  - Replaces every `BuiltinPositionActuatorCfg` L0_V2 actuator cfg with `L0V2TnMotorActuatorCfg`.
  - Exports `L0_V2_ACTION_VELOCITY_LIMIT` as TN table max-speed values for actual joint overspeed rewards.
  - Keeps `L0_V2_ACTION_SCALE` computed from actuator `effort_limit` and `stiffness`.

- Modify `unitree_rl_mjlab/src/tasks/tracking/config/l0_v2/env_cfgs.py`
  - Stops setting `joint_pos_action.velocity_limit` for staged training tasks.
  - Keeps actual motor/joint velocity overspeed rewards.
  - Removes target-rate and target-jerk overspeed reward additions from L0_V2 Stage III paths.

- Modify `unitree_rl_mjlab/tests/test_l0_v2_wo_estimation_tasks.py`
  - Updates stage config assertions for no action target-rate hard limits.
  - Updates expected velocity limits to TN max-speed values.
  - Asserts target-rate/target-jerk overspeed rewards are absent while actual joint overspeed rewards remain.

- Modify `unitree_rl_mjlab/tests/test_l0_v2_sequential_handoff.py`
  - Updates sequential Stage-II assertions so the task no longer expects Stage-I 2x action target-rate hard limits.

- Create `unitree_rl_mjlab/tests/test_l0_v2_tn_actuator.py`
  - Tests exact multi-point interpolation, symmetric clipping, per-joint motor-type resolution, and default L0_V2 actuator cfg type.

---

### Task 1: Add Failing TN Actuator Unit Tests

**Files:**
- Create: `unitree_rl_mjlab/tests/test_l0_v2_tn_actuator.py`
- Do not modify production files in this task.

- [ ] **Step 1: Write the failing tests**

Create `unitree_rl_mjlab/tests/test_l0_v2_tn_actuator.py`:

```python
from __future__ import annotations

import unittest

import torch


class L0V2TnActuatorTest(unittest.TestCase):
  def test_piecewise_interpolation_preserves_exact_multi_point_curve(self):
    from src.assets.robots.l0_v2.tn_actuator import (
      TnMotorTable,
      interpolate_tn_torque,
    )

    table = TnMotorTable(
      speed=(0.00, 0.31, 10.79, 15.50, 19.58, 21.666),
      torque=(12.0, 12.0, 9.0, 6.0, 3.0, 0.0),
      max_speed=21.666,
    )
    speed = torch.tensor(
      [[0.0, 0.31, 5.55, 10.79, 13.145, 15.50, 17.54, 19.58, 21.666, 30.0]],
      dtype=torch.float32,
    )

    torque = interpolate_tn_torque(speed, table)

    expected = torch.tensor(
      [[12.0, 12.0, 10.5, 9.0, 7.5, 6.0, 4.5, 3.0, 0.0, 0.0]],
      dtype=torch.float32,
    )
    torch.testing.assert_close(torque, expected, rtol=1.0e-5, atol=1.0e-5)

  def test_symmetric_tn_clip_uses_absolute_speed_for_both_torque_signs(self):
    from src.assets.robots.l0_v2.tn_actuator import (
      TnMotorTable,
      clip_effort_by_tn_table,
    )

    table = TnMotorTable(
      speed=(0.0, 10.0, 20.0),
      torque=(8.0, 4.0, 0.0),
      max_speed=20.0,
    )
    effort = torch.tensor([[10.0, -10.0, 3.0, -3.0]], dtype=torch.float32)
    joint_vel = torch.tensor([[10.0, -10.0, 30.0, -30.0]], dtype=torch.float32)
    joint_limit = torch.full_like(effort, 8.0)

    clipped = clip_effort_by_tn_table(effort, joint_vel, table, joint_limit)

    expected = torch.tensor([[4.0, -4.0, 0.0, -0.0]], dtype=torch.float32)
    torch.testing.assert_close(clipped, expected, rtol=0.0, atol=1.0e-6)

  def test_l0_v2_joint_motor_mapping_uses_requested_motor_types(self):
    from src.assets.robots.l0_v2.l0_v2_constants import (
      L0_V2_JOINT_MOTOR_TYPES,
      L0_V2_MOTOR_TN_TABLES,
      l0_v2_motor_type_for_joint,
    )

    self.assertEqual(l0_v2_motor_type_for_joint("left_hip_roll_joint"), "DM4340P")
    self.assertEqual(l0_v2_motor_type_for_joint("right_knee_joint"), "RS06")
    self.assertEqual(l0_v2_motor_type_for_joint("neck_pitch_joint"), "EC2806")
    self.assertEqual(L0_V2_JOINT_MOTOR_TYPES["ankle_roll"], "EC2806")
    self.assertEqual(L0_V2_MOTOR_TN_TABLES["EC2806"].torque, (12.0, 12.0, 9.0, 6.0, 3.0, 0.0))

  def test_default_l0_v2_articulation_uses_explicit_tn_motor_actuators(self):
    from src.assets.robots.l0_v2.l0_v2_constants import L0_V2_ARTICULATION
    from src.assets.robots.l0_v2.tn_actuator import L0V2TnMotorActuatorCfg

    self.assertTrue(L0_V2_ARTICULATION.actuators)
    for actuator_cfg in L0_V2_ARTICULATION.actuators:
      self.assertIsInstance(actuator_cfg, L0V2TnMotorActuatorCfg)
      self.assertGreater(actuator_cfg.stiffness, 0.0)
      self.assertGreater(actuator_cfg.damping, 0.0)
      self.assertGreater(actuator_cfg.effort_limit, 0.0)
      self.assertIn(actuator_cfg.motor_type, {
        "DM4340P",
        "DM4310P",
        "RS00",
        "EC2806",
        "RS06",
        "RS05",
      })


if __name__ == "__main__":
  unittest.main()
```

- [ ] **Step 2: Run tests to verify they fail for missing implementation**

Run:

```bash
cd /data-ssd/zhang/luvbotic/KungFuAthleteBot/unitree_rl_mjlab
/home/shibo/anaconda3/envs/unitree_rl_mjlab/bin/python -m unittest tests/test_l0_v2_tn_actuator.py
```

Expected: FAIL/ERROR because `src.assets.robots.l0_v2.tn_actuator` and L0_V2 TN constants do not exist yet.

- [ ] **Step 3: Commit the failing tests**

```bash
cd /data-ssd/zhang/luvbotic/KungFuAthleteBot
git add unitree_rl_mjlab/tests/test_l0_v2_tn_actuator.py
git commit -m "test: specify L0_V2 TN motor actuator behavior"
```

---

### Task 2: Implement The Explicit TN Actuator

**Files:**
- Create: `unitree_rl_mjlab/src/assets/robots/l0_v2/tn_actuator.py`
- Modify: `unitree_rl_mjlab/src/assets/robots/l0_v2/l0_v2_constants.py`
- Test: `unitree_rl_mjlab/tests/test_l0_v2_tn_actuator.py`

- [ ] **Step 1: Add the L0_V2 TN actuator implementation**

Create `unitree_rl_mjlab/src/assets/robots/l0_v2/tn_actuator.py`:

```python
"""Explicit L0_V2 TN-curve motor actuator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Generic, TypeVar

import mujoco
import mujoco_warp as mjwarp
import torch

from mjlab.actuator import ActuatorCmd, IdealPdActuator, IdealPdActuatorCfg

if TYPE_CHECKING:
  from mjlab.entity import Entity


@dataclass(frozen=True)
class TnMotorTable:
  speed: tuple[float, ...]
  torque: tuple[float, ...]
  max_speed: float

  def __post_init__(self) -> None:
    if len(self.speed) != len(self.torque):
      raise ValueError("TN speed and torque samples must have the same length")
    if len(self.speed) < 2:
      raise ValueError("TN table must contain at least two samples")
    if self.speed[0] != 0.0:
      raise ValueError("TN table speed samples must start at 0.0")
    previous = self.speed[0]
    for value in self.speed[1:]:
      if value <= previous:
        raise ValueError("TN table speed samples must be strictly increasing")
      previous = value
    if self.max_speed != self.speed[-1]:
      raise ValueError("TN table max_speed must match the final speed sample")


def interpolate_tn_torque(speed: torch.Tensor, table: TnMotorTable) -> torch.Tensor:
  speed_abs = speed.abs()
  result = torch.zeros_like(speed_abs)

  for i in range(len(table.speed) - 1):
    left_speed = float(table.speed[i])
    right_speed = float(table.speed[i + 1])
    left_torque = float(table.torque[i])
    right_torque = float(table.torque[i + 1])

    if i == len(table.speed) - 2:
      mask = (speed_abs >= left_speed) & (speed_abs <= right_speed)
    else:
      mask = (speed_abs >= left_speed) & (speed_abs < right_speed)
    if not torch.any(mask):
      continue
    ratio = (speed_abs - left_speed) / max(right_speed - left_speed, 1.0e-9)
    segment_torque = left_torque + ratio * (right_torque - left_torque)
    result = torch.where(mask, segment_torque, result)

  return result.clamp_min(0.0)


def clip_effort_by_tn_table(
  effort: torch.Tensor,
  joint_vel: torch.Tensor,
  table: TnMotorTable,
  joint_torque_limit: torch.Tensor,
) -> torch.Tensor:
  tn_limit = interpolate_tn_torque(joint_vel, table)
  limit = torch.minimum(tn_limit, joint_torque_limit.abs())
  return torch.clamp(effort, min=-limit, max=limit)


L0V2TnMotorCfgT = TypeVar("L0V2TnMotorCfgT", bound="L0V2TnMotorActuatorCfg")


@dataclass(kw_only=True)
class L0V2TnMotorActuatorCfg(IdealPdActuatorCfg):
  motor_type: str
  tn_table: TnMotorTable

  def build(
    self, entity: Entity, target_ids: list[int], target_names: list[str]
  ) -> L0V2TnMotorActuator:
    return L0V2TnMotorActuator(self, entity, target_ids, target_names)


class L0V2TnMotorActuator(
  IdealPdActuator[L0V2TnMotorCfgT], Generic[L0V2TnMotorCfgT]
):
  def __init__(
    self,
    cfg: L0V2TnMotorCfgT,
    entity: Entity,
    target_ids: list[int],
    target_names: list[str],
  ) -> None:
    super().__init__(cfg, entity, target_ids, target_names)
    self._joint_vel: torch.Tensor | None = None

  def initialize(
    self,
    mj_model: mujoco.MjModel,
    model: mjwarp.Model,
    data: mjwarp.Data,
    device: str,
  ) -> None:
    super().initialize(mj_model, model, data, device)
    self._joint_vel = torch.zeros(
      (data.nworld, len(self._target_names)),
      dtype=torch.float,
      device=device,
    )

  def compute(self, cmd: ActuatorCmd) -> torch.Tensor:
    assert self._joint_vel is not None
    self._joint_vel[:] = cmd.vel
    return super().compute(cmd)

  def _clip_effort(self, effort: torch.Tensor) -> torch.Tensor:
    assert self.force_limit is not None
    assert self._joint_vel is not None
    return clip_effort_by_tn_table(
      effort,
      self._joint_vel,
      self.cfg.tn_table,
      self.force_limit,
    )
```

- [ ] **Step 2: Replace L0_V2 actuator constants with TN cfgs**

Modify `unitree_rl_mjlab/src/assets/robots/l0_v2/l0_v2_constants.py`:

```python
from src.assets.robots.l0_v2.tn_actuator import (
  L0V2TnMotorActuatorCfg,
  TnMotorTable,
)
```

Remove:

```python
from mjlab.actuator import BuiltinPositionActuatorCfg
```

Add the exact provided tables after the effort-limit constants:

```python
L0_V2_JOINT_TORQUE_LIMITS: dict[str, float] = {
  "left_hip_pitch_joint": 36.0,
  "left_hip_roll_joint": 27.0,
  "left_hip_yaw_joint": 12.5,
  "left_knee_joint": 36.0,
  "left_ankle_pitch_joint": 14.0,
  "left_ankle_roll_joint": 12.0,
  "right_hip_pitch_joint": 36.0,
  "right_hip_roll_joint": 27.0,
  "right_hip_yaw_joint": 12.5,
  "right_knee_joint": 36.0,
  "right_ankle_pitch_joint": 14.0,
  "right_ankle_roll_joint": 12.0,
  "left_shoulder_pitch_joint": 5.5,
  "left_shoulder_roll_joint": 5.5,
  "left_elbow_roll_joint": 5.5,
  "right_shoulder_pitch_joint": 5.5,
  "right_shoulder_roll_joint": 5.5,
  "right_elbow_roll_joint": 5.5,
  "neck_yaw_joint": 12.0,
  "neck_pitch_joint": 12.0,
  "neck_roll_joint": 12.0,
}

L0_V2_MOTOR_TN_TABLES: dict[str, TnMotorTable] = {
  "DM4340P": TnMotorTable(speed=(0.0, 3.768, 10.472), torque=(27.0, 9.0, 0.0), max_speed=10.472),
  "DM4310P": TnMotorTable(speed=(0.0, 12.566, 20.944), torque=(7.0, 7.0, 0.0), max_speed=20.944),
  "RS00": TnMotorTable(speed=(0.0, 4.712, 32.777), torque=(14.0, 14.0, 0.0), max_speed=32.777),
  "EC2806": TnMotorTable(
    speed=(0.00, 0.31, 10.79, 15.50, 19.58, 21.666),
    torque=(12.0, 12.0, 9.0, 6.0, 3.0, 0.0),
    max_speed=21.666,
  ),
  "RS06": TnMotorTable(speed=(0.0, 26.180, 53.407), torque=(36.0, 36.0, 0.0), max_speed=53.407),
  "RS05": TnMotorTable(speed=(0.0, 7.330, 50.265), torque=(5.5, 5.5, 0.0), max_speed=50.265),
}

L0_V2_JOINT_MOTOR_TYPES: dict[str, str] = {
  "hip_roll": "DM4340P",
  "hip_yaw": "DM4310P",
  "ankle_pitch": "RS00",
  "ankle_roll": "EC2806",
  "hip_pitch": "RS06",
  "knee": "RS06",
  "shoulder_pitch": "RS05",
  "shoulder_roll": "RS05",
  "elbow_roll": "RS05",
  "neck_yaw": "EC2806",
  "neck_pitch": "EC2806",
  "neck_roll": "EC2806",
}


def l0_v2_motor_type_for_joint(joint_name: str) -> str:
  matches = [
    motor_type
    for joint_key, motor_type in L0_V2_JOINT_MOTOR_TYPES.items()
    if joint_key in joint_name
  ]
  if len(matches) != 1:
    raise ValueError(f"Expected one L0_V2 motor type for {joint_name}, got {matches}")
  return matches[0]
```

Replace every `BuiltinPositionActuatorCfg(...)` with `L0V2TnMotorActuatorCfg(...)`, adding `motor_type=...` and `tn_table=...`. Example:

```python
L0_V2_ACTUATOR_HIP_ROLL = L0V2TnMotorActuatorCfg(
  target_names_expr=(".*_hip_roll_joint",),
  stiffness=STIFFNESS_HIP_ROLL,
  damping=DAMPING_HIP_ROLL,
  effort_limit=EFFORT_LIMIT_4340P,
  armature=ARMATURE_HIP_ROLL,
  motor_type="DM4340P",
  tn_table=L0_V2_MOTOR_TN_TABLES["DM4340P"],
)
```

Update the `L0_V2_ACTION_SCALE` loop:

```python
for actuator in L0_V2_ARTICULATION.actuators:
  assert isinstance(actuator, L0V2TnMotorActuatorCfg)
  effort = actuator.effort_limit
  stiffness = actuator.stiffness
  names = actuator.target_names_expr
  for name in names:
    if stiffness:
      L0_V2_ACTION_SCALE[name] = 0.25 * effort / stiffness
```

Replace `L0_V2_ACTION_VELOCITY_LIMIT` with TN max-speed values:

```python
L0_V2_ACTION_VELOCITY_LIMIT: dict[str, float] = {
  ".*_hip_pitch_joint": L0_V2_MOTOR_TN_TABLES["RS06"].max_speed,
  ".*_hip_roll_joint": L0_V2_MOTOR_TN_TABLES["DM4340P"].max_speed,
  ".*_hip_yaw_joint": L0_V2_MOTOR_TN_TABLES["DM4310P"].max_speed,
  ".*_knee_joint": L0_V2_MOTOR_TN_TABLES["RS06"].max_speed,
  ".*_ankle_pitch_joint": L0_V2_MOTOR_TN_TABLES["RS00"].max_speed,
  ".*_ankle_roll_joint": L0_V2_MOTOR_TN_TABLES["EC2806"].max_speed,
  ".*_shoulder_pitch_joint": L0_V2_MOTOR_TN_TABLES["RS05"].max_speed,
  ".*_shoulder_roll_joint": L0_V2_MOTOR_TN_TABLES["RS05"].max_speed,
  ".*_elbow_roll_joint": L0_V2_MOTOR_TN_TABLES["RS05"].max_speed,
  "neck_yaw_joint": L0_V2_MOTOR_TN_TABLES["EC2806"].max_speed,
  "neck_pitch_joint": L0_V2_MOTOR_TN_TABLES["EC2806"].max_speed,
  "neck_roll_joint": L0_V2_MOTOR_TN_TABLES["EC2806"].max_speed,
}
```

- [ ] **Step 3: Run the TN actuator tests**

Run:

```bash
cd /data-ssd/zhang/luvbotic/KungFuAthleteBot/unitree_rl_mjlab
/home/shibo/anaconda3/envs/unitree_rl_mjlab/bin/python -m unittest tests/test_l0_v2_tn_actuator.py
```

Expected: PASS.

- [ ] **Step 4: Commit the actuator implementation**

```bash
cd /data-ssd/zhang/luvbotic/KungFuAthleteBot
git add unitree_rl_mjlab/src/assets/robots/l0_v2/tn_actuator.py unitree_rl_mjlab/src/assets/robots/l0_v2/l0_v2_constants.py
git commit -m "feat: add explicit L0_V2 TN motor actuators"
```

---

### Task 3: Update Config Tests For TN-Governed Target Motion

**Files:**
- Modify: `unitree_rl_mjlab/tests/test_l0_v2_wo_estimation_tasks.py`
- Modify: `unitree_rl_mjlab/tests/test_l0_v2_sequential_handoff.py`
- Test: `unitree_rl_mjlab/tests/test_l0_v2_wo_estimation_tasks.py`
- Test: `unitree_rl_mjlab/tests/test_l0_v2_sequential_handoff.py`

- [ ] **Step 1: Update stage target-rate assertions**

In `test_stage_tasks_drop_estimation_terms_and_use_unrestricted_target_rates`, remove the import of `L0_V2_ACTION_VELOCITY_LIMIT`, remove `stage_i_velocity_limit` and `expected_velocity_limits`, and assert:

```python
      self.assertIsInstance(joint_pos_action, RateLimitedJointPositionActionCfg)
      self.assertIsNone(joint_pos_action.velocity_limit)
      self.assertIsNone(joint_pos_action.velocity_limit_curriculum_start_multiplier)
      self.assertIsNone(joint_pos_action.velocity_limit_curriculum_end_multiplier)
```

In `test_stage_ii_uses_simple_getup_support_and_soft_speed_curriculum`, replace:

```python
    self.assertEqual(action.velocity_limit, L0_V2_ACTION_VELOCITY_LIMIT)
```

with:

```python
    self.assertIsNone(action.velocity_limit)
```

In `test_stage_iii_adds_soft_speed_refinement_without_hard_limits`, replace:

```python
    self.assertEqual(action.velocity_limit, L0_V2_ACTION_VELOCITY_LIMIT)
```

with:

```python
    self.assertIsNone(action.velocity_limit)
```

In `test_stage_ii_sequential_tasks_are_conservative_and_explicit` in `test_l0_v2_sequential_handoff.py`, remove the Stage-I 2x limit construction and replace:

```python
      self.assertEqual(action.velocity_limit, stage_i_velocity_limit)
```

with:

```python
      self.assertIsNone(action.velocity_limit)
```

- [ ] **Step 2: Update expected TN speed limits**

In `test_l0_v2_motor_limits_match_recovery_finetune_limits`, rename it to `test_l0_v2_motor_limits_match_tn_tables` and set:

```python
    expected_velocity_limits = {
      ".*_hip_pitch_joint": 53.407,
      ".*_hip_roll_joint": 10.472,
      ".*_hip_yaw_joint": 20.944,
      ".*_knee_joint": 53.407,
      ".*_ankle_pitch_joint": 32.777,
      ".*_ankle_roll_joint": 21.666,
      ".*_shoulder_pitch_joint": 50.265,
      ".*_shoulder_roll_joint": 50.265,
      ".*_elbow_roll_joint": 50.265,
      "neck_yaw_joint": 21.666,
      "neck_pitch_joint": 21.666,
      "neck_roll_joint": 21.666,
    }
```

Keep the existing expected effort limits unchanged.

- [ ] **Step 3: Update overspeed reward assertions**

In `test_stage_ii_uses_simple_getup_support_and_soft_speed_curriculum`, keep the `soft_active_motor_overspeed` reward assertion, but expect:

```python
    self.assertEqual(reward.params["velocity_limit"], L0_V2_ACTION_VELOCITY_LIMIT)
```

where `L0_V2_ACTION_VELOCITY_LIMIT` now means TN max-speed limits.

In `test_stage_iii_adds_soft_speed_refinement_without_hard_limits`, delete the `target_rewards = {...}` loop and replace it with:

```python
    for reward_name in (
      "soft_target_rate_overspeed",
      "soft_leg_target_rate_overspeed",
      "soft_shoulder_target_rate_overspeed",
      "soft_critical_target_rate_overspeed",
    ):
      self.assertNotIn(reward_name, cfg.rewards)
```

Keep the `soft_active_motor_overspeed`, `soft_leg_motor_overspeed`, `soft_shoulder_motor_overspeed`, and `soft_critical_joint_velocity_overspeed` assertions.

In `test_stage_iii_finetune_folds_in_recovery_spike_suppression`, change the first reward loop to only include:

```python
    for reward_name in (
      "soft_active_motor_overspeed",
      "soft_leg_motor_overspeed",
      "soft_shoulder_motor_overspeed",
    ):
```

Delete the `global_jerk` and `arm_jerk` positive assertions and replace them with:

```python
    self.assertNotIn("soft_remaining_spike_target_jerk_overspeed", cfg.rewards)
    self.assertNotIn("soft_stage_iii_finetune_arm_target_jerk_overspeed", cfg.rewards)
```

- [ ] **Step 4: Run config tests to verify they fail before config changes**

Run:

```bash
cd /data-ssd/zhang/luvbotic/KungFuAthleteBot/unitree_rl_mjlab
/home/shibo/anaconda3/envs/unitree_rl_mjlab/bin/python -m unittest tests/test_l0_v2_wo_estimation_tasks.py tests/test_l0_v2_sequential_handoff.py
```

Expected: FAIL because production configs still set action velocity limits and still add target-rate/target-jerk rewards.

- [ ] **Step 5: Commit the failing config tests**

```bash
cd /data-ssd/zhang/luvbotic/KungFuAthleteBot
git add unitree_rl_mjlab/tests/test_l0_v2_wo_estimation_tasks.py unitree_rl_mjlab/tests/test_l0_v2_sequential_handoff.py
git commit -m "test: specify TN-governed L0_V2 training config"
```

---

### Task 4: Remove Target-Rate Hard Limits And Target-Rate Rewards

**Files:**
- Modify: `unitree_rl_mjlab/src/tasks/tracking/config/l0_v2/env_cfgs.py`
- Test: `unitree_rl_mjlab/tests/test_l0_v2_wo_estimation_tasks.py`
- Test: `unitree_rl_mjlab/tests/test_l0_v2_sequential_handoff.py`

- [ ] **Step 1: Disable the training-stage velocity hard constraint function**

Modify `_set_training_stage_velocity_hard_constraint` to explicitly clear action velocity limits:

```python
def _set_training_stage_velocity_hard_constraint(
  cfg: ManagerBasedRlEnvCfg,
  velocity_limit: dict[str, float] | None = None,
) -> None:
  del velocity_limit
  joint_pos_action = cfg.actions["joint_pos"]
  assert isinstance(joint_pos_action, RateLimitedJointPositionActionCfg)
  joint_pos_action.velocity_limit = None
  joint_pos_action.velocity_limit_curriculum_start_multiplier = None
  joint_pos_action.velocity_limit_curriculum_end_multiplier = None
```

This keeps existing call sites stable but makes the branch behavior explicit.

- [ ] **Step 2: Remove target-rate reward additions in Stage III refinement**

In `_add_stage_iii_speed_refinement_rewards`, delete the reward blocks named:

```python
"soft_target_rate_overspeed"
"soft_leg_target_rate_overspeed"
"soft_shoulder_target_rate_overspeed"
"soft_critical_target_rate_overspeed"
```

Do not delete:

```python
"soft_active_motor_overspeed"
"soft_leg_motor_overspeed"
"soft_shoulder_motor_overspeed"
"soft_critical_joint_velocity_overspeed"
```

- [ ] **Step 3: Stop retuning removed target-rate rewards**

In `_set_stage_iii_finetune_speed_polish_curriculum`, remove these names from the loop:

```python
"soft_target_rate_overspeed"
"soft_leg_target_rate_overspeed"
"soft_shoulder_target_rate_overspeed"
```

The loop should only retune:

```python
for reward_name in (
  "soft_active_motor_overspeed",
  "soft_leg_motor_overspeed",
  "soft_shoulder_motor_overspeed",
):
```

- [ ] **Step 4: Remove target-jerk reward additions**

In `_add_stage_iii_finetune_global_spike_rewards`, delete the `soft_remaining_spike_target_jerk_overspeed` block.

In `_add_stage_iii_finetune_velocity_polish_rewards`, delete the `soft_stage_iii_finetune_arm_target_jerk_overspeed` block.

Do not remove actual joint velocity overspeed blocks using `mdp.penalty_joint_velocity_overspeed_with_success_curriculum`.

- [ ] **Step 5: Run config tests**

Run:

```bash
cd /data-ssd/zhang/luvbotic/KungFuAthleteBot/unitree_rl_mjlab
/home/shibo/anaconda3/envs/unitree_rl_mjlab/bin/python -m unittest tests/test_l0_v2_wo_estimation_tasks.py tests/test_l0_v2_sequential_handoff.py
```

Expected: PASS.

- [ ] **Step 6: Commit the config implementation**

```bash
cd /data-ssd/zhang/luvbotic/KungFuAthleteBot
git add unitree_rl_mjlab/src/tasks/tracking/config/l0_v2/env_cfgs.py
git commit -m "feat: govern L0_V2 target motion with TN motors"
```

---

### Task 5: Verify Broader L0_V2 Task Registration And Compilation

**Files:**
- Modify only if verification exposes a real regression.
- Test: existing `unitree_rl_mjlab/tests`.

- [ ] **Step 1: Run targeted L0_V2 registration and distillation tests**

Run:

```bash
cd /data-ssd/zhang/luvbotic/KungFuAthleteBot/unitree_rl_mjlab
/home/shibo/anaconda3/envs/unitree_rl_mjlab/bin/python -m unittest \
  tests/test_l0_v2_wo_estimation_tasks.py \
  tests/test_l0_v2_sequential_handoff.py \
  tests/test_l0_v2_stage3_novel_actor.py \
  tests/test_l0_v2_stage3_distill.py \
  tests/test_l0_v2_tn_actuator.py
```

Expected: PASS.

- [ ] **Step 2: Run full unittest discovery**

Run:

```bash
cd /data-ssd/zhang/luvbotic/KungFuAthleteBot/unitree_rl_mjlab
/home/shibo/anaconda3/envs/unitree_rl_mjlab/bin/python -m unittest discover -s tests -p 'test_*.py'
```

Expected: PASS. If tests fail only because pytest-style tests are not collected by unittest, keep the command output as the source of truth.

- [ ] **Step 3: Run compileall**

Run:

```bash
cd /data-ssd/zhang/luvbotic/KungFuAthleteBot/unitree_rl_mjlab
/home/shibo/anaconda3/envs/unitree_rl_mjlab/bin/python -m compileall -q src tests scripts
```

Expected: exit code 0.

- [ ] **Step 4: Check git status**

Run:

```bash
cd /data-ssd/zhang/luvbotic/KungFuAthleteBot
git status --short --branch
```

Expected: branch `tn-explicit-motor-config`, no unexpected unrelated changes. Planning docs may still be modified if not yet committed.

- [ ] **Step 5: Commit verification-driven fixes if any**

If Step 1-3 required fixes:

```bash
cd /data-ssd/zhang/luvbotic/KungFuAthleteBot
git add \
  unitree_rl_mjlab/src/assets/robots/l0_v2/tn_actuator.py \
  unitree_rl_mjlab/src/assets/robots/l0_v2/l0_v2_constants.py \
  unitree_rl_mjlab/src/tasks/tracking/config/l0_v2/env_cfgs.py \
  unitree_rl_mjlab/tests/test_l0_v2_tn_actuator.py \
  unitree_rl_mjlab/tests/test_l0_v2_wo_estimation_tasks.py \
  unitree_rl_mjlab/tests/test_l0_v2_sequential_handoff.py
git commit -m "fix: stabilize explicit TN motor config"
```

If no fixes were needed, do not create an empty commit.

---

### Task 6: Update Planning Docs And Final Verification

**Files:**
- Modify: `unitree_rl_mjlab/docs/task_plan.md`
- Modify: `unitree_rl_mjlab/docs/findings.md`
- Modify: `unitree_rl_mjlab/docs/progress.md`
- Modify: `unitree_rl_mjlab/docs/CONTEXT.md` only if implementation changes terminology

- [ ] **Step 1: Mark Phase 11 complete**

In `unitree_rl_mjlab/docs/task_plan.md`, update:

```markdown
| 11. Plan explicit TN motor actuator config | in_progress | Replace the L0_V2 implicit/builtin position actuator route with explicit motor torque computation configured from the provided per-motor TN curves on this branch. |
```

to:

```markdown
| 11. Implement explicit TN motor actuator config | complete | Replaced the L0_V2 implicit/builtin position actuator route with explicit motor torque computation configured from the provided per-motor TN curves on this branch. |
```

- [ ] **Step 2: Add final findings**

Append to `unitree_rl_mjlab/docs/findings.md`:

```markdown
- The final explicit TN motor implementation uses symmetric torque clipping from `TN(abs(joint_vel))` through an L0_V2-specific actuator and leaves actual joint overspeed rewards in place.
- L0_V2 training configs on `tn-explicit-motor-config` no longer hard-clip action target-rate and no longer add target-rate or target-jerk overspeed rewards.
```

- [ ] **Step 3: Add final progress entry**

Append to `unitree_rl_mjlab/docs/progress.md`:

```markdown
- Implemented explicit L0_V2 TN motor actuators, removed L0_V2 action target-rate hard constraints on this branch, kept actual joint overspeed rewards with TN max-speed limits, and removed target-rate/target-jerk overspeed rewards.
- Verification: targeted TN/config tests passed; unittest discovery passed; compileall passed.
```

If any command did not pass, replace the second sentence with the actual command and failure.

- [ ] **Step 4: Run final verification**

Run:

```bash
cd /data-ssd/zhang/luvbotic/KungFuAthleteBot/unitree_rl_mjlab
/home/shibo/anaconda3/envs/unitree_rl_mjlab/bin/python -m unittest \
  tests/test_l0_v2_tn_actuator.py \
  tests/test_l0_v2_wo_estimation_tasks.py \
  tests/test_l0_v2_sequential_handoff.py
/home/shibo/anaconda3/envs/unitree_rl_mjlab/bin/python -m compileall -q src tests scripts
```

Expected: both commands exit 0.

- [ ] **Step 5: Commit docs**

```bash
cd /data-ssd/zhang/luvbotic/KungFuAthleteBot
git add \
  unitree_rl_mjlab/docs/task_plan.md \
  unitree_rl_mjlab/docs/findings.md \
  unitree_rl_mjlab/docs/progress.md \
  unitree_rl_mjlab/docs/CONTEXT.md \
  unitree_rl_mjlab/docs/superpowers/plans/2026-05-25-explicit-tn-motor.md
git commit -m "docs: plan explicit L0_V2 TN motor config"
```

---

## Self-Review

**Spec coverage:** The plan covers exact multi-point TN interpolation, symmetric clipping, branch-level direct L0_V2 replacement, removal of action target-rate hard limits, keeping actual overspeed rewards with TN max-speed limits, and removal of target-rate/target-jerk overspeed rewards.

**Placeholder scan:** No task uses placeholder language. Every task lists exact files, commands, and concrete code snippets.

**Type consistency:** `TnMotorTable`, `L0V2TnMotorActuatorCfg`, `interpolate_tn_torque`, and `clip_effort_by_tn_table` are introduced before tests/config references depend on them.

---

## Post-Plan Update: Smooth TN Policy Targets

The original plan intentionally removed target-rate and target-jerk overspeed rewards so the first TN experiment would be governed by explicit actuator torque-speed clipping rather than reward-only substitutes for motor physics. That implementation was completed and used for the first Stage-I run.

After evaluating `model_22000.pt` and final `model_29999.pt`, the observed problem was different: recovery and sequential handoff succeeded, torque limits were respected, but tracking stayed coarse and target-rate over-limit remained high. The follow-up change therefore keeps the original actuator decision intact, keeps hard action target-rate clipping disabled, and adds soft policy-target smoothing rewards:

- `soft_target_rate_overspeed`
- `soft_target_jerk_overspeed` with `aggregation="topk_mean"` and `top_k=3`
- stronger `action_rate_l2` (`weight=-0.12`, `recovery_scale=1.0`)

This supersedes the plan's final statement that target-rate and target-jerk overspeed rewards should remain absent for all subsequent TN training. They are now present as soft smoothness penalties, not as hard action limits.
