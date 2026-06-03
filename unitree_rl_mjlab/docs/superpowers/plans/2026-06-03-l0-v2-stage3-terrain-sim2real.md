# L0_V2 Stage-III Terrain Robustness Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Rework canonical L0_V2 Stage-III so it starts from Stage-II behavior, then adds task-conditioned terrain, stronger pushes, and Stage-III-local stronger sim2real randomization.

**Architecture:** Stage-III will continue to be a factory-layer variant in `src/tasks/tracking/config/l0_v2/env_cfgs.py`, built from `l0_v2_flat_tracking_standing_env_cfg_stage_II_canonical`. Terrain origin selection belongs in `MotionStandingCommand._resample_command`, because that is where recovery vs tracking is sampled. Stronger actuator robustness needs a stage-local L0_V2 robot cfg helper so Stage-II constants and behavior stay unchanged.

**Tech Stack:** Python dataclass configs, mjlab terrain generator configs, mjlab command manager, unittest-compatible config tests.

---

### Task 1: Add Stage-Local Sim2real Robot Config

**Files:**
- Modify: `src/assets/robots/l0_v2/l0_v2_constants.py`
- Test: `tests/test_l0_v2_stage3_terrain_robustness.py`

- [ ] **Step 1: Write failing tests for default and stronger robot cfg helpers**

Create `tests/test_l0_v2_stage3_terrain_robustness.py` with:

```python
import unittest

from src.assets.robots.l0_v2.l0_v2_constants import (
  L0_V2_SIM2REAL_DELAY_LAG_RANGE,
  L0_V2_SIM2REAL_TN_TORQUE_SCALE_RANGE,
  get_l0_v2_sim2real_robot_cfg,
  get_l0_v2_stronger_sim2real_robot_cfg,
)


class L0V2Stage3TerrainRobustnessTest(unittest.TestCase):
  def test_default_sim2real_robot_cfg_preserves_stage2_ranges(self):
    robot_cfg = get_l0_v2_sim2real_robot_cfg()
    actuator = robot_cfg.articulation.actuators[0]
    self.assertEqual(actuator.delay_min_lag, L0_V2_SIM2REAL_DELAY_LAG_RANGE[0])
    self.assertEqual(actuator.delay_max_lag, L0_V2_SIM2REAL_DELAY_LAG_RANGE[1])
    self.assertEqual(
      actuator.base_cfg.tn_torque_scale_range,
      L0_V2_SIM2REAL_TN_TORQUE_SCALE_RANGE,
    )

  def test_stronger_sim2real_robot_cfg_uses_stage3_ranges(self):
    robot_cfg = get_l0_v2_stronger_sim2real_robot_cfg()
    actuator = robot_cfg.articulation.actuators[0]
    self.assertEqual(actuator.delay_min_lag, 0)
    self.assertEqual(actuator.delay_max_lag, 8)
    self.assertEqual(actuator.base_cfg.tn_torque_scale_range, (0.90, 1.10))


if __name__ == "__main__":
  unittest.main()
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```bash
python -m unittest tests.test_l0_v2_stage3_terrain_robustness
```

Expected: FAIL because `get_l0_v2_stronger_sim2real_robot_cfg` does not exist.

- [ ] **Step 3: Implement parameterized sim2real helper**

In `src/assets/robots/l0_v2/l0_v2_constants.py`, replace the fixed helper area with:

```python
L0_V2_STAGE_III_SIM2REAL_DELAY_LAG_RANGE = (0, 8)
L0_V2_STAGE_III_SIM2REAL_PD_GAIN_RANGE = (0.90, 1.10)
L0_V2_STAGE_III_SIM2REAL_TN_TORQUE_SCALE_RANGE = (0.90, 1.10)


def _make_l0_v2_sim2real_actuator(
  actuator: L0V2TnMotorActuatorCfg,
  *,
  delay_lag_range: tuple[int, int] = L0_V2_SIM2REAL_DELAY_LAG_RANGE,
  tn_torque_scale_range: tuple[float, float] = L0_V2_SIM2REAL_TN_TORQUE_SCALE_RANGE,
) -> DelayedActuatorCfg:
  return DelayedActuatorCfg(
    base_cfg=replace(
      actuator,
      tn_torque_scale_range=tn_torque_scale_range,
    ),
    delay_target=("position", "velocity", "effort"),
    delay_min_lag=delay_lag_range[0],
    delay_max_lag=delay_lag_range[1],
  )


def make_l0_v2_sim2real_articulation(
  *,
  delay_lag_range: tuple[int, int] = L0_V2_SIM2REAL_DELAY_LAG_RANGE,
  tn_torque_scale_range: tuple[float, float] = L0_V2_SIM2REAL_TN_TORQUE_SCALE_RANGE,
) -> EntityArticulationInfoCfg:
  return EntityArticulationInfoCfg(
    actuators=tuple(
      _make_l0_v2_sim2real_actuator(
        actuator,
        delay_lag_range=delay_lag_range,
        tn_torque_scale_range=tn_torque_scale_range,
      )
      for actuator in L0_V2_ARTICULATION.actuators
    ),
    soft_joint_pos_limit_factor=0.9,
  )
```

Keep `L0_V2_SIM2REAL_ARTICULATION = make_l0_v2_sim2real_articulation()` and add:

```python
def get_l0_v2_stronger_sim2real_robot_cfg() -> EntityCfg:
  """Get an L0_V2 robot config with Stage-III stronger sim2real robustness."""
  return EntityCfg(
    init_state=HOME_KEYFRAME,
    collisions=(FULL_COLLISION,),
    spec_fn=get_spec,
    articulation=make_l0_v2_sim2real_articulation(
      delay_lag_range=L0_V2_STAGE_III_SIM2REAL_DELAY_LAG_RANGE,
      tn_torque_scale_range=L0_V2_STAGE_III_SIM2REAL_TN_TORQUE_SCALE_RANGE,
    ),
  )
```

- [ ] **Step 4: Run test to verify it passes**

Run:

```bash
python -m unittest tests.test_l0_v2_stage3_terrain_robustness
```

Expected: PASS.

### Task 2: Add Task-Conditioned Terrain Origin Selection

**Files:**
- Modify: `src/tasks/tracking/mdp/commands.py`
- Test: `tests/test_l0_v2_stage3_terrain_robustness.py`

- [ ] **Step 1: Write failing pure helper tests**

Append these tests:

```python
import torch

from src.tasks.tracking.mdp.commands import _sample_task_conditioned_terrain_types


class L0V2Stage3TerrainRobustnessTest(unittest.TestCase):
  # Keep Task 1 tests in this same class.

  def test_task_conditioned_terrain_types_keep_recovery_conservative(self):
    recovery_mask = torch.tensor([True, True, False, False])
    sampled = _sample_task_conditioned_terrain_types(
      recovery_mask,
      num_terrain_types=4,
      recovery_terrain_type_ids=(0,),
      tracking_terrain_type_ids=(0, 1, 2, 3),
      device="cpu",
    )
    self.assertTrue(torch.equal(sampled[:2], torch.tensor([0, 0])))
    self.assertTrue(torch.all((sampled[2:] >= 0) & (sampled[2:] <= 3)))

  def test_task_conditioned_terrain_types_ignore_invalid_columns(self):
    recovery_mask = torch.tensor([True, False])
    sampled = _sample_task_conditioned_terrain_types(
      recovery_mask,
      num_terrain_types=2,
      recovery_terrain_type_ids=(0, 3),
      tracking_terrain_type_ids=(1, 2, 3),
      device="cpu",
    )
    self.assertEqual(int(sampled[0]), 0)
    self.assertEqual(int(sampled[1]), 1)
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```bash
python -m unittest tests.test_l0_v2_stage3_terrain_robustness
```

Expected: FAIL because `_sample_task_conditioned_terrain_types` does not exist.

- [ ] **Step 3: Add config fields and helper**

In `MotionStandingCommandCfg`, add:

```python
task_conditioned_terrain_origins: bool = False
recovery_terrain_type_ids: tuple[int, ...] = (0,)
tracking_terrain_type_ids: tuple[int, ...] = ()
```

Near the existing sampling helpers, add:

```python
def _valid_terrain_type_ids(
  terrain_type_ids: tuple[int, ...],
  num_terrain_types: int,
) -> torch.Tensor:
  valid_ids = sorted({int(i) for i in terrain_type_ids if 0 <= int(i) < num_terrain_types})
  if not valid_ids:
    valid_ids = [0]
  return torch.tensor(valid_ids, dtype=torch.long)


def _sample_task_conditioned_terrain_types(
  recovery_mask: torch.Tensor,
  *,
  num_terrain_types: int,
  recovery_terrain_type_ids: tuple[int, ...],
  tracking_terrain_type_ids: tuple[int, ...],
  device: str | torch.device,
) -> torch.Tensor:
  recovery_ids = _valid_terrain_type_ids(recovery_terrain_type_ids, num_terrain_types).to(device)
  tracking_ids = _valid_terrain_type_ids(
    tracking_terrain_type_ids or tuple(range(num_terrain_types)),
    num_terrain_types,
  ).to(device)
  terrain_types = torch.empty(recovery_mask.numel(), device=device, dtype=torch.long)
  recovery_local_ids = torch.where(recovery_mask)[0]
  tracking_local_ids = torch.where(~recovery_mask)[0]
  if recovery_local_ids.numel() > 0:
    choices = torch.randint(0, recovery_ids.numel(), (recovery_local_ids.numel(),), device=device)
    terrain_types[recovery_local_ids] = recovery_ids[choices]
  if tracking_local_ids.numel() > 0:
    choices = torch.randint(0, tracking_ids.numel(), (tracking_local_ids.numel(),), device=device)
    terrain_types[tracking_local_ids] = tracking_ids[choices]
  return terrain_types
```

- [ ] **Step 4: Use helper in `_resample_command`**

After `reset_standing_indices` is assigned in `MotionStandingCommand._resample_command`, add:

```python
    if self.cfg.task_conditioned_terrain_origins:
      terrain = getattr(self._env.scene, "_terrain", None)
      terrain_origins = getattr(terrain, "terrain_origins", None)
      env_origins = getattr(terrain, "env_origins", None)
      if terrain is not None and terrain_origins is not None and env_origins is not None:
        num_rows, num_cols = terrain_origins.shape[:2]
        terrain_levels = torch.zeros(env_ids.numel(), device=self.device, dtype=torch.long)
        terrain_types = _sample_task_conditioned_terrain_types(
          reset_standing_indices,
          num_terrain_types=num_cols,
          recovery_terrain_type_ids=self.cfg.recovery_terrain_type_ids,
          tracking_terrain_type_ids=self.cfg.tracking_terrain_type_ids,
          device=self.device,
        )
        if hasattr(terrain, "terrain_levels"):
          terrain.terrain_levels[env_ids] = terrain_levels
        if hasattr(terrain, "terrain_types"):
          terrain.terrain_types[env_ids] = terrain_types
        terrain.env_origins[env_ids] = terrain_origins[terrain_levels, terrain_types]
```

- [ ] **Step 5: Run tests**

Run:

```bash
python -m unittest tests.test_l0_v2_stage3_terrain_robustness
```

Expected: PASS.

### Task 3: Rebuild Stage-III From Stage-II With Terrain, Push, and Stronger Sim2real

**Files:**
- Modify: `src/tasks/tracking/config/l0_v2/env_cfgs.py`
- Modify: `src/assets/robots/__init__.py`
- Test: `tests/test_l0_v2_stage3_terrain_robustness.py`

- [ ] **Step 1: Write failing config tests**

Append:

```python
from mjlab.terrains import TerrainEntityCfg
from mjlab.terrains.primitive_terrains import (
  BoxFlatTerrainCfg,
  BoxInvertedPyramidStairsTerrainCfg,
  BoxPyramidStairsTerrainCfg,
  BoxRandomGridTerrainCfg,
)

from src.tasks.tracking.config.l0_v2.env_cfgs import (
  L0_V2_STAGE_III_PUSH_VELOCITY_RANGE,
  l0_v2_flat_tracking_standing_env_cfg_stage_II_canonical,
  l0_v2_flat_tracking_standing_env_cfg_stage_III_stabilize,
)
from src.tasks.tracking.mdp.commands import MotionStandingCommandCfg


class L0V2Stage3TerrainRobustnessTest(unittest.TestCase):
  # Keep previous tests in this same class.

  def test_stage3_preserves_stage2_command_semantics(self):
    stage2 = l0_v2_flat_tracking_standing_env_cfg_stage_II_canonical(
      has_state_estimation=False,
    )
    stage3 = l0_v2_flat_tracking_standing_env_cfg_stage_III_stabilize(
      has_state_estimation=False,
    )
    stage2_cmd = stage2.commands["motion"]
    stage3_cmd = stage3.commands["motion"]
    self.assertEqual(stage3_cmd.tracking_standing_weight, stage2_cmd.tracking_standing_weight)
    self.assertEqual(stage3_cmd.tracking_standing_weight_initial, stage2_cmd.tracking_standing_weight_initial)
    self.assertEqual(stage3_cmd.sequential_handoff_enabled, stage2_cmd.sequential_handoff_enabled)
    self.assertEqual(stage3_cmd.pose_range, stage2_cmd.pose_range)
    self.assertEqual(stage3_cmd.velocity_range, stage2_cmd.velocity_range)
    self.assertEqual(set(stage3.rewards), set(stage2.rewards))

  def test_stage3_uses_generator_terrain_and_task_conditioned_origins(self):
    stage3 = l0_v2_flat_tracking_standing_env_cfg_stage_III_stabilize()
    terrain = stage3.scene.terrain
    self.assertIsInstance(terrain, TerrainEntityCfg)
    self.assertEqual(terrain.terrain_type, "generator")
    self.assertEqual(terrain.max_init_terrain_level, 0)
    self.assertEqual(terrain.terrain_generator.num_rows, 1)
    self.assertEqual(terrain.terrain_generator.num_cols, 4)
    sub_terrains = terrain.terrain_generator.sub_terrains
    self.assertIsInstance(sub_terrains["flat"], BoxFlatTerrainCfg)
    self.assertIsInstance(sub_terrains["stairs_up"], BoxPyramidStairsTerrainCfg)
    self.assertIsInstance(sub_terrains["stairs_down"], BoxInvertedPyramidStairsTerrainCfg)
    self.assertIsInstance(sub_terrains["random_grid"], BoxRandomGridTerrainCfg)
    motion_cmd = stage3.commands["motion"]
    self.assertIsInstance(motion_cmd, MotionStandingCommandCfg)
    self.assertTrue(motion_cmd.task_conditioned_terrain_origins)
    self.assertEqual(motion_cmd.recovery_terrain_type_ids, (0,))
    self.assertEqual(motion_cmd.tracking_terrain_type_ids, (0, 1, 2, 3))

  def test_stage3_uses_stronger_push_and_sim2real_events(self):
    stage2 = l0_v2_flat_tracking_standing_env_cfg_stage_II_canonical()
    stage3 = l0_v2_flat_tracking_standing_env_cfg_stage_III_stabilize()
    self.assertEqual(
      stage3.events["push_robot"].params["velocity_range"],
      L0_V2_STAGE_III_PUSH_VELOCITY_RANGE,
    )
    self.assertEqual(stage3.events["push_robot"].interval_range_s, (1.0, 3.0))
    self.assertEqual(stage2.events["actuator_pd_gains"].params["kp_range"], (0.95, 1.05))
    self.assertEqual(stage3.events["actuator_pd_gains"].params["kp_range"], (0.90, 1.10))
    actuator = stage3.scene.entities["robot"].articulation.actuators[0]
    self.assertEqual(actuator.delay_max_lag, 8)
```

- [ ] **Step 2: Run tests to verify they fail**

Run:

```bash
python -m unittest tests.test_l0_v2_stage3_terrain_robustness
```

Expected: FAIL because Stage-III is still flat stabilize and no stronger push constant exists.

- [ ] **Step 3: Export stronger robot cfg**

In `src/assets/robots/__init__.py`, export:

```python
  L0_V2_STAGE_III_SIM2REAL_PD_GAIN_RANGE as L0_V2_STAGE_III_SIM2REAL_PD_GAIN_RANGE,
  get_l0_v2_stronger_sim2real_robot_cfg as get_l0_v2_stronger_sim2real_robot_cfg,
```

- [ ] **Step 4: Add terrain imports and Stage-III constants**

In `src/tasks/tracking/config/l0_v2/env_cfgs.py`, import:

```python
from mjlab.terrains import TerrainEntityCfg, TerrainGeneratorCfg
from mjlab.terrains.primitive_terrains import (
  BoxFlatTerrainCfg,
  BoxInvertedPyramidStairsTerrainCfg,
  BoxPyramidStairsTerrainCfg,
  BoxRandomGridTerrainCfg,
)
```

Add constants:

```python
L0_V2_STAGE_III_PUSH_VELOCITY_RANGE = {
  "x": (-0.75, 0.75),
  "y": (-0.75, 0.75),
  "z": (-0.3, 0.3),
  "roll": (-0.78, 0.78),
  "pitch": (-0.78, 0.78),
  "yaw": (-1.17, 1.17),
}
```

- [ ] **Step 5: Add Stage-III terrain and robustness helpers**

Add helpers:

```python
def _make_l0_v2_stage_iii_terrain() -> TerrainEntityCfg:
  return TerrainEntityCfg(
    terrain_type="generator",
    terrain_generator=TerrainGeneratorCfg(
      size=(10.0, 10.0),
      num_rows=1,
      num_cols=4,
      curriculum=False,
      sub_terrains={
        "flat": BoxFlatTerrainCfg(proportion=0.25, size=(10.0, 10.0)),
        "stairs_up": BoxPyramidStairsTerrainCfg(
          proportion=0.25,
          size=(10.0, 10.0),
          step_height_range=(0.0, 0.05),
          step_width=0.3,
          platform_width=3.0,
        ),
        "stairs_down": BoxInvertedPyramidStairsTerrainCfg(
          proportion=0.25,
          size=(10.0, 10.0),
          step_height_range=(0.0, 0.05),
          step_width=0.3,
          platform_width=3.0,
        ),
        "random_grid": BoxRandomGridTerrainCfg(
          proportion=0.25,
          size=(10.0, 10.0),
          grid_width=0.3,
          grid_height_range=(0.0, 0.03),
          platform_width=2.0,
          merge_similar_heights=True,
        ),
      },
    ),
    max_init_terrain_level=0,
  )


def _apply_l0_v2_stage_iii_robustness_overrides(
  cfg: ManagerBasedRlEnvCfg,
  play: bool,
) -> None:
  if play:
    return
  cfg.scene.entities = {"robot": get_l0_v2_stronger_sim2real_robot_cfg()}
  cfg.scene.terrain = _make_l0_v2_stage_iii_terrain()
  cfg.events["push_robot"].params["velocity_range"] = L0_V2_STAGE_III_PUSH_VELOCITY_RANGE
  cfg.events["push_robot"].interval_range_s = (1.0, 3.0)
  cfg.events["actuator_pd_gains"].params["kp_range"] = L0_V2_STAGE_III_SIM2REAL_PD_GAIN_RANGE
  cfg.events["actuator_pd_gains"].params["kd_range"] = L0_V2_STAGE_III_SIM2REAL_PD_GAIN_RANGE
  motion_cmd = cfg.commands["motion"]
  assert isinstance(motion_cmd, MotionStandingCommandCfg)
  motion_cmd.task_conditioned_terrain_origins = True
  motion_cmd.recovery_terrain_type_ids = (0,)
  motion_cmd.tracking_terrain_type_ids = (0, 1, 2, 3)
```

- [ ] **Step 6: Replace Stage-III stabilize body**

Use:

```python
def l0_v2_flat_tracking_standing_env_cfg_stage_III_stabilize(
  has_state_estimation: bool = True,
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Stage-III terrain and sim2real robustness finetune."""
  cfg = l0_v2_flat_tracking_standing_env_cfg_stage_II_canonical(
    has_state_estimation=has_state_estimation,
    play=play,
  )
  _apply_l0_v2_stage_iii_robustness_overrides(cfg, play)
  return cfg
```

- [ ] **Step 7: Run tests**

Run:

```bash
python -m unittest tests.test_l0_v2_stage3_terrain_robustness
```

Expected: PASS.

### Task 4: Verify Imports, Config Construction, and Remote Readiness

**Files:**
- Modify if needed: files touched above

- [ ] **Step 1: Compile changed Python files**

Run:

```bash
python3 -m py_compile src/assets/robots/l0_v2/l0_v2_constants.py src/assets/robots/__init__.py src/tasks/tracking/mdp/commands.py src/tasks/tracking/config/l0_v2/env_cfgs.py tests/test_l0_v2_stage3_terrain_robustness.py
```

Expected: exit code 0.

- [ ] **Step 2: Instantiate Stage-II and Stage-III configs**

Run:

```bash
python - <<'PY'
from src.tasks.tracking.config.l0_v2.env_cfgs import (
  l0_v2_flat_tracking_standing_env_cfg_stage_II_canonical,
  l0_v2_flat_tracking_standing_env_cfg_stage_III_stabilize,
)

stage2 = l0_v2_flat_tracking_standing_env_cfg_stage_II_canonical(has_state_estimation=False)
stage3 = l0_v2_flat_tracking_standing_env_cfg_stage_III_stabilize(has_state_estimation=False)
print(stage2.scene.terrain.terrain_type)
print(stage3.scene.terrain.terrain_type)
print(stage3.commands["motion"].task_conditioned_terrain_origins)
print(stage3.events["push_robot"].params["velocity_range"])
print(stage3.scene.entities["robot"].articulation.actuators[0].delay_max_lag)
PY
```

Expected output contains:

```text
plane
generator
True
{'x': (-0.75, 0.75), 'y': (-0.75, 0.75), 'z': (-0.3, 0.3), 'roll': (-0.78, 0.78), 'pitch': (-0.78, 0.78), 'yaw': (-1.17, 1.17)}
8
```

- [ ] **Step 3: Check git diff**

Run:

```bash
git diff -- src/assets/robots/l0_v2/l0_v2_constants.py src/assets/robots/__init__.py src/tasks/tracking/mdp/commands.py src/tasks/tracking/config/l0_v2/env_cfgs.py tests/test_l0_v2_stage3_terrain_robustness.py
```

Expected: only Stage-III terrain/sim2real behavior, helper tests, and no committed credentials.

- [ ] **Step 4: Optional remote smoke**

If local config checks pass and remote access is needed, run a short remote smoke on `192.168.0.17` without storing credentials in the repo. Use the existing SSH workflow for that machine and run a one-env or low-env Stage-III config creation/smoke before any long training.
