# L0_V2 Pure Mimic Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add an L0_V2 pure mimic training task that excludes fall recovery, keeps actor `motion_anchor_pos_b` and `base_lin_vel`, and uses a stricter tracking reward profile.

**Architecture:** Build a new L0_V2 task id from the existing pure tracking config instead of modifying Stage-I/II/III standing configs. The new config reuses explicit TN motor setup, unrestricted target-rate action config, and full tracking observations, then layers task-local reward tightening and removes interval pushes for a clean mimic-only first cut.

**Tech Stack:** Python, mjlab task registry, `ManagerBasedRlEnvCfg`, `MotionCommandCfg`, `RewardTermCfg`, `unittest`.

---

## File Structure

- Modify: `unitree_rl_mjlab/src/tasks/tracking/config/l0_v2/env_cfgs.py`
  - Add constants for strict pure mimic reward weights/stds.
  - Add `_tighten_l0_v2_pure_mimic_tracking_rewards(cfg)`.
  - Add `l0_v2_flat_pure_mimic_env_cfg(play=False)`.
- Modify: `unitree_rl_mjlab/src/tasks/tracking/config/l0_v2/__init__.py`
  - Register `L0_V2-Pure-Mimic` and play config.
- Create: `unitree_rl_mjlab/tests/test_l0_v2_pure_mimic.py`
  - Assert registration, command type, observation terms, no recovery mechanics, strict reward params, no push event, and TN/rate-limited action invariants.
- Modify: `unitree_rl_mjlab/docs/task_plan.md`
  - Mark Phase 21 complete after implementation and verification.
- Modify: `unitree_rl_mjlab/docs/progress.md`
  - Log implementation, commands run, and verification results.
- Modify: `unitree_rl_mjlab/docs/findings.md`
  - Record final behavior and any deviations from this plan.

## Design Decisions

- Task id: `L0_V2-Pure-Mimic`.
- Base config: `l0_v2_flat_tracking_env_cfg(has_state_estimation=True)`.
- Actor observation: full tracking actor terms, including `motion_anchor_pos_b` and `base_lin_vel`.
- Command type: `MotionCommandCfg`, not `MotionStandingCommandCfg`.
- Fall recovery: absent by construction. Do not set `tracking_standing_weight`, do not use `INIT_STATE_FILE`, do not add recovery rewards, and do not enable sequential handoff.
- Push event: remove `push_robot` for this first pure mimic cut, so poor mimic performance is not confounded with forced disturbance recovery.
- Startup domain randomization: keep `base_com`, `encoder_bias`, and `foot_friction`; these are not fall recovery mechanics.
- Strict reward profile:
  - `motion_global_root_pos`: weight `0.8`, std `0.20`.
  - `motion_global_root_ori`: weight `0.8`, std `0.30`.
  - `motion_body_pos`: weight `1.5`, std `0.20`.
  - `motion_body_ori`: weight `1.5`, std `0.30`.
  - `motion_body_lin_vel`: weight `1.5`, std `0.70`.
  - `motion_body_ang_vel`: weight `1.5`, std `2.00`.
- Smooth motor penalties: do not add recovery-gated smooth-target penalties in the first pure mimic task. Add them later only if training/eval shows target jitter under TN motors.

### Task 1: Add Pure Mimic Config Helper

**Files:**
- Modify: `unitree_rl_mjlab/src/tasks/tracking/config/l0_v2/env_cfgs.py`
- Test: `unitree_rl_mjlab/tests/test_l0_v2_pure_mimic.py`

- [ ] **Step 1: Write the failing tests**

Create `unitree_rl_mjlab/tests/test_l0_v2_pure_mimic.py`:

```python
from __future__ import annotations

import unittest


class L0V2PureMimicTaskTest(unittest.TestCase):
  def test_pure_mimic_task_is_registered_and_uses_full_tracking_observations(self):
    import src.tasks  # noqa: F401
    from mjlab.tasks.registry import list_tasks, load_env_cfg
    from mjlab.tasks.tracking.mdp import MotionCommandCfg
    from src.tasks.tracking.mdp import MotionStandingCommandCfg

    self.assertIn("L0_V2-Pure-Mimic", set(list_tasks()))

    cfg = load_env_cfg("L0_V2-Pure-Mimic")
    motion_cmd = cfg.commands["motion"]
    actor_terms = cfg.observations["actor"].terms
    critic_terms = cfg.observations["critic"].terms

    self.assertIsInstance(motion_cmd, MotionCommandCfg)
    self.assertNotIsInstance(motion_cmd, MotionStandingCommandCfg)
    self.assertIn("motion_anchor_pos_b", actor_terms)
    self.assertIn("base_lin_vel", actor_terms)
    self.assertIn("motion_anchor_pos_b", critic_terms)
    self.assertIn("base_lin_vel", critic_terms)
    self.assertNotIn("push_robot", cfg.events)
    self.assertNotIn("reward_recovery_upper_body_height_progress", cfg.rewards)
    self.assertNotIn("reward_recovery_standing_success", cfg.rewards)
    self.assertFalse(hasattr(motion_cmd, "tracking_standing_weight"))
    self.assertFalse(hasattr(motion_cmd, "sequential_handoff_enabled"))

  def test_pure_mimic_uses_strict_tracking_rewards(self):
    import src.tasks  # noqa: F401
    from mjlab.tasks.registry import load_env_cfg

    cfg = load_env_cfg("L0_V2-Pure-Mimic")

    expected = {
      "motion_global_root_pos": (0.8, 0.20),
      "motion_global_root_ori": (0.8, 0.30),
      "motion_body_pos": (1.5, 0.20),
      "motion_body_ori": (1.5, 0.30),
      "motion_body_lin_vel": (1.5, 0.70),
      "motion_body_ang_vel": (1.5, 2.00),
    }
    for reward_name, (weight, std) in expected.items():
      reward = cfg.rewards[reward_name]
      self.assertAlmostEqual(reward.weight, weight)
      self.assertAlmostEqual(reward.params["std"], std)

  def test_pure_mimic_keeps_tn_action_path_without_target_rate_hard_limit(self):
    import src.tasks  # noqa: F401
    from mjlab.tasks.registry import load_env_cfg
    from src.tasks.tracking.mdp.actions import RateLimitedJointPositionActionCfg

    cfg = load_env_cfg("L0_V2-Pure-Mimic")
    joint_pos_action = cfg.actions["joint_pos"]

    self.assertIsInstance(joint_pos_action, RateLimitedJointPositionActionCfg)
    self.assertIsNone(joint_pos_action.velocity_limit)
    self.assertIsNone(joint_pos_action.velocity_limit_curriculum_start_multiplier)
    self.assertIsNone(joint_pos_action.velocity_limit_curriculum_end_multiplier)

  def test_pure_mimic_play_config_starts_reference_without_training_noise(self):
    import src.tasks  # noqa: F401
    from mjlab.tasks.registry import load_env_cfg

    cfg = load_env_cfg("L0_V2-Pure-Mimic", play=True)
    motion_cmd = cfg.commands["motion"]

    self.assertEqual(motion_cmd.pose_range, {})
    self.assertEqual(motion_cmd.velocity_range, {})
    self.assertEqual(motion_cmd.sampling_mode, "start")
    self.assertFalse(cfg.observations["actor"].enable_corruption)
    self.assertNotIn("push_robot", cfg.events)


if __name__ == "__main__":
  unittest.main()
```

- [ ] **Step 2: Run tests to verify they fail**

Run:

```bash
PYTHONPATH=unitree_rl_mjlab:. /home/shibo/anaconda3/envs/unitree_rl_mjlab/bin/python -m unittest unitree_rl_mjlab.tests.test_l0_v2_pure_mimic -v
```

Expected: fail with registry/config errors because `L0_V2-Pure-Mimic` is not registered yet.

- [ ] **Step 3: Add strict reward constants**

In `unitree_rl_mjlab/src/tasks/tracking/config/l0_v2/env_cfgs.py`, add below the existing L0_V2 smooth/stabilize constants:

```python
L0_V2_PURE_MIMIC_TRACKING_REWARD_PROFILE = {
  "motion_global_root_pos": {"weight": 0.8, "std": 0.20},
  "motion_global_root_ori": {"weight": 0.8, "std": 0.30},
  "motion_body_pos": {"weight": 1.5, "std": 0.20},
  "motion_body_ori": {"weight": 1.5, "std": 0.30},
  "motion_body_lin_vel": {"weight": 1.5, "std": 0.70},
  "motion_body_ang_vel": {"weight": 1.5, "std": 2.00},
}
```

- [ ] **Step 4: Add strict reward helper**

In the same file, add this helper near `_add_smooth_target_penalties`:

```python
def _tighten_l0_v2_pure_mimic_tracking_rewards(
  cfg: ManagerBasedRlEnvCfg,
) -> None:
  for reward_name, profile in L0_V2_PURE_MIMIC_TRACKING_REWARD_PROFILE.items():
    reward = cfg.rewards[reward_name]
    reward.weight = profile["weight"]
    reward.params["std"] = profile["std"]
```

- [ ] **Step 5: Add pure mimic env config factory**

In the same file, add below `l0_v2_flat_tracking_env_cfg`:

```python
def l0_v2_flat_pure_mimic_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """L0_V2 pure mimic task with full tracking observations and strict rewards."""
  cfg = l0_v2_flat_tracking_env_cfg(
    has_state_estimation=True,
    play=play,
  )
  cfg.events.pop("push_robot", None)
  _tighten_l0_v2_pure_mimic_tracking_rewards(cfg)
  return cfg
```

- [ ] **Step 6: Run the focused tests**

Run:

```bash
PYTHONPATH=unitree_rl_mjlab:. /home/shibo/anaconda3/envs/unitree_rl_mjlab/bin/python -m unittest unitree_rl_mjlab.tests.test_l0_v2_pure_mimic -v
```

Expected: still fail because the task id is not registered yet.

### Task 2: Register The Pure Mimic Task

**Files:**
- Modify: `unitree_rl_mjlab/src/tasks/tracking/config/l0_v2/__init__.py`
- Test: `unitree_rl_mjlab/tests/test_l0_v2_pure_mimic.py`

- [ ] **Step 1: Register `L0_V2-Pure-Mimic`**

In `unitree_rl_mjlab/src/tasks/tracking/config/l0_v2/__init__.py`, insert this tuple after `L0_V2-Tracking` and before `L0_V2-Tracking-No-State-Estimation`:

```python
  (
    "L0_V2-Pure-Mimic",
    l0_v2_flat_pure_mimic_env_cfg(),
    l0_v2_flat_pure_mimic_env_cfg(play=True),
    MotionTrackingOnPolicyRunner,
  ),
```

- [ ] **Step 2: Run the focused tests**

Run:

```bash
PYTHONPATH=unitree_rl_mjlab:. /home/shibo/anaconda3/envs/unitree_rl_mjlab/bin/python -m unittest unitree_rl_mjlab.tests.test_l0_v2_pure_mimic -v
```

Expected: pass all 4 tests.

- [ ] **Step 3: Commit config and tests**

Run:

```bash
git add unitree_rl_mjlab/src/tasks/tracking/config/l0_v2/env_cfgs.py \
  unitree_rl_mjlab/src/tasks/tracking/config/l0_v2/__init__.py \
  unitree_rl_mjlab/tests/test_l0_v2_pure_mimic.py
git commit -m "feat: add L0_V2 pure mimic task"
```

Expected: commit succeeds on branch `tn-explict-mimic`.

### Task 3: Verify Existing L0_V2 Task Invariants

**Files:**
- No production file changes expected.
- Modify docs after verification.

- [ ] **Step 1: Run focused L0_V2 regression tests**

Run:

```bash
PYTHONPATH=unitree_rl_mjlab:. /home/shibo/anaconda3/envs/unitree_rl_mjlab/bin/python -m unittest \
  unitree_rl_mjlab.tests.test_l0_v2_pure_mimic \
  unitree_rl_mjlab.tests.test_l0_v2_wo_estimation_tasks \
  -v
```

Expected: pure mimic tests pass and existing L0_V2 task tests pass.

- [ ] **Step 2: Run config import smoke**

Run:

```bash
PYTHONPATH=unitree_rl_mjlab:. /home/shibo/anaconda3/envs/unitree_rl_mjlab/bin/python - <<'PY'
import src.tasks  # noqa: F401
from mjlab.tasks.registry import load_env_cfg

for play in (False, True):
  cfg = load_env_cfg("L0_V2-Pure-Mimic", play=play)
  actor_terms = tuple(cfg.observations["actor"].terms)
  print(f"play={play}", type(cfg.commands["motion"]).__name__, actor_terms)
  assert "motion_anchor_pos_b" in actor_terms
  assert "base_lin_vel" in actor_terms
  assert "push_robot" not in cfg.events
PY
```

Expected output contains `MotionCommandCfg` twice and includes both `motion_anchor_pos_b` and `base_lin_vel`.

- [ ] **Step 3: Compile touched Python files**

Run:

```bash
PYTHONPATH=unitree_rl_mjlab:. /home/shibo/anaconda3/envs/unitree_rl_mjlab/bin/python -m py_compile \
  unitree_rl_mjlab/src/tasks/tracking/config/l0_v2/env_cfgs.py \
  unitree_rl_mjlab/src/tasks/tracking/config/l0_v2/__init__.py \
  unitree_rl_mjlab/tests/test_l0_v2_pure_mimic.py
```

Expected: command exits with status 0 and prints no errors.

- [ ] **Step 4: Update planning docs**

Update `unitree_rl_mjlab/docs/task_plan.md` Phase 21 status to `complete`, append verification commands/results to `unitree_rl_mjlab/docs/progress.md`, and add final implementation details to `unitree_rl_mjlab/docs/findings.md`.

- [ ] **Step 5: Commit docs**

Run:

```bash
git add unitree_rl_mjlab/docs/task_plan.md \
  unitree_rl_mjlab/docs/findings.md \
  unitree_rl_mjlab/docs/progress.md \
  unitree_rl_mjlab/docs/CONTEXT.md \
  unitree_rl_mjlab/docs/superpowers/plans/2026-05-29-l0-v2-pure-mimic.md
git commit -m "docs: plan L0_V2 pure mimic task"
```

Expected: commit succeeds after implementation verification is recorded.

## Training Smoke Recommendation

After implementation, run a short smoke from a good mimic-compatible checkpoint rather than launching a long train immediately:

```bash
PYTHONPATH=unitree_rl_mjlab:. /home/shibo/anaconda3/envs/unitree_rl_mjlab/bin/python unitree_rl_mjlab/scripts/train.py \
  --task L0_V2-Pure-Mimic \
  --num_envs 8192 \
  --agent.max-iterations=5000 \
  --agent.algorithm.learning-rate=1.0e-4 \
  --resume-optimizer=False
```

Expected early check: tracking joint-position error should not degrade versus the source checkpoint; target-rate and active motor overspeed metrics should remain bounded. If target jitter appears, add pure-mimic-specific soft target-rate/jerk penalties as a follow-up plan instead of changing this first-cut task in place.

## Self-Review

- Spec coverage: pure mimic is covered by `MotionCommandCfg`; no fall recovery is enforced by using the base tracking config and asserting no recovery state/rewards; actor pos/lin_vel observations are asserted in tests; strict tracking rewards are asserted by exact weights/stds.
- Placeholder scan: no placeholder tasks, missing code, or open-ended test instructions remain.
- Type consistency: tests use `MotionCommandCfg` for the pure tracking command and explicitly reject `MotionStandingCommandCfg`; action tests use the existing `RateLimitedJointPositionActionCfg`.
