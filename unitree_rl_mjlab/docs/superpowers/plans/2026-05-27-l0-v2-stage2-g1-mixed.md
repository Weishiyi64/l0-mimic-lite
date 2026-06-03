# L0_V2 Stage-II G1-Style Mixed Training Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make L0_V2 Stage-II training use G1-style 50/50 get-up/tracking reset sampling without in-episode recovery-to-tracking handoff.

**Architecture:** Keep existing L0_V2 Stage-II task ids and actuator settings. Change the `L0_V2-Stage-II-Sequential*` configs so they no longer enable sequential handoff and instead behave as explicitly named mixed reset-sampling configs with `tracking_standing_weight=(0.5, 0.5)`.

**Tech Stack:** Python unittest, mjlab task registry/configs, L0_V2 tracking config.

---

### Task 1: Lock The Desired Config Behavior

**Files:**
- Modify: `unitree_rl_mjlab/tests/test_l0_v2_sequential_handoff.py`
- Modify: `unitree_rl_mjlab/src/tasks/tracking/config/l0_v2/env_cfgs.py`
- Modify: `unitree_rl_mjlab/docs/findings.md`
- Modify: `unitree_rl_mjlab/docs/progress.md`

- [x] **Step 1: Write the failing test**

Change the Stage-II config test so both `L0_V2-Stage-II-Sequential` task ids require 50/50 reset sampling and disabled handoff:

```python
self.assertEqual(motion_cmd.tracking_standing_weight, (0.5, 0.5))
self.assertIsNone(motion_cmd.tracking_standing_weight_initial)
self.assertFalse(motion_cmd.sequential_handoff_enabled)
```

- [x] **Step 2: Run test to verify it fails**

Run:

```bash
/home/shibo/anaconda3/envs/unitree_rl_mjlab/bin/python -m unittest tests/test_l0_v2_sequential_handoff.py
```

Expected: fail because the current config still enables sequential handoff.

- [x] **Step 3: Write minimal implementation**

In `l0_v2_flat_tracking_standing_env_cfg_stage_II_sequential`, keep the 50/50 reset sampling override and remove the handoff-enabling assignments:

```python
motion_cmd.tracking_standing_weight = (0.5, 0.5)
motion_cmd.tracking_standing_weight_initial = None
motion_cmd.tracking_curriculum_body_pos_threshold = None
motion_cmd.tracking_curriculum_anchor_pos_threshold = None
```

- [x] **Step 4: Run tests and compile checks**

Run:

```bash
/home/shibo/anaconda3/envs/unitree_rl_mjlab/bin/python -m unittest tests/test_l0_v2_sequential_handoff.py tests/test_l0_v2_wo_estimation_tasks.py
/home/shibo/anaconda3/envs/unitree_rl_mjlab/bin/python -m compileall -q src/tasks/tracking/config/l0_v2 tests/test_l0_v2_sequential_handoff.py
```

Expected: all tests pass and compileall exits 0.

- [x] **Step 5: Document and commit**

Update `docs/findings.md` and `docs/progress.md` with the decision: no more in-episode handoff; use G1-style 50/50 get-up/tracking reset sampling. Commit only touched source/test/doc files for this change.
