# Recovery-To-Tracking Handoff Implementation Plan

> **Status:** Historical plan. The explicit 4s-dwell handoff direction below was superseded on 2026-05-28 by the current old Stage-II-like mixed-reset alignment. Use the "Current Status" section before acting on any steps in this file.

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make fall recovery transition into stable motion tracking without the robot jumping after it stands.

**Original Architecture:** Treat recovery, pure tracking, mixed resets, and same-episode handoff as separate concepts. First instrument the handoff boundary so we can prove whether the failure comes from missing transition training, reference phase mismatch, weak standing readiness, or abrupt reward/command switching. Then add an explicit true-handoff task and conservative readiness/phase-selection logic with a hard minimum recovery dwell time before handoff instead of silently changing the existing mixed-reset task semantics.

**Tech Stack:** Python, PyTorch, mjlab `ManagerBasedRlEnv`, RSL-RL runner, existing L0_V2 `MotionStandingCommand`, `pytest`/`unittest`, remote GPU eval scripts.

---

## Current Status: Superseded By Stage-II Alignment

This plan captured the explicit same-episode handoff direction with a 4s dwell gate. That implementation was tried, verified, and then superseded by the user's later instruction to remove logic not present in the earliest successful Stage-II setup.

Current active code/config state:

- `L0_V2-Stage-II-Handoff-wo_estimation` remains registered only as a compatibility task id.
- The active semantics are old Stage-II-like mixed resets: `tracking_standing_weight=(1.0, 1.0)`, `tracking_standing_weight_initial=None`, and `sequential_handoff_enabled=False`.
- The explicit 4s dwell gate, root velocity gates, `compute_handoff_readiness`, `recovery_elapsed_steps`, recovery-only settle penalties, and recovery-only height/success rewards have been removed from the active code path.
- The intended retained differences from the older Stage-II run are `wo_estimation`, explicit TN motor torque-speed clipping, disabled hard action target velocity clipping, and soft target-rate / target-jerk / actual motor overspeed penalties.
- Remote verification after the final alignment passed: `py_compile` for touched files and `PYTHONPATH=. python -m unittest tests.test_l0_v2_sequential_handoff` with 4 tests.
- Active remote run: `tn_oldstage2_align_woest_from_stage1_model29999_20260528_162014`, PID `693659`, launched from latest remote Stage-I `model_29999.pt`.

The unchecked task steps below are kept as historical design notes for the explicit handoff direction and should not be executed for the current active experiment without a new decision.

---

## File Structure

- Modify: `unitree_rl_mjlab/src/tasks/tracking/mdp/commands.py`
  - Add richer handoff readiness state and metrics to `MotionStandingCommand`.
  - Add a separate recovery elapsed-step counter; do not overload reference `time_steps`.
  - Add configurable phase-selection behavior for handoff instead of always resetting `time_steps` to `0`.
- Modify: `unitree_rl_mjlab/src/tasks/tracking/config/l0_v2/env_cfgs.py`
  - Keep `L0_V2-Stage-II-Sequential*` as mixed-reset semantics.
  - Add a clearly named true-handoff config, for example `L0_V2-Stage-II-Handoff-wo_estimation`.
- Modify: `unitree_rl_mjlab/src/tasks/tracking/config/l0_v2/__init__.py`
  - Register the true-handoff task id.
- Modify: `unitree_rl_mjlab/scripts/eval_l0_v2_policy.py`
  - Add handoff boundary diagnostics: pre-handoff state, candidate tracking frame error, first N post-handoff errors, and action target jump.
- Modify: `unitree_rl_mjlab/tests/test_l0_v2_sequential_handoff.py`
  - Preserve existing mixed-reset tests.
  - Add unit tests for true-handoff config and readiness gates.
- Modify: `unitree_rl_mjlab/tests/test_eval_l0_v2_policy.py`
  - Add tests for diagnostic summary fields.
- Modify: `unitree_rl_mjlab/docs/CONTEXT.md`
  - Keep glossary distinction between mixed resets and same-episode handoff.

## Root-Cause Summary To Validate

Current evidence says:

- Pure recovery succeeds.
- Pure tracking succeeds.
- The current Stage-II-Sequential config is not a same-episode handoff task. Tests assert `sequential_handoff_enabled == False`.
- The eval script's sequential mode manually flips `command.is_standing_task` to `False` and sets `command.time_steps` to `0`.
- Post-handoff body pose is not catastrophic, but anchor and joint errors jump: `anchor_pos_err_last_50_mean ~= 0.506`, `joint_pos_err_last_50_mean ~= 4.83`, while pure tracking is much lower.
- User requirement: a recovery env must remain in recovery for at least `4.0s` before handoff. Passing the standing height threshold alone is not enough.

The leading explanation is: the policy has not been trained on the same-episode transition, and handoff currently activates a tracking reference frame that is not aligned with the recovered robot state.

## 2026-05-28 Superseded Minimum Executable Implementation

This section records the attempted explicit-handoff implementation that has since been removed from the active code path.

Implemented the user's requested minimum slice:

- Stable counts only start accumulating after `recovery_elapsed_s >= 4.0`.
- Recovery elapsed time uses a separate `recovery_elapsed_steps` counter, not `time_steps`.
- Handoff readiness now supports height, elapsed-time, root linear velocity, and root angular velocity gates.
- Added explicit task `L0_V2-Stage-II-Handoff-wo_estimation`; existing `Stage-II-Sequential*` tasks keep mixed-reset semantics.
- Added small recovery-settling penalties to reduce post-stand jumping before handoff.

Remote verification on `192.168.0.17`:

```bash
cd /home/luvbot/jackzhang/beyondmimc_get_up/unitree_rl_mjlab
PYTHONPATH=. /home/luvbot/miniconda3/envs/beyondmimc_mjlab/bin/python -m unittest tests.test_l0_v2_sequential_handoff
```

Result: `Ran 5 tests in 2.135s`, `OK`.

---

### Task 1: Add Unit Coverage For The Existing Semantic Split

**Files:**
- Modify: `unitree_rl_mjlab/tests/test_l0_v2_sequential_handoff.py`

- [ ] **Step 1: Add a test that locks mixed-reset semantics**

Add this test below `test_stage_ii_sequential_tasks_use_g1_style_mixed_resets`:

```python
  def test_stage_ii_sequential_name_is_mixed_reset_not_handoff(self):
    import src.tasks  # noqa: F401
    from mjlab.tasks.registry import load_env_cfg

    cfg = load_env_cfg("L0_V2-Stage-II-Sequential-wo_estimation")
    motion_cmd = cfg.commands["motion"]

    self.assertEqual(motion_cmd.tracking_standing_weight, (0.5, 0.5))
    self.assertIsNone(motion_cmd.tracking_standing_weight_initial)
    self.assertFalse(motion_cmd.sequential_handoff_enabled)
    self.assertTrue(motion_cmd.sequential_handoff_reset_time_steps)
```

- [ ] **Step 2: Run the test**

Run:

```bash
cd unitree_rl_mjlab
pytest tests/test_l0_v2_sequential_handoff.py::L0V2SequentialHandoffTest::test_stage_ii_sequential_name_is_mixed_reset_not_handoff -q
```

Expected: `1 passed`.

- [ ] **Step 3: Commit**

```bash
git add tests/test_l0_v2_sequential_handoff.py
git commit -m "test: lock mixed-reset semantics for stage ii sequential"
```

---

### Task 2: Add Handoff Diagnostic Metrics To Eval

**Files:**
- Modify: `unitree_rl_mjlab/scripts/eval_l0_v2_policy.py`
- Modify: `unitree_rl_mjlab/tests/test_eval_l0_v2_policy.py`

- [ ] **Step 1: Add a pure helper test**

Add this helper test to `EvalL0V2PolicyTest`:

```python
  def test_summarize_handoff_boundary_metrics(self):
    module = load_eval_module()
    rows = [
      {
        "step": 10,
        "height_ratio": 0.91,
        "anchor_pos_err": 0.52,
        "body_pos_err": 0.08,
        "joint_pos_err": 4.7,
        "joint_vel_err": 13.0,
        "action_jump": 0.34,
      },
      {
        "step": 12,
        "height_ratio": 0.95,
        "anchor_pos_err": 0.40,
        "body_pos_err": 0.05,
        "joint_pos_err": 3.0,
        "joint_vel_err": 8.0,
        "action_jump": 0.20,
      },
    ]

    summary = module.summarize_handoff_boundary_metrics(rows)

    self.assertEqual(summary["handoff_boundary_count"], 2)
    self.assertEqual(summary["handoff_boundary_step_mean"], 11.0)
    self.assertEqual(summary["handoff_boundary_anchor_pos_err_mean"], 0.46)
    self.assertEqual(summary["handoff_boundary_joint_pos_err_mean"], 3.85)
    self.assertEqual(summary["handoff_boundary_action_jump_max"], 0.34)
```

- [ ] **Step 2: Run the failing test**

Run:

```bash
cd unitree_rl_mjlab
pytest tests/test_eval_l0_v2_policy.py::EvalL0V2PolicyTest::test_summarize_handoff_boundary_metrics -q
```

Expected: fail with `AttributeError: module ... has no attribute 'summarize_handoff_boundary_metrics'`.

- [ ] **Step 3: Implement the helper**

Add near the existing numeric helpers in `scripts/eval_l0_v2_policy.py`:

```python
def summarize_handoff_boundary_metrics(rows: list[dict[str, float]]) -> dict[str, float]:
  if not rows:
    return {
      "handoff_boundary_count": 0,
      "handoff_boundary_step_mean": 0.0,
      "handoff_boundary_anchor_pos_err_mean": 0.0,
      "handoff_boundary_body_pos_err_mean": 0.0,
      "handoff_boundary_joint_pos_err_mean": 0.0,
      "handoff_boundary_joint_vel_err_mean": 0.0,
      "handoff_boundary_action_jump_max": 0.0,
    }

  def mean(name: str) -> float:
    return round(sum(float(row[name]) for row in rows) / len(rows), 6)

  return {
    "handoff_boundary_count": len(rows),
    "handoff_boundary_step_mean": mean("step"),
    "handoff_boundary_anchor_pos_err_mean": mean("anchor_pos_err"),
    "handoff_boundary_body_pos_err_mean": mean("body_pos_err"),
    "handoff_boundary_joint_pos_err_mean": mean("joint_pos_err"),
    "handoff_boundary_joint_vel_err_mean": mean("joint_vel_err"),
    "handoff_boundary_action_jump_max": round(
      max(float(row["action_jump"]) for row in rows),
      6,
    ),
  }
```

- [ ] **Step 4: Record boundary rows in sequential eval**

In the sequential block, before `command.is_standing_task[handoff_mask] = False`, capture current errors:

```python
handoff_rows: list[dict[str, float]] = []
```

Initialize it near `sequential_handoff_step`.

Then inside the handoff block:

```python
for env_id in torch.where(handoff_mask)[0].detach().cpu().tolist():
  action_jump = 0.0
  if prev_action is not None:
    action_jump = float(action[env_id].sub(prev_action[env_id]).square().mean().sqrt().item())
  handoff_rows.append({
    "step": float(step_index + 1),
    "height_ratio": float(current_height_ratio[env_id].detach().cpu().item()),
    "anchor_pos_err": float(command.metrics["error_anchor_pos"][env_id].detach().cpu().item()),
    "body_pos_err": float(command.metrics["error_body_pos"][env_id].detach().cpu().item()),
    "joint_pos_err": float(command.metrics["error_joint_pos"][env_id].detach().cpu().item()),
    "joint_vel_err": float(command.metrics["error_joint_vel"][env_id].detach().cpu().item()),
    "action_jump": action_jump,
  })
```

After sequential summary creation:

```python
summary.update(summarize_handoff_boundary_metrics(handoff_rows))
```

- [ ] **Step 5: Run tests**

Run:

```bash
cd unitree_rl_mjlab
pytest tests/test_eval_l0_v2_policy.py -q
```

Expected: all tests pass.

- [ ] **Step 6: Run sequential eval on latest checkpoint**

Run on the GPU host:

```bash
cd /home/luvbot/jackzhang/beyondmimc_get_up/unitree_rl_mjlab
MUJOCO_GL=egl /home/luvbot/miniconda3/envs/beyondmimc_mjlab/bin/python scripts/eval_l0_v2_policy.py \
  --task-id L0_V2-Stage-II-Sequential-wo_estimation \
  --checkpoint-file logs/rsl_rl/l0_v2_tracking/2026-05-27_20-34-37_tn_mixed_stage2_from_stage1_model29999_20260527_203434/model_56500.pt \
  --motion-file src/assets/motions/l0_v2/dance1_subject2_feet_ground_best_mjlab_footlock_smooth.npz \
  --mode sequential \
  --num-envs 64 \
  --steps 500 \
  --keep-terminations \
  --out-dir logs/l0_v2_policy_eval/handoff_diagnostics_model_56500
```

Expected: `summary.json` contains `handoff_boundary_*` fields. If `joint_pos_err_mean` is high at the boundary, the phase/pose mismatch hypothesis is supported.

- [ ] **Step 7: Commit**

```bash
git add scripts/eval_l0_v2_policy.py tests/test_eval_l0_v2_policy.py
git commit -m "feat: add recovery tracking handoff diagnostics"
```

---

### Task 3: Add Configurable Handoff Readiness Gates

**Files:**
- Modify: `unitree_rl_mjlab/src/tasks/tracking/mdp/commands.py`
- Modify: `unitree_rl_mjlab/tests/test_l0_v2_sequential_handoff.py`

- [ ] **Step 1: Write helper tests for stricter readiness**

Add tests:

```python
  def test_handoff_readiness_requires_min_recovery_time_height_and_low_velocity(self):
    from src.tasks.tracking.mdp.commands import compute_handoff_readiness

    height_ratio = torch.tensor([0.9, 0.9, 0.7], dtype=torch.float32)
    root_lin_vel = torch.tensor([0.10, 0.80, 0.05], dtype=torch.float32)
    root_ang_vel = torch.tensor([0.20, 0.20, 0.10], dtype=torch.float32)
    recovery_elapsed_s = torch.tensor([4.1, 4.2, 5.0], dtype=torch.float32)

    ready = compute_handoff_readiness(
      height_ratio=height_ratio,
      recovery_elapsed_s=recovery_elapsed_s,
      root_lin_vel_norm=root_lin_vel,
      root_ang_vel_norm=root_ang_vel,
      min_recovery_time_s=4.0,
      height_threshold=0.85,
      max_root_lin_vel=0.30,
      max_root_ang_vel=0.50,
    )

    torch.testing.assert_close(
      ready,
      torch.tensor([True, False, False]),
      rtol=0,
      atol=0,
    )
```

- [ ] **Step 2: Run failing test**

```bash
cd unitree_rl_mjlab
pytest tests/test_l0_v2_sequential_handoff.py::L0V2SequentialHandoffTest::test_handoff_readiness_requires_min_recovery_time_height_and_low_velocity -q
```

Expected: fail because helper does not exist.

- [ ] **Step 3: Implement readiness helper and config fields**

Add near `update_sequential_handoff_state`:

```python
def compute_handoff_readiness(
  *,
  height_ratio: torch.Tensor,
  recovery_elapsed_s: torch.Tensor,
  root_lin_vel_norm: torch.Tensor,
  root_ang_vel_norm: torch.Tensor,
  min_recovery_time_s: float,
  height_threshold: float,
  max_root_lin_vel: float | None,
  max_root_ang_vel: float | None,
) -> torch.Tensor:
  ready = (height_ratio >= float(height_threshold)) & (
    recovery_elapsed_s >= float(min_recovery_time_s)
  )
  if max_root_lin_vel is not None:
    ready = ready & (root_lin_vel_norm <= float(max_root_lin_vel))
  if max_root_ang_vel is not None:
    ready = ready & (root_ang_vel_norm <= float(max_root_ang_vel))
  return ready
```

Extend `MotionStandingCommandCfg`:

```python
  sequential_handoff_min_recovery_time_s: float = 4.0
  sequential_handoff_max_root_lin_vel: float | None = None
  sequential_handoff_max_root_ang_vel: float | None = None
```

- [ ] **Step 4: Add independent recovery elapsed tracking**

In `MotionStandingCommand.__init__`, add:

```python
self.recovery_elapsed_steps = torch.zeros(
  self.num_envs,
  device=self.device,
  dtype=torch.long,
)
```

In `_resample_command`, after resetting `_sequential_handoff_stable_counts`, add:

```python
self.recovery_elapsed_steps[env_ids] = 0
```

In `_update_command`, after `self.time_steps += 1`, add:

```python
self.recovery_elapsed_steps = torch.where(
  self.is_standing_task,
  self.recovery_elapsed_steps + 1,
  torch.zeros_like(self.recovery_elapsed_steps),
)
```

Do not use `time_steps` as recovery elapsed time. `time_steps` is also reference-motion phase and can be sampled by `adaptive`, `uniform`, or `start` modes.

- [ ] **Step 5: Use readiness in `_update_sequential_handoff`**

Replace the height-only call with:

```python
root_lin_vel_norm = torch.norm(self.robot_anchor_lin_vel_w, dim=-1)
root_ang_vel_norm = torch.norm(self.robot_anchor_ang_vel_w, dim=-1)
recovery_elapsed_s = self.recovery_elapsed_steps.to(dtype=height_ratio.dtype) * float(
  self._env.step_dt
)
ready_mask = compute_handoff_readiness(
  height_ratio=height_ratio,
  recovery_elapsed_s=recovery_elapsed_s,
  root_lin_vel_norm=root_lin_vel_norm,
  root_ang_vel_norm=root_ang_vel_norm,
  min_recovery_time_s=self.cfg.sequential_handoff_min_recovery_time_s,
  height_threshold=self.cfg.sequential_handoff_height_ratio_threshold,
  max_root_lin_vel=self.cfg.sequential_handoff_max_root_lin_vel,
  max_root_ang_vel=self.cfg.sequential_handoff_max_root_ang_vel,
)
self._sequential_handoff_stable_counts, handoff_mask = (
  update_sequential_handoff_state(
    height_ratio=ready_mask.to(dtype=height_ratio.dtype),
    recovery_mask=getup_recovery_mask,
    stable_counts=self._sequential_handoff_stable_counts,
    threshold=0.5,
    stable_steps=self.cfg.sequential_handoff_stable_steps,
  )
)
```

- [ ] **Step 6: Run tests**

```bash
cd unitree_rl_mjlab
pytest tests/test_l0_v2_sequential_handoff.py -q
```

Expected: all tests pass.

- [ ] **Step 7: Commit**

```bash
git add src/tasks/tracking/mdp/commands.py tests/test_l0_v2_sequential_handoff.py
git commit -m "feat: add dwell and velocity gates for recovery tracking handoff"
```

---

### Task 4: Add Explicit True-Handoff L0_V2 Task

**Files:**
- Modify: `unitree_rl_mjlab/src/tasks/tracking/config/l0_v2/env_cfgs.py`
- Modify: `unitree_rl_mjlab/src/tasks/tracking/config/l0_v2/__init__.py`
- Modify: `unitree_rl_mjlab/tests/test_l0_v2_sequential_handoff.py`

- [ ] **Step 1: Add registry test**

Add:

```python
  def test_stage_ii_handoff_task_enables_same_episode_handoff(self):
    import src.tasks  # noqa: F401
    from mjlab.tasks.registry import list_tasks, load_env_cfg

    self.assertIn("L0_V2-Stage-II-Handoff-wo_estimation", set(list_tasks()))
    cfg = load_env_cfg("L0_V2-Stage-II-Handoff-wo_estimation")
    motion_cmd = cfg.commands["motion"]

    self.assertEqual(motion_cmd.tracking_standing_weight, (0.5, 0.5))
    self.assertIsNone(motion_cmd.tracking_standing_weight_initial)
    self.assertTrue(motion_cmd.sequential_handoff_enabled)
    self.assertGreaterEqual(motion_cmd.sequential_handoff_min_recovery_time_s, 4.0)
    self.assertGreaterEqual(motion_cmd.sequential_handoff_stable_steps, 25)
    self.assertGreaterEqual(motion_cmd.sequential_handoff_height_ratio_threshold, 0.85)
    self.assertLessEqual(motion_cmd.sequential_handoff_max_root_lin_vel, 0.30)
    self.assertLessEqual(motion_cmd.sequential_handoff_max_root_ang_vel, 0.80)
```

- [ ] **Step 2: Run failing test**

```bash
cd unitree_rl_mjlab
pytest tests/test_l0_v2_sequential_handoff.py::L0V2SequentialHandoffTest::test_stage_ii_handoff_task_enables_same_episode_handoff -q
```

Expected: fail because task is not registered.

- [ ] **Step 3: Implement config function**

Add to `env_cfgs.py` after `l0_v2_flat_tracking_standing_env_cfg_stage_II_sequential`:

```python
def l0_v2_flat_tracking_standing_env_cfg_stage_II_handoff_wo_estimation(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  cfg = l0_v2_flat_tracking_standing_env_cfg_stage_II_sequential(
    has_state_estimation=False,
    play=play,
  )
  motion_cmd = cfg.commands["motion"]
  assert isinstance(motion_cmd, MotionStandingCommandCfg)
  motion_cmd.sequential_handoff_enabled = True
  motion_cmd.sequential_handoff_min_recovery_time_s = 4.0
  motion_cmd.sequential_handoff_height_ratio_threshold = 0.85
  motion_cmd.sequential_handoff_stable_steps = 50
  motion_cmd.sequential_handoff_max_root_lin_vel = 0.30
  motion_cmd.sequential_handoff_max_root_ang_vel = 0.80
  motion_cmd.sequential_handoff_reset_time_steps = True
  return cfg
```

- [ ] **Step 4: Register task**

Add to `src/tasks/tracking/config/l0_v2/__init__.py`:

```python
register_task(
  "L0_V2-Stage-II-Handoff-wo_estimation",
  l0_v2_flat_tracking_standing_env_cfg_stage_II_handoff_wo_estimation(),
  l0_v2_flat_tracking_standing_env_cfg_stage_II_handoff_wo_estimation(play=True),
  rsl_rl_cfg=l0_v2_ppo_cfg_wo_estimation(),
)
```

Import the new function in the same file if imports are explicit.

- [ ] **Step 5: Run tests**

```bash
cd unitree_rl_mjlab
pytest tests/test_l0_v2_sequential_handoff.py -q
```

Expected: all tests pass.

- [ ] **Step 6: Commit**

```bash
git add src/tasks/tracking/config/l0_v2/env_cfgs.py src/tasks/tracking/config/l0_v2/__init__.py tests/test_l0_v2_sequential_handoff.py
git commit -m "feat: add explicit l0 v2 recovery tracking handoff task"
```

---

### Task 5: Add Phase-Selection Experiment Before Changing Training

**Files:**
- Modify: `unitree_rl_mjlab/scripts/eval_l0_v2_policy.py`
- Modify: `unitree_rl_mjlab/tests/test_eval_l0_v2_policy.py`

- [ ] **Step 1: Add pure helper test for nearest-frame selection**

Add:

```python
  def test_select_nearest_reference_frame_by_joint_position(self):
    module = load_eval_module()
    joint_pos = torch.tensor(
      [
        [0.0, 0.0],
        [1.0, 1.0],
        [2.0, 2.0],
      ],
      dtype=torch.float32,
    )
    robot_joint_pos = torch.tensor([[1.2, 0.9]], dtype=torch.float32)

    frame = module.select_nearest_reference_frame_by_joint_position(
      motion_joint_pos=joint_pos,
      robot_joint_pos=robot_joint_pos,
    )

    self.assertEqual(frame.tolist(), [1])
```

- [ ] **Step 2: Run failing test**

```bash
cd unitree_rl_mjlab
pytest tests/test_eval_l0_v2_policy.py::EvalL0V2PolicyTest::test_select_nearest_reference_frame_by_joint_position -q
```

Expected: fail because helper does not exist.

- [ ] **Step 3: Implement eval helper**

Add:

```python
def select_nearest_reference_frame_by_joint_position(
  *,
  motion_joint_pos: torch.Tensor,
  robot_joint_pos: torch.Tensor,
) -> torch.Tensor:
  if motion_joint_pos.ndim != 2:
    raise ValueError("motion_joint_pos must have shape [frames, joints]")
  if robot_joint_pos.ndim != 2:
    raise ValueError("robot_joint_pos must have shape [envs, joints]")
  diff = motion_joint_pos.unsqueeze(0) - robot_joint_pos.unsqueeze(1)
  return torch.square(diff).mean(dim=-1).argmin(dim=1)
```

- [ ] **Step 4: Add eval-only option**

Add CLI option:

```python
  parser.add_argument(
    "--sequential-handoff-time-step-mode",
    choices=("zero", "nearest_joint"),
    default="zero",
  )
```

In sequential handoff block:

```python
if args.sequential_handoff_time_step_mode == "zero":
  command.time_steps[handoff_mask] = 0
else:
  command.time_steps[handoff_mask] = select_nearest_reference_frame_by_joint_position(
    motion_joint_pos=command.motion.joint_pos,
    robot_joint_pos=command.robot_joint_pos[handoff_mask],
  )
```

- [ ] **Step 5: Compare eval modes**

Run both:

```bash
cd /home/luvbot/jackzhang/beyondmimc_get_up/unitree_rl_mjlab
for MODE in zero nearest_joint; do
  MUJOCO_GL=egl /home/luvbot/miniconda3/envs/beyondmimc_mjlab/bin/python scripts/eval_l0_v2_policy.py \
    --task-id L0_V2-Stage-II-Sequential-wo_estimation \
    --checkpoint-file logs/rsl_rl/l0_v2_tracking/2026-05-27_20-34-37_tn_mixed_stage2_from_stage1_model29999_20260527_203434/model_56500.pt \
    --motion-file src/assets/motions/l0_v2/dance1_subject2_feet_ground_best_mjlab_footlock_smooth.npz \
    --mode sequential \
    --num-envs 64 \
    --steps 500 \
    --keep-terminations \
    --sequential-handoff-time-step-mode "$MODE" \
    --out-dir "logs/l0_v2_policy_eval/handoff_${MODE}_model_56500"
done
```

Expected: `nearest_joint` should reduce boundary `joint_pos_err` and post-handoff jumping if phase mismatch is dominant.

- [ ] **Step 6: Commit**

```bash
git add scripts/eval_l0_v2_policy.py tests/test_eval_l0_v2_policy.py
git commit -m "feat: compare handoff reference phase selection modes"
```

---

### Task 6: Choose Training Strategy Based On Diagnostics

**Files:**
- Modify after diagnostics only: `unitree_rl_mjlab/src/tasks/tracking/mdp/commands.py`
- Modify after diagnostics only: `unitree_rl_mjlab/src/tasks/tracking/config/l0_v2/env_cfgs.py`

- [ ] **Step 1: If nearest-frame eval fixes jumping, implement config field**

Add to `MotionStandingCommandCfg`:

```python
  sequential_handoff_time_step_mode: Literal["zero", "nearest_joint"] = "zero"
```

Use the same nearest-joint logic inside `_update_sequential_handoff`.

- [ ] **Step 2: If nearest-frame eval does not fix jumping, train true-handoff**

Launch a true-handoff run:

```bash
cd /home/luvbot/jackzhang/beyondmimc_get_up/unitree_rl_mjlab
RUN=tn_mixed_stage2_handoff_from_56500_$(date +%Y%m%d_%H%M%S)
LOG=logs/launch/${RUN}.out
mkdir -p logs/launch
setsid nohup /home/luvbot/miniconda3/envs/beyondmimc_mjlab/bin/python scripts/train.py \
  L0_V2-Stage-II-Handoff-wo_estimation \
  --motion-file=src/assets/motions/l0_v2/dance1_subject2_feet_ground_best_mjlab_footlock_smooth.npz \
  --env.scene.num-envs=8192 \
  --env.commands.motion.sampling-mode=adaptive \
  --agent.logger=tensorboard \
  --agent.run-name="$RUN" \
  --agent.max-iterations=10000 \
  --agent.resume=True \
  --agent.load-run=2026-05-27_20-34-37_tn_mixed_stage2_from_stage1_model29999_20260527_203434 \
  --agent.load-checkpoint=model_56500.pt \
  --enable-nan-guard=True > "$LOG" 2>&1 &
echo "RUN=$RUN"
echo "LOG=$LOG"
```

- [ ] **Step 3: Evaluate every 1000 iterations**

Run:

```bash
cd /home/luvbot/jackzhang/beyondmimc_get_up/unitree_rl_mjlab
for ITER in 57000 58000 59000 60000 61000 62000 63000 64000 65000; do
  CKPT="logs/rsl_rl/l0_v2_tracking/<handoff-run-dir>/model_${ITER}.pt"
  [ -f "$CKPT" ] || continue
  MUJOCO_GL=egl /home/luvbot/miniconda3/envs/beyondmimc_mjlab/bin/python scripts/eval_l0_v2_policy.py \
    --task-id L0_V2-Stage-II-Handoff-wo_estimation \
    --checkpoint-file "$CKPT" \
    --motion-file src/assets/motions/l0_v2/dance1_subject2_feet_ground_best_mjlab_footlock_smooth.npz \
    --mode sequential \
    --num-envs 64 \
    --steps 500 \
    --keep-terminations \
    --out-dir "logs/l0_v2_policy_eval/handoff_train_model_${ITER}"
done
```

Expected success criterion:
- `sequential_handoff_pct >= 95`
- `sequential_final_standing_success_pct >= 95`
- `sequential_post_handoff_anchor_pos_err_last_50_mean <= 0.12`
- `sequential_post_handoff_joint_pos_err_last_50_mean <= 1.2`
- no visible jumping in recorded sequential play video

---

## Self-Review

- Spec coverage: explains why current behavior happens, distinguishes mixed resets from handoff, adds diagnostics, adds readiness gates, and proposes training/eval path.
- Placeholder scan: no `TBD`, no unspecified tests, no empty "add appropriate handling" steps.
- Type consistency: helper names and config field names are consistent across tests and implementation snippets.

## Open Design Question

Should the desired handoff behavior be "recover to reference frame 0 and then track from the start" or "recover to any stable pose and choose the nearest compatible reference frame"? My recommendation is to test nearest-frame handoff first, because the current `time_steps = 0` boundary is the clearest source of joint/anchor discontinuity.
