# L0_V2 Split ONNX Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Export L0_V2 `policy.onnx` and `motion.onnx` from play-time checkpoint loading and consume them as separate sim2sim artifacts while preserving legacy bundled ONNX compatibility.

**Architecture:** Add a reference-only ONNX model for motion buffers and keep the existing bundled model for compatibility. Trigger split export from `scripts/play.py` after the trained checkpoint and motion command are loaded. Update sim2sim loading so split mode uses separate actor and motion ONNX sessions, while legacy mode still uses the bundled session.

**Tech Stack:** Python, PyTorch ONNX export, ONNX Runtime, MuJoCo, `unittest`.

---

### Task 1: Make Split ONNX Export Callable From Play

**Files:**
- Modify: `src/tasks/tracking/rl/runner.py`
- Modify: `src/tasks/tracking/rl/distill_runner.py`
- Modify: `scripts/play.py`

- [ ] **Step 1: Add a motion-reference ONNX module in `runner.py`**

Add a `_OnnxMotionReferenceModel` next to `_OnnxMotionModel`:

```python
class _OnnxMotionReferenceModel(nn.Module):
  """ONNX-exportable model that returns only reference motion tensors."""

  def __init__(self, motion):
    super().__init__()
    self.register_buffer("joint_pos", motion.joint_pos.to("cpu"))
    self.register_buffer("joint_vel", motion.joint_vel.to("cpu"))
    self.register_buffer("body_pos_w", motion.body_pos_w.to("cpu"))
    self.register_buffer("body_quat_w", motion.body_quat_w.to("cpu"))
    self.register_buffer("body_lin_vel_w", motion.body_lin_vel_w.to("cpu"))
    self.register_buffer("body_ang_vel_w", motion.body_ang_vel_w.to("cpu"))
    self.time_step_total: int = self.joint_pos.shape[0]  # type: ignore[index]

  def forward(self, time_step):
    time_step_clamped = torch.clamp(
      time_step.long().squeeze(-1), max=self.time_step_total - 1
    )
    return (
      self.joint_pos[time_step_clamped],  # type: ignore[index]
      self.joint_vel[time_step_clamped],  # type: ignore[index]
      self.body_pos_w[time_step_clamped],  # type: ignore[index]
      self.body_quat_w[time_step_clamped],  # type: ignore[index]
      self.body_lin_vel_w[time_step_clamped],  # type: ignore[index]
      self.body_ang_vel_w[time_step_clamped],  # type: ignore[index]
    )
```

- [ ] **Step 2: Add `export_motion_reference_to_onnx()` in `runner.py`**

Export with input `time_step` and outputs `joint_pos,joint_vel,body_pos_w,body_quat_w,body_lin_vel_w,body_ang_vel_w`.

- [ ] **Step 3: Add play-time export helper**

Add `export_split_onnx_for_play()` in `scripts/play.py`:

```python
def export_split_onnx_for_play(runner, export_dir=Path("logs/rsl_rl/temp/exported")):
  export_dir.mkdir(parents=True, exist_ok=True)
  runner.export_policy_to_onnx(str(export_dir), "policy.onnx")
  runner.export_motion_reference_to_onnx(str(export_dir), "motion.onnx")
  runner.attach_export_metadata(str(export_dir), "policy.onnx")
```

- [ ] **Step 4: Keep training save lightweight**

Keep `runner.save()` and `distill_runner.save()` on the existing bundled ONNX path. Do not export `motion.onnx` from every training checkpoint save.

### Task 2: Support Split Sim2Sim Loading

**Files:**
- Modify: `scripts/sim2sim_l0_v2.py`
- Test: `tests/test_l0_v2_mujoco_sim2sim.py`

- [ ] **Step 1: Add loader tests**

Test that a run directory with `policy.onnx` and `motion.onnx` resolves to split paths. Test that a legacy run directory with only `run_name.onnx` still resolves to legacy.

- [ ] **Step 2: Add a session bundle abstraction**

Represent split versus legacy sessions explicitly. Split sessions call policy with only `obs` and motion with only `time_step`; legacy sessions call one session with both inputs and retrieve both actions and reference tensors.

- [ ] **Step 3: Update `run()`**

At startup, resolve `policy_path` and optional `motion_path`. During initialization and control loop, fetch reference tensors through a helper that hides split versus legacy mode. Fetch actions through a helper that hides split versus legacy mode.

- [ ] **Step 4: Keep target control unchanged**

Do not change PD, TN torque clipping, target-rate limiting, ghost rendering, or init behavior.

### Task 3: Docs And Verification

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Update README sim2sim examples**

Show the split command first:

```bash
POLICY_ONNX="../logs/remote_artifacts/stg1_stg2_final_ckpts_curves_20260529/stage2/onnx/policy.onnx"
MOTION_ONNX="../logs/remote_artifacts/stg1_stg2_final_ckpts_curves_20260529/stage2/onnx/motion.onnx"
python scripts/sim2sim_l0_v2.py \
  --policy-path="${POLICY_ONNX}" \
  --motion-path="${MOTION_ONNX}" \
  --xml-path="${XML_PATH}" \
  --init-mode motion_start \
  --duration-s 60 \
  --tn-limits \
  --viewer
```

Keep a short compatibility note for `model_59998_motion_policy.onnx`.

- [ ] **Step 2: Run focused verification**

```bash
cd unitree_rl_mjlab
PYTHONPATH=. python -m unittest tests/test_l0_v2_mujoco_sim2sim.py tests/test_sim2sim_target_rate_limit.py tests/test_sim2sim_l0_v2_tn_limits.py
PYTHONPATH=. python -m py_compile scripts/sim2sim_l0_v2.py src/tasks/tracking/rl/runner.py src/tasks/tracking/rl/distill_runner.py
```

- [ ] **Step 3: Inspect generated or existing ONNX files**

Confirm `policy.onnx` has input `obs`, output `actions`, and metadata. Confirm `motion.onnx` has input `time_step` and reference outputs.
