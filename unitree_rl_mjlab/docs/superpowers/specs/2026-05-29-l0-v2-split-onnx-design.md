# L0_V2 Split ONNX Export Design

## Goal

Align L0_V2 sim2sim artifacts with the G1 deployment layout by storing the actor policy and reference motion as separate ONNX files:

```text
onnx/
  policy.onnx
  motion.onnx
```

The existing bundled `model_*.onnx` format remains supported so current artifacts and commands continue to run.

## Current State

The L0_V2 runner exports:

- `model_<run>.onnx`: bundled actor plus motion reference, with inputs `obs,time_step` and outputs `actions,joint_pos,joint_vel,body_pos_w,body_quat_w,body_lin_vel_w,body_ang_vel_w`.
- `policy.onnx`: actor-only, but currently without metadata.

The G1 reference directory at `/data-ssd/zhang/LeggedRobot/whole_body_tracking_g1/logs/rsl_rl/temp/l0_v2_mimic_05290` uses:

- `policy.onnx`: actor-only, input `obs`, output `actions`, with deployment metadata.
- `motion.onnx`: reference-only, input `time_step`, reference-state outputs.

## Design

Add a reference-only ONNX model beside the existing actor and bundled models. The reference-only model reads the motion buffers from `MotionCommand.motion`, clamps `time_step` to the final frame, and returns the same reference tensors currently emitted by the bundled model. L0_V2 motion data does not currently expose a contact mask in this codebase, so the first implementation will not invent a fake `contact_mask` output.

Attach base deployment metadata to `policy.onnx`, not only to the legacy bundled ONNX. This makes the actor-only file self-describing for sim2sim and downstream deployment. The sim2sim PD gains still come from the local L0_V2 actuator config rather than ONNX `joint_stiffness/joint_damping`, preserving the current TN motor behavior.

Split export is triggered from `scripts/play.py`, after the checkpoint has been loaded and the tracking environment has loaded its motion command. Training-time `runner.save()` remains compatible with the existing bundled ONNX export and does not pay the extra split-export cost on every checkpoint.

Update `scripts/sim2sim_l0_v2.py` to accept `--motion-path`. If `--motion-path` is supplied, `--policy-path` is treated as an actor-only model and the reference comes from the motion ONNX. If `--motion-path` is omitted, the script keeps the legacy bundled behavior. Run-directory discovery should prefer the split format when both `policy.onnx` and `motion.onnx` are present, but still find the legacy bundled file otherwise.

## Data Flow

Split mode:

```text
motion.onnx(time_step) -> reference joint/body tensors
policy.onnx(obs) -> actions
actions * action_scale + default_joint_pos -> target_q
software PD + TN clipping -> MuJoCo motor torque
```

Legacy mode:

```text
bundled.onnx(obs,time_step) -> actions + reference joint/body tensors
actions * action_scale + default_joint_pos -> target_q
software PD + TN clipping -> MuJoCo motor torque
```

## Files

- `unitree_rl_mjlab/src/tasks/tracking/rl/runner.py`: add `_OnnxMotionReferenceModel`, expose `export_motion_reference_to_onnx()`, and expose metadata attachment for play-time export.
- `unitree_rl_mjlab/src/tasks/tracking/rl/distill_runner.py`: mirror the same callable split export behavior for distillation play.
- `unitree_rl_mjlab/scripts/play.py`: export `policy.onnx + motion.onnx` to `logs/rsl_rl/temp/exported` during trained tracking playback.
- `unitree_rl_mjlab/scripts/sim2sim_l0_v2.py`: support split and legacy sessions through a small loader abstraction.
- `unitree_rl_mjlab/tests/test_l0_v2_mujoco_sim2sim.py`: cover split discovery and loader behavior.
- `unitree_rl_mjlab/README.md`: update L0_V2 sim2sim examples to show split ONNX first and legacy bundled ONNX as compatibility.

## Validation

Run focused tests:

```bash
cd unitree_rl_mjlab
PYTHONPATH=. python -m unittest tests/test_l0_v2_mujoco_sim2sim.py tests/test_sim2sim_target_rate_limit.py tests/test_sim2sim_l0_v2_tn_limits.py
PYTHONPATH=. python -m py_compile scripts/sim2sim_l0_v2.py src/tasks/tracking/rl/runner.py src/tasks/tracking/rl/distill_runner.py
```

Inspect existing reference artifacts to confirm the target interface:

```bash
python - <<'PY'
import onnx
for path in ["policy.onnx", "motion.onnx"]:
    model = onnx.load(path)
    print(path, [i.name for i in model.graph.input], [o.name for o in model.graph.output])
PY
```
