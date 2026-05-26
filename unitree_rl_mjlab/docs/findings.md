# Architecture Findings

## 2026-05-22

- No existing `CONTEXT.md`, `CONTEXT-MAP.md`, `docs/adr`, `AGENTS.md`, `task_plan.md`, `findings.md`, or `progress.md` were present at session start.
- Root directory mixes source, tests, training/eval scripts, logs, models, motion data, W&B runs, egg-info, and Python bytecode caches.
- Main source tree currently visible:
  - `src/assets/robots/*`: robot constants, XMLs, and meshes for `l0_v2`, `unitree_g1`, `unitree_a2`, `unitree_go2`, `unitree_h1_2`, `unitree_r1`.
  - `src/assets/motions/*`: bundled motion assets and init states.
  - `src/tasks/tracking/config/{g1,l0_v2}`: robot-specific environment and RL configs.
  - `src/tasks/tracking/mdp`: actions, commands, metrics, observations, rewards, terminations.
  - `src/tasks/tracking/rl`: training runners and distillation runner.
  - `scripts`: train/eval/sim2sim/conversion/visualization launch and utility scripts.
  - `tests` plus several root-level `test_*.py` files.
- `setup.py` uses `packages=["src"]`, so it appears to omit subpackages under `src/tasks` and `src/assets`; this may be intentional only if the package is run from repo root, but it is a packaging risk.
- Runtime path: `scripts/train.py` imports `src.tasks`; `src/tasks/__init__.py` imports task packages for registry side effects; config package `__init__.py` files register task ids with env cfg, play env cfg, RL cfg, and runner class.
- `src/tasks/tracking/config/l0_v2/env_cfgs.py` mixes robot facts, stage variants, play overrides, actor observation layout variants, action velocity hard constraints, and reward curricula.
- `tracking_env_cfg.py` and `tracking_standing_env_cfg.py` duplicate large parts of the base config.
- `src/tasks/tracking/mdp/__init__.py` wildcard-reexports `mjlab.envs.mdp` and all task-local MDP modules, making call sites compact but making ownership less explicit.
- Root `.gitignore` was missing; generated logs, W&B runs, egg-info, and bytecode caches were visible as top-level project structure.
- Top-level `models/` and `motion/` currently contain tracked files. Do not hide them with ignore rules until the project decides whether they are durable examples or local generated artifacts.
- `MUJOCO_LOG.TXT` and at least one ONNX export are tracked today, so the initial ignore rules were narrowed instead of hiding them.
- Decision recorded in `docs/adr/0001-separate-durable-assets-from-generated-artifacts.md`: durable assets go to explicit checked-in asset/example locations; generated artifacts go to ignored output locations; top-level `models/` and `motion/` need classification before ignore/storage changes.
- The five root-level `test_*.py` files are `unittest` suites. They can move to `tests/` if dynamic script loads resolve from the repository root instead of the test file directory.

## Constraints From User

- The project should favor direct, simple interfaces and concrete data flow.
- New abstractions must prove they reduce total complexity.
- Avoid speculative layers, Base* classes, manager/factory/coordinator naming, silent fallback, implicit synchronization, and adapter wrappers added only to avoid changing old code.

## 2026-05-25 L0_V2 Rate-Limited Tracking Diagnosis

- The problematic exported ONNX uses a 114d actor observation layout: `command,motion_anchor_ori_b,base_ang_vel,joint_pos,joint_vel,actions`; it lacks `motion_anchor_pos_b` and `base_lin_vel`, which weakens closed-loop tracking correction.
- Existing training-side `MotionStandingCommand` samples each environment as tracking or recovery at reset and does not switch a successful recovery environment back to tracking during the episode.
- Sequential recovery-to-tracking handoff exists only in `scripts/eval_l0_v2_policy.py`, where the eval script mutates `command.is_standing_task[handoff_mask] = False`; this is not currently trained.
- Earlier no-speed-limit policies could track well because large joint target jumps were allowed. Adding `RateLimitedJointPositionAction` makes the same reference harder or impossible to follow if the motion exceeds motor-speed limits.
- A May 18 run showed recovery-biased sampling (`tracking_standing_weight=(0.1, 0.9)`, initial `(0.4, 0.6)`), which can amplify tracking forgetting once rate limits make tracking harder.
- The first fix should keep existing task ids stable, add a new sequential Stage-II task for experiments, and add an explicit motion feasibility check before launching long training.
- The default L0_V2 dance motion is mostly motor-speed feasible, but has short spikes: max reference target-rate ratio is `2.482823` on `right_hip_roll_joint`; overall at/over-limit samples are `0.072446%`. This argues for smoothing or a velocity-limit curriculum rather than assuming every frame is feasible at 1x limits from the start.

## 2026-05-25 Explicit TN Motor Config Planning

- The current L0_V2 robot asset uses `BuiltinPositionActuatorCfg`, which creates MuJoCo builtin position actuators rather than an explicit Python-side motor torque path.
- `mjlab` provides `IdealPdActuatorCfg`, which creates MuJoCo `<motor>` actuators and computes PD torque explicitly in Python before clipping.
- `mjlab` also provides `DcMotorActuatorCfg`, but its built-in torque-speed model is a simple linear DC motor curve. It cannot exactly encode the provided multi-point TN tables, especially the EC2806 table with multiple decreasing torque points.
- The user clarified that the desired TN curve behavior belongs in the motor/actuator configuration path, not in an added reward penalty.
- The direct design direction is an L0_V2-specific explicit TN actuator that reuses the `IdealPdActuator` motor route and replaces only torque clipping with per-joint piecewise-linear interpolation from the provided TN tables.
- The user confirmed the implementation should preserve the exact multi-point TN tables rather than approximate them with `mjlab.DcMotorActuatorCfg`.
- The user chose symmetric TN torque limiting: compute available torque from `TN(abs(joint_vel))` and clip both positive and negative requested torque to that same magnitude, without a separate braking-side curve.
- The user chose branch-level direct replacement: on `tn-explicit-motor-config`, existing L0_V2 task ids should use explicit TN motor actuators by default rather than adding separate `*-TN` task ids.
- The user chose to remove the training action target velocity hard constraint when explicit TN motor actuators are active, so feasibility is governed by the motor torque envelope rather than target-rate clipping.
- The user chose to keep actual joint overspeed rewards but remove target-rate and target-jerk overspeed rewards. Kept overspeed rewards should use TN table `max_speed` values rather than the recovery finetune velocity-limit table.
- The final explicit TN motor implementation uses symmetric torque clipping from `TN(abs(joint_vel))` through an L0_V2-specific actuator and leaves actual joint overspeed rewards in place.
- L0_V2 training configs on `tn-explicit-motor-config` no longer hard-clip action target-rate and no longer add target-rate or target-jerk overspeed rewards.

## 2026-05-26 TN Motor Smooth-Action Follow-Up

- Final Stage-I TN checkpoint `model_29999.pt` still reached 100% recovery standing success, but tracking stayed coarse: pure tracking body position error mean `0.115422`, joint position error mean `3.546108`, and sequential handoff remained 100% with mean handoff time `0.719844s`.
- The eval summaries showed torque limiting itself was not being violated (`torque_over_limit_pct=0.0`), while target-rate over-limit stayed high around `8%` across recovery/tracking/sequential. This points to policy command jitter rather than a missing TN torque clamp.
- The corrective config direction is to keep explicit TN torque-speed clipping and keep hard action target-rate limits disabled, but add soft target-rate and top-k target-jerk penalties so the policy learns smoother motor-feasible targets instead of relying on ideal actuator authority.
- L0_V2 Stage-I/II/III configs on `tn-explicit-motor-config` now include `soft_target_rate_overspeed`, top-k `soft_target_jerk_overspeed`, and stronger `action_rate_l2` (`-0.12`, recovery scale `1.0`). This supersedes the earlier "remove all target-rate/target-jerk rewards" finding for continued training after `model_29999.pt`.
- The first Stage-II resume with this config exposed a config-signature bug rather than a learning signal: Stage-II inherited plain `mdp.action_rate_l2`, but `_add_smooth_target_penalties` added `recovery_scale`. The fix is to explicitly use `mdp.action_rate_l2_with_recovery_scale` for L0_V2 smooth-action stages and test reward-param signature compatibility.
