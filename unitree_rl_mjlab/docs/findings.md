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
