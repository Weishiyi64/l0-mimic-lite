# AGENTS.md — L0 Mimic-Lite

This repository trains L0 V5 whole-body motion-imitation policies with
PyTorch, Hydra, `active_adaptation`, and MJLab. Training behavior and exported
sim-to-sim behavior are both acceptance criteria.

## Project defaults and run discipline

- Run train, play, eval, conversion, and deployment workflows through
  `projects/mimic-lite/scripts/`; use `README.md` for commands and
  `projects/mimic-lite/cfg/` for their authoritative configuration.
- For ordinary L0 work, explicitly pass `task=tracking-base-l0`,
  `task/motion=l0/filtered_v1`, and `backend=mjlab`; the base Hydra configs
  otherwise default to the G1 task.
- Keep Hydra logs and checkpoints under
  `projects/mimic-lite/experiments/<YYYYMMDD>_<short-name>/`, using an explicit
  `hydra.run.dir`. Keep this fork's runs out of `projects/hdmi/`.
- Before a GPU-backed train, play, eval, export, or sim2sim launch, inspect
  `nvidia-smi`. Use a GPU with no active compute job; if none is available,
  report the conflict instead of overlapping jobs. The validation workflow in
  `projects/mimic-lite/scripts/validate_pretrained_finetune.sh` may share a GPU
  when its free-memory check passes before each stage; the minimum is 4096 MiB
  by default and can be set with `--min-free-gpu-mb` / `MIN_FREE_GPU_MB`.
- The MJLab container sets `HF_HUB_OFFLINE=1`,
  `HF_HUB_DISABLE_TELEMETRY=1`, and `MIMIC_LITE_LOCAL_ASSETS_ONLY=1`. Preserve
  those values for direct host launches; local assets must not acquire a
  network fallback.

## Project contract

- Robot and actuator source: `projects/mimic-lite/mimic_lite/assets/l0_v5.py`;
  training and standalone rehearsal MJCF: `l0_v5_description/mjcf/l0.xml`.
  New training defaults to `l0_v5_wbc_pd`; the explicit upper-body-PD rollback
  is `l0_v5_zero_upper_pd`. Both remain V5 dynamics.
- Canonical policy joint order: the 21 actuated joints in the legacy-named
  `L0_V2_JOINT_NAMES` compatibility constant.
  The `floating_base` free joint is outside the policy interface. Resolve all
  qpos, qvel, actuator, dataset, and deployment mappings by joint name.
- Default command semantics: `HybridRandomJointTracking` follows motion data
  with the lower body while generating quintic random targets for arms and neck.
  Do not silently replace this hybrid task with pure motion tracking.
- Standard PPO actor ABI: `policy[399] + command[240] -> action[21]`. Policy
  history offsets are `[0, 1, 2, 3, 4, 8, 16]`; command reference offsets are
  `[-8, -4, -2, 0, 1, 2, 3, 4]`.
- Action semantics use normalized offsets in canonical joint order and radians:
  `position_target = default_joint_pos + offset + action * action_scale`. L0
  scales come from `task.l0_action_scaling`.
- Control period is `0.02 s` (50 Hz) with a `0.005 s` MJLab physics step. The
  action path samples 1--3 physics-substep delay and smoothing coefficient
  `[0.8, 1.0]`.
- Actuators are explicit PD motors with the effort, velocity, armature,
  friction, and TN torque-speed envelopes defined in `l0_v5.py`, sourced from
  `l0_v5_description/l0_constants.py`.
- Canonical native export is `projects/mimic-lite/scripts/play.py`; canonical
  unchanged-controller packaging is
  `projects/mimic-lite/scripts/deploy/prepare_monolithic_deploy.sh`; canonical
  rehearsal is `projects/mimic-lite/scripts/deploy/sim2sim.sh`.

These are deployment interfaces. When one changes, update training, export,
standalone runtime, monolithic adapter/config, tests, and documentation together.

## Repository map

- `projects/mimic-lite/cfg/` — Hydra tasks, motions, algorithms, curricula, and
  experiment recipes.
- `projects/mimic-lite/mimic_lite/assets/` — robot models, actuators, sensors,
  collisions, and canonical joint/body order.
- `projects/mimic-lite/mimic_lite/tasks/` — actions, commands, observations,
  rewards, randomization, terminations, and PACE/STAR task logic.
- `projects/mimic-lite/mimic_lite_learning/` — PPO, PPO-ROA, SAC, TD3, replay,
  and policy modules.
- `projects/mimic-lite/scripts/` — supported train, play, eval, conversion,
  stratification, export, and sim2sim entry points.
- `projects/mimic-lite/tests/` — focused CPU regression tests.

## Guardrails

- Preserve observation/action order, dimensions, units, normalization, history,
  delay, smoothing, scaling, and command semantics across training and deployment.
- Keep deployable actors on sensor-available inputs. Privileged observations
  remain critic-only unless an explicit interface change updates deployment too.
- Preserve the lower-body motion / upper-body random-command partition when
  changing observations, rewards, curricula, or exported command packing.
- Randomize fields consumed by the configured MJLab/TN actuator and sensor
  models. Custom randomization restores nominal values before every sample and
  does not accumulate across resets.
- Document each reward helper's return sign. Evaluate root, body, joint,
  hand/head, contact, progress, and termination evidence; aggregate return alone
  is not proof of imitation quality.
- Keep `tracking-base-l0` as the Stage-I base. PACE/STAR changes belong to
  `tracking-pace-star-l0` and require compatible motion-stratification data.
- Diagnose the actual checkpoint with its resolved configuration before changing
  rewards, sampling, or curricula.
- Use the canonical exporter and rehearsal path. A loadable ONNX file does not
  pass if joint order, action scale, timing, preprocessing, or behavior diverges.

## Workflow

1. Start from the closest validated L0 task or experiment recipe and identify
   every deliberate contract change.
2. Add or run focused CPU tests for changed selectors, policy I/O, rewards,
   command partitions, resets, curricula, checkpoint conversion, or deploy data.
3. For environment, configuration, policy, or training-loop changes, check GPU
   occupancy and run the standard smoke with `task.num_envs=16`, `total_iters=2`,
   and `wandb.mode=disabled`. It must initialize, roll out, optimize, and save a
   finite checkpoint.
4. For behavior changes, evaluate the actual checkpoint and report progress,
   tracking metrics, termination causes, motion/clip coverage, and representative
   successes and failures.
5. For interface or deployment changes, export, package, and run deterministic
   sim2sim; verify names, shapes, joint order, action scale, timing, and finite
   outputs.

A change is complete when every applicable gate passes. Report the commands run,
artifacts produced, observed behavior, and any gate not run with the reason.

## Task-specific guidance

- When creating or substantially changing an environment, reward, observation,
  command, reset, termination, or success definition, read
  `docs/agent-guides/environment-and-reward-design.md`.
- When changing curricula, PACE/STAR, interpreting or resuming a run, or
  diagnosing a failing policy, read
  `docs/agent-guides/training-and-diagnosis.md`.
- Before changing export, actuators, sensors, timing, command packing, sim2sim,
  or hardware-facing behavior, read `docs/agent-guides/sim-to-real.md`.

## Coding taste

- Use Linus-style good taste: prefer the simplest correct design with the fewest
  concepts, branches, and moving parts.
- Eliminate special cases through better data structures and control flow
  instead of piling on conditionals or abstractions.
- Add an abstraction only when it reduces total complexity; keep straightforward
  code straightforward.
