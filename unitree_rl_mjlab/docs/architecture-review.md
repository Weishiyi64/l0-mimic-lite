# Architecture Review

Date: 2026-05-22

## Current Map

The runtime path is:

1. `scripts/train.py` imports `src.tasks`, which imports task packages through `mjlab.utils.lab_api.tasks.importer.import_packages`.
2. `src/tasks/tracking/config/{g1,l0_v2}/__init__.py` registers task ids with concrete environment config, play environment config, RL config, and runner class.
3. Base environment factories live in `src/tasks/tracking/tracking_env_cfg.py` and `src/tasks/tracking/tracking_standing_env_cfg.py`.
4. Robot-specific config files mutate those base configs with robot assets, body names, terminations, observation layouts, action limits, play overrides, and stage-specific rewards.
5. MDP behavior lives under `src/tasks/tracking/mdp`: command state, action limiting, observations, rewards, metrics, and terminations.
6. Runners under `src/tasks/tracking/rl` export ONNX policy artifacts, migrate selected checkpoint layouts, and train the Stage III distillation student.
7. `scripts/*` contains training, play, eval, sim2sim, conversion, motion preview, and launch workflows.
8. Tests are split between `tests/` and root-level `test_*.py`.

## Friction

1. Root directory does not separate source from generated artifacts.
   Logs, W&B runs, models, motion scratch data, egg-info, bytecode caches, and tests are all visible at the top level. This makes the repository harder to scan and increases the chance that generated state gets treated like project structure.

2. L0_V2 environment config is a large multi-axis mutation module.
   `src/tasks/tracking/config/l0_v2/env_cfgs.py` mixes robot facts, stage definitions, play-mode overrides, actor-observation variants, velocity hard constraints, motor-speed curricula, reward bundles, and distillation layout checks.

3. Base tracking and standing-tracking configs duplicate most of the same structure.
   `tracking_env_cfg.py` and `tracking_standing_env_cfg.py` repeat observations, actions, events, rewards, terminations, simulation config, and viewer config, then diverge around the command type and recovery-specific terms.

4. Task registration is import-side-effect driven.
   `src/tasks/__init__.py` imports packages to populate the registry. That works with `mjlab`, but the interface is implicit: task ids, env factory names, play variants, and runner classes are not visible from one data structure.

5. Sim2sim and evaluation scripts duplicate policy, metadata, quaternion, joint mapping, and motor-limit helpers.
   `scripts/sim2sim_l0_v2.py`, `scripts/sim2sim_l0_v2_actor.py`, `scripts/eval_l0_v2_policy.py`, and `scripts/eval_l0_v2_stage3_checkpoint.py` each carry pieces of the same operational model.

6. Tests are split across two locations.
   Root-level `test_*.py` and `tests/test_*.py` both exist. This weakens locality for the behavior under test and makes the intended test entrypoint less obvious.

7. Packaging config appears too shallow.
   `setup.py` declares `packages=["src"]`, which appears to omit `src.tasks`, `src.assets`, and their subpackages when installed as a package.

## Deepening Opportunities

1. **Repository hygiene first**

   **Files**: `.gitignore`, root generated directories, root `test_*.py`, `tests/`, `setup.py`.

   **Problem**: The first view of the repo does not distinguish source, durable assets, generated experiment outputs, and caches.

   **Solution**: Add a root `.gitignore`; choose one test location; decide explicitly whether top-level `models/` and `motion/` are durable checked-in examples or local generated outputs; keep generated experiment outputs ignored under `logs/`, `wandb/`, and local run directories.

   **Benefits**: Locality improves because source and tests are easier to find. Test surface improves because test discovery can target one directory.

2. **Make L0_V2 stage config data-driven, not layer-driven**

   **Files**: `src/tasks/tracking/config/l0_v2/env_cfgs.py`, `tests/test_l0_v2_recovery_config.py`, `tests/test_l0_v2_stage3_distill.py`, `tests/test_l0_v2_stage3_novel_actor.py`, root `test_l0_v2_wo_estimation_tasks.py`.

   **Problem**: The module has too many mutation helpers and stage functions whose differences are hard to audit. The interface is several near-identical factory functions; the implementation encodes stage differences through scattered imperative edits.

   **Solution**: Define one small table of concrete stage facts: base standing config, observation terms to drop, velocity hard-constraint mode, reward bundles to apply, play tracking weights, and runner mode. Keep the existing public task ids and factory functions while making each function read from explicit stage data.

   **Benefits**: Locality improves because stage facts live in one place. Leverage improves because adding or reviewing a stage becomes a table diff plus targeted helper behavior, not a scan through hundreds of lines.

3. **Consolidate shared tracking config once**

   **Files**: `src/tasks/tracking/tracking_env_cfg.py`, `src/tasks/tracking/tracking_standing_env_cfg.py`, robot config files.

   **Problem**: Base tracking and standing tracking share large blocks but copy them. Divergence risk is high when an observation, event, sim setting, or reward should change for both.

   **Solution**: Extract one plain function that builds the shared base dictionaries and accepts only the real difference: command config and recovery-specific reward/termination additions. Avoid a new class hierarchy.

   **Benefits**: Locality improves because shared defaults have one owner. Leverage improves because robot-specific configs mutate a smaller, more consistent base.

4. **Turn task registration into explicit data**

   **Files**: `src/tasks/tracking/config/{g1,l0_v2}/__init__.py`, `src/tasks/__init__.py`.

   **Problem**: Task ids are visible only as repeated registration calls with side effects. The mapping between task id, env factory, play factory, RL config, and runner is not easy to inspect or test.

   **Solution**: Keep `register_mjlab_task`, but drive the repeated calls from tuples or a small dataclass of concrete task specs. Do not add a registry abstraction around `mjlab`; just make the existing data explicit.

   **Status**: Partially done for `g1` and `l0_v2` with explicit tuples and one registration loop per module.

   **Benefits**: Locality improves because task metadata can be reviewed in one compact table. Test leverage improves because a single test can assert expected ids and variants.

5. **Extract sim2sim/eval operational helpers**

   **Files**: `scripts/sim2sim_l0_v2.py`, `scripts/sim2sim_l0_v2_actor.py`, `scripts/eval_l0_v2_policy.py`, `scripts/eval_l0_v2_stage3_checkpoint.py`, `src/assets/robots/l0_v2/l0_v2_constants.py`.

   **Problem**: Policy loading, ONNX metadata fallback, quaternion math, joint order mapping, observation layouts, and motor-limit summaries are duplicated in scripts.

   **Solution**: Move duplicated pure helpers into a small script-local library such as `scripts/l0_v2_eval_lib.py` or package-local module if imported by tests. Keep scripts as command-line orchestration.

   **Benefits**: Locality improves because operational invariants have one implementation. Test leverage improves because helpers can be tested without launching full evaluation.

## Recommended First Cut

Start with repository hygiene and explicit L0_V2 stage data. These are the highest leverage because they improve navigability before changing training behavior. The `models/` and `motion/` directories should be handled according to ADR 0001 rather than hidden by `.gitignore`, because this repository currently tracks files there.
