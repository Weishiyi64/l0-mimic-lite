# L0 Training, PACE/STAR, and Diagnosis

Read this guide when changing a curriculum or PACE/STAR behavior, interpreting
or resuming a run, or diagnosing a policy that is failing, unstable, or learning
the wrong motion-imitation behavior.

## Training and curriculum rules

- `tracking-base-l0` is the validated Stage-I task.
  `tracking-pace-star-l0` is the Stage-II difficult-motion task; keep its changes
  isolated from Stage I unless the base task itself is intentionally revised.
- Generate motion roles through
  `projects/mimic-lite/scripts/stratify_l0_motions.py`. Validate that the role
  file matches the current motion set, clip length, checkpoint, and task before
  using it for Stage II.
- Express schedule points in optimizer iterations and per-environment steps:
  `env_steps = iterations * cfg.algo.train_every`. Resolve `train_every` from the
  active recipe; it is 32 for standard PPO and differs in some PACE/ROA recipes.
- Keep reward-weight schedules separate from command-range, reset, disturbance,
  clip-sampling, and curriculum-parameter schedules. Verify whether each runtime
  path interpolates or applies a step change.
- Mutate the live runtime configuration actually consumed by the task. If setup
  copies a configuration object, editing the original is a silent no-op; test by
  reading the effective value back.
- Align stages with measured learning. Consolidate current tracking before
  widening random upper-body targets, increasing disturbances, hardening resets,
  or adding regularization.
- Treat discontinuities at a stage boundary as evidence about the changed stage,
  not automatically as optimizer noise.

## Run record

Before substantial training, keep the following with the experiment directory:

- commit hash and dirty-tree state;
- exact launch command and resolved Hydra configuration;
- task, motion set, experiment/algo recipe, and PACE/STAR role file;
- initialization checkpoint and checkpoint load mode;
- backend, device, environment count, seed, and iteration count;
- curriculum schedule and experiment-tracker run ID.

The record is complete when another clean checkout can reconstruct the run
without relying on interactive shell history.

## Reading a run

Read mean return together with:

- clip progress, first-episode length, success rate, and termination causes;
- root/body/lower-joint tracking and the active arm, hand, neck, and head metrics;
- curriculum position scale and mastered/challenging clip coverage;
- every active weighted reward component;
- observations, actions, states, losses, and gradients for non-finite values;
- representative videos of successes and common failure clusters.

A zero-weight term is disabled evidence, not successful behavior. Interpret each
metric against its active weight, curriculum state, and sampled motion panel.

## Diagnosis loop

1. Select the actual checkpoint and recover its resolved configuration. Confirm
   whether loading uses resume, finetune, or eval semantics.
2. Reproduce with `projects/mimic-lite/scripts/eval.py` using fixed seeds and a
   controlled motion or clip panel.
3. Measure progress, termination causes, tracking errors, contacts, orientation,
   velocities, action profiles, and per-role/per-clip outcomes.
4. Watch representative successes and every frequent failure cluster; simulator
   metrics and visual behavior must agree.
5. Form one hypothesis tied to measured evidence, then change the smallest
   relevant reward, reset, observation, physics, sampling, or curriculum element.
6. Repeat the same tests, smoke, and evaluation panel before comparing runs.

Diagnosis is complete only when the evidence distinguishes the leading
hypothesis from plausible alternatives. Rising aggregate return alone does not
meet that criterion.
