# L0 Environment and Reward Design

Read this guide when creating or substantially changing an L0 environment,
reward, observation, command, reset, termination, curriculum signal, or task
success definition.

## Environment workflow

1. Start from `projects/mimic-lite/cfg/task/tracking-base-l0.yaml` or the closest
   validated derived task. Preserve the L0 V2 model, TN actuators, policy
   interface, action delay/smoothing, noise, randomization, and export contract;
   list every deliberate difference.
2. Resolve joints and bodies by name against the active asset. Preserve
   `L0_V2_JOINT_NAMES` at policy and deployment boundaries; MJCF, qpos, qvel,
   actuator, and motion-dataset indices are not interchangeable.
3. Verify physics before training. Reset representative motions and inspect base
   pose, contacts, joint limits, velocities, tracking frames, and reachability of
   new success or curriculum thresholds.
4. Keep tuned constants and their gates together in Hydra. Apply symmetry only
   when the L0 model, observations, actions, commands, and objective share it.
5. Add focused CPU tests for selectors, shapes/order, reward signs, gates,
   latches, resets, terminations, curricula, and task inheritance, then run the
   canonical smoke from the repository-root `AGENTS.md`.

The environment is ready for substantial training only when the intended
tracking behavior is physically reachable, thresholds match measured states,
focused tests pass, and the smoke remains finite.

## L0 task invariants

- The default `HybridRandomJointTracking` task obtains lower-body targets from
  motion data and generates quintic random targets for arms and neck. Keep those
  joint sets disjoint and exhaustive over the 21 tracked joints.
- Changing `use_motion_upper_body`, the random joint ranges, segment duration,
  reference velocity limits, or position-scale curriculum changes the task
  definition; test and report it as such.
- Keep tracking-body, reward-body, lower-joint, arm-joint, and neck-joint
  selections explicit. A broad regex must be tested against the L0 V2 model.
- Measure foot, hand-endpoint, and head targets from the current L0 geometry and
  frames. Do not transfer offsets or thresholds from G1, Atom, or an older L0
  revision without measurement.

## Reward invariants

- Record each helper's output range. A non-negative cost takes a negative weight;
  an already non-positive penalty takes a positive weight. Logged weighted
  penalties remain non-positive.
- Judge imitation with state evidence: root/body/joint tracking, hand/head error,
  foot contacts, clip progress, and termination cause. Aggregate return alone is
  insufficient.
- Audit stable exploits: lying or leaning while preserving joint pose, parking at
  joint limits, arm/head shortcuts, foot scuffing, oscillation, and premature
  termination.
- Separate motion blockers from smoothness costs. Tight velocity, action-rate,
  torque-rate, or pose penalties can suppress dynamic reference motions; compare
  realized reward mass and behavior, not raw weights.
- Set exponential/Gaussian widths near the remaining error scale that matters.
  For conjunctive tracking requirements, verify additive terms do not create a
  compromise pose.
- Reward and termination changes must retain diagnostic metrics even when their
  optimization weight is disabled.

## Observation and command coverage

- Keep the deployable actor on sensor-available `policy` and `command` inputs;
  privileged observations remain critic-only.
- History offsets, future-reference offsets, field order, noise, normalization,
  and reset padding are policy-interface state. Update native export, standalone
  sim2sim, the monolithic adapter, tests, and documentation together.
- Exercise clip starts/ends, rewind resets, difficult motions, upper-body range
  edges, contact transitions, and non-timeout failures; measure their rollout
  fractions rather than relying on uniform-sampling assumptions.

Completion criterion: tests cover the changed task definition and likely exploit
states, while a smoke rollout demonstrates finite values and the documented
policy interface.
