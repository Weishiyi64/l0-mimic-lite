# L0 Sim-to-Real, Export, and Hardware

Read this guide before changing policy export, runtime inference, actuator or
sensor modeling, control timing, command packing, standalone sim2sim, the
monolithic ROS2 adapter, or hardware-facing behavior.

## Policy interface parity

Training, native ONNX, standalone MuJoCo, monolithic deployment, and the target
runtime must agree on:

- the 21-joint `L0_V2_JOINT_NAMES` order;
- native `policy[399]` and `command[240]` dimensions, field order, units,
  normalization, history/future offsets, and reset padding;
- action dimension, default pose, scale, units, smoothing, delay, and clipping;
- 50 Hz policy timing, observation age, previous-action state, and dropped-frame
  behavior;
- motion joint/body order, FPS, root and anchor frames, quaternion convention,
  and clip-boundary behavior.

`projects/mimic-lite/scripts/play.py` is the canonical native exporter. Treat its
ONNX and adjacent YAML as one artifact pair; do not hand-copy joint order, gains,
action scale, observation config, or motion metadata. Compare simulator-native
and exported outputs on identical recorded inputs within a declared numerical
tolerance. Loading successfully is not interface parity.

## Actuators, physics, and randomization

- Resolve qpos, qvel, and actuator addresses by joint name. The `floating_base`
  free joint and raw simulator indices are not policy indices.
- Keep explicit PD gains, effort/velocity limits, armature, friction, and TN
  torque-speed tables in `mimic_lite/assets/l0_v2.py` aligned with standalone
  and monolithic rehearsal.
- Randomize fields the active MJLab/TN actuator and sensor implementations
  consume. Restore nominal mass, COM, friction, gains, offsets, delay, and
  smoothing before every sample so repeated resets do not drift.
- Actor-facing observations and tracking rewards use the same biased, delayed,
  filtered, or remapped sensor view unless privileged tracking is deliberate,
  documented, and tested.
- Treat systematic mounting offsets as calibration parameters. Zero-centered
  randomization teaches tolerance but does not identify a fixed hardware bias.

## Export and rehearsal gate

1. Export the selected checkpoint through `scripts/play.py`; retain the ONNX/YAML
   pair and exact checkpoint/config provenance.
2. Export the reference motion through
   `scripts/deploy/export_motion_to_onnx.py` at the policy's 50 Hz reference rate.
3. Build the unchanged-controller bundle with
   `scripts/deploy/prepare_monolithic_deploy.sh`. It must emit validated
   `policy.onnx`, `motion.onnx`, and `rl_config.yaml` artifacts.
4. Run deterministic `scripts/deploy/sim2sim.sh deploy` with fixed inputs and no
   randomization. Verify `obs[1,560] -> actions[1,21]`, finite outputs, joint
   order, action scale, timing, tracking metrics, and observed motion.
5. For robustness changes, repeat with the relevant TN motor, delay/smoothing,
   and randomization enabled, using fixed seeds for comparisons.

The gate passes only when metadata, input/output names and shapes, joint order,
action scale, timing, numerical outputs, and visual behavior agree.

## Hardware gate

Hardware execution requires explicit human authorization and a deployment-side
safety plan. Before commanding the robot:

1. Rehearse the exact TensorRT/ROS2 observation, command, and action pipeline.
2. Verify command packing, initial/reference behavior, policy switching, timing,
   scaling, clipping, filtering, stale-input handling, and emergency stop.
3. Start with short trials, conservative motion/command bounds, recorded
   telemetry, current and thermal limits, and physical support where appropriate.
4. Expand the envelope only after traces and video agree with expected behavior
   and every safety termination has been exercised.

Sim-to-real validation is complete when interface parity is measured, the
deployment rehearsal passes, and the human-approved hardware plan has explicit
bounds and stop conditions.
