# Project Context

## Domain Vocabulary

**Motion tracking** — A reinforcement-learning task where a robot follows a reference motion trajectory. The reference provides target joint states and body kinematics over time.

**Fall recovery** — A standing task variant where some environments start from fallen or unstable initial states and the policy is rewarded for reaching a usable standing posture.

**Tracking stage** — A named training configuration for one phase of the motion-tracking or fall-recovery curriculum. Current L0_V2 stages include Stage I, Stage II, Stage III, and Stage III distillation.

**Motion command** — The command term that loads the reference motion, samples the current reference timestep, exposes target joint/body state, and records tracking metrics.

**Standing motion command** — A motion command variant that also tracks standing/recovery state such as recovery phase, upper-body height, and standing-task sampling.

**Actor observation** — The observation group consumed by the policy actor.

**Teacher actor observation** — The full actor observation group exposed only for Stage III distillation training, where the frozen teacher consumes the larger observation layout.

**Student actor observation** — The reduced actor observation group used by the Stage III student policy after dropping selected terms.

**Task registry** — The `mjlab` registry populated by importing `src.tasks`; scripts use task ids to load environment config, RL config, and runner class.

**Sim2sim check** — A MuJoCo-side policy playback or evaluation script used to verify exported policies and motion/reference handling outside the training environment.

**Motion asset** — A local `.npz`, `.pth`, video, image, or CSV file used as a reference motion, initial state set, or diagnostic artifact.

**Explicit TN motor** — An L0_V2 actuator model where Python-side PD control outputs torque through a MuJoCo `<motor>` actuator and clips available torque by the motor's torque-speed curve. It is distinct from reward penalties that merely discourage overspeed after the actuator has already produced torque.

**TN table** — A per-motor torque-speed envelope represented as ordered speed and torque samples, interpreted with exact piecewise-linear interpolation over absolute joint speed. It defines available motor torque, not action target speed, and should not be approximated by a single-line DC motor model when the table has multiple segments.

**Symmetric TN torque limit** — The L0_V2 explicit TN motor interpretation where the same available torque from `TN(abs(joint_velocity))` clips positive and negative actuator torque. It does not treat motoring and braking directions differently.

**TN-governed target motion** — A branch-specific L0_V2 training interpretation where position targets are not hard-clipped by action target-rate limits; the explicit TN motor torque envelope is the primary actuator feasibility constraint.

**Actual motor overspeed reward** — A soft L0_V2 reward that looks at measured joint velocity and actuator work relative to motor speed limits. In the explicit TN motor branch, it remains useful as a real joint-speed diagnostic and should use TN table `max_speed` values.

**Tracking/recovery reset-sampling ratio** — The probability split used when a standing motion command resets environments as motion-tracking tasks or fall-recovery tasks. It is not the same as the actual timestep ratio when a task can hand off from recovery into tracking during an episode.

**Mixed recovery/tracking resets** — A standing-command training setup where each reset samples either a fall-recovery initial state or a motion-tracking initial state, but the selected task type remains fixed for that episode. This is different from same-episode recovery-to-tracking handoff even if a task name contains "Sequential".

**Sequential recovery-to-tracking handoff** — A training or evaluation behavior where an environment starts as fall recovery, reaches a stable standing criterion, and then continues the same episode as a motion-tracking task.

**Handoff readiness** — The conditions required before a fall-recovery environment may switch to motion tracking in a same-episode handoff setup. A given experiment may define these conditions narrowly, such as height plus stable counts, or more conservatively, such as adding dwell time or velocity gates.
