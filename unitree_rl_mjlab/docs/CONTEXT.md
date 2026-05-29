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

**Pure mimic task** — An L0_V2 motion-tracking task that uses `MotionCommandCfg` only, starts from reference-motion tracking states, and does not sample fall-recovery initial states, recovery rewards, standing-task masks, or same-episode recovery-to-tracking handoff. Pure mimic may still use startup domain randomization unless an experiment explicitly disables it.

**Full tracking actor observation** — The actor observation layout that keeps `motion_anchor_pos_b` and `base_lin_vel` alongside command, anchor orientation, angular velocity, joint state, and previous actions. It is distinct from `wo_estimation` and Stage-III novel actor layouts that intentionally remove anchor position and base linear velocity.

**Strict tracking reward profile** — A motion-tracking reward setting that tightens tracking exponent standard deviations and/or increases tracking reward weights for anchor position/orientation, tracked-body position/orientation, and tracked-body linear/angular velocity. It is a reward-profile choice, not a new task family by itself.

**Sequential recovery-to-tracking handoff** — A training or evaluation behavior where an environment starts as fall recovery, reaches a stable standing criterion, and then continues the same episode as a motion-tracking task.

**Handoff readiness** — The conditions required before a fall-recovery environment may switch to motion tracking in a same-episode handoff setup. A given experiment may define these conditions narrowly, such as height plus stable counts, or more conservatively, such as adding dwell time or velocity gates.

**Recovery finetune velocity limit** — A left-right symmetric motor speed limit derived from recovery-policy evaluation peaks by taking the larger observed value within each symmetric joint group and flooring it to an integer rad/s value. It is distinct from the robot's original hardware velocity limit.
_Avoid_: hardware limit, URDF limit, old limit

**Stage III finetune** — The final L0_V2 training stage after Stage II that keeps mimic/tracking training and adaptive motion sampling active while adding recovery finetune constraints. It is not a recovery-only stage.
_Avoid_: Stage IV, recovery-only finetune

**Training-stage velocity hard constraint** — The action target speed limit that is active at full strength from L0_V2 Stage I onward during staged training. It uses the recovery finetune velocity limit rather than leaving target rates unrestricted, and it applies to staged training tasks rather than generic L0_V2 tracking or checkpoint tasks.
_Avoid_: soft speed reward, later-stage-only limit

**Stage I relaxed velocity hard constraint** — The Stage I action target speed limit used when the strict recovery finetune velocity limit prevents the policy from reaching standing. It keeps the hard constraint active from Stage I, but uses 2x the recovery finetune velocity limit only for Stage I. Stage II and Stage III return to the recovery finetune velocity limit.
_Avoid_: removing Stage I hard limit, applying 2x speed to Stage II

## Example Dialogue

Developer: Should Stage III use the hardware velocity limit or the recovery finetune velocity limit?

Domain expert: Use the recovery finetune velocity limit when tuning recovery behavior. Keep left-right symmetric joint groups, choose the larger evaluated peak within each group, then floor it.

Developer: Does Stage III finetune remove mimic/tracking training?

Domain expert: No. Stage III finetune keeps mimic/tracking training active and folds the final recovery constraints into Stage III.

Developer: Should Stage III finetune switch motion sampling to start frames only?

Domain expert: No. Stage III finetune keeps adaptive motion sampling because mimic/tracking training remains active.

Developer: Should target speed limits wait until Stage II or Stage III?

Domain expert: No. The training-stage velocity hard constraint is active from Stage I onward.

Developer: Should the training-stage velocity hard constraint use a curriculum multiplier?

Domain expert: No. It is active at full strength from the start of Stage I.

Developer: What if Stage I cannot stand up under the recovery finetune velocity limit?

Domain expert: Keep Stage I hard-limited, but relax the Stage I speed table to 2x the recovery finetune velocity limit. Stage II should use the original recovery finetune velocity limit.
