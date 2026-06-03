# Project Context

## Domain Vocabulary

**Motion tracking** — A reinforcement-learning task where a robot follows a reference motion trajectory. The reference provides target joint states and body kinematics over time.

**Fall recovery** — A standing task variant where some environments start from fallen or unstable initial states and the policy is rewarded for reaching a usable standing posture.

**Tracking stage** — A named training configuration for one phase of the motion-tracking or fall-recovery curriculum. The canonical L0_V2 set is two mimic tasks plus three stages, each in a full-actor and a `wo_estimation` variant, plus a Stage III distillation task and a checkpoint/debug entry (see ADR 0002). **Stage I** establishes get-up and tracking under the relaxed velocity limit. **Stage II** is the mixed recovery/tracking reset config without same-episode recovery-to-tracking handoff. **Stage III** is the flat-ground deployment stabilization finetune. Each stage is one factory whose `has_state_estimation` flag selects the full or `wo_estimation` actor observation.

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

**Pure mimic task** — An L0_V2 motion-tracking task that uses `MotionCommandCfg` only, starts from reference-motion tracking states, and does not sample fall-recovery initial states, recovery rewards, standing-task masks, or same-episode recovery-to-tracking handoff. Pure mimic may still use startup domain randomization unless an experiment explicitly disables it. `L0_V2_mimic_wo_estimation` keeps these pure-tracking semantics while dropping actor-side state-estimation terms and enabling training-side sim2real actuator robustness.

**Full tracking actor observation** — The actor observation layout that keeps `motion_anchor_pos_b` and `base_lin_vel` alongside command, anchor orientation, angular velocity, joint state, and previous actions. It is distinct from `wo_estimation` and Stage-III novel actor layouts that intentionally remove anchor position and base linear velocity.

**Strict tracking reward profile** — A motion-tracking reward setting that tightens tracking exponent standard deviations and/or increases tracking reward weights for anchor position/orientation, tracked-body position/orientation, and tracked-body linear/angular velocity. It is a reward-profile choice, not a new task family by itself.

**Foot-first deployment failure** — A real-robot mimic failure where a foot contact problem is the first visible instability, before root posture drift or action discontinuity becomes dominant. The first contact problem may be swing-foot catching, stance-foot slip, early/late touchdown, or insufficient foot clearance.
_Avoid_: generic deployment instability, root-first fall, action-first failure

**Stance-foot slip deployment failure** — A foot-first deployment failure where the planted support foot moves on the ground before the robot loses balance. It includes sliding during steady support and sliding or jitter during contact-foot exchange.
_Avoid_: swing-foot catching, root-first fall

**Contact-exchange foot slip** — A stance-foot slip deployment failure that happens around support-leg exchange: the old support foot is dragged before lift-off and/or the new touchdown foot slides before stable support. It is distinct from stable double-support contact with no visible sliding.
_Avoid_: generic double-support instability, swing-foot catching

**Real-only contact-exchange slip** — A contact-exchange foot slip that does not reproduce in MuJoCo sim2sim playback but appears on the physical robot. It points first to sim2real gaps in contact material, foot geometry, low-level control latency, actuator response, or state estimation rather than to a plainly infeasible reference in MuJoCo.
_Avoid_: sim2sim tracking failure, reference-only failure

**Motor deployment gap** — A sim2real mismatch where the physical robot's low-level motor response differs from the simulated actuator path, including command delay, target filtering, PD gains, torque-speed limits, saturation, deadband, or measured joint-state latency. It is distinct from a reference-motion issue when MuJoCo sim2sim playback is stable.
_Avoid_: generic sim2real gap, contact-only gap

**IdealPD actuator path** — The training/sim actuator interpretation where a joint-position target is converted directly into torque by an ideal PD equation, typically `kp * (q_des - q) + kd * (v_des - dq) + tau_ff`, then clipped by the configured actuator limits. For L0_V2 joint-position actions, the policy sets `q_des`; the intended deployment-equivalent command is `v_des = 0` and `tau_ff = 0`.
_Avoid_: assuming real motor firmware, CAN transport, or protocol quantization behaves identically to this path

**Command-equivalent motor setup** — A deployment setup where the high-level command semantics match simulation: the policy sends position targets, the low-level controller sends `q_des`, `dq_des = 0`, `tau_ff = 0`, and nominal `kp/kd` values matching simulated stiffness/damping. This establishes that the same command is being requested, not that the real motor response is dynamically identical.
_Avoid_: treating matching kp/kd numbers as proof of sim2real actuator equivalence

**Response-unequal motor setup** — A real deployment condition where the command-equivalent setup still behaves differently from simulation because the physical path includes 50 Hz policy updates, 500 Hz zero-order hold, skipped updates on overrun, CAN latency, protocol quantization, motor-side saturation, current/thermal/battery limits, feedback filtering, or stale feedback. This is the highest-priority explanation when MuJoCo sim2sim is stable but the real robot slips during contact exchange.
_Avoid_: immediately blaming reference motion, terrain, or push randomization before measuring motor tracking

**Front-down recovery** — A fall-recovery case where the robot starts with its front side facing the ground and must roll or reorient into a usable get-up posture before standing. It is more sensitive to action-rate and target-jerk penalties than ordinary standing or tracking because successful recovery can require a short burst of motion.
_Avoid_: generic recovery, front-up recovery

**Recovery smoothness scale** — A reward parameter that weakens an action-rate or target-jerk penalty only while an environment is in recovery. It lets front-down recovery keep burst capacity while preserving stronger smoothness pressure in tracking.
_Avoid_: globally lowering smoothness, removing motor safety penalties

**Post-standing fall penalty** — A recovery-only penalty that activates after the robot has already reached a standing height threshold, then penalizes dropping below a lower fall threshold. It targets "stood up and fell again" behavior without punishing the initial fallen state.
_Avoid_: low-height penalty applied from reset, immediate get-up shaping

**Bounded head contact penalty** — A head-terrain contact force penalty with a deadband and bounded cost, typically using `1 - exp(-(force - deadband) / scale)` after the deadband. It discourages high head impact or head-as-support behavior without letting the head penalty dominate the get-up objective.
_Avoid_: unbounded force penalty, banning light grazing contact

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
