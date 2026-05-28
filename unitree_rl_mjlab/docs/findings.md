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

## 2026-05-27 Stage-II Post-Getup Tracking Diagnosis

- The May 14 Stage-II checkpoint `2026-05-14_23-49-26.../model_60000.pt` saved `tracking_standing_weight=(1.0, 1.0)` and `tracking_standing_weight_initial=null`, so that run sampled tracking/recovery at 50/50 on reset with no tracking/recovery curriculum.
- Current source `L0_V2-Stage-II-wo_estimation` calls `_add_simple_getup_support_rewards`, which sets `tracking_standing_weight=(0.2, 0.8)`, `tracking_standing_weight_initial=(0.5, 0.5)`, and a small curriculum step. In training terms, Stage II starts at 50% tracking / 50% recovery on reset, and can move toward 20% tracking / 80% recovery only after tracking error EMAs are under threshold.
- `MotionStandingCommand._sample_recovery_mask` normalizes those two weights and samples a boolean recovery mask on reset. For plain Stage II, a recovery environment remains a recovery environment for the whole episode; there is no in-episode switch to tracking after standing up.
- The separate `L0_V2-Stage-II-Sequential-wo_estimation` task changes this behavior: it starts with 50/50 reset sampling, enables sequential handoff, and flips successful recovery environments into tracking after the height ratio is above `0.8` for `25` stable steps.
- Therefore "recovery/tracking ratio" must be reported in two ways: reset-sampling ratio and actual timestep ratio. In a sequential task, even a recovery-heavy reset ratio can become mostly tracking timesteps if handoff happens early.
- The observed "stand up then jump on the ground" behavior is consistent with a policy that learned recovery and pure tracking as separate reset modes, but was not trained to pass through a post-getup tracking stabilization state in the same episode.
- The latest documented Stage-II smooth-action training used the plain `L0_V2-Stage-II-wo_estimation` task, not the sequential task, so a sequential recovery-to-tracking rollout remains partially out-of-distribution for that policy.
- In the completed `tn_smooth_stage2_from_model29999_30k_20260526_152220` run, final logged curriculum weights were tracking/recovery `0.2/0.8`, and final measured timestep fractions were about tracking/recovery `0.2287/0.7713`. The run therefore spent roughly three quarters of final training timesteps in recovery mode.
- The Stage-II play video handoff happened very early, at step `25` (`0.5s`). Because plain Stage-II did not train in-episode handoff, this early switch creates a state distribution that the policy has little direct training on: just-stood posture plus tracking command frame reset.
- The next useful experiment is not "more plain Stage-II"; it is a controlled alignment between training and evaluation. Either train `L0_V2-Stage-II-Sequential-wo_estimation`, or add a direct TN tracking-biased sequential variant, then evaluate the same sequential handoff behavior.
- Keep the TN actuator and soft target smoothing fixed in the next run. Changing the motor model, target smoothing, and handoff curriculum at the same time would make it impossible to identify which factor fixed or worsened the jump.
- The interrupted sequential Stage-II run stopped around iteration `41366/59999` after a `model_40000.pt` play check still showed post-getup jumping/low-stance tracking. Evidence points away from raw torque-limit failure: eval reported `torque_over_limit_pct=0.0`, actual joint velocity overspeed only `0.00997%`, and active overspeed samples only `0.001935%`.
- The strongest current cause is a post-handoff target discontinuity and under-trained stabilization window: `model_40000.pt` reached 100% handoff in 128 envs, but final standing success at 10s was only `92.1875%`, post-handoff joint position error mean was `3.336060`, last-50 post-handoff joint position error mean was `3.820645`, and target-rate over-limit was `3.054621%` with max target-rate ratio `7.602513`.
- In the final training log before stopping, pure tracking reset metrics stayed moderate (`tracking/error_joint_pos` around `1.24`), while recovery reset metrics stayed much worse (`recovery/error_joint_pos` around `4.67`). The video symptom is therefore the recovery-to-tracking transition state, not pure tracking from a clean reset.
- Continuing the same run is unlikely to directly fix the jump because the objective still rewards recovery success and tracking separately more strongly than the short post-handoff settling behavior. The next config should explicitly shape the handoff window: delay handoff until stance is not just tall but dynamically quiet, ramp tracking targets/weights after handoff, and add a direct post-handoff stability or target-delta penalty.
- The user chose to drop in-episode handoff instead of shaping it further: match the G1 Stage-II pattern by training half get-up resets and half tracking resets, with no mode switch after an episode starts.
- The L0_V2 `L0_V2-Stage-II-Sequential*` task ids are retained for compatibility, but on this branch they now mean explicit 50/50 mixed reset sampling with `sequential_handoff_enabled=False`.

## 2026-05-28 Recovery-To-Tracking Handoff Investigation

### Observed Behavior
- Recovery alone: policy stands successfully from a low/fallen state.
- Tracking alone: policy follows the motion with low body and anchor error.
- Sequential recovery then tracking: policy hands off after standing, but tracking error remains high and the behavior appears as jumping.

### Open Questions
- What exact state or command reset occurs at handoff?
- Does tracking begin at the motion phase matching the recovered physical pose?
- Are base/root/anchor references discontinuous at handoff?
- Does the policy receive enough state to disambiguate post-recovery tracking phase?
- Are standing success thresholds too permissive, causing handoff before the robot is dynamically settled?

### Emerging Hypothesis
- The likely failure is not "cannot recover" or "cannot track", because isolated evals passed. The failure is probably a boundary-condition mismatch at handoff: robot state after get-up does not match the tracking reference frame/phase that becomes active.
- The task name `L0_V2-Stage-II-Sequential*` is misleading: tests assert this config uses 50/50 mixed recovery/tracking resets and `sequential_handoff_enabled == False`. Training did not expose the policy to same-episode recovery-to-tracking handoff.
- In both production command code and eval script, handoff changes the task mask and resets `time_steps` to `0`. This activates the start of the reference motion after the robot has recovered into whatever pose recovery produced, which can create a large command discontinuity.

### Strong Candidate Causes
1. **Not trained on the transition**: Stage-II-Sequential samples recovery and tracking starts separately, but does not train recovery episodes to become tracking episodes.
2. **Reference phase discontinuity**: handoff resets the reference to motion frame 0 even if the recovered robot state is not close to frame 0.
3. **Handoff readiness too weak**: current criterion is upper-body height ratio for N consecutive steps. It does not require low velocity, feet stable, body orientation close to reference, action target smoothness, or anchor/body/joint closeness.
4. **Reward mode discontinuity**: recovery rewards/penalty scaling turn off and tracking rewards turn on abruptly when `is_standing_task` flips.

### User Constraint Added
- Handoff should not be allowed immediately when height first satisfies the threshold. A recovery env should run for at least 4 seconds before switching to tracking so the robot can settle.
- `time_steps` should not be overloaded as recovery elapsed time because it also represents reference-motion phase. Add a separate recovery elapsed counter.

### Superseded Fix Attempt
- A minimal explicit handoff fix was implemented first: separate recovery elapsed counter, 4s dwell before stable counts, optional root velocity gates, and small recovery-settling penalties.
- That direction was superseded by the user's later constraint: remove logic not present in the earliest successful Stage-II config.
- The previous wrong finetune from Stage-II `model_59998.pt` was killed and should not be treated as the active experiment.

### Current Implemented Configuration
- The active task id `L0_V2-Stage-II-Handoff-wo_estimation` is a compatibility name, not a description of the active curriculum. It currently means old Stage-II-like mixed resets with `sequential_handoff_enabled=False`.
- The deliberate differences from the earliest successful Stage-II setup are `wo_estimation`, explicit TN motor torque-speed clipping, disabled hard action target velocity clipping, and soft target-rate / target-jerk / actual motor overspeed penalties.

## 2026-05-28 Stage-II Alignment To Earliest Successful Run

- The earliest successful Stage-II reference the user pointed to used `tracking_standing_weight=(1.0, 1.0)` and `tracking_standing_weight_initial=None`, which means 50/50 reset sampling without the current recovery-heavy curriculum.
- That older Stage-II setup did not use explicit same-episode handoff, a 4s dwell gate, root velocity handoff gates, or recovery-only settling objectives.
- The user explicitly chose to remove those newer handoff-specific additions for the active run and align with the older Stage-II behavior as much as possible.
- The current active task id `L0_V2-Stage-II-Handoff-wo_estimation` is therefore a compatibility name, not a description of the active curriculum. It currently means old Stage-II-like mixed resets with `sequential_handoff_enabled=False`.
- The controlled differences intentionally left in place are `wo_estimation`, the explicit TN motor actuator/torque-speed curve, disabled hard action target velocity clipping, and soft target-rate / target-jerk / actual motor overspeed rewards.
- Full-state observation was not restored for this run. This keeps the test focused on whether Stage-II sampling/objective drift caused the regression while preserving the current deployment-facing `wo_estimation` actor layout.
- The wrong Stage-II-source finetune was killed. The active restart uses the latest remote Stage-I checkpoint: `logs/rsl_rl/l0_v2_tracking/2026-05-25_23-08-36_tn_explicit_motor_stage1_20260525_230832/model_29999.pt`.
