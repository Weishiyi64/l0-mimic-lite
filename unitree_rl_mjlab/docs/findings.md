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

## 2026-05-29 Stage-III wo_estimation Rewrite

- The existing G1 Stage-III (`make_tracking_standing_env_cfg_1307_stage_III`) has a silent bug: it adds a `randomize_terrain` event, but the scene uses `terrain_type="plane"` with no terrain generator configured. `terrain_origins` is `None`, so `randomize_env_origins` returns immediately and terrain randomization never happens.
- The Stage-III `wo_estimation` variant was a one-line delegate to Stage-II, adding nothing. A first rewrite accidentally rebuilt Stage-III directly from `make_tracking_standing_env_cfg_1307_stage_II()` and dropped the active Stage-II handoff/aligned soft motor-speed objective; review caught this through failing Stage-III tests.
- The corrected Stage-III `wo_estimation` now inherits `L0_V2-Stage-II-Handoff-wo_estimation` first, preserving old Stage-II-like mixed resets (`tracking_standing_weight=(1.0, 1.0)`, `tracking_standing_weight_initial=None`, `sequential_handoff_enabled=False`), `wo_estimation`, explicit TN motor torque-speed clipping, disabled hard action target-rate clipping, and soft actual-motor / target-rate / target-jerk penalties.
- Box-based terrains (`BoxFlatTerrainCfg`, `BoxPyramidStairsTerrainCfg`, `BoxInvertedPyramidStairsTerrainCfg`, `BoxRandomGridTerrainCfg`) were chosen over heightfield terrains (`HfRandomUniformTerrainCfg`, `HfPyramidSlopedTerrainCfg`, `HfWaveTerrainCfg`) because heightfield terrains have mujoco-warp compilation issues. The `ROUGH_TERRAINS_CFG` reference in `mjlab.terrains.config` uses the same box-based types with harder params (0-0.1m step height); L0_V2 Stage-III uses lower difficulty (0-0.05m stairs, random-grid height bound 0-0.03m, which samples cell heights from `[-bound, +bound]`) appropriate for continuation from the final Stage-II checkpoint.
- The terrain generator needs `terrain_type="generator"` on the scene's `TerrainEntityCfg` plus a `TerrainGeneratorCfg` with `sub_terrains` dict; without this, terrain events are silently skipped.
- `BoxFlatTerrainCfg` and `BoxPyramidStairsTerrainCfg` live in `mjlab.terrains.primitive_terrains`, not `mjlab.terrains.config`.
- The `VELOCITY_RANGE_ADD` constant in `tracking_standing_env_cfg.py` already has the desired values for larger push perturbations: x/y ±0.75, z ±0.3, yaw ±1.17. No new constant needed.
- Reset events run before `command_manager.reset`, while `MotionStandingCommand._resample_command` writes root and joint state later. Therefore Stage-III reset robustness should be expressed through `motion_cmd.pose_range` and `motion_cmd.velocity_range`; `reset_base` / `reset_robot_joints` events would be misleading because their state writes can be overwritten.
- Stg1 and Stg2 are completely unaffected by the Stg3 rewrite — verified by importing and instantiating both configs after the change.
- Stage-III finetune is a distribution shift from Stage-II because it changes terrain, reset perturbations, pushes, and reward scales. A first remote resume that also loaded the Stage-II optimizer state destabilized within a few PPO updates (`model_60000.pt` saved, then actor observation NaNs after value loss spiked). A same-env 8192-env rollout without PPO updates did not produce NaNs over 300 steps, so the practical mitigation is to resume model/value/normalizer/iteration state while resetting optimizer state via `scripts/train.py --resume-optimizer=False`.
- Observation NaNs were intermittent rather than a deterministic bad observation term: a 30-iteration run with actor/critic `nan-policy=warn` completed without ObservationManager warnings. The active long run uses `nan-policy=sanitize` as a guardrail while checkpoint-level sequential eval decides whether Stage-III is actually improving recovery-to-mimic behavior.
- Sanitizing observations did not make the aggressive Stage-III stable: the long run crashed at `60576/89998` with invalid policy distribution std after value loss exploded. The practical next cut is terrain-only Stage-III: remove inherited and added push events, remove command reset pose/velocity randomization, keep Stage-II reward scales, and lower PPO learning rate before trying the 30k run again.
- The terrain-only Stage-III cut was still too hard as a direct 30k continuation from final Stage-II. In a remote smoke with `lr=1.0e-4`, `--resume-optimizer=False`, and observation sanitization, tracking joint-position error rose from roughly `0.84` to `1.2296`, recovery joint-position error rose to `3.0993`, and tracking failure rose to `29.75` within a few hundred iterations. The run was stopped before launching a long train.
- A same-checkpoint Stage-II-Handoff control smoke with the same low LR and optimizer reset stayed stable around `tracking/error_joint_pos=0.82-0.84`, `recovery/error_joint_pos=1.15-1.20`, and value loss near `0.04`. Therefore the current failure is not caused by the resume mechanism or optimizer reset; it is caused by the terrain/recovery distribution shift.
- Do not treat that `1.0e-4` control/continuation learning rate as the aligned Stage-II setting. The successful final aligned Stage-II run that produced `model_59998.pt` used `algorithm.learning_rate: 0.001` in its archived `agent.yaml`, and the source `l0_v2` RL config default is still `1.0e-3`.
- Updated Stage-III direction: keep mixed recovery/tracking resets, but condition terrain on the sampled task. Recovery resets are forced to the flat terrain column because the fall-recovery init states were generated for flat ground; tracking/mimic resets can sample flat or small terrain. This preserves recovery training without putting fallen states directly onto stairs/random-grid terrain.
- Implementation detail: task-conditioned terrain origin selection must live in `MotionStandingCommand._resample_command` after `reset_standing_indices` is sampled. A plain `randomize_terrain` reset event runs too early, before the command samples recovery vs tracking for the new episode, so it cannot make a correct task-conditioned decision.
- Current safe path: continue the aligned Stage-II-Handoff task from the final Stage-II checkpoint (or a short stable Stage-II continuation checkpoint) and monitor every 5k. Treat Stage-III terrain as experimental until the task-conditioned terrain cut passes a short remote smoke.

## 2026-05-29 Final Stage-II Eval And Archive

- The aligned Stage-II run completed at `model_59998.pt`; final training-log mixed-reset `tracking/error_joint_pos` was around `0.8401`, slightly above the user's desired `0.8` threshold.
- The direct recovery-to-mimic sequential eval on the final checkpoint was better than the mixed-reset training log: 128/128 envs handed off, final standing success was `100%`, post-handoff joint position error mean was `0.779144`, and post-handoff last-50 joint position error mean was `0.737528`.
- The single-env 12s recovery-to-mimic video run handed off at step `32` (`0.64s`) and measured post-handoff joint position error mean `0.710623`, last-50 mean `0.640849`, body position error mean `0.020383`, and anchor position error mean `0.081642`.
- Motor limits were not the remaining bottleneck in the final sequential eval: torque over-limit was `0%`, actual joint velocity over-limit was `0%`, and active/passive overspeed samples were zero.
- The final Stage-I source checkpoint, final Stage-II checkpoint, TensorBoard event curves, params, and launch logs were archived locally under `logs/remote_artifacts/stg1_stg2_final_ckpts_curves_20260529/`.

## 2026-05-29 Stage-III Stabilize Flat Cut

- The terrain Stage-III attempts are not the right first Stage-III step for deployment stability. Even conservative terrain-only continuation from final Stage-II rapidly raised tracking error, which made terrain a confounder for the user's immediate problem: mimic/get-up actions are too violent and post-getup legs can jump.
- New first-use task: `L0_V2-Stage-III-Stabilize-wo_estimation`.
- Scope is intentionally narrow: flat plane only, no terrain generator, no task-conditioned terrain origins, no push event, no pose/velocity reset randomization, no same-episode handoff logic, and no recovery-only heavy objective.
- It inherits the active Stage-II-Handoff/aligned setup first: old Stage-II-like mixed recovery/tracking resets with `tracking_standing_weight=(1.0, 1.0)`, `tracking_standing_weight_initial=None`, `sequential_handoff_enabled=False`, 114d `wo_estimation` actor observations, explicit TN motor torque-speed limits, and disabled hard target-rate clipping.
- Stabilization changes are limited to stronger smoothness penalties and small root settling penalties:
  - `action_rate_l2` weight `-0.18`, recovery scale `1.25`.
  - `soft_active_motor_overspeed` weight `-0.30`, velocity margin `0.95`, warmup `60000`.
  - `soft_target_rate_overspeed` weight `-0.12`, velocity margin `0.8`, warmup `60000`.
  - `soft_target_jerk_overspeed` weight `-0.20`, jerk margin `0.6`, top-k `5`, warmup `60000`.
  - Added root vertical velocity and roll/pitch angular velocity penalties with small weights `-0.03`.
- Recommended training smoke is short and low learning rate from a good Stage-II checkpoint: `--agent.algorithm.learning-rate=3.0e-5`, `--agent.max-iterations=5000`, `--resume-optimizer=False`. Only after video/eval confirms less violent behavior should this become a longer Stage-III finetune.

## 2026-05-29 L0_V2 Pure Mimic Planning

- Created and switched to branch `tn-explict-mimic` from the current `tn-explicit-motor-config` worktree state.
- The existing `L0_V2-Tracking` path is already the closest code match for pure mimic:
  - It builds from `make_tracking_env_cfg()` and uses `MotionCommandCfg`, not `MotionStandingCommandCfg`.
  - It has no `tracking_standing_weight`, no recovery init-state file, no standing-task mask, no recovery rewards, and no same-episode handoff path.
  - With default `has_state_estimation=True`, actor observations keep both `motion_anchor_pos_b` and `base_lin_vel`.
- The `wo_estimation`, Stage-III novel actor, and distillation student paths are the configs that remove `motion_anchor_pos_b` and `base_lin_vel`; the pure mimic task should avoid those helpers.
- `l0_v2_flat_tracking_env_cfg()` still applies `_apply_common_l0_v2_overrides()`, so it uses the L0_V2 robot asset, explicit TN motor actuators, and unrestricted target-rate action config inherited from this branch.
- Base tracking rewards live in `tracking_env_cfg.py`: anchor position/orientation, tracked-body position/orientation, tracked-body linear/angular velocity, action-rate, joint-limit, and self-collision. A strict reward profile can be layered by changing only the new L0_V2 pure mimic config's reward params.
- Recommended first cut: add a new `L0_V2-Pure-Mimic` task id rather than changing `L0_V2-Tracking`, remove interval `push_robot` for the pure mimic task, keep startup friction/COM/encoder domain randomization, keep full actor observations, and tighten tracking reward stds/weights moderately.
- Implemented first cut:
  - New task id: `L0_V2-Pure-Mimic`.
  - Config factory: `l0_v2_flat_pure_mimic_env_cfg(play=False)`.
  - Registry entry uses `MotionTrackingOnPolicyRunner` and the standard L0_V2 RL config.
  - Actor terms are full tracking terms: `command`, `motion_anchor_pos_b`, `motion_anchor_ori_b`, `base_lin_vel`, `base_ang_vel`, `joint_pos`, `joint_vel`, `actions`.
  - Training and play configs remove `push_robot`; startup `base_com`, `encoder_bias`, and `foot_friction` remain.
  - Strict reward profile: root pos/ori weights `0.8` with stds `0.20/0.30`; body pos/ori/lin_vel/ang_vel weights `1.5` with stds `0.20/0.30/0.70/2.00`.
  - No recovery rewards, no standing command state, no tracking/recovery reset-sampling ratio, and no same-episode handoff.

## 2026-06-02 L0_V2 Staged Sim2Real Actuator Robustness

- The deployment instability report was scoped to staged recovery/tracking tasks, not the pure mimic task. `L0_V2-Pure-Mimic` remains a clean full-observation mimic baseline and should not be used as the first place to add recovery/deployment robustness.
- The useful G1-side sim2real ideas that fit this codebase are actuator-side perturbations: command delay, PD gain randomization, and motor-strength randomization. Existing L0_V2 configs already have observation corruption, COM offset, encoder bias, foot friction randomization, and interval pushes where appropriate.
- L0_V2 explicit TN motor strength cannot be represented by `dr.effort_limits` alone, because that only changes the hard force limit; the TN curve still governs available torque at speed. The correct local hook is to scale the interpolated TN torque limit before taking the min with the force limit.
- Staged training configs now use a separate sim2real robot articulation that wraps each explicit TN actuator with `DelayedActuatorCfg`. Default L0_V2 articulation stays deterministic, which keeps generic tracking, pure mimic, checkpoint, and play configs stable.
- Staged training applies:
  - synchronized actuator lag sampled from `0-5` physics steps at reset,
  - PD stiffness/damping scale sampled from `[0.95, 1.05]` at reset,
  - TN torque curve scale sampled from `[0.95, 1.05]` through the explicit TN actuator reset path.
- `L0_V2-Checkpoint` explicitly disables this staged sim2real path even though it reuses the Stage-I factory, because it is a checkpoint/debug entry rather than a staged training task.

## 2026-06-02 L0_V2 Real-Motor IdealPD Gap

- Matching simulation `stiffness/damping` to deployment `kp/kd` only proves command equivalence, not dynamic equivalence. The simulated IdealPD path directly applies `kp * (q_des - q) + kd * (0 - dq)` through an ideal torque actuator, while the physical path passes through policy scheduling, low-level zero-order hold, CAN transport, protocol encoding, motor firmware, feedback filtering, and safety/overrun behavior.
- The ROS2 deploy baseline sends policy actions at `50 Hz` and the low-level controller repeats the latest position target at `500 Hz` with `dq_des = 0` and `tau_ff = 0`. This matches the training-side joint-position command semantics, so the remaining gap should be treated as response-unequal motor behavior rather than a wrong high-level command format.
- Both `skip_infer_on_overrun` and `skip_control_on_overrun` are enabled in deployment configs. When a loop overruns, the robot effectively holds the previous command for longer than nominal. This is not yet explicitly represented by the current actuator delay randomization, which only samples `0-5` physics-step command lag.
- The older real actuator bridge path shows additional real-motor effects absent from IdealPD simulation: joint-to-motor coordinate transforms through zero offset, direction, and reduction; `kp/kd` divided by `reduction^2`; torque divided by `reduction`; finite protocol encoding; and model-level `p/v/t/kp/kd` clamping for DM/RobStride motors.
- Real joint velocity and IMU signals are filtered in the hardware bridge, and missing feedback can keep stale joint values until recovery or emergency handling. Training observation corruption/noise does not yet directly model this feedback filter/staleness.
- For real-only contact-exchange slip, the next diagnosis should first log `q_des`, measured `q/dq/tau`, overrun counts, policy/low-level counters, and CAN tx-rx duration around touchdown. If `q_des - q` or delayed/stale `dq` grows before the foot slides, prioritize motor response modeling; if tracking error stays small while the foot still slides, then prioritize contact/friction/foot geometry.
- Recommended next training-side ablations are policy-step action hold or skipped-update randomization, observation latency/filter randomization, and wider TN torque-strength ranges such as `[0.85, 1.05]` or `[0.75, 1.00]` before adding broader terrain or push randomization.

## 2026-06-02 Stage-II Front-Down Recovery Repair

- A Stage-II sim2real continuation from `model_59998.pt` was launched locally with `L0_V2-Stage-II-Handoff-wo_estimation`, 8192 envs, `--agent.max-iterations=10000`, `--agent.algorithm.learning-rate=3.0e-4`, and `--resume-optimizer=False`. It used the recorded pure-mimic motion `dance1_subject2_pure_mimic_policy_30k_recorded.npz`.
- The formal run confirmed staged sim2real randomization was active: startup `base_com`, `encoder_bias`, `foot_friction`; reset `actuator_pd_gains`, `actuator_delay`; interval `push_robot` with x/y velocity range `[-0.5, 0.5] m/s`, z `[-0.2, 0.2] m/s`, roll/pitch `[-0.52, 0.52] rad/s`, yaw `[-0.78, 0.78] rad/s`, interval `[1.0, 3.0] s`.
- Early training improved mean reward and episode length, but recovery diagnostics showed the user's reported front-down regression: recovery samples remained around half the batch, yet `recovery/roll_success` and `recovery/roll_success_event` stayed near zero, and `recovery/front_z` / `recovery/roll_alignment` stayed negative.
- The likely conflict is recovery burst capacity versus global smoothing. Current Stage-II had `action_rate_l2.recovery_scale=1.0` and `soft_target_jerk_overspeed` had no recovery scale, so front-down recovery paid the same smoothness price as tracking. Logs showed `soft_target_jerk_overspeed_penalty_scale` had climbed to about `0.96`, meaning the jerk penalty was nearly fully active while the front-down recovery objective still needed short burst motions.
- Stage-II repair keeps the old aligned mixed-reset semantics (`tracking_standing_weight=(1.0, 1.0)`, no same-episode handoff) but changes the recovery distribution and recovery-side penalties:
  - `recovery_front_up_weight=0.2`, so 80% of recovery starts are front-down cases.
  - `action_rate_l2.recovery_scale=0.5`.
  - `soft_target_jerk_overspeed.recovery_scale=0.35`.
  - `soft_target_jerk_overspeed` now supports `recovery_scale` directly in `penalty_action_target_jerk_overspeed`.
- Added `penalty_recovery_post_standing_fall` to avoid "stands up then falls again": once a recovery get-up env reaches upper-body height ratio `0.8`, dropping below `0.65` is penalized. This avoids punishing the initial fallen pose.
- Added separate Stage-II head front/back terrain contact sensors:
  - `head_front_ground_contact` matches `neck_roll_link_collision_[01]`.
  - `head_back_ground_contact` matches `neck_roll_link_collision_[23]`.
  - The center head collision sphere `neck_roll_link_collision_4` is intentionally excluded from these front/back penalties.
- Stage-II head contact cost uses a 5N deadband and bounded exponential shape: `cost = 1 - exp(-(force - 5) / 50)` for force above deadband. The history/contact aggregation is `max`, `max_scaled_cost=1.0`, and reward weight is `-1.0`, so each front/back head penalty is bounded by `-1`.
- The old systemd training run was still active after code edits, but it had already loaded the old config. Any run meant to use these repair changes must be restarted from a checkpoint after the code change.

## 2026-06-03 Stage-II Sim2Real Finetune Checkpoint Comparison

- The repaired Stage-II sim2real finetune completed from `model_59998.pt` to final checkpoint `model_69997.pt` in run `tn_frontdown_repair_stage2_from_no_com_model59998_10k_20260602_163822`.
- Same-seed clean evals, push evals, and hard push+termination evals were run for both `model_59998.pt` and `model_69997.pt` using `L0_V2-Stage-II-Handoff-wo_estimation`, the recorded pure-mimic motion, 256 envs, 500-step recovery, and 700-step sequential recovery-to-mimic.
- Clean recovery and clean sequential evals showed no success-rate gain from the 10k finetune because the source `model_59998.pt` was already saturated:
  - `model_59998.pt`: recovery standing `100%`, front-down standing `100%`, front-down ever-roll `100%`, sequential handoff `100%`, sequential final standing `100%`.
  - `model_69997.pt`: recovery standing `100%`, front-down standing `100%`, front-down ever-roll `100%`, sequential handoff `100%`, sequential final standing `100%`.
- In clean sequential eval, `model_59998.pt` had lower post-handoff errors and faster handoff than `model_69997.pt`:
  - handoff mean/max time `0.854s / 1.86s` vs `0.980s / 6.36s`;
  - post-handoff anchor position error mean `0.1631` vs `0.2242`;
  - post-handoff body position error mean `0.0127` vs `0.0148`;
  - post-handoff joint position error mean `0.4132` vs `0.4444`.
- In push eval with terminations disabled, both checkpoints again kept `100%` recovery/front-down/sequential success, but `model_59998.pt` stayed cleaner:
  - recovery target-rate over-limit `0.726%` vs `1.097%`, action-rate mean `0.02345` vs `0.03821`, overspeed samples `0` vs `4`;
  - sequential handoff mean/max time `0.851s / 1.30s` vs `0.973s / 5.10s`;
  - sequential target-rate over-limit `0.606%` vs `0.867%`, overspeed samples `0` vs `7`, active overspeed samples `0` vs `1`.
- In the harder push+termination eval, neither checkpoint triggered task terminations (`done_pct_over_steps_envs=0.0`, `episodes_done_count=0` for both recovery and sequential), so both passed the success/failure check.
- The hard push+termination eval still favored `model_59998.pt` for deployment cleanliness:
  - Recovery: `model_59998.pt` had action-rate mean `0.02355`, target-rate max ratio `6.02`, target-rate over-limit `0.726%`, actual joint velocity over-limit `0.000037%`, and one passive overspeed sample. `model_69997.pt` had action-rate mean `0.04087`, target-rate max ratio `8.74`, target-rate over-limit `1.175%`, actual joint velocity over-limit `0.000446%`, and 12 passive overspeed samples.
  - Sequential: `model_59998.pt` had handoff mean/max time `0.852s / 1.34s`, post-handoff anchor/body/joint position error means `0.1583 / 0.0127 / 0.4119`, target-rate max ratio `6.03`, target-rate over-limit `0.609%`, and no active overspeed. `model_69997.pt` had handoff mean/max time `0.962s / 5.50s`, post-handoff anchor/body/joint position error means `0.2167 / 0.0150 / 0.4467`, target-rate max ratio `9.75`, target-rate over-limit `0.893%`, and one active overspeed sample.
- The `model_69997.pt` hard sequential active-overspeed sample occurred on `left_ankle_pitch_joint`: actual-velocity max ratio `1.244`, active overspeed max ratio `1.107`, mechanical-power max ratio `1.047`, and per-joint mechanical-power-over-limit percentage `0.000558%`. This is rare, but it is aligned with the real-robot risk around ankle target spikes, touchdown instability, and support-foot slip.
- Interpretation: the 10k sim2real finetune preserved recovery and handoff capability under the repaired objective, but did not improve clean or push robustness relative to `model_59998.pt`. It made `model_69997.pt` more conservative in some recovery tail cases but also more aggressive at action/target-rate and ankle motor boundaries.
- Deployment recommendation from these evals is to try `model_59998.pt` before `model_69997.pt`. Use `model_69997.pt` as a secondary comparison checkpoint, not as the primary deployment candidate, unless real-world trials contradict the sim pressure eval.
- If `model_59998.pt` still slips on the real robot, the next intervention should be deployment action smoothing / target-rate limiting / action-hold ablations and motor-response logging, not simply continuing the `model_69997.pt` sim2real finetune.
