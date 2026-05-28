# Recovery-To-Tracking Handoff Findings

## Observed Behavior
- Recovery alone: policy stands successfully from a low/fallen state.
- Tracking alone: policy follows the motion with low body and anchor error.
- Sequential recovery then tracking: policy hands off after standing, but tracking error remains high and the behavior appears as jumping.

## Open Questions
- What exact state or command reset occurs at handoff?
- Does tracking begin at the motion phase matching the recovered physical pose?
- Are base/root/anchor references discontinuous at handoff?
- Does the policy receive enough state to disambiguate post-recovery tracking phase?
- Are standing success thresholds too permissive, causing handoff before the robot is dynamically settled?

## Code/Docs Findings
- `unitree_rl_mjlab/docs/CONTEXT.md` defines **Sequential recovery-to-tracking handoff** as an environment that starts as fall recovery, reaches a stable standing criterion, and continues the same episode as motion tracking.
- `docs/stg1-recovery-design-summary.md` says recovery success is primarily based on upper-body height ratio, with `height_ratio >= 0.8` treated as standing success.
- `MotionStandingCommandCfg` includes `sequential_handoff_enabled`, `sequential_handoff_height_ratio_threshold`, `sequential_handoff_stable_steps`, and `sequential_handoff_reset_time_steps`.
- Search results show `_update_sequential_handoff` sets `is_standing_task[handoff_mask] = False` and may reset `time_steps[handoff_mask] = 0`.

## Emerging Hypothesis
- The likely failure is not "cannot recover" or "cannot track", because isolated evals passed. The failure is probably a boundary-condition mismatch at handoff: robot state after get-up does not match the tracking reference frame/phase that becomes active.
- The task name `L0_V2-Stage-II-Sequential*` is misleading for this symptom: tests assert this config uses 50/50 mixed recovery/tracking resets and `sequential_handoff_enabled == False`. That means training did not expose the policy to same-episode recovery-to-tracking handoff.
- In both production command code and eval script, handoff changes the task mask and resets `time_steps` to `0`. This activates the start of the reference motion after the robot has recovered into whatever pose recovery produced, which can create a large command discontinuity.

## Strong Candidate Causes
1. **Not trained on the transition**: Stage-II-Sequential samples recovery and tracking starts separately, but does not train recovery episodes to become tracking episodes.
2. **Reference phase discontinuity**: handoff resets the reference to motion frame 0 even if the recovered robot state is not close to frame 0.
3. **Handoff readiness too weak**: current criterion is upper-body height ratio for N consecutive steps. It does not require low velocity, feet stable, body orientation close to reference, action target smoothness, or anchor/body/joint closeness.
4. **Reward mode discontinuity**: recovery rewards/penalty scaling turn off and tracking rewards turn on abruptly when `is_standing_task` flips.

## User Constraint Added
- Handoff should not be allowed immediately when height first satisfies the threshold. A recovery env should run for at least 4 seconds before switching to tracking so the robot can settle.
- `time_steps` should not be overloaded as recovery elapsed time because it also represents reference-motion phase and may be initialized by sampling mode. Add a separate recovery elapsed counter.

## Superseded Fix Attempt
- A minimal explicit handoff fix was implemented first: separate recovery elapsed counter, 4s dwell before stable counts, optional root velocity gates, and small recovery-settling penalties.
- That direction was superseded by the user's later constraint: remove logic not present in the earliest successful Stage-II config, including 4s dwell, velocity gates, recovery-only settling objectives, and recovery-only height/success rewards.
- The previous wrong finetune from Stage-II `model_59998.pt` was killed and should not be treated as the active experiment.

## Current Implemented Configuration
- The active task id remains `L0_V2-Stage-II-Handoff-wo_estimation` for script compatibility, but it no longer means explicit same-episode handoff.
- Current task semantics are old Stage-II-like mixed resets:
  - `tracking_standing_weight=(1.0, 1.0)`,
  - `tracking_standing_weight_initial=None`,
  - no in-episode recovery-to-tracking switch,
  - no recovery-only handoff/readiness/stabilization objectives.
- The deliberate differences from the earliest successful Stage-II setup are:
  - actor remains `wo_estimation`,
  - explicit TN motor torque-speed clipping remains active,
  - hard action target velocity clipping remains disabled,
  - soft target-rate, target-jerk, and actual motor overspeed penalties remain active.
- This is a controlled compromise: it tests whether the current failure came from the changed Stage-II objective/sampling rather than from `wo_estimation` or TN motor changes.

## Verification
- Remote syntax check passed in `/home/luvbot/miniconda3/envs/beyondmimc_mjlab/bin/python`.
- Remote targeted unittest passed:
  `PYTHONPATH=. python -m unittest tests.test_l0_v2_sequential_handoff`
  Result after the final alignment: 4 tests passed.
- Remote config print confirmed no `sequential_handoff_min_recovery_time_s`, no root velocity gates, no actor `motion_anchor_pos_b` or `base_lin_vel`, no action target hard velocity limit, TN soft rewards present, and recovery-only rewards absent.
- Active remote run:
  - PID: `693659`
  - Run: `tn_oldstage2_align_woest_from_stage1_model29999_20260528_162014`
  - Train dir: `logs/rsl_rl/l0_v2_tracking/2026-05-28_16-20-18_tn_oldstage2_align_woest_from_stage1_model29999_20260528_162014`
  - Source checkpoint: `logs/rsl_rl/l0_v2_tracking/2026-05-25_23-08-36_tn_explicit_motor_stage1_20260525_230832/model_29999.pt`
