# Architecture Cleanup Plan

Goal: make this repository easier to understand, change, and verify without adding speculative architecture layers.

## Project Rule

Use Linux philosophy and Linus taste as the first-order engineering constraint:
- Prefer simple, direct data flow and control flow.
- Solve real problems, not hypothetical future cases.
- Delete complexity in the design instead of hiding it behind manager, factory, coordinator, Base*, or generic layers.
- Keep interfaces small and clear.
- Compose existing stable modules before adding new abstractions.
- Prefer better data structures over growing if/else trees.
- Use direct names that expose semantics, ownership, lifetime, and failure paths.
- Surface broken invariants at the point of failure; do not silently smooth bad state.
- Add abstractions only when they reduce total complexity.
- Avoid architecture layers for pattern uniformity, excessive OO, excessive inheritance, excessive config, excessive generics, weakly related tiny-file fragmentation, silent fallback, implicit synchronization, magic defaults, and adapter wrappers whose only purpose is avoiding old-code edits.

## Phases

| Phase | Status | Purpose |
| --- | --- | --- |
| 1. Establish project rules and planning files | complete | Persist the engineering constraint and create working memory files. |
| 2. Zoom out over the repository | complete | Map domain modules, data flow, scripts, tests, and generated artifacts. |
| 3. Identify architecture friction | complete | Find shallow modules, scattered invariants, unclear interfaces, and test gaps. |
| 4. Produce candidates | complete | Write concrete deepening opportunities with files, problem, solution, and benefits. |
| 5. Grill one decision | complete | Ask the next highest-leverage question and update docs when a term or decision resolves. |
| 6. Consolidate root unittest files | complete | Move root-level tests into `tests/` without changing production behavior. |
| 7. Make task registration explicit | complete | Replace repeated registry calls with compact task tables while preserving task ids and configs. |
| 8. Diagnose rate-limited L0_V2 tracking loss | complete | Identify why stg1/stg2 recovery survives while tracking degrades under motor-speed constraints. |
| 9. Add training guardrails for rate-limited tracking | complete | Add motion feasibility audit, training-side recovery-to-tracking handoff, and a conservative Stage-II sequential task. |
| 10. Run fresh L0_V2 Stage-I then Stage-II sequential training | in_progress | Train `L0_V2-Stage-I-wo_estimation` for 30k iterations from scratch, then resume `L0_V2-Stage-II-Sequential-wo_estimation` for 30k iterations from the Stage-I checkpoint. |
| 11. Implement explicit TN motor actuator config | complete | Replaced the L0_V2 implicit/builtin position actuator route with explicit motor torque computation configured from the provided per-motor TN curves on this branch. |
| 12. Stabilize TN motor policy targets | complete | Kept explicit TN motor torque limits and no hard target-rate clipping, but added soft target-rate and target-jerk penalties plus stronger action-rate smoothing after final Stage-I eval showed coarse tracking and post-getup foot jitter. |
| 13. Fix Stage-II post-getup tracking collapse | in_progress | Diagnose why Stage-II can stand but jumps or loses tracking after handoff, then choose the next training config: plain mixed Stage-II, sequential handoff Stage-II, or a tracking-biased handoff variant. |
| 14. Train tracking-compatible Stage-II handoff | stopped | Stopped after `model_40000.pt` play showed the in-episode handoff itself was the jump source. |
| 15. Switch Stage-II to G1-style mixed resets | superseded | Disabled L0_V2 in-episode handoff and trained/evaluated with 50/50 get-up/tracking reset sampling. The user later asked to align more closely with the earliest successful Stage-II settings. |
| 16. Align current Stage-II-like run to the earliest successful Stage-II | complete | Used old Stage-II-style `tracking_standing_weight=(1.0, 1.0)` and no explicit handoff/dwell/recovery-only objectives, while keeping `wo_estimation` and TN motor/smooth-target changes. |
| 17. Archive final Stage-I/Stage-II checkpoints and curves | complete | Pull local copies of the Stage-I source checkpoint, final Stage-II checkpoint, TensorBoard event curves, params, launch logs, and final recovery-to-mimic eval/video artifacts. |
| 18. Rewrite Stage-III wo_estimation for robustness + strict tracking | superseded | The aggressive rewrite and later terrain-only cut destabilized remote PPO from final Stage-II. The terrain adaptation cut was later retired during canonical L0_V2 registry cleanup. |
| 19. Continue aligned Stage-II-Handoff from final Stage-II | stopped | The low-LR continuation was stopped at latest full checkpoint `model_74000.pt`; future Stage-II runs should use the default `1.0e-3` learning rate to match the `model_59998.pt` aligned Stage-II training. |
| 20. Add flat Stage-III Stabilize task | complete | Add `L0_V2-Stage-III-Stabilize-wo_estimation` as the first Stage-III cut: flat ground only, no terrain/push, old Stage-II-like mixed resets, `wo_estimation`, TN motor, and stronger smoothness/root-settling penalties. |
| 21. Add L0_V2 pure mimic task with full tracking observations | complete | On branch `tn-explict-mimic`, added `L0_V2-Pure-Mimic`: a `MotionCommandCfg`-based pure mimic task that excludes fall recovery, keeps `motion_anchor_pos_b` and `base_lin_vel` in actor observations, and tightens tracking rewards without changing existing Stage-I/II/III task ids. |
| 22. Train and record L0_V2 pure mimic on footlock-smooth motion | complete | Completed local 30000-iteration `L0_V2-Pure-Mimic` training on `dance1_subject2_feet_ground_best_mjlab_footlock_smooth.npz`; final checkpoint is `model_29999.pt`, and the full policy rollout was recorded as `src/assets/motions/l0_v2/dance1_subject2_pure_mimic_policy_30k_recorded.npz`. |
| 23. Add staged sim2real actuator robustness | complete | On branch `tn-explict-mimic`, added actuator command delay, per-reset PD gain randomization, and explicit TN torque-strength randomization to L0_V2 Stage-I/II/III training configs while keeping `L0_V2-Pure-Mimic`, generic tracking, checkpoint, and play configs deterministic. |
| 24. Repair Stage-II front-down recovery under sim2real smoothing | complete | Updated `L0_V2-Stage-II-Handoff-wo_estimation` to keep 50/50 recovery/tracking mixed resets, bias recovery starts toward front-down cases, weaken recovery-side action-rate/target-jerk penalties, penalize post-standing falls, and add bounded front/back head contact force penalties. |
| 25. Compare Stage-II deployment candidates under pressure eval | complete | Same-seed clean, push, and push+termination evals compared source `model_59998.pt` with repaired sim2real finetune `model_69997.pt`; both kept 100% recovery/handoff success, but `model_59998.pt` had cleaner target-rate, overspeed, handoff-tail, and post-handoff tracking metrics. |
| 26. Consolidate canonical L0_V2 registry | complete | Fold old alias/compatibility task ids into the canonical set from ADR 0002, rename the active Stage-II factory to canonical mixed-reset semantics, and remove retired Stage-II/Stage-III factory code. |
| 27. Remove transient test scaffolding and shrink L0_V2 standing config | complete | Treat `unitree_rl_mjlab/tests` as intermediate cleanup scaffolding, delete it, then verify production code through import/config/compile checks. |
| 28. Add pure mimic wo_estimation sim2real task | complete | Add `L0_V2_mimic_wo_estimation` as a pure `MotionCommandCfg` mimic task with reduced actor observations and training-side sim2real actuator robustness, without fall-recovery command/rewards/resets. |

## Recovery-To-Tracking Handoff Investigation Goal

Explain and minimally fix why the policy can stand up after fall recovery but then fails to enter stable tracking, seen as persistent jumping after standing.

### Evidence Incorporated
- `model_56000.pt` eval showed pure recovery and pure tracking are stable independently.
- Sequential recovery-to-tracking handoff reached 100% handoff and 100% standing, but post-handoff tracking errors were much worse than pure tracking.
- User observed that after standing, the agent keeps jumping instead of entering tracking.
- The older successful Stage-II run used `tracking_standing_weight=(1.0, 1.0)` with no initial curriculum override and no same-episode handoff.
- Current controlled compromise keeps `wo_estimation` and explicit TN motor / soft target smoothing, but otherwise aligns the new Stage-II-like training task with that older mixed-reset setup.

## Decisions

- `docs/CONTEXT.md` is reserved for domain vocabulary only.
- Project-level engineering constraints belong in `docs/AGENTS.md`, not in `docs/CONTEXT.md`.
- Architecture cleanup should start with documentation and deletion/reorganization candidates before code refactors.
- Root generated artifacts should be ignored before any source refactor so the first repository view is stable.
- Top-level `models/` and `motion/` need an explicit durability decision before changing ignore or storage policy.
- Durable assets required for tests/examples/reproducible workflows should live in explicit checked-in asset locations such as `src/assets/...` or `examples/...`; generated training/eval outputs should live in ignored output directories.
- Rate-limited L0_V2 training should expose feasibility and handoff explicitly rather than hiding them behind a broader training framework.
- The first implementation cut should add a new Stage-II sequential task instead of changing existing task ids, preserving prior experiments and making A/B runs direct.
- Explicit TN motor work should model actuator torque limits inside the motor/actuator path, not as a reward-only penalty.
- On branch `tn-explicit-motor-config`, the branch is the experiment boundary; existing L0_V2 task ids can be changed directly to use explicit TN motor actuators.
- On branch `tn-explicit-motor-config`, remove L0_V2 training-stage action target velocity hard constraints so target motion is governed by explicit TN motor torque limits rather than target-rate clipping.
- On branch `tn-explicit-motor-config`, keep actual joint overspeed rewards using TN table `max_speed`.
- Initial explicit TN motor training removed target-rate and target-jerk rewards to avoid reward-only substitutes for actuator physics. After evaluating `model_22000.pt` and `model_29999.pt`, the observed failure mode was policy target jitter under the physical TN actuator, so Stage-I/II/III now add soft target-rate and target-jerk penalties without restoring hard action velocity limits.
- Current source `L0_V2-Stage-II-wo_estimation` samples recovery/tracking independently at reset and uses a curriculum from initial 50/50 toward target 20/80 tracking/recovery; it does not train successful recovery episodes to hand off into tracking.
- The sequential handoff experiment was stopped after `model_40000.pt` showed that in-episode recovery-to-tracking switching creates the jump/low-stance failure mode under explicit TN motor limits.
- The G1-style 50/50 mixed-reset experiment was an intermediate correction. It was superseded by the user's later request to align the current run with the earliest successful Stage-II setup rather than the G1 reset ratio.
- Current decision: do not switch modes inside the episode and do not add 4s dwell, velocity gates, or recovery-only stabilization objectives for the active run.
- Current canonical `L0_V2-Stage-II` / `L0_V2-Stage-II-wo_estimation` use old Stage-II-like mixed resets with `tracking_standing_weight=(1.0, 1.0)`, `tracking_standing_weight_initial=None`, and `sequential_handoff_enabled=False`.
- The intentional differences from the earliest successful Stage-II run are `wo_estimation`, explicit TN motor torque-speed clipping, disabled hard action target velocity clipping, and soft target-rate / target-jerk / actual motor overspeed penalties.
- Stage-III `wo_estimation` is the canonical flat-ground stabilize task. It inherits canonical Stage-II mixed-reset semantics, preserves `sequential_handoff_enabled=False`, explicit TN motor limits, no hard target-rate clipping, and the current soft actual-motor / target-rate / target-jerk penalties, then adds stronger smoothness/root-settling penalties without terrain.
- Stage-III reset randomization should live on `MotionStandingCommand.pose_range` / `velocity_range`, not `reset_base` / `reset_robot_joints` events, because reset events run before `command_manager.reset` and can be overwritten by `MotionStandingCommand._resample_command`.
- The aligned Stage-II run completed as `tn_oldstage2_align_woest_from_stage1_model29999_20260528_162014`, resumed from latest remote Stage-I `model_29999.pt`, and produced final checkpoint `model_59998.pt`.
- Final recovery-to-mimic sequential eval is the primary behavior check for this run, not the mixed-reset training log alone.
- Local artifact preservation lives under `logs/remote_artifacts/stg1_stg2_final_ckpts_curves_20260529/` with a `MANIFEST.md`, the source Stage-I checkpoint/curves, and the final Stage-II checkpoint/curves.
- The `tn_stage2_handoff_cont_lr1e4_from60097_20260529_1430` diagnostic continuation was stopped at latest full checkpoint `model_74000.pt` and archived locally. Treat its `1.0e-4` learning rate as diagnostic-only. Stage-II training should use the default `1.0e-3` learning rate, matching the final aligned `model_59998.pt` run.
- First-use Stage-III is now canonical `L0_V2-Stage-III-wo_estimation`, not a separate terrain Stage-III task. Its scope is flat-ground deployment stability: reduce violent mimic/get-up actions, post-getup leg jumping, target-rate/jerk spikes, and root vertical/roll-pitch motion without adding terrain as a confounder.
- Branch `tn-explict-mimic` is the experiment boundary for the next pure mimic cut. The preferred design is a new task id derived from `L0_V2-Tracking`, not a standing-stage task with recovery weights set to zero, because `MotionCommandCfg` already excludes fall-recovery state and keeps the full tracking actor observation by default.
- Implemented `L0_V2-Pure-Mimic` as a new task id derived from `l0_v2_flat_tracking_env_cfg(has_state_estimation=True)`. It removes interval pushes, preserves startup randomization, keeps explicit TN motor / unrestricted target-rate behavior, and applies the strict tracking reward profile only to the new task.
- Implemented staged sim2real actuator robustness for L0_V2 Stage-I/II/III training tasks and the `L0_V2_mimic_wo_estimation` pure mimic training task: delayed explicit TN actuators with synchronized 0-5 physics-step command lag, PD gain scaling in `[0.95, 1.05]`, and TN torque-strength scaling in `[0.95, 1.05]`. Full-actor pure mimic, checkpoint, and all play configs remain outside this training randomization path.
- Current Stage-II repair decision: keep canonical `L0_V2-Stage-II-wo_estimation` as 50/50 recovery/tracking mixed resets (`tracking_standing_weight=(1.0, 1.0)`), set `recovery_front_up_weight=0.2` so front-down starts make up 80% of recovery resets, and relax only recovery-side smoothness (`action_rate_l2.recovery_scale=0.5`, `soft_target_jerk_overspeed.recovery_scale=0.35`) so front-down get-up keeps burst capacity.
- Current Stage-II post-get-up decision: add a recovery-only post-standing fall penalty that marks an environment after upper-body height ratio reaches `0.8`, then penalizes falling below `0.65`. This targets "stands up then falls again" without penalizing the initial fallen state.
- Current Stage-II head-contact decision: add separate front/back head-terrain force sensors on `neck_roll_link_collision_[01]` and `[23]`; use a 5N deadband and bounded exponential cost with max cost `1.0`, history aggregation `max`, and reward weight `-1.0` so each front/back head penalty is bounded by `-1`.
- Deployment-candidate decision after pressure evals: prefer `model_59998.pt` over `model_69997.pt` for the next real-robot trial. The 10k repaired sim2real finetune preserved 100% recovery/front-down/sequential success, but `model_59998.pt` showed faster handoff, lower post-handoff tracking errors, fewer target-rate spikes, fewer overspeed samples, no active overspeed, and no power-over-limit samples under push+termination eval. Keep `model_69997.pt` as a secondary comparison checkpoint rather than the primary deployment candidate.
- Repository test files under `unitree_rl_mjlab/tests` are cleanup-time scaffolding, not maintained production source. Current verification for this cleanup pass should use compile checks plus direct task/config instantiation rather than re-creating a test suite.

## Errors Encountered

| Error | Attempt | Resolution |
| --- | --- | --- |
| `using-superpowers` path under `.codex/skills` did not exist | Read skill file from wrong skill root | Re-read from `/home/shibo/.codex/superpowers/skills/using-superpowers/SKILL.md`. |
| `python -m pytest --collect-only -q` failed because `pytest` is missing | Tried lightweight test discovery | Recorded as verification gap; no source code was changed. |
| `git status` shows deletions under `../docs` and `../retarget` | Checked worktree after test move | Treated as unrelated external changes outside this subproject; not reverted. |
| `python -m unittest tests/test_l0_v2_sequential_handoff.py` failed because `python` is not in PATH | Tried active shell default Python | Used `/home/shibo/anaconda3/envs/unitree_rl_mjlab/bin/python`. |
| `python -m pytest -q tests` failed because `pytest` is missing in the conda env | Tried to run pytest-style function tests | Recorded as a verification gap; unittest and compile checks passed. |
| Remote launch failed with CUDA error 803 | Prepended `/home/luvbot/.cache/nvidia-580.126.09/...` to `LD_LIBRARY_PATH` | Removed the stale user-space NVIDIA library path; remote system driver is `580.159.03` and PyTorch CUDA works without the override. |
| `git add unitree_rl_mjlab/tests/test_l0_v2_tn_actuator.py` refused because `unitree_rl_mjlab/tests` is ignored | Tried normal add for a new planned test file | Used `git add -f` for the intentional test file only. |
| New Stage-II smooth-action resume crashed with `action_rate_l2() got an unexpected keyword argument 'recovery_scale'` | Launched `L0_V2-Stage-II-wo_estimation` from `model_29999.pt` | Added reward-param signature coverage and switched L0_V2 smooth-action stages to `mdp.action_rate_l2_with_recovery_scale`. |
| Resume launch with `--agent.max-iterations=60000` displayed `30018/89999` | Assumed `max_iterations=60000` meant target total iteration 60000 | Stopped the run and relaunched with `--agent.max-iterations=30000`, which displayed `30005/59999` and matches 30000 new Stage-II iterations from `model_29999.pt`. |
| Handoff/dwell task diverged from the old successful Stage-II setup | Added explicit 4s dwell, velocity gates, and recovery-only settling objectives | Removed those extras and aligned the active task with old Stage-II-like mixed resets while preserving `wo_estimation` and TN motor changes. |
| Finetune source checkpoint was wrong for the user's requested restart | Launched from Stage-II `model_59998.pt` during the handoff experiment | Killed that run and relaunched from the latest remote Stage-I `model_29999.pt`. |
| Stage-III launch failed in `BoxRandomGridTerrainCfg` with `ValueError: high - low < 0` | Set `grid_height_range=(-0.03, 0.03)` as if it were a sampled height interval | Changed it to the expected non-negative bound range `(0.0, 0.03)`; the terrain implementation samples cell heights from `[-bound, +bound]`. |
| Stage-III resume stopped after a few PPO updates with actor observation NaNs | Loaded Stage-II optimizer moments into a changed Stage-III terrain/reward distribution | Added `scripts/train.py --resume-optimizer=False`; use it for Stage-III so model/value/normalizer/iteration resume while the optimizer state is reset. |
| Stage-III aggressive and terrain-only resumes both degraded before `model_65000.pt` | Tried all-at-once terrain/push/reset/reward change, then a conservative terrain-only cut | Stopped Stage-III long training and launched a stable Stage-II-Handoff continuation instead; next Stage-III attempt needs a smaller terrain curriculum or terrain-aware recovery reset before long training. |
| Plain `randomize_terrain` cannot keep recovery flat and mimic on terrain | Reset events run before `MotionStandingCommand._resample_command`, so they do not know the new recovery/tracking mask | The terrain Stage-III direction was retired during canonical registry cleanup; task-conditioned terrain origin support was removed with that retired factory. |
| `git add unitree_rl_mjlab/tests/test_l0_v2_pure_mimic.py` refused because `unitree_rl_mjlab/tests` is ignored | Tried normal add for a new intentional test file | Used `git add -f` for this test file only, matching the existing repository pattern for tracked tests under the ignored tests directory. |
