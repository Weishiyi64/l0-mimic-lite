# Progress Log

## 2026-05-22

- Read requested skills: `zoom-out`, `improve-codebase-architecture`, `grill-with-docs`, `planning-with-files`; also corrected and read `using-superpowers`.
- Checked for existing project docs and planning files; none were present.
- Scanned top-level repository shape, `src` tree, `src/tasks` tree, and `setup.py`.
- Created planning files for the architecture cleanup pass.
- Added `docs/AGENTS.md` with the project-level Linux philosophy / Linus taste engineering constraint.
- Added `docs/CONTEXT.md` as a domain glossary only.
- Added `docs/architecture-review.md` with the repository map, friction points, and deepening candidates.
- Added root `.gitignore` for generated experiment outputs, Python caches, local builds, and W&B runs. Removed broad `models/`, `motion/`, `MUJOCO_LOG.TXT`, and ONNX ignores after verification showed tracked files there.
- Verified `git ls-files -i --exclude-standard` returns no tracked files hidden by the new ignore rules.
- `python -m pytest --collect-only -q` could not run because the active Python environment does not have `pytest` installed.
- Recorded artifact ownership decision in `docs/adr/0001-separate-durable-assets-from-generated-artifacts.md`.
- Moved root-level documentation and planning files into `docs/`; kept `.gitignore` at the repository root so ignore rules still apply.
- Checked `docs/` for image/media files and Markdown media references; none were present. Created `docs/figure/` for future documentation figures.
- Baseline ran root-level unittest suites before moving them: `python -m unittest test_active_motor_overspeed_reward test_eval_l0_v2_policy test_l0_v2_wo_estimation_tasks test_rate_limited_actions test_sim2sim_l0_v2_actor` passed 27 tests.
- Moved the five root-level unittest files into `tests/` and updated script-path resolution in the moved eval/sim2sim tests.
- Verified moved unittest suites with `python -m unittest tests/test_active_motor_overspeed_reward.py tests/test_eval_l0_v2_policy.py tests/test_l0_v2_wo_estimation_tasks.py tests/test_rate_limited_actions.py tests/test_sim2sim_l0_v2_actor_root.py`; 27 tests passed.
- Confirmed no root-level `test_*.py` files remain in this subproject.
- Observed unrelated deletions outside this subproject in `git status` under `../docs` and `../retarget`; left them untouched.
- Baseline ran task-registration-related unittest files before editing registration modules: `python -m unittest tests/test_l0_v2_wo_estimation_tasks.py tests/test_l0_v2_stage3_distill.py tests/test_l0_v2_stage3_novel_actor.py` passed 10 tests.
- Converted G1 and L0_V2 task registration modules from repeated calls to explicit task tuples plus one registration loop per module.
- Verified task-registration refactor with `python -m unittest tests/test_l0_v2_wo_estimation_tasks.py tests/test_l0_v2_stage3_distill.py tests/test_l0_v2_stage3_novel_actor.py`; 10 tests passed.
- Re-ran moved unittest suites with `python -m unittest tests/test_active_motor_overspeed_reward.py tests/test_eval_l0_v2_policy.py tests/test_l0_v2_wo_estimation_tasks.py tests/test_rate_limited_actions.py tests/test_sim2sim_l0_v2_actor_root.py`; 27 tests passed.
- Ran `python -m unittest discover -s tests -p 'test_*.py'`; 27 unittest tests passed. Pytest-style function tests still require `pytest`, which is not installed in the active environment.
- Ran `python -m compileall -q src tests scripts`; compilation completed with exit code 0.
- Rechecked `python -m pytest --collect-only -q`; it still cannot run because the active Python environment does not have `pytest` installed.

## 2026-05-25

- Read `docs/AGENTS.md` and kept the implementation direction small and direct: no new framework, no broad refactor.
- Diagnosed the L0_V2 rate-limited tracking regression as a combination of motor-speed target limiting, recovery-biased sampling, and absence of training-side recovery-to-tracking handoff.
- Started Phase 9 to add a motion feasibility audit script, training-side sequential handoff support, and a new conservative Stage-II sequential task while preserving existing task ids.
- Added `scripts/check_l0_v2_motion_feasibility.py`, `MotionStandingCommand` sequential handoff support, and new task ids `L0_V2-Stage-II-Sequential` / `L0_V2-Stage-II-Sequential-wo_estimation`.
- Added `tests/test_l0_v2_sequential_handoff.py` covering the handoff counter, new task config facts, and motion feasibility summaries. Verified the test failed before implementation and passed after implementation.
- Ran the feasibility audit on `src/assets/motions/l0_v2/dance1_subject2_feet_ground_best_mjlab_footlock_smooth.npz`; output was written under ignored `logs/l0_v2_motion_feasibility/`.
- Verification: `/home/shibo/anaconda3/envs/unitree_rl_mjlab/bin/python -m unittest tests/test_l0_v2_sequential_handoff.py` passed 3 tests; related config/action tests passed 11 tests; unittest discovery passed 30 tests; compileall passed.
- Verification gap: `/home/shibo/anaconda3/envs/unitree_rl_mjlab/bin/python -m pytest -q tests` cannot run because `pytest` is not installed.
- Synced the sequential handoff code, tests, docs, feasibility script, and existing warm-start checkpoint to remote host `192.168.1.70` under `/home/luvbot/jackzhang/beyondmimc_get_up`.
- Verified the new sequential handoff unittest on the remote conda environment: `/home/luvbot/miniconda3/envs/unitree_rl_mjlab/bin/python -m unittest tests/test_l0_v2_sequential_handoff.py` passed 3 tests.
- Launched a fresh remote training chain per request: `L0_V2-Stage-I-wo_estimation` for 30k iterations from scratch, then `L0_V2-Stage-II-Sequential-wo_estimation` for 30k iterations resumed from the Stage-I checkpoint.
- First launch attempt failed with CUDA error 803 because the launch script injected an old NVIDIA `580.126.09` user-space library path while the system driver is `580.159.03`. Removed that override and confirmed PyTorch sees the RTX 4080 without `LD_LIBRARY_PATH`.
- Active launch: PID `1768079`, log `logs/launch/l0v2_stage1_stage2_seq_20260525_205700.log`, Stage-I run name `stage1_scratch_wo_estimation_30k_2x_limit_20260525_205700`. Early check showed Stage-I at iteration `13/30000` and GPU compute process `1768083`.
- Created branch `tn-explicit-motor-config` from clean `devel_zsj` after committing and pushing `dd42950`.
- Read `docs/AGENTS.md` for this branch and kept the planned actuator change direct: no reward-only substitute, no generic motor framework, no broad refactor.
- Confirmed `mjlab` has explicit `<motor>` actuator support through `IdealPdActuatorCfg` and a simple `DcMotorActuatorCfg`; the built-in DC motor curve is not enough to exactly represent the user-provided multi-point TN tables.
- Added Phase 11 to `docs/task_plan.md` and recorded explicit TN motor planning findings.
- Resolved the first grill question: explicit TN motor should use exact multi-point piecewise-linear curves, not the built-in single-line DC motor approximation.
- Resolved the second grill question: TN torque clipping should be symmetric on torque sign and use `TN(abs(joint_vel))`.
- Resolved the third grill question: because this work is isolated on `tn-explicit-motor-config`, replace the existing L0_V2 actuator config directly instead of registering additional TN-specific task ids.
- Resolved the fourth grill question: remove the existing L0_V2 training-stage action target velocity hard constraint on this branch; explicit TN motor torque limits should govern actuator feasibility.
- Resolved the fifth grill question: keep actual joint overspeed rewards using TN max-speed limits, but remove action target-rate and target-jerk overspeed rewards from L0_V2 configs on this branch.
- Wrote implementation plan `docs/superpowers/plans/2026-05-25-explicit-tn-motor.md` with TDD tasks for the L0_V2 explicit TN actuator, config changes, tests, and verification.
- Task 1 red check: `test_l0_v2_tn_actuator.py` fails as expected because `tn_actuator` and L0_V2 TN constants do not exist yet. Normal `git add` refused the new test because `unitree_rl_mjlab/tests` is ignored, so the planned test file needs `git add -f`.
- Implemented explicit L0_V2 TN motor actuators, removed L0_V2 action target-rate hard constraints on this branch, kept actual joint overspeed rewards with TN max-speed limits, and removed target-rate/target-jerk overspeed rewards.
- Verification: targeted L0_V2 TN/config/distillation tests passed 17 tests; unittest discovery passed 34 tests; compileall passed.
- Synced branch `tn-explicit-motor-config` to remote host `192.168.0.17` under `/home/luvbot/jackzhang/beyondmimc_get_up`.
- Remote verification on `192.168.0.17`: `python -m unittest tests/test_l0_v2_tn_actuator.py tests/test_l0_v2_wo_estimation_tasks.py tests/test_l0_v2_sequential_handoff.py` passed 17 tests, and `python -m compileall -q src tests scripts` passed.
- Launched Stage-I TN explicit motor training on `192.168.0.17`: PID `187961`, run name `tn_explicit_motor_stage1_20260525_230832`, log `logs/launch/tn_explicit_motor_stage1_20260525_230832.out`, task `L0_V2-Stage-I-wo_estimation`, motion `dance1_subject2_feet_ground_best_mjlab_footlock_smooth.npz`, 8192 envs, adaptive sampling, 30000 iterations, NaN guard enabled.
- Added remote watcher PID `397171` on `192.168.0.17` to wait for Stage-I PID `187961`, require `logs/rsl_rl/l0_v2_tracking/2026-05-25_23-08-36_tn_explicit_motor_stage1_20260525_230832/model_30000.pt`, then launch `L0_V2-Stage-II-wo_estimation` with run name `tn_explicit_motor_stage2_20260525_230832`, 8192 envs, adaptive sampling, 60000 max iterations, resume from the Stage-I checkpoint, and NaN guard enabled.
- Evaluated current Stage-I checkpoint `model_22000.pt` on `192.168.0.17` with `eval_l0_v2_policy.py` using 128 envs and 500 steps. Recovery mode reached 100% final/ever standing success with final height ratio mean `0.993911`; tracking mode had body position error mean `0.074210`, joint position error mean `2.723787`, and no torque-limit violations; sequential mode reached 100% handoff with mean handoff time `0.693438s`, but post-handoff tracking remained coarse.
- Stopped the remote Stage-II watcher before it could auto-launch, leaving the Stage-I run active. Added TN smooth-action training penalties to reduce post-getup foot jitter without restoring hard action velocity limits: stronger `action_rate_l2`, `soft_target_rate_overspeed`, and top-k `soft_target_jerk_overspeed` on L0_V2 Stage-I/II/III configs.
- Synced the TN smooth-action config to `192.168.0.17` and verified `tests/test_l0_v2_wo_estimation_tasks.py` there. The old Stage-I run completed without starting Stage-II; its final checkpoint is `model_29999.pt` under `logs/rsl_rl/l0_v2_tracking/2026-05-25_23-08-36_tn_explicit_motor_stage1_20260525_230832/`.
- Evaluated final Stage-I checkpoint `model_29999.pt` on `192.168.0.17` with recovery/tracking/sequential modes and recorded a 12s sequential play video. Recovery still reached 100% final standing success, pure tracking remained coarse with body position error mean `0.115422` and joint position error mean `3.546108`, and sequential handoff reached 100% with mean handoff time `0.719844s`. Pulled the summaries and video to local `logs/remote_artifacts/tn_explicit_final_model_29999_20260526_150544/`.
- First attempt to resume new Stage-II from `model_29999.pt` with the smooth-action config failed before iteration 0: `action_rate_l2()` received an unsupported `recovery_scale` param. Added a regression test that checks Stage-I/II/III reward params against reward function signatures, then fixed L0_V2 smooth-action config to use `mdp.action_rate_l2_with_recovery_scale` with explicit `command_name="motion"`.
- Verification after the fix: `/home/shibo/anaconda3/envs/unitree_rl_mjlab/bin/python -m unittest tests/test_l0_v2_wo_estimation_tasks.py` passed 11 tests, full unittest discovery passed 35 tests, and `/home/shibo/anaconda3/envs/unitree_rl_mjlab/bin/python -m compileall -q src tests scripts` passed.
- Synced the reward-param fix to `192.168.0.17` by copying the touched files into the existing dirty remote worktree, because the remote checkout was not on a clean `tn-explicit-motor-config` branch and `git pull --ff-only` was blocked by earlier local modifications. Remote verification passed `tests/test_l0_v2_wo_estimation_tasks.py` and compileall for the touched config/test files.
- An initial corrected-code Stage-II launch used `--agent.max-iterations=60000`, which the runner interpreted as 60000 additional iterations from `model_29999.pt` and displayed as `30018/89999`; stopped it after the semantic mismatch was observed.
- Active Stage-II resume on `192.168.0.17`: PID `595418`, run name `tn_smooth_stage2_from_model29999_30k_20260526_152220`, launch log `logs/launch/tn_smooth_stage2_from_model29999_30k_20260526_152220.out`, task `L0_V2-Stage-II-wo_estimation`, checkpoint `model_29999.pt`, `--agent.max-iterations=30000`. Fresh launch check showed `Learning iteration 30005/59999`, confirming approximately 30000 new Stage-II iterations rather than 60000.
- Monitoring at `32770/59999` after about 1h27m runtime: process `595418` was still running on the RTX 4090 with about `10983 MiB` GPU memory and `75%` utilization. Recent training metrics showed mean reward around `47.86`, mean episode length `388.58`, tracking body position error around `0.0662`, tracking joint position error around `2.0494`, tracking joint velocity error around `15.5564`, soft target-rate overspeed metric around `0.1220`, and soft target-jerk overspeed around `2.9775`. Latest checkpoint observed: `model_32500.pt`.
- Stage-II resume `tn_smooth_stage2_from_model29999_30k_20260526_152220` completed on `192.168.0.17`; process `595418` exited and the RTX 4090 returned to idle. Final observed checkpoint is `model_59998.pt`. The final log block at `59998/59999` showed mean reward `51.41`, mean episode length `385.01`, tracking body position error `0.0656`, tracking joint position error `2.2044`, tracking joint velocity error `18.0011`, soft target-rate overspeed `0.1714`, soft target-jerk overspeed `3.0177`, and no Traceback/CUDA/NaN guard errors.
- Played `model_59998.pt` in a 12s sequential recovery-to-tracking rollout on `192.168.0.17` with EGL video recording. The checkpoint was trained with plain task `L0_V2-Stage-II-wo_estimation`; the play rollout used eval-side sequential logic to start as recovery and manually switch to tracking after the standing criterion, not a policy trained with `L0_V2-Stage-II-Sequential-wo_estimation`. Handoff happened at step `25` (about `0.5s`). Pulled the 1280x720, 50fps, 600-frame video to local `logs/remote_artifacts/tn_smooth_stage2_model59998_play_20260527/tn-smooth-stage2-model59998-sequential.mp4`.

## 2026-05-27

- Investigated the user's Stage-II question about recovery/tracking ratio and post-getup tracking collapse.
- Confirmed the May 14 Stage-II checkpoint saved `tracking_standing_weight=(1.0, 1.0)`, i.e. 50/50 reset sampling with no curriculum.
- Confirmed current source `L0_V2-Stage-II-wo_estimation` starts Stage II at 50/50 reset sampling and targets 20/80 tracking/recovery after the tracking-error curriculum becomes ready.
- Confirmed plain Stage II does not hand off a recovery episode to tracking after standing; the separate `L0_V2-Stage-II-Sequential-wo_estimation` task is the config that trains in-episode recovery-to-tracking handoff.
- Added Phase 13 to `docs/task_plan.md` and recorded the Stage-II post-getup tracking diagnosis in `docs/findings.md`.
- Updated the planning docs with the next recommended experiment: stop extending plain Stage-II, train the behavior being evaluated by using or adding a tracking-compatible sequential Stage-II handoff config, and keep TN actuator plus soft target smoothing fixed for the next controlled comparison.
- Launched a new tracking-compatible Stage-II run from the existing Stage-I checkpoint `model_29999.pt`, not from the plain Stage-II `model_59998.pt`: task `L0_V2-Stage-II-Sequential-wo_estimation`, run name `tn_seq_stage2_from_stage1_model29999_20260527_143539`, PID `672635`, launch log `logs/launch/tn_seq_stage2_from_stage1_model29999_20260527_143539.out`, `--agent.max-iterations=30000`, 8192 envs, adaptive sampling, tensorboard logger, NaN guard enabled.
- Preflight for that run verified the remote sequential config: tracking/recovery reset sampling `(0.5, 0.5)`, no initial curriculum override, `sequential_handoff_enabled=True`, handoff threshold `0.8`, stable steps `25`, action target hard velocity limit `None`, and both `soft_target_rate_overspeed` and `soft_target_jerk_overspeed` enabled.
- Early launch check at `30020/59999` showed the run healthy on the RTX 4090 with about `10978 MiB` GPU memory and `78%` utilization. The logged timestep fractions were tracking/recovery about `0.4985/0.5015`, unlike the previous plain Stage-II final `0.2287/0.7713`; early tracking joint position error was about `0.9299` while recovery joint position error was about `3.7100`.
- Monitoring at `32906/59999` after about 1h30m runtime: process `672635` was still running on the RTX 4090 with about `10979 MiB` GPU memory and `78%` utilization. The latest checkpoint observed was `model_32500.pt`. Recent metrics showed tracking/recovery timestep fractions about `0.5057/0.4943`, tracking body position error `0.0381`, tracking joint position error `1.2953`, tracking joint velocity error `14.3874`, recovery body position error `0.1240`, recovery joint position error `4.2784`, mean reward `8.79`, mean episode length `174.54`, soft target-rate overspeed `0.2430`, and soft target-jerk overspeed `5.3325`.
- Monitoring at `33980/59999` after about 2h03m runtime: process `672635` was still running on the RTX 4090 with about `10978 MiB` GPU memory and `80%` utilization. The latest checkpoint observed was `model_33500.pt`. Recent metrics showed tracking/recovery timestep fractions about `0.5285/0.4715`, tracking body position error `0.0387`, tracking joint position error `1.2575`, tracking joint velocity error `14.9593`, recovery body position error `0.1093`, recovery joint position error `4.1951`, mean reward `12.95`, mean episode length `227.70`, `tracking_failure` termination around `27.375`, `time_out` around `7.875`, soft target-rate overspeed `0.2490`, and soft target-jerk overspeed `5.5857`.
- Monitoring at `35326/59999` after about 2h44m runtime: process `672635` was still running on the RTX 4090 with about `10978 MiB` GPU memory and `76%` utilization. The latest checkpoint observed was `model_35000.pt`. Recent metrics showed tracking/recovery timestep fractions about `0.4849/0.5151`, tracking body position error `0.0345`, tracking joint position error `1.1253`, tracking joint velocity error `13.8791`, recovery body position error `0.0992`, recovery joint position error `4.1682`, mean reward `27.70`, mean episode length `325.44`, `tracking_failure` termination around `14.5417`, `time_out` around `12.6667`, soft target-rate overspeed `0.1829`, and soft target-jerk overspeed `4.4040`.
- Monitoring at `37152/59999` after about 3h40m runtime: process `672635` was still running on the RTX 4090 with about `10977 MiB` GPU memory and `80%` utilization. The latest checkpoint observed was `model_37000.pt`. Recent metrics showed tracking/recovery timestep fractions about `0.4981/0.5019`, tracking body position error `0.0369`, tracking joint position error `1.1667`, tracking joint velocity error `13.7607`, recovery body position error `0.1026`, recovery joint position error `5.1460`, mean reward `26.83`, mean episode length `284.07`, `tracking_failure` termination around `14.5000`, `time_out` around `12.1667`, soft target-rate overspeed `0.1539`, and soft target-jerk overspeed `3.7910`. No Traceback, CUDA error, runtime error, or NaN guard dump was observed in the launch log.
- Played current sequential Stage-II checkpoint `model_40000.pt` on `192.168.0.17` with an explicit recovery-to-tracking handoff play setup: one env, no terminations, `sequential_handoff_enabled=True`, 25 stable handoff steps, and a 12s/600-frame EGL video. Pulled the 1280x720, 50fps video and logs to local `logs/remote_artifacts/tn_seq_stage2_model40000_play_20260527/`. Visual check showed the robot getting up and entering the tracking section without an immediate fall, but still with a low/squat stance and imperfect foot/reference tracking. A 128-env sequential eval on the same checkpoint showed 100% handoff, mean handoff time `0.697656s`, 92.1875% final standing success at 10s, post-handoff body position error mean `0.065823`, post-handoff joint position error mean `3.336060`, last-50 post-handoff joint position error mean `3.820645`, 0% torque over-limit samples, and 0.00997% actual joint velocity overspeed samples.
- Stopped remote sequential Stage-II training PID `672635` on `192.168.0.17` per request. The process exited after `Learning iteration 41366/59999`; the RTX 4090 returned to idle, and the latest saved checkpoint observed was `model_41000.pt`. Recorded the post-getup jumping diagnosis in `docs/findings.md`: the current evidence points to a sharp post-handoff target/stabilization problem rather than a TN torque-limit violation.
- Changed the next Stage-II config direction per user request: do not switch a get-up episode into tracking. Updated `L0_V2-Stage-II-Sequential*` on this branch to follow the G1-style mixed-reset pattern: `tracking_standing_weight=(0.5, 0.5)`, no initial curriculum override, and `sequential_handoff_enabled=False`. Verified the config change with a red/green update to `tests/test_l0_v2_sequential_handoff.py`, then ran related L0_V2 config tests and compile checks locally.
- Synced the G1-style mixed-reset Stage-II config to `192.168.0.17`, verified the same 14 L0_V2 tests remotely, and launched a new Stage-II resume from Stage-I `model_29999.pt`: PID `676499`, task `L0_V2-Stage-II-Sequential-wo_estimation`, run name `tn_mixed_stage2_from_stage1_model29999_20260527_203434`, launch log `logs/launch/tn_mixed_stage2_from_stage1_model29999_20260527_203434.out`, `--agent.max-iterations=30000`. Early check showed `Learning iteration 30008/59999`, RTX 4090 memory about `10978 MiB`, and the expected fixed curriculum weights tracking/recovery `0.5/0.5` with `sequential_handoff_enabled=False`.
- Monitoring at `35300/59999` after about 2h45m runtime: process `676499` was still running on the RTX 4090 with about `10979 MiB` GPU memory and `75%` utilization. The latest checkpoint observed was `model_35000.pt`. Recent metrics showed tracking/recovery timestep fractions about `0.5135/0.4865`, fixed curriculum weights tracking/recovery `0.5/0.5`, tracking body position error `0.0485`, tracking joint position error `2.4097`, tracking joint velocity error `15.7692`, recovery body position error `0.0830`, recovery joint position error `4.0549`, mean reward `31.49`, mean episode length `310.11`, `tracking_failure` termination around `13.6667`, `time_out` around `13.0000`, soft target-rate overspeed `0.1016`, and soft target-jerk overspeed `2.5999`. No Traceback, CUDA error, runtime error, or NaN guard dump was observed in the launch log.

## 2026-05-28

- User chose to align the current Stage-II-like run with the earliest successful Stage-II setup and remove newer logic that was not present there.
- Stopped the wrong handoff/dwell direction:
  - explicit 4s dwell before stable counts,
  - root linear/angular velocity handoff gates,
  - `compute_handoff_readiness`,
  - separate `recovery_elapsed_steps`,
  - recovery-only settle penalties,
  - recovery-only upper-body height progress and standing-success rewards.
- Updated `L0_V2-Stage-II-Handoff-wo_estimation` to be a compatibility task id for old Stage-II-like mixed resets, not an explicit in-episode handoff task.
- Current active config facts:
  - `tracking_standing_weight=(1.0, 1.0)`,
  - `tracking_standing_weight_initial=None`,
  - `sequential_handoff_enabled=False`,
  - `has_state_estimation=False`,
  - no actor `motion_anchor_pos_b` or `base_lin_vel`,
  - no hard action target velocity limit,
  - explicit TN motor plus soft actual-motor, target-rate, and target-jerk overspeed penalties still enabled.
- Remote verification on `192.168.0.17` after the final alignment:
  - `py_compile` passed for changed command, reward, config, registry, and test files.
  - `PYTHONPATH=. python -m unittest tests.test_l0_v2_sequential_handoff` passed 4 tests.
  - A config print confirmed removed dwell/velocity gate fields and recovery-only rewards are absent.
- Killed the wrong finetune that had launched from Stage-II `model_59998.pt` with PID `689251`.
- Launched the active finetune from the latest remote Stage-I checkpoint:
  - Task: `L0_V2-Stage-II-Handoff-wo_estimation`
  - Run: `tn_oldstage2_align_woest_from_stage1_model29999_20260528_162014`
  - PID: `693659`
  - Log: `logs/launch/tn_oldstage2_align_woest_from_stage1_model29999_20260528_162014.out`
  - Train dir: `logs/rsl_rl/l0_v2_tracking/2026-05-28_16-20-18_tn_oldstage2_align_woest_from_stage1_model29999_20260528_162014`
  - Source checkpoint: `logs/rsl_rl/l0_v2_tracking/2026-05-25_23-08-36_tn_explicit_motor_stage1_20260525_230832/model_29999.pt`
  - Early status check showed PID `693659` alive, `Learning iteration 30196/59999`, and latest checkpoint `model_30000.pt`.
- Updated local docs to reflect the final active configuration and the superseded handoff/dwell attempt, then synced `docs/CONTEXT.md`, `docs/task_plan.md`, `docs/findings.md`, and `docs/progress.md` to the remote training repo on `192.168.0.17`.
