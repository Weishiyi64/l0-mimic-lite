# Recovery-To-Tracking Handoff Investigation Plan

## Goal
Explain and minimally fix why the policy can stand up after fall recovery but then fails to enter stable tracking, seen as persistent jumping after standing.

## Current Status
- Phase 1: Planning files initialized. Status: complete
- Phase 2: Read domain docs and relevant code paths. Status: complete
- Phase 3: Build root-cause hypotheses from eval/play evidence. Status: complete
- Phase 4: Produce a concrete instrumentation and experiment plan. Status: complete
- Phase 5: Save final implementation/debug plan under `docs/superpowers/plans/`. Status: complete
- Phase 6: Implement the minimum executable 4-second handoff dwell gate. Status: superseded
- Phase 7: Verify targeted behavior on the remote training environment. Status: superseded by the later config alignment
- Phase 8: Align the current Stage-II run back to the earliest successful Stage-II-style mixed reset setup while keeping `wo_estimation` and TN motor changes. Status: complete
- Phase 9: Restart remote finetune from the latest remote Stage-I `model_29999.pt`. Status: complete; training continues remotely
- Phase 10: Update local and remote docs with the final active configuration and superseded handoff attempt. Status: complete

## Evidence To Incorporate
- `model_56000.pt` eval showed pure recovery and pure tracking are stable independently.
- Sequential recovery-to-tracking handoff reached 100% handoff and 100% standing, but post-handoff tracking errors were much worse than pure tracking.
- User observed that after standing, the agent keeps jumping instead of entering tracking.
- Existing local videos include pure recovery and pure tracking recordings under `videos/`.
- The older successful Stage-II run used `tracking_standing_weight=(1.0, 1.0)` with no initial curriculum override and no same-episode handoff.
- Current controlled compromise keeps `wo_estimation` and explicit TN motor / soft target smoothing, but otherwise aligns the new Stage-II-like training task with that older mixed-reset setup.

## Decisions
- Treat the latest user request as a minimal production code change.
- Preserve unrelated local modifications.
- Use "Mixed recovery/tracking resets" for reset-level 50/50 sampling.
- Use "Sequential recovery-to-tracking handoff" only for same-episode recovery-to-tracking transition.
- The 4s dwell gate, root velocity gates, recovery-only settle penalties, and recovery-only height/success rewards were tried as a minimum handoff fix, then removed per user request because they were not part of the earliest successful Stage-II setup.
- `L0_V2-Stage-II-Handoff-wo_estimation` is now a compatibility task id for the current aligned Stage-II-like config, not an explicit in-episode handoff curriculum.
- Current training config uses `tracking_standing_weight=(1.0, 1.0)`, no initial tracking/recovery curriculum override, and `sequential_handoff_enabled=False`.
- Current training config keeps `wo_estimation`, explicit TN motor torque-speed limits, disabled hard action target velocity clipping, and the soft target-rate / target-jerk / actual motor overspeed penalties.
- Current training was restarted from the latest remote Stage-I checkpoint: `logs/rsl_rl/l0_v2_tracking/2026-05-25_23-08-36_tn_explicit_motor_stage1_20260525_230832/model_29999.pt`.

## Errors Encountered
| Error | Attempt | Resolution |
|---|---|---|
| Local Python lacks project deps | `python3 -m unittest tests.test_l0_v2_sequential_handoff...` | Used remote `beyondmimc_mjlab` conda env instead. |
| Local Python is 3.8 while project syntax needs 3.10+ | Local syntax check would not be reliable for `float | None` syntax | Ran `py_compile` remotely with Python 3.10. |
| First handoff finetune used the wrong source checkpoint | Launched from the latest Stage-II `model_59998.pt` | Killed that run and relaunched from the latest remote Stage-I `model_29999.pt` per user correction. |
| Explicit handoff/dwell change diverged from the older Stage-II setup | Added 4s dwell, root velocity gates, and recovery-only settling objectives | Removed those additions and aligned the task to old Stage-II-style mixed resets while keeping `wo_estimation` and TN motor changes. |
