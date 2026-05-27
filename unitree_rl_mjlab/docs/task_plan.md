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
| 14. Train tracking-compatible Stage-II handoff | pending | Resume from `model_59998.pt` or `model_29999.pt` with a Stage-II task that actually trains recovery-to-tracking handoff and enough tracking timesteps, then eval sequential play before any Stage-III continuation. |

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
- Current source `L0_V2-Stage-II-wo_estimation` samples recovery/tracking independently at reset and uses a curriculum from initial 50/50 toward target 20/80 tracking/recovery; it does not train successful recovery episodes to hand off into tracking. The separate `L0_V2-Stage-II-Sequential-wo_estimation` task uses 50/50 reset sampling plus recovery-to-tracking handoff.
- Next Stage-II attempt should not continue plain `L0_V2-Stage-II-wo_estimation` for more iterations. The policy was evaluated with sequential recovery-to-tracking, but trained on reset-only recovery/tracking modes. The next run should train the same behavior being evaluated: use a sequential handoff task and bias enough timesteps toward tracking after handoff.
- Preferred next experiment: add or use a tracking-biased sequential Stage-II config with reset sampling around 50/50, sequential handoff enabled, handoff stable steps around 10-25, and post-handoff tracking retained in the same episode. Keep explicit TN motor and soft target-rate/jerk penalties unchanged for the first controlled comparison.
- Fallback if sequential Stage-II still jumps: split the problem into two short probes before more long runs: tracking-only TN smooth fine-tune to recover pure tracking quality, and recovery-only handoff probe to measure whether the jump is caused by the handoff reset-to-frame-0 transition or by insufficient tracking policy skill.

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
