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
