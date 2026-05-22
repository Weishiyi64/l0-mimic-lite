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

## Decisions

- `docs/CONTEXT.md` is reserved for domain vocabulary only.
- Project-level engineering constraints belong in `docs/AGENTS.md`, not in `docs/CONTEXT.md`.
- Architecture cleanup should start with documentation and deletion/reorganization candidates before code refactors.
- Root generated artifacts should be ignored before any source refactor so the first repository view is stable.
- Top-level `models/` and `motion/` need an explicit durability decision before changing ignore or storage policy.
- Durable assets required for tests/examples/reproducible workflows should live in explicit checked-in asset locations such as `src/assets/...` or `examples/...`; generated training/eval outputs should live in ignored output directories.

## Errors Encountered

| Error | Attempt | Resolution |
| --- | --- | --- |
| `using-superpowers` path under `.codex/skills` did not exist | Read skill file from wrong skill root | Re-read from `/home/shibo/.codex/superpowers/skills/using-superpowers/SKILL.md`. |
| `python -m pytest --collect-only -q` failed because `pytest` is missing | Tried lightweight test discovery | Recorded as verification gap; no source code was changed. |
| `git status` shows deletions under `../docs` and `../retarget` | Checked worktree after test move | Treated as unrelated external changes outside this subproject; not reverted. |
