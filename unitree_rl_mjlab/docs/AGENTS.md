# AGENTS.md

## Project Engineering Constraint

Linux philosophy and Linus taste are first-order engineering constraints in this repository, not style suggestions.

Default direction:

- Prefer simple, direct data flow and control flow.
- Solve real problems; do not pre-build complex frameworks for hypothetical future cases.
- Delete complexity in the design instead of hiding it behind `manager`, `factory`, `coordinator`, `Base*`, or overly generic names.

Required:

- Prefer small, clear interfaces.
- Compose existing stable modules before adding new abstractions.
- Do not add universal layers, unified abstraction layers, `Base*` classes, or over-general wrappers unless they clearly reduce total complexity.
- Prefer better data structures over growing special-case `if`/`else` branches.
- Use direct names that describe real semantics, ownership, lifetime, and failure paths.
- Do not silently smooth bad state; surface broken invariants at the point where they are detected.
- A new abstraction must show that it reduces total complexity. Moving complexity around is not enough.

Discouraged:

- Architecture layers added only for pattern uniformity.
- Excessive OO, inheritance, configuration, or generics.
- Splitting complex interactions into many weakly related tiny files.
- Silent fallback, implicit synchronization, or magic defaults that keep the surface tidy while hiding invalid state.
- Adapter wrappers whose main purpose is avoiding edits to old code.

## Architecture Workflow

- Use file-based planning for multi-step work: keep `docs/task_plan.md`, `docs/findings.md`, and `docs/progress.md` current.
- Keep `docs/CONTEXT.md` as a domain glossary only. Do not put implementation decisions, architecture plans, or coding standards there.
- Record hard-to-reverse, surprising, trade-off-heavy decisions as ADRs under `docs/adr/` when they arise.

## Git Workflow

- Do not commit or push after every small edit.
- Group related changes into coherent modules first, review the full diff, then commit one meaningful block at a time.
- Push only when the user explicitly asks for a push, or when a completed batch has been approved for remote sync.
- Before committing, summarize the staged scope in terms of feature/module boundaries, not individual line edits.
- Keep documentation-only changes, script/tooling changes, model/config changes, and experiment data changes in separate commits unless the user asks for a single combined checkpoint.
