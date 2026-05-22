# 0001. Separate Durable Assets From Generated Artifacts

Date: 2026-05-22

## Status

Accepted

## Context

The repository currently has top-level `models/` and `motion/` directories with tracked files. It also has packaged assets under `src/assets/`.

Generated training and evaluation outputs can become very large and make the repository hard to scan. At the same time, a small number of reference motions, init states, and example policies may be useful for reproducing tests or demos.

Blindly adding `models/` and `motion/` to `.gitignore` would hide future generated files, but it would not clarify whether the files already tracked there are intended project assets or accidental local output.

## Decision

Durable assets and generated artifacts are separate concepts:

- Durable assets required for tests, examples, or reproducible workflows should live under an explicit checked-in asset location such as `src/assets/...` or `examples/...`.
- Generated training, evaluation, sim2sim, W&B, log, and export outputs should live under ignored output locations such as `logs/`, `wandb/`, or a future documented run-output directory.
- Top-level `models/` and `motion/` should not be broadly ignored until the tracked files in those directories are classified and moved, kept, or removed intentionally.
- `.gitignore` should not hide tracked files as a substitute for deciding ownership and lifetime.

## Consequences

- Repository hygiene work must first classify existing top-level `models/` and `motion/` contents.
- Future reproducibility assets need explicit names and locations.
- Generated outputs should be easy to delete and should not be required for source navigation.
- This avoids silent cleanup that makes the repository look tidy while leaving asset ownership ambiguous.
