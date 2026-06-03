# 0002. Consolidate L0_V2 Tasks to a Canonical Set

Date: 2026-06-03

## Status

Accepted

## Context

The L0_V2 registry grew to 17 task ids on `tn-explict-mimic`. The names no
longer matched behavior, and the live training path hid behind variant names:

- The current Stage II was `L0_V2-Stage-II-Handoff-wo_estimation`, while the
  plain `L0_V2-Stage-II` / `L0_V2-Stage-II-wo_estimation` were a superseded
  "legacy" config and `L0_V2-Stage-II-Sequential*` were an earlier mixed-reset
  experiment.
- The current Stage III was `L0_V2-Stage-III-Stabilize-wo_estimation`, while
  `L0_V2-Stage-III` was a velocity-polish finetune that already dropped
  `motion_anchor_pos_b` / `base_lin_vel` (so it was not actually a full-actor
  task), `L0_V2-Stage-III-NoAnchorPosLinVelActor` was a byte-identical alias of
  it, and `L0_V2-Stage-III-wo_estimation` was a separate terrain-adaptation
  experiment.
- `L0_V2-Tracking`, `-Tracking-No-State-Estimation`, `-Tracking-Standing` were
  generic bases with no production caller.

A task id is an interface: scripts, docs, and saved run commands select behavior
by id. Reading the training chain required a README decoder table instead of the
id itself.

## Decision

The canonical L0_V2 set is **8 training tasks + 2 special tasks = 10 registered
ids**. Each stage is one factory whose `has_state_estimation` flag toggles the
full / `wo_estimation` actor observation, mirroring the existing Stage I shape.
Pure mimic has both a full-actor task and a `wo_estimation` sim2real-training
task.

| Canonical id | Source factory (behavior preserved) |
| --- | --- |
| `L0_V2_mimic` | `l0_v2_flat_pure_mimic_env_cfg` (was `L0_V2-Pure-Mimic`) |
| `L0_V2_mimic_wo_estimation` | `l0_v2_flat_pure_mimic_env_cfg(has_state_estimation=False, enable_sim2real_robustness=True)` |
| `L0_V2-Stage-I` / `-wo_estimation` | `…_stage_I` (unchanged) |
| `L0_V2-Stage-II` / `-wo_estimation` | `…_stage_II_canonical` (was `…-Handoff-wo_estimation`) |
| `L0_V2-Stage-III` / `-wo_estimation` | `…_stage_III_stabilize` (was `…-Stabilize-wo_estimation`) |
| `L0_V2-Stage-III-Distill` | `…_stage_III_distill` (unchanged; separate distill runner) |
| `L0_V2-Checkpoint` | `…_stage_I(…disabled…)` (unchanged; debug entry) |

`L0_V2-Stage-II` (full) and `L0_V2-Stage-III` (full) are newly the full-actor
counterparts of the canonical Stage-II / Stage-III stabilize configs, built by passing
`has_state_estimation=True` to the same factory.

Retired ids: `L0_V2-Tracking`, `-Tracking-No-State-Estimation`,
`-Tracking-Standing`, `-Stage-II-Sequential`, `-Stage-II-Sequential-wo_estimation`,
`-Stage-II-Handoff-wo_estimation` (folded), `-Stage-III-NoAnchorPosLinVelActor`
(alias), `-Stage-III-Stabilize-wo_estimation` (folded), and the
terrain-adaptation `-Stage-III-wo_estimation` (replaced by stabilize).

Behavior equivalence was checked during cleanup with deterministic config
snapshots before retiring the compatibility ids. The repository does not keep
temporary test scaffolding as maintained source.

## Consequences

- The registry reads as one 10-row table; the id names the behavior.
- Callers that hard-coded retired ids move to canonical ids:
  `record_l0_v2_policy_motion.py` (`L0_V2_mimic`) and
  `eval_l0_v2_stage3_checkpoint.py` (`L0_V2-Stage-III-wo_estimation`).
- The velocity-polish Stage III and the terrain-adaptation Stage III configs are
  removed. If either is needed again it must be reintroduced as an explicit,
  named experiment rather than a default task.
- Renaming changes a public interface; external scripts and saved run commands
  that referenced old ids must be updated.
- The old generic standing factory is removed with the retired
  `L0_V2-Tracking-Standing` id. Future standing variants should be named after
  their actual stage or experiment behavior, not kept as anonymous bases.
