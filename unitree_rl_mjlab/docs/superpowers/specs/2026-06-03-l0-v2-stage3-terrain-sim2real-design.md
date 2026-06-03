# L0_V2 Stage-III Task-Conditioned Terrain and Robustness Design

Date: 2026-06-03

## Goal

Rework canonical `L0_V2-Stage-III` and `L0_V2-Stage-III-wo_estimation` so Stage-III first matches canonical Stage-II training semantics, then adds task-conditioned terrain, stronger pushes, and stronger sim2real randomization.

The requested Stage-III behavior is not the current flat-ground stabilize finetune. It should be a continuation task for terrain-aware fall recovery and mimic/tracking robustness.

## Current Baseline

Canonical Stage-II is `l0_v2_flat_tracking_standing_env_cfg_stage_II_canonical`.

It provides:

- mixed recovery/tracking sampling with `tracking_standing_weight = (1.0, 1.0)`;
- no sequential handoff;
- Stage-II recovery/tracking rewards and post-standing fall penalty;
- soft motor-speed, action-target-rate, and target-jerk penalties;
- staged sim2real actuator configuration;
- default interval push event inherited from the base standing task.

Canonical Stage-III currently points to `l0_v2_flat_tracking_standing_env_cfg_stage_III_stabilize`, which inherits Stage-II but then removes pushes and terrain events, forces plane terrain, clears command pose/velocity perturbations, and adds flat-ground stabilization penalties.

## Design

Stage-III should start by calling `l0_v2_flat_tracking_standing_env_cfg_stage_II_canonical(...)`.

The implementation must preserve Stage-II semantics unless explicitly overridden below:

- Preserve mixed recovery/tracking weights.
- Preserve `sequential_handoff_enabled = False`.
- Preserve Stage-II reward set and reward scales.
- Preserve `wo_estimation` behavior through `has_state_estimation=False`.
- Do not keep the current Stage-III stabilize-only penalties, because the first requirement is to align Stage-III with Stage-II before adding robustness.

## Task-Conditioned Terrain

Stage-III terrain should use a generator scene rather than a no-op reset event.

Use box-based sub-terrains:

- flat terrain;
- ascending pyramid stairs;
- descending pyramid stairs;
- random grid terrain.

Recommended initial difficulty:

- stairs step height range: `0.0` to `0.05` m;
- stairs step width: `0.3` m;
- stairs platform width: `3.0` m;
- random grid cell width: `0.3` m;
- random grid height bound range: `0.0` to `0.03` m;
- random grid platform width: `2.0` m;
- one terrain row, four terrain columns;
- `max_init_terrain_level = 0`.

Terrain selection must be task-conditioned:

- recovery resets should use flat or conservative terrain columns only;
- mimic/tracking resets may use flat, stairs, and random grid columns.

This logic should live after recovery/tracking sampling, inside or immediately adjacent to `MotionStandingCommand._resample_command`. A plain reset event is not sufficient because reset events happen before command reset and cannot know the sampled recovery/tracking mask.

## Stronger Pushes

Stage-III should keep an interval `push_robot` event and strengthen it relative to Stage-II.

Use the old stronger range as the first cut:

- linear x/y: `(-0.75, 0.75)` m/s;
- linear z: `(-0.3, 0.3)` m/s;
- angular roll/pitch: `(-0.78, 0.78)` rad/s;
- angular yaw: `(-1.17, 1.17)` rad/s;
- interval: keep `(1.0, 3.0)` seconds.

Do not also increase push frequency in this cut. Push magnitude is the only push change.

## Stronger Sim2real

Stage-III should use stronger sim2real randomization without changing Stage-II global constants or Stage-II robot behavior.

Recommended first-cut ranges:

- actuator PD gain scale: `(0.90, 1.10)`;
- actuator delay lag: `(0, 8)`;
- TN torque scale: `(0.90, 1.10)` if stage-local robot cfg construction supports it.

If TN torque scale is currently only wired through module constants, add a stage-local helper for the Stage-III robot cfg rather than mutating global Stage-II constants.

## Non-Goals

- Do not reintroduce the retired Stage-III velocity-polish task.
- Do not reintroduce the old all-terrain recovery reset that places every recovery init state on arbitrary stairs or random grids.
- Do not add same-episode sequential handoff logic.
- Do not change Stage-II canonical behavior.
- Do not change `L0_V2-Stage-III-Distill`; distillation remains a separate task.

## Verification

Implementation should include focused config checks that assert:

- Stage-III inherits Stage-II command and reward semantics before robustness overrides.
- Stage-III no longer clears `pose_range` or `velocity_range`.
- Stage-III has a generator terrain with the expected box sub-terrains.
- Stage-III uses stronger push ranges.
- Stage-III uses stronger PD gain and delay randomization than Stage-II.
- Stage-II remains unchanged.
- `L0_V2-Stage-III-wo_estimation` still drops the same actor observation terms as other `wo_estimation` tasks.

Run the targeted local tests available in this repository. If pytest is unavailable, use the existing direct Python/unittest-style harness patterns documented in `docs/progress.md`.
