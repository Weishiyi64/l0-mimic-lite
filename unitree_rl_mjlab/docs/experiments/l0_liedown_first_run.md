# L0_V2 LieDown First Training Run

## Source

- Source file: `/home/luvbotic/下载/l0_result_clip_l0_LieDown_2.npz`
- SHA256: `5db772f8d3295179e67c5da769f0387bb84c47c1307594b5b2cb9095545f3142`
- Frames: 257
- FPS: 50
- Duration: 5.14 s
- Motion: standing to lying down

## Converted motion

- Output: `src/assets/motions/l0_v2/l0_LieDown_2_tracking.npz`
- Preview: normal
- Joint-limit violations: none
- Maximum observed joint velocity: approximately 8.6 rad/s

## Smoke training

- Task: `L0_V2_mimic`
- Environments: 64
- Iterations: 50
- Run: `2026-09-20_14-23-36_liedown_smoke`
- Final checkpoint: `model_49.pt`
- Total samples: 76800
- Final mean reward: -0.66
- Final mean episode length: 15.52
- Result: pipeline completed successfully; policy was not expected to converge.

## Learning run

- Task: `L0_V2_mimic`
- Environments: 512
- Iterations: 1000
- Run: `2026-09-20_14-45-43_liedown_learning_1k`
- Final checkpoint: `model_999.pt`
- Final mean reward: 24.61
- Final mean episode length: 440.31 steps (approximately 8.81 s)
- Final root position error: 0.119
- Final root orientation error: 0.207
- Final body position error: 0.052
- Final body orientation error: 0.759
- Final joint position error: 2.333
- Final joint velocity error: 14.303

## Checkpoint comparison

| Checkpoint | Observation |
| --- | --- |
| `model_100.pt` | The robot falls immediately and does not follow the reference motion. |
| `model_500.pt` | The robot lies down at approximately the reference pace, but tracking errors remain throughout the motion and the final lying pose does not match the reference. |
| `model_999.pt` | The robot lies down at approximately the reference pace. Tracking error is visible before the fall and becomes smaller during the lying-down phase, but the final lying pose still does not match the reference. |

## Current conclusion

The policy learned the overall timing and direction of the LieDown motion between
`model_100.pt` and `model_999.pt`. Tracking improved substantially during the
lying-down phase, but the initial transition and final lying pose still need
improvement. The final policy should therefore be treated as a successful first
learning run, not as a converged or deployment-ready policy.

## Continuation run

- Source checkpoint: `model_999.pt`
- Additional iterations: 2000
- Run: `2026-09-20_15-24-07_liedown_continue_2k`
- Final checkpoint: `model_2998.pt`
- Final mean reward: 39.38
- Final mean episode length: 457.89 steps (approximately 9.16 s)
- Final root position error: 0.125
- Final root orientation error: 0.253
- Final body position error: 0.052
- Final body orientation error: 0.647
- Final joint position error: 1.599
- Final joint velocity error: 11.329

The continuation improved mean reward, episode length, body orientation tracking,
joint position tracking, and joint velocity tracking relative to `model_999.pt`.
The root position and orientation errors did not improve, so the final checkpoint
is not uniformly better across every tracking metric.

## Continuation checkpoint comparison

| Checkpoint | Observation |
| --- | --- |
| `model_2000.pt` | The robot follows the green reference more closely than `model_2998.pt`, especially in body orientation and motion timing. |
| `model_2998.pt` | The motion is good overall, but the robot does not overlap the green reference as closely as `model_2000.pt`. |

The visual comparison agrees with the metrics. At iteration 2000, body orientation,
joint velocity, body linear velocity, and body angular velocity errors were lower,
and mean episode length was higher. At iteration 2998, total reward was higher and
action-rate, joint-limit, and self-collision penalties were smaller, but visual
tracking was worse. Therefore, `model_2000.pt` is currently the preferred tracking
checkpoint, while `model_2998.pt` is retained as the smoother, lower-penalty final
checkpoint. A larger checkpoint number does not necessarily mean better reference
tracking because PPO optimizes the weighted sum of all reward terms.


## Model 2998 Sim2Sim

### ONNX artifacts

Source checkpoint:

`logs/rsl_rl/l0_v2_tracking/2026-09-20_15-24-07_liedown_continue_2k/model_2998.pt`

Export directory:

`logs/rsl_rl/l0_v2_tracking/2026-09-20_15-24-07_liedown_continue_2k/sim2sim_model2998`

SHA256:

- `policy.onnx`: `1215a498cd65cf58bbf381afde971d7400d8fbafc0b784682cfed46a6d333430`
- `motion.onnx`: `4f6af18b63b1caee93a4973d63bd8cae28db450cfb17292674b0b80676e438de`

Reference motion:

`src/assets/motions/l0_v2/l0_LieDown_2_tracking.npz`


### First no-randomization run

Command settings:

- Checkpoint: `model_2998.pt`
- Sim2real randomization: disabled
- Target rate limit: disabled
- Duration: 5.14 s
- Reference ghost: enabled

Runtime result:

- The simulation reached the final lying pose.
- The physical robot and reference ghost did not fully overlap at the final pose.
- No obvious simulation explosion was observed.
- The interactive viewer reported `GLXBadContext` while destroying the GLX context after the run.
- This appears to be a native viewer cleanup issue rather than a policy or ONNX inference failure.
- A headless video run is required to inspect the complete motion.


### No-randomization comparison

Two Model 2998 sim2sim videos were evaluated:

1. Sim2real randomization disabled, target rate limit disabled.
2. Sim2real randomization disabled, target rate limit enabled.

Results:

- Both sim2sim runs were visually similar to the Model 2998 `play.py` result.
- The ONNX policy reproduced the original checkpoint behavior successfully.
- No significant additional tracking degradation was observed in the independent sim2sim execution path.
- Enabling the target position rate limit did not produce an obvious visual difference for this motion.
- The remaining mismatch with the reference ghost is therefore mainly inherited from the trained policy, rather than introduced by ONNX export or sim2sim.


### Randomized sim2sim evaluation

| Seed | Result | Notes |
|---:|---|---|
| 0 | Success | Completed the LieDown motion |
| 1 | Success | Completed the LieDown motion |
| 2 | Success | Completed the LieDown motion |
| 3 | Fail | 直接向前倒下了 |
| 4 | Fail | 蹲下时向前倒下 |

- Success rate: `3 / 5 = 60%`
- Failure rate: `2 / 5 = 40%`
- The policy reproduced the motion reliably without randomization, but was not consistently robust to the sim2real randomization profile.

### Initial analysis of randomized failures

- Seeds 0, 1 and 2 succeeded.
- Seeds 3 and 4 failed.
- Success rate: `3 / 5 = 60%`.
- Seed 3 fell directly forward.
- Seed 4 fell forward during the crouching phase.

The clearest shared difference was actuator delay:

- Successful seeds: delays 0, 3 and 2.
- Failed seeds: delays 5 and 4.

Seed 3 also had the lowest foot friction (`0.385`), which may have
combined with the five-step actuator delay.

Seed 4 had a relatively high positive base COM Z offset (`+0.0476 m`),
which may have increased instability during crouching.

These observations show correlation rather than causation because each
seed changes multiple physical parameters simultaneously. The next test
disables initialization randomization for seeds 3 and 4 while preserving
their domain-randomization parameters.


### Initialization-randomization ablation

Seed 3:

- Original result: failed immediately by falling forward.
- Initialization randomization disabled: still failed immediately.
- Conclusion: the failure is primarily caused by the sampled domain
  parameters rather than the randomized initial state.
- Main suspects: five-step actuator delay and low foot friction (`0.385`).

Seed 4:

- Original result: fell forward during the crouching phase.
- Initialization randomization disabled: succeeded.
- Conclusion: Seed 4's domain parameters were survivable without the
  randomized initial condition. The original failure was caused by the
  initial perturbation or its interaction with the four-step delay and
  elevated base COM.


### Seed 3 target-rate-limit ablation

Seed 3 was evaluated with:

- Sim2real domain randomization enabled.
- Initialization randomization disabled.
- Target position rate limit disabled.

The robot still fell forward immediately in the same way as the
previous Seed 3 tests.

This excludes initialization randomization and target position rate
limiting as necessary causes of the Seed 3 failure. The remaining cause
is within the sampled dynamics parameters or their interaction.

The leading suspects are:

- Five simulation-step actuator delay, approximately 25 ms.
- Low foot friction of `0.385`.
- Their combined effect on forward balance.
