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
