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