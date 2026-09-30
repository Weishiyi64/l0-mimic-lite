# Stage 2.5: held lower-body stance with mixed upper-body tracking

Experiment: `20260928_stage25_stance_upper_1k`.

These source inputs were synchronized from the K0504 training snapshot. The
runtime changes are now in `mimic_lite/tasks/command.py` and
`mimic_lite/tasks/rewards/stance.py`; the original nominal PD settings are
already present in `mimic_lite/assets/l0_v2.py`. Checkpoints, generated motion
data and logs remain outside Git.

To reconstruct the run on K0504 from a clean checkout at
`/data/home/zsj/l0_mimic-lite`, install this directory into the ignored
experiment `inputs` directory. The scripts expect that layout:

```bash
REPO=/data/home/zsj/l0_mimic-lite
EXP="$REPO/projects/mimic-lite/experiments/20260928_stage25_stance_upper_1k"
mkdir -p "$EXP/inputs" "$EXP/source_inputs"
cp -a "$REPO/projects/mimic-lite/scripts/stage25/." "$EXP/inputs/"
cp /data/home/zsj/stage3_blender_k16190jj_20260917/source_inputs/k16190jj_checkpoint_10000.pt \
  "$EXP/source_inputs/k16190jj_checkpoint_10000.pt"
sha256sum "$EXP/source_inputs/k16190jj_checkpoint_10000.pt"
# Expected: b85469dba25d4fe66489f4dbda547d284fa18fb2a8ec3a67e3b30ca6423a7dca
python "$EXP/inputs/build_data.py" \
  --model "$REPO/projects/mimic-lite/mimic_lite/assets/l0_v2/xmls/l0_v2.xml" \
  --source /data/home/zsj/stage3_blender_k16190jj_20260917/source_inputs/blender \
  --output "$EXP/stance_data"
bash "$EXP/inputs/pipeline.sh"
```

`finetune.yaml` is the resolved configuration from the completed run;
`prepare_runtime.py` regenerates it from the source checkpoint before training.

- Initialize from original-PD Stage 2 `k16190jj/checkpoint_10000.pt`.
- Original PD: ankles damping ratio 3.0, other joints 2.5, natural frequency 5 Hz.
- Transfer weights, reset optimizers and update count, freeze normalization.
- 1,000 PPO updates; checkpoints at 250/500/750/1000; GPUs 6/7, 8192 environments per rank.
- At each episode reset, independently sample upper tracking mode: 50% original smooth random targets; 50% recorded Blender upper-body motion. This is a probability per episode, not an exact per-step quota. Mode is held until that environment resets.
- Both upper modes use a held lower-body reference. Pick one of five knee-flexion bins (0/15/30/45/60 degrees); use IK-corrected hips/ankles/root so feet retain their standing positions and orientations. All 12 lower joints remain policy controlled.
- 225 reference clips: 45 Blender motions × 5 poses. Final data directory is `stance_data`; `data` is an unused early prototype.
- Lower-body velocity cost weight 0.2; lower raw motor target rate cost weight 0.01; existing foot slip cost enabled at 0.5. Other rewards use final Stage 2 weights.
- Training retains dynamics, reset, observation and action-path randomization. Nominal reference is held; actual reset state may include the inherited reset noise.

`test_mixed_upper.py` exercises the actual command methods: sampling ratio, mode persistence, partial resets, position and velocity selection, lower-reference preservation and probability endpoints. Runtime checks additionally record per-rank counts and held-reference differences.

Remote root: `/data/home/zsj/l0-mimic-lite-20260928_stage25_stance_upper_1k`.
Experiment logs: `projects/mimic-lite/experiments/20260928_stage25_stance_upper_1k/records/`.

Required launch gates: CPU contracts → 16 environments/rank × 2 updates → 8192 environments/rank × 2 updates → 1,000 update run. The pipeline stops if a gate fails. The completed 1,000-update checkpoint reduced lower-joint movement in paired simulation, but increased lower stance bias and upper tracking error; it should not replace the original Stage 2 checkpoint without further validation.
