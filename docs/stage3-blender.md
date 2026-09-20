# Stage3 Blender full-body fine-tuning

Use `projects/mimic-lite/cfg/stage3_blender.yaml` with the canonical train/eval
entry points. This standalone recipe preserves the completed 500-update
reference-aware experiment settings without changing Stage1/Stage2 defaults.
It follows all 21 reference joints, disables PACE/STAR, freezes rollout VecNorm,
and keeps symmetric swing-height reward weight 4.0 and swing-contact weight 2.0.
Reference mirroring is disabled in this Stage3 recipe, as in the evaluated runs;
the preceding Stage2 mirror augmentation is unchanged.

The optional corrected Stage2 recipe is
`exp=ppo/pace_star_roa_mirror_heighttracking`: it inherits the existing mirror
curriculum and selects symmetric foot-height tracking plus contact weight 2.0.
The original Stage2 recipes retain their old rewards and weights.

Set paths to a local Blender motion collection and a compatible Stage2 checkpoint:

```bash
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 MIMIC_LITE_LOCAL_ASSETS_ONLY=1
export L0_BLENDER_MOTIONS=/absolute/path/to/blender
export L0_STAGE2_CHECKPOINT=/absolute/path/to/checkpoint_10000.pt
export L0_EXPERIMENT_ROOT=/absolute/path/to/projects/mimic-lite/experiments
nvidia-smi
python projects/mimic-lite/scripts/train.py --config-name stage3_blender
```

The motion collection has the same layout as other local motion datasets (including
its `motions/` directory). Use an idle GPU; expose the chosen device through the
container or `CUDA_VISIBLE_DEVICES`. The validated initialization was the corrected
Stage2 `k16190jj/checkpoint_10000.pt` (SHA256
`b85469dba25d4fe66489f4dbda547d284fa18fb2a8ec3a67e3b30ca6423a7dca`).
Checkpoints and datasets are external inputs, not Git content.

For the standard short training check, append:

```bash
task.num_envs=16 total_iters=2 checkpoint_interval=2 wandb.mode=disabled
```

Evaluate an actual Stage3 checkpoint through the existing entry point:

```bash
python projects/mimic-lite/scripts/eval.py --config-name stage3_blender \
  checkpoint_path=/absolute/path/to/stage3_checkpoint.pt \
  task.num_envs=256 +eval_steps=1000 +eval_output=/absolute/path/to/rollout.pt
```

This is a fixed-step rollout, not the previous 45-motion/five-trial diagnostic
aggregation. Keep detailed run records and aggregate reports in the experiment
output directory or research notes.

## Reward variants

The default `mimic_lite.reference_compatible_polygon_com_exp` uses the reference
full-body CoM and each environment's randomized body masses/inertial positions.
On reference single support, actual contact must be on the same foot. The
positive reward in [0, 1] is
`exp(-max(actual_distance - reference_distance - tolerance, 0)^2 / sigma^2)`.
Defaults are sigma 0.08 m, tolerance 0.01 m, weight 2.0. This constrains excess
distance outside the support polygon, not CoM displacement direction or dynamic
balance. Double contact, flight and wrong-side support receive zero on active frames.

For the same-side-only control, append:

```bash
task.reward.loco.single_support_com._target_=mimic_lite.matched_polygon_com_exp
```

For the original reward at weight 0.5, append:

```bash
task.reward.loco.single_support_com._target_=mimic_lite.single_support_polygon_com_exp stage3_com_weight=0.5
```

`stage3_com_weight` updates both the reward and its weight schedule. Values 2.0
and 0.0 give the original-constraint and disabled-constraint controls. The entropy
schedule still ends at update 1000 while training stops at 500, matching the
experiment. Do not silently shorten that schedule when changing the stop point.

`algo.freeze_rollout_vecnorm` is a new default-off PPO option. Existing symmetry
loss support, PACE normalization semantics and legacy ROA flags remain unchanged.

Focused regression checks (in the existing MJLab environment):

```bash
PYTHONPATH=.:projects/mimic-lite python -m unittest discover -s projects/mimic-lite/tests -p 'test_stage3_reference_com.py'
PYTHONPATH=.:projects/mimic-lite python -m unittest discover -s projects/mimic-lite/tests -p 'test_swing_height_tracking.py'
PYTHONPATH=.:projects/mimic-lite python -c 'import active_adaptation as aa; aa.set_backend("mjlab"); import unittest; unittest.main(module=None)' discover -s projects/mimic-lite/tests -p 'test_symmetry_loss.py'
```
