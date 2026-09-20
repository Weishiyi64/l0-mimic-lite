# Stage3 Blender / CoM experiment snapshot — 2026-09-17

This archive preserves the code actually used for the completed Stage3 experiments.
It does not change the current Stage1/Stage2 recipes or register rewards in ordinary training.

## Contents

- `stage3_com_refaware_20260917/`: reference-aware CoM reward, batched reference FK,
  training/evaluation launchers, resolved configurations, verification records and averaged results.
- `stage3_com_ablation_20260917/`: previous weight-2/weight-0 control workflow and diagnostic dependencies.
- `source_overlay/`: differences between the actual remote training source and Git base
  `f103662`. This includes the symmetric swing-height reward, its independent Stage2 recipe,
  Stage3 rollout-normalization freeze, and diagnostic changes.
- `source_manifest.json`: LF-normalized SHA256 for the downloaded cfg/tasks/learning/scripts/tests
  source files (deployment export artifacts excluded). This is a scoped source manifest, not a
  complete repository hash.

## Reproduction and isolation

The remote source predates the local symmetry-loss additions. Its PPO/observation/config files
are archived verbatim as an overlay, **not merged into the live implementation**. In particular,
applying this overlay directly to the current working tree would remove symmetry-loss support.
To reconstruct the experiment source, use a separate checkout of `f103662` and apply the overlay
there, preserving the live repository. Existing untracked local research/launcher files are not
part of this snapshot.

The validated runtime is `l0-mimic-lite-mjlab:2.3.2` on K0504 under user `zsj`.
Launchers retain the original `/data/home/zsj/...` host paths and `/experiment`, `/prior`,
`/blender`, `/stage3-source` container mounts. Review those paths before reuse on another host.
Restore the two archived experiment directories at their matching host paths. The source repo,
robot assets, motion/warp caches and original Stage3 source-input directory are external inputs;
this is an execution archive, not a self-contained one-command installer.
Do not rerun the one-off `build_helpers.py` generator over the validated helpers: the archived
runtime helpers include subsequent fixes. Existing output directories deliberately prevent
accidental duplicate training. Use fresh output locations for a new experiment.

Required Stage2 initialization: `k16190jj/checkpoint_10000.pt`, SHA256
`b85469dba25d4fe66489f4dbda547d284fa18fb2a8ec3a67e3b30ca6423a7dca`.
Model checkpoints, Blender data, ONNX files, caches, videos and credentials are not committed.
Evaluation scripts also require the historical control checkpoints/results listed in their paths.

## Validation and result interpretation

All three branches completed 500 updates, with 250/500 checkpoints evaluated on 45 Blender
motions, five trials each (1,350 new rollouts). Archived records cover the three smoke tests,
finite training/checkpoint checks, frozen normalization, initialization equality and isolation.
The FK test covered 135 reference poses against MuJoCo, maximum CoM difference approximately
2.15e-7 m. These are records from the original remote runs, not newly rerun training after archival.

`average_report.md` reports motion-macro averages and a fixed high-dynamic subgroup consisting
of two huanhu clips and kick_ball. Only kick_ball has reference single support in that subgroup.
The five 500-update comparisons are control2, control0, com05, matched and refaware; they are not
the earlier five-model Stage2/Stage3 comparison. Refaware improves overall swing contact and
support correctness but does not dominate high-dynamic tracking. One training seed is insufficient
to claim significance. No global-root position error is used in the delivered average report.

Windows portability: the original `stage3_com_ablation_20260917/inputs/com2.yaml`
is stored as `inputs/control2.yaml` because COM2 is a Windows reserved device name.
On Linux restore it to `inputs/com2.yaml` before running the archived launchers.

Two source-overlay files have trailing whitespace removed for Git hygiene. Their original
LF hashes remain in `sha256_lf`; `archive_sha256_lf` records the whitespace-cleaned copy.
