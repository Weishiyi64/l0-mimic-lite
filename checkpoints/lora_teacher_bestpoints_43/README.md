# L0 LoRA frozen teacher bestpoints (43 actions)

This directory is the local, canonical teacher catalog for the 43-action LoRA
training set. Every `bestpoints/*_teacher_bestpoint.pt` file is a complete,
successful single-action policy checkpoint.

These checkpoints are **teacher-only**:

- never initialize the LoRA student from a teacher bestpoint;
- initialize every student with
  `checkpoints/base_o47xcbco/checkpoint_10000.pt` using `transfer`;
- freeze the teacher and supervise the student's Gaussian action mean;
- use distillation weight `1.0` at update 0 and linearly decay it to zero over
  the first 1000 optimizer updates;
- train the seven rank-16 LoRA adapters, configured bias/LayerNorm deltas and
  actor standard deviation; keep the seven Base Linear weights frozen.

Files:

- `bestpoints/L0_<action>_teacher_bestpoint.pt`: normalized teacher filenames;
- `manifest.json`: action IDs, category, source path, hashes, actor ABI and role;
- `action_id_map.json`: stable lexicographic action-ID mapping for later adapter
  bank work;
- `SHA256SUMS`: integrity verification for all 43 copied checkpoints.

Verify the catalog from this directory with:

```bash
sha256sum -c SHA256SUMS
```

`L0_excited_1` training uses the repository's canonical original model
`l0_v5_description/mjcf/l0.xml` (SHA256
`9f2149a6cef9b714bef53ae8765d6fa2fa663cae6478294d3916dd8366ec0c0f`).
Its requested source NPZ was certified against the earlier 113-degree knee
limit model. The prepared training copy changes only its model certification to
the current XML after proving identical FK and zero added limit violation; the
motion arrays are unchanged. See:

`projects/mimic-lite/experiments/20261023_lora_single_motion_pilot/L0_excited_1/inputs/current_model/recertification_summary.json`

The repository ignores `checkpoints/`, so these large local assets are not in
Git history. `manifest.json` retains their original paths and SHA256 hashes.
