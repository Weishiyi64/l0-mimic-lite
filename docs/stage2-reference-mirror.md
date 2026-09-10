# Stage-II original plus mirrored references

## SONIC-style recipe

Replace the existing experiment argument with:

```sh
+exp=ppo/pace_star_roa_jump_dynamics_curriculum_mirror
```

This inherits the current jump curriculum and enables paired references.
Policy symmetry / mirror loss stays off (`algo.sym_loss_coef=0`). Turn it on
later with an explicit positive coefficient if needed.
Keep the existing task, motion set, Stage-I transfer checkpoint and role map.
The original recipe remains available; an explicit `false` override disables
augmentation even with the new recipe.

[SONIC v3, Section 3.1](https://arxiv.org/html/2511.07820v3#S3.SS1)
describes original/mirrored motion pairs. We adopt that pairing for L0's
lower-body/root references and retain hybrid upper-body commands. Lazy storage,
family weights and independent PACE bins are L0 implementation choices, not
settings specified by SONIC. Iterations remain 10000: the reference count doubles,
not the rollout budget. Split held-out source motions before augmentation so
an original and its mirror cannot cross the train/test boundary.

## Switch

Append this override to the existing Stage-II training command:

```sh
task.command.reference_mirror_augmentation=true
```

The default is `false` in `projects/mimic-lite/cfg/task/tracking-pace-star-l0.yaml`.
Disabling the switch retains the original dataset object, motion IDs, sampling,
and PACE role validation. Stage I is unchanged.

## Dataset contract

For N source motions, enabling the switch exposes exactly 2N motion entries:

| Entries | ID | Reference |
| --- | --- | --- |
| Originals | `0 .. N-1` | Unmodified source reference |
| Mirrors | `N .. 2N-1` | Mirror of source ID `id-N` |

Each mirror has its own stable motion path label ending in `::mirror_xz`, length,
clip IDs, and PACE difficulty bins. Frame counts also double. A selected motion
keeps its identity throughout a rollout and failure rewind. There is no random
per-frame or per-reset reference-flip mask.

The pose storage is shared and mirrored values are computed on lookup, so the
implementation does not duplicate large NPZ files or the full GPU pose cache.
The mirror path is an index label, not a new file to open. The verifier exports
a manifest mapping every original ID/path to its mirrored ID/path.

The original dataset-family weights are retained. Each original/mirror pair
initially receives equal weight within its family; PACE can subsequently assign
different sampling probabilities to their independent difficulty bins. This
does not require half of every minibatch to be mirrored. Keeping the same total
training iterations does not double the number of optimization updates.

## Reference semantics

The world-XZ reflection swaps left/right names using the L0 asset mappings:

- Position and linear velocity: `(x,y,z) -> (x,-y,z)`.
- Quaternion, wxyz: `(w,x,y,z) -> (w,-x,y,-z)`.
- Angular velocity, an axial vector: `(wx,wy,wz) -> (-wx,wy,-wz)`.
- Joint position and velocity: asset-specified name permutation and signs.
- Left/right foot contact columns: swapped together with the reference.

The same dataset lookup serves reset state and past/current/future references.
The existing hybrid command still replaces upper-body targets with its random
arm/neck trajectories and computes their FK. Thus the effective augmentation is
the lower-body/root motion reference. Enabling this switch with
`use_motion_upper_body=true` is rejected. Policy input dimensions, joint order,
actions, rewards, and actuator settings are unchanged.

## PACE roles

A role map measured on the original N motions is first validated against that
original dataset. Its clips are then duplicated onto the mirrored IDs. The
mirrored clips inherit their source roles/rejection categories as initialization
labels; these labels are **not measured mirrored mastery**. The loader explicitly
logs `mirrored_roles=inherited_not_measured` and keeps independent difficulty
scores afterward.

An independently stratified 2N role map is also accepted and retains its measured
mirror-specific roles. Evaluation uses the dataset selected by this same explicit
switch; set it to `false` for the original-only comparison panel.

## Verification

Inside the configured training runtime, from the repository root:

```sh
python -m unittest discover -s projects/mimic-lite/tests -p test_mirrored_dataset.py -v
python projects/mimic-lite/scripts/verify_l0_reference_mirror.py \
  --config /path/to/stage2/runs/train/.hydra/config.yaml \
  --output-dir /path/to/validation
```

The CPU tests cover stable doubled IDs, original-value preservation, named joint
and velocity transforms, double-mirror identity, actual L0 MuJoCo lower-body FK,
contact/history alignment, sampling weights, rewind, role expansion, and the
live Stage-II switch/PACE index integration.

Before a production run, use an idle GPU for the canonical training smoke with
`task.num_envs=16 total_iters=2 wandb.mode=disabled` and the switch enabled. Record
the resolved configuration and finite checkpoint. Tracking improvement requires
a trained checkpoint and paired original/mirror evaluation; dataset validation
alone does not establish an improvement.
