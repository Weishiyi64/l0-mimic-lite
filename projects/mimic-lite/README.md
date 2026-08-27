# MimicLite

## Setup

Clone the `active-adaptation` repository and the MimicLite project:

```bash
git clone -b dev/hdmi https://github.com/Agent-3154/active-adaptation.git
cd active-adaptation
git clone https://github.com/EGalahad/mimic-lite projects/mimic-lite
```

Setup uv venv directories and install dependencies:

```bash
mkdir -p venv/mjlab
cp projects/mimic-lite/pyproject-mjlab.toml venv/mjlab/pyproject.toml

mkdir -p venv/isaaclab
cp projects/mimic-lite/pyproject-isaaclab.toml venv/isaaclab/pyproject.toml
```

The repository should now look like this:

```text
active-adaptation/
├── venv/
│   ├── mjlab/
│   │   └── pyproject.toml
│   └── isaaclab/
│       └── pyproject.toml
├── active_adaptation/
├── projects/
│   └── mimic-lite/
└─ scripts/
```

Refresh project discovery:

```bash
uv --project venv/mjlab run aa-discover-projects
```

This command generates the project registry at `.cache/projects.json`. Open that file and make sure both MimicLite entries are enabled:

Set up environment variables:

```bash
export WANDB_API_KEY=<your_wandb_api_key>
export HF_TOKEN=<your_huggingface_token>
```

Training motion datasets are available in the [any4hdmi Hugging Face collection](https://huggingface.co/collections/elijahgalahad/any4hdmi). Dataset conversion and validation tools are maintained in [`EGalahad/any4hdmi`](https://github.com/EGalahad/any4hdmi).

## Released Checkpoints

The released checkpoint set contains three PPO policies trained for 4,000 iterations. Wall-clock times are reported on RTX 4090 GPUs.

| Policy | Actor hidden dimensions | Parallel environments | Checkpoint | Wall-clock time |
| --- | --- | ---: | --- | ---: |
| MimicLite-Huge | `[1024, 1024, 1024]` | `32 × 8192` | [`xua2csee`](https://wandb.ai/elijahgalahad/mimic_lite/runs/xua2csee) | 3 h 30 min |
| MimicLite-Base | `[256, 256, 256]` | `8 × 8192` | [`iij0q0b5`](https://wandb.ai/elijahgalahad/mimic_lite/runs/iij0q0b5) | 2 h 57 min |
| MimicLite-Small | `[128, 128, 128]` | `4 × 8192` | [`zb9e19ih`](https://wandb.ai/elijahgalahad/mimic_lite/runs/zb9e19ih) | 3 h 00 min |

Training-time sources: Huge [`55ie49o5`](https://wandb.ai/elijahgalahad/mimic_lite/runs/55ie49o5), Base [`07k900hl`](https://wandb.ai/elijahgalahad/mimic_lite/runs/07k900hl), and Small [`akq50h1n`](https://wandb.ai/elijahgalahad/mimic_lite/runs/akq50h1n).

## Train

Run single-stage PPO:

```bash
bash scripts/launch_ddp.sh 0,1,2,3,4,5,6,7 projects/mimic-lite/scripts/train.py venv/mjlab \
  task=tracking-base task/motion=g1/mixture +exp=ppo/train backend=mjlab
```

The recommended PPO defaults use the deployable encoder-decoder student,
Muon, BF16/DDP, 5 epochs x 8 minibatches, joint actor gradient clipping at 4,
and entropy `0.008 -> 0.002` from iteration 500 to 3500. Rollout and training
module compilation are disabled: the RP1 factorial ablation found that both
compiled branches learned worse tracking curves, while joint clipping without
compile matched the PPO-ROA teacher.

Select the actor observation mode through the module config:

- Default direct student: `+exp=ppo/train`; the encoder consumes `policy` and
  `command`, without privileged actor observations.
- Privileged teacher diagnostic: add `algo/ppo/module=roa_teacher`; the encoder
  consumes `priv` while the actor also consumes `policy`.
- Original single-MLP actor: add an ordinary module such as
  `algo/ppo/module=large`; it consumes `actor_in_keys` directly.

Keep `algo.compile=false`, `algo.compile_rollout=false`, and
`algo.compile_train_modules=false` unless compilation is revalidated with a
new controlled training ablation. BF16 and DDP were separately cleared and
should remain enabled.

### L0 Stage-II PACE/STAR workflow

Stage II remains **experimental and is not approved for deployment**. The first
direct 5,000-update run used five PPO epochs, a shared `1e-7` learning rate,
`clip_param=0.2`, and STAR from update zero. It drifted to KL `0.08`, reached a
`98.3%` body-orientation termination rate, and regressed hand, head, body, and
root tracking. Do not use that run as the current Stage-II result.

The later v2 experiment used the conservative optimizer now in
`ppo/pace_star`, but its actual lineage was not a direct Stage-I-to-STAR run:

```text
Stage-I (10,000 updates)
  -> five-trial, 10-second-clip stratification
  -> PACE-only warm-up (500 updates; checkpoints every 100)
  -> fixed-panel checkpoint selection (selected update 200)
  -> PACE+STAR activation and DDP smoke checks
  -> two-GPU PACE+STAR production (5,000 updates)
  -> retention and difficult-panel evaluation
```

PACE-only is a model-selection stage, not a requirement to use its final
checkpoint. In the historical panel, checkpoints 100/200/300/400/500 obtained
14/16/14/15/12 successes respectively; checkpoint 200 was selected as the best
observed acquisition/retention trade-off. The production run resumed its actor,
critic, optimizers, Stage-I reference actor, PACE EMA/consolidation weight,
difficulty scores, and update position before enabling STAR.

#### Historical v2 manifest

Use these values to identify the existing result. Paths are not provenance;
verify the hashes before comparing or resuming artifacts.

| Item | Historical value |
| --- | --- |
| Git commit | `d0baeee60e60dc42a6106e1b801bf74f5f4360af` |
| Container image | `l0-mimic-lite-mjlab:2.3.2` |
| Container image ID | `sha256:75b9c4e15ce15bd76db49dd61727c206472a4350c3f7767a2ec7c4749f4e1b11` |
| Stage-I checkpoint SHA256 | `f93db1fba597cb9b71b4161bf5fec65364636df85c0321152b379b8ad70b5beb` |
| Strict role-map SHA256 | `f57a14fb89fc255180263d18253d32b0cd81a20c27fa33745a531b2bd91dc8a8` |
| Selected PACE checkpoint-200 SHA256 | `cf8a53ca807f663bcd49f109b183cf674708269bc91df0ccc70af710c6a483da` |
| Final PACE+STAR checkpoint-5000 SHA256 | `83f0bf481b8b791ebc4e54ec2758926508c93d131652a8757540966cd335f0bb` |
| PACE warm-up offline run | `1arvttav` |
| PACE+STAR production offline run | `3wv7m2ts` |
| Role-map statistics | format 2, 50 Hz, 500-step clips, 5 trials, scale `1.0` |
| Production parallelism | 2 ranks, 4,096 environments/rank, 8,192 global |

The historical role map and checkpoints are external artifacts; they are not
stored in Git. Archive them in immutable storage together with the dataset
manifest before relying on the hashes above.

Run every command below from the `active-adaptation` repository root. The
commands use the `venv/mjlab` uv project created in [Setup](#setup).

#### Current committed Stage-II configuration

The commands below load `cfg/exp/ppo/pace_star.yaml`. Its important values at
the manifest commit are:

| Group | Value |
| --- | --- |
| Rollout/update | `train_every=24`, 2 PPO epochs, 4 minibatches |
| Optimizer | Muon; actor LR `1e-5`, critic LR `3e-4` |
| Adaptive actor LR | desired KL `0.01`, range `1e-7` to `3e-5`, early-stop multiplier `2.0` |
| PPO | clip `0.1`, max grad norm `1.0`, gamma `0.99`, lambda `0.95` |
| Precision/entropy | AMP disabled; entropy fixed at `0.005` |
| PACE | base `0.3`, gain `5.0`, target acquisition ratio `0.6`, EMA beta `0.99`, frozen VecNorm |
| STAR | disabled by default; `star_start_update=0`; top-k ratio `0.10`, resample ratio `0.10` when enabled |

The consolidation error sums squared error over all 29 action dimensions and
then averages over valid consolidation samples, matching the reduction order
in PACE Eq. (15). The current STAR resample ratio is an experimental `10%` of
each acquisition minibatch; PACE+STAR Eq. (28) specifies `25%`. Keep this
difference explicit in comparisons and treat a switch to `0.25` as an ablation,
not as a silent cleanup of the historical v2 recipe.

`star_start_update` lets a single Stage-I-to-Stage-II run keep STAR inactive
for an initial PACE window. The historical v2 recipe still used a separate
PACE-only job plus an explicit `algo.star_enabled=false` override; do not
treat a delayed-start run as the same lineage.

#### Checkpoint load modes

`checkpoint_load_mode` is now required when a checkpoint is loaded:

| Mode | Default in | Restores |
| --- | --- | --- |
| `transfer` | Stage-I to Stage-II warm-up | actor, critic, and VecNorm only |
| `resume` | `cfg/train.yaml` | full training state, including optimizer and PACE |
| `eval` | `eval`, `play`, and `stratify_l0` | policy weights without optimizer or PACE |

Missing `policy` fails immediately. A fresh Stage-I checkpoint must be loaded
into Stage II with `checkpoint_load_mode=transfer`. Otherwise the Stage-I
optimizer overwrites the conservative Stage-II actor learning rate. PACE-to-STAR
activation is a `resume`.

#### L0 hybrid upper-body privileged residuals

`tracking-base-l0` now adds four privileged residuals for
`left_elbow_roll_link`, `right_elbow_roll_link`, and `neck_roll_link`. Motion
npz files do not store those bodies; the targets are forward-kinematic from
the existing hybrid arm and neck joints. PPO-ROA's teacher encoder is additive:
`policy + command + priv`. Command is no longer dropped when
`teacher_use_priv=true`, because it carries the future joint targets used by
the L0 upper-body curriculum.

Root-position reward on the shared tracking task now uses `body_pos_exp`
instead of a 200-step windowed XY displacement. The L0 Stage-II root-position
curriculum gate can be disabled by setting
`root_position_score_threshold=null`.

#### Alternative Stage-I / Stage-II recipes

These are committed configs, not replacements for the historical v2 recipe:

| Recipe | Stage I | Stratify | Stage II |
| --- | --- | --- | --- |
| Historical student | `+exp=ppo/train` | `stratify_l0` | `+exp=ppo/pace_star` |
| Single-MLP huge | `+exp=ppo/train_huge` | `--config-name stratify_l0_huge` | `+exp=ppo/pace_star_huge` |
| PPO-ROA student | `+exp=ppo_roa/train` (`total_iters=8500`) | convert, then `--config-name stratify_l0_roa` | `+exp=ppo/pace_star_roa` |

A three-stage PPO-ROA checkpoint cannot be loaded directly into
`mimic_lite_ppo`. Convert the student first:

```bash
uv --project venv/mjlab run python \
  projects/mimic-lite/scripts/convert_roa_student_checkpoint.py \
  src_checkpoint=/absolute/path/to/roa_student.pt \
  output_path=/absolute/path/to/roa_student_mimic_lite.pt
```

The converter remaps `encoder_student` / `actor_student` onto
`algo/ppo/module=ppo_roa_student` and writes a transfer checkpoint without
optimizer or PACE state.

#### 1. Train Stage I

The historical Stage-I run used these Hydra overrides:

```bash
uv --project venv/mjlab run python projects/mimic-lite/scripts/train.py \
  task=tracking-base-l0 \
  task/motion=l0/filtered_v1 \
  +exp=ppo/train \
  backend=mjlab \
  total_iters=10000 \
  wandb.mode=offline
```

Record the final runtime upper-body `position_scale` from the curriculum log.
The historical value was `1.0`. The current checkpoint schema does not store
that runtime value; `task.command.position_scale_start` is only the configured
initial value and must not be substituted for the final scale.

When starting Stage II from a newly trained Stage-I checkpoint, load it as
`transfer`. The archived historical Stage-I checkpoint had no optimizer state
and therefore happened to behave like a transfer checkpoint.

#### 2. Generate the strict role map

The stratifier partitions each reference motion along its time axis into
10-second clips (500 steps at 50 Hz). This is temporal reference-motion
segmentation, not decomposition of the 29-dimensional robot action. Each clip
starts at its own first frame, is evaluated five times, and is mastered when its
completion rate is at least `0.8`.

```bash
STAGE1_CKPT=/absolute/path/to/stage1_checkpoint_10000.pt
ROLE_MAP=/absolute/path/to/motion_roles_stage1_strict.json

uv --project venv/mjlab run python \
  projects/mimic-lite/scripts/stratify_l0_motions.py \
  task=tracking-pace-star-l0 \
  task/motion=l0/filtered_v1 \
  backend=mjlab \
  checkpoint_path="$STAGE1_CKPT" \
  checkpoint_load_mode=eval \
  stage1_upper_position_scale=1.0 \
  motion_role_output="$ROLE_MAP" \
  stratify_trials=5 \
  task.num_envs=256
```

Before training, verify format version 2, non-empty mastered and challenging
sets, `target_fps=50`, `clip_steps=500`, five attempts for every clip, complete
coverage without gaps/overlaps, and finite metrics. Also record both SHA256
values:

```bash
sha256sum "$STAGE1_CKPT" "$ROLE_MAP"
```

The current role-map payload records a checkpoint path but not its content
hash. Until checkpoint provenance is added to the schema, compare the hashes
out of band and reject a mismatched pair manually.

#### 3. Run the PACE-only warm-up

Use one full 8,192-environment rollout rank, disable STAR explicitly, save every
100 updates, and keep local JSONL/TensorBoard/W&B-offline records.

```bash
uv --project venv/mjlab run python projects/mimic-lite/scripts/train.py \
  task=tracking-pace-star-l0 \
  task/motion=l0/filtered_v1 \
  +exp=ppo/pace_star \
  backend=mjlab \
  checkpoint_path="$STAGE1_CKPT" \
  checkpoint_load_mode=transfer \
  task.command.motion_role_path="$ROLE_MAP" \
  task.command.stage2_upper_position_scale=1.0 \
  algo.star_enabled=false \
  total_iters=500 \
  task.num_envs=8192 \
  checkpoint_interval=100 \
  upload_interval=100 \
  wandb.mode=offline
```

Evaluate checkpoints 100, 200, 300, 400, and 500 on the same fixed panel and a
larger Stage-I-mastered retention set. Selection must require finite metrics,
retention within an explicit tolerance, and at least one challenging-clip
improvement. Do not automatically select checkpoint 200 in a new run; it was
the historical winner, not a universal hyperparameter. Save a machine-readable
selection receipt containing panel IDs, trial count, seed, per-clip results,
selected checkpoint SHA256, Stage-I SHA256, role-map SHA256, Git commit, and
container image ID.

#### 4. Activate STAR and run smoke checks

Set `PACE_CKPT` to the gate-selected warm-up checkpoint. This transition is a
resume: its optimizer, frozen Stage-I reference actor, PACE state, difficulty
scores, and iteration must be restored.

```bash
PACE_CKPT=/absolute/path/to/gate_selected_pace_checkpoint.pt

# Single-rank activation smoke.
uv --project venv/mjlab run python projects/mimic-lite/scripts/train.py \
  task=tracking-pace-star-l0 task/motion=l0/filtered_v1 \
  +exp=ppo/pace_star backend=mjlab \
  checkpoint_path="$PACE_CKPT" \
  checkpoint_load_mode=resume \
  task.command.motion_role_path="$ROLE_MAP" \
  task.command.stage2_upper_position_scale=1.0 \
  algo.star_enabled=true total_iters=50 task.num_envs=8192 \
  checkpoint_interval=50 upload_interval=50 wandb.mode=disabled
```

Require finite metrics, non-zero `star/selected_pairs`, non-zero
`star/selected_fragments`, a non-empty STAR transition pool, acceptable KL and
clamp ratios, and no checkpoint-load warnings. Then run a two-rank integration
smoke with the same global rollout size:

```bash
MASTER_PORT=29500  # choose an unused port
uv --project venv/mjlab run python -m torch.distributed.run \
  --nproc_per_node=2 --master_port="$MASTER_PORT" \
  projects/mimic-lite/scripts/train.py \
  task=tracking-pace-star-l0 task/motion=l0/filtered_v1 \
  +exp=ppo/pace_star backend=mjlab \
  checkpoint_path="$PACE_CKPT" \
  checkpoint_load_mode=resume \
  task.command.motion_role_path="$ROLE_MAP" \
  task.command.stage2_upper_position_scale=1.0 \
  algo.star_enabled=true total_iters=2 task.num_envs=4096 \
  checkpoint_interval=2 upload_interval=2 wandb.mode=disabled
```

#### 5. Run two-GPU PACE+STAR production

Check GPU occupancy immediately before launch and keep 4,096 environments per
rank so that two ranks preserve the 8,192-environment global rollout batch.

```bash
sha256sum \
  projects/mimic-lite/mimic_lite_learning/ppo.py \
  projects/mimic-lite/mimic_lite/tasks/progressive_l0.py \
  "$ROLE_MAP" "$PACE_CKPT"

MASTER_PORT=29500  # choose an unused port
uv --project venv/mjlab run python -m torch.distributed.run \
  --nproc_per_node=2 --master_port="$MASTER_PORT" \
  projects/mimic-lite/scripts/train.py \
  task=tracking-pace-star-l0 task/motion=l0/filtered_v1 \
  +exp=ppo/pace_star backend=mjlab \
  checkpoint_path="$PACE_CKPT" \
  checkpoint_load_mode=resume \
  task.command.motion_role_path="$ROLE_MAP" \
  task.command.stage2_upper_position_scale=1.0 \
  algo.star_enabled=true \
  total_iters=5000 task.num_envs=4096 \
  checkpoint_interval=1000 upload_interval=1000 \
  wandb.mode=offline
```

The v2 production checkpoint resumed PACE update 200 and finished with
`last_iter=15197`, `num_updates=5200`, actor LR `3e-5`, and critic LR `3e-4`.
Those values describe the historical artifact; do not hard-code them as
acceptance targets for a new stochastic run.

#### 6. Evaluate retention and acquisition

Use the exact same trial count, clip definitions, seeds, termination settings,
and fixed panels for Stage I, selected PACE, and final PACE+STAR checkpoints.
Report at least:

- full Stage-I-mastered retention, not only the small gate panel;
- ordinary-difficulty retention;
- per-clip completion rate and termination counts;
- the number of improved, unchanged, and regressed clips;
- root/body/joint/hand/head tracking metrics;
- KL, clamp ratio, critic explained variance, PACE consolidation loss, and all
  STAR activation/pool metrics.

Video comparisons are supplementary and must not replace the metric audit.
The historical gate used a small panel and its selected checkpoint still listed
some regressed clips, so it does not establish zero forgetting over the full
Stage-I-mastered set.

#### Reproduction boundary and known correctness gaps

A clean clone of `d0baeee` contains the algorithm and unit tests, but not the
historical checkpoints, role map, dataset manifest, gate scripts, or receipts.
The current repository therefore supports algorithm-level reruns, not a
self-contained proof of the historical result. Before presenting a new run as
trusted or deployable, close these items:

Load-mode filtering is implemented (`transfer` drops optimizer/PACE state;
`resume` keeps it; missing `policy` fails immediately). The remaining gaps
are:

1. Version the checkpoint schema and save runtime curriculum metadata. Bind
   role maps, PACE checkpoints, and receipts to checkpoint/dataset SHA256.
2. Fix KL gating so a pre-step check can block an update and a fresh post-step
   forward records the actual maximum post-step minibatch KL.
3. Aggregate distributed difficulty observations as per-bin failure sums and
   counts before one global EMA update; averaging rank-local EMA values is not
   equivalent.
4. Distinguish complete training role maps from filtered diagnostic panels so
   a panel may be a subset or contain one role while still binding its parent
   role-map hash.
5. Replace the historical collection of one-off shell scripts with a small,
   versioned gate/receipt runner. Production must refuse to start unless the
   retention, STAR activation, DDP smoke, and provenance receipts pass.
6. Unify the full and gradient-accumulation PPO update semantics, or continue
   rejecting PACE with `grad_accum_steps != 1`.
7. Decide whether the target is historical-v2 reproduction (`10%` STAR
   resampling) or paper-faithful Eq. (28) (`25%` of the acquisition minibatch),
   and record that choice in the experiment receipt.

Run the committed regression tests before every smoke or production launch:

```bash
uv --project venv/mjlab run python -m unittest discover \
  -s projects/mimic-lite/tests -p 'test_*.py' -v
```

Each `motion_cfgs` entry controls partitioning and runtime storage independently:

- `shard: true` gives each distributed rank a disjoint, motion-aligned subset; it defaults to `false`.
- `full_motion: true` keeps the visible dataset resident in GPU memory, while `false` uses persistent window pools with asynchronous prefetching.

The default G1 mixture enables sharding only for the full SONIC dataset.

Play a PPO checkpoint:

```bash
uv --project venv/mjlab run projects/mimic-lite/scripts/play.py \
  task=tracking-base task/motion=g1/lafan \
  +exp=ppo/train algo/ppo/module=huge \
  task.num_envs=4 task.termination.root_pos_error.enabled=false \
  checkpoint_path=run:elijahgalahad/mimic_lite/xua2csee
```

## Troubleshooting

### IsaacLab Warp cache

If IsaacLab picks up Isaac Sim's bundled Warp instead of the venv-installed
`warp-lang`, clear the cached Omni Warp extensions and retry:

```bash
rm -rf venv/isaaclab/.venv/lib/python3.11/site-packages/isaacsim/extscache/omni.warp*
rm -rf venv/isaaclab/.venv/lib/python3.11/site-packages/isaacsim/kit/data/Kit/Isaac-Sim/5.1/exts/3/omni.warp*
```

### mjlab MuJoCo compatibility

If mjlab training fails with an error like `mujoco.mjtEnableBit.mjENBL_MULTICCD` missing while importing `mujoco_warp`, your environment likely resolved `mujoco>=3.8`. Pin `mujoco<3.8` and resync the environment:

```bash
uv --project venv/mjlab add 'mujoco<3.8'
uv --project venv/mjlab sync
```

## Citation

If you find MimicLite useful in your research, please cite:

```bibtex
@misc{mimiclite2026,
  author       = {{RoboParty Lab Team}},
  title        = {MimicLite: Efficient and Effective General Humanoid Motion Tracking},
  year         = {2026},
  howpublished = {\url{https://github.com/EGalahad/mimic-lite}},
  note         = {Technical report: \url{https://github.com/Roboparty/MimicLite/blob/main/mimic-lite.pdf}}
}
```
