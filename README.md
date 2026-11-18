# AMP_mjlab — Luvbotic L0 AMP Locomotion

> **Current robot: L0 V5.** The sole L0 flat task is `l0_flat_amp`, matching `2026-10-27_16-03-45_v5_c2_strict_symmetric_condim3_turn`. It uses a structural C2 policy, symmetric XML and AMP, paired physical randomization, condim=3 and sliding friction 0.2–1.2. The rough task is retained.

[中文 README](README_zh.md)

AMP (Adversarial Motion Priors) humanoid **locomotion** training on **mjlab (MuJoCo)** + a
local **rsl_rl** fork, for the **Luvbotic L0** biped (**12 DoF, legs only**).

This project originated as an AMP port of LeggedLab_AMP (Isaac/PhysX). The retained flat recipe preserves the strict-symmetric C2 experiment, not the current Isaac workspace configuration. [`L0_V2_AMP_COMPARISON.md`](L0_V2_AMP_COMPARISON.md) records the historical V2 comparison.

> Deployment integration code: [ccrpRepo/wbc_fsm](https://github.com/ccrpRepo/wbc_fsm) (`MJAmp State`).

## What it is

- **Robot**: Luvbotic L0, 12 active leg DoFs (arms/neck welded in the MJCF, bodies kept for mass).
- **Task**: velocity-tracking locomotion, pure walk/run (no fall-recovery).
- **AMP**: a single actor-critic + an AMP discriminator (LSGAN, independent optimizer, gradient
  penalty). AMP observations are a 48-d joint + foot-anchor layout over 3 history frames (144-d).
- **Expert data**: LeggedLab `*.txt` motion clips (engine-independent numbers), loaded directly —
  no NPZ/CSV conversion step.
- **Extras**: optional structural C2 equivariant actor/invariant critic, symmetric observation normalization, penalty/command curriculum, domain
  randomization (mass / armature / gains / friction / push / action delay), ONNX export.

## Requirements

- Linux, NVIDIA GPU + driver
- Python 3.11
- conda

## Install

```bash
# 1. Create the env
conda create -n mjlab python=3.11 -y
conda activate mjlab

# 2. Install this project (pulls mjlab==1.2.0 and deps)
cd AMP_mjlab
python -m pip install -e .

# 3. Override mjlab's bundled rsl-rl with the local AMP fork
#    (a pip dependency-conflict warning about rsl-rl-lib is expected and can be ignored)
python -m pip install -e ./rsl_rl

# 4. Extra runtime deps not auto-pulled
python -m pip install scipy

# 5. Apply the mjlab observation-manager patch (adds history_ordering="time")
MJLAB_DIR=$(python -c "import mjlab, os; print(os.path.dirname(mjlab.__file__))")
cp mjlab_patch/mjlab/managers/observation_manager.py "$MJLAB_DIR/managers/observation_manager.py"
```

Notes:
- The checked environment uses `warp-lang==1.12.1`; mjlab's dependency has only a lower
  bound, so a fresh install may resolve a different version. For warp ≥ 1.13,
  `src/__init__.py` provides the `wp.context` compatibility alias.
- The rsl_rl fork is required: it carries the LeggedLab-parity AMP stack (`amp_ppo`,
  `AMPDiscriminator`, `amp_on_policy_runner`, `motion_loader`).

Environment checked for these runs: Python 3.11, mjlab 1.2.0, PyTorch 2.7.0+cu128,
MuJoCo 3.9.0, mujoco-warp 3.8.1, warp-lang 1.12.1, and tyro 1.0.13.

## Tasks and training

- `l0_flat_amp`: the only L0 flat task, matching the 2026-10-27 16:03 strict-symmetry run.
- `Luvbotic-L0-AMP-Rough`: unchanged rough task.

```bash
conda activate mjlab
./train.sh
# Equivalent:
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python scripts/train.py l0_flat_amp
```

All required settings are in the registered task: 4096 environments, seed 42, C2 [784,392,196], symmetric XML, paired physics randomization, invariant AMP discriminator/normalization, condim=3, friction 0.2–1.2, 24 rollout steps, 2M expert transitions and 100000 maximum iterations. AMP semantics remain `c2`, not `c2_amp_fixed`. The eight clips in `amp_symmetric_turn` include turn_around_001 and its mirror in place of walk1_subject5.

Run `python -m unittest discover -s tests -p 'test_flat_reproduction.py' -v` to check complete configuration, event order and numerical code/model/data fingerprints. Configuration and arithmetic are preserved by this task rename; bitwise equality of a complete GPU training trajectory is not guaranteed. Resume does not restore full simulator/RNG state.

Historical flat task registrations and launchers were removed; saved deployment policies remain available.

## Play / Deploy

The repository includes both exact ONNX files used for these robot deployments:

| Robot policy | Training run under `logs/rsl_rl/l0_flat_amp/` | Network |
| --- | --- | --- |
| `l0_v5_amp_10271_mjlab` | `2026-10-27_12-38-45_v5_c2_friction02_12_condim34` | Structural C2 |
| `l0_v5_amp_10272_mjlab_no_torsional_friction` | `2026-10-27_12-50-43_v5_original_motions_symmetric_condim3_friction02_12` | Original MLP |

Run either policy without training logs or re-export:

### AMP expert replay

Replay one AMP TXT file or recursively replay a directory without policy inference
or dynamics integration:

```bash
./replay_amp.sh --motion src/assets/motions/luvbotic_l0/amp_symmetric_turn
./replay_amp.sh --motion src/assets/motions/luvbotic_l0/amp_turn_stop_policy6200_v2 --validate-only
./replay_amp.sh --motion src/assets/motions/luvbotic_l0/amp_symmetric_turn \
  --video-dir output/amp_replay --seconds 5
```

The reusable Python API is in `scripts.amp_replay`; use `load_amp_clip()`,
`AMPReplay.set_time()`, or `replay_amp()`. The viewer controls are N/P for clip
selection, Space to pause, R to restart, and F to toggle camera tracking. Ctrl+C
or the MuJoCo window close button exits the complete replay process cleanly.

```bash
conda activate mjlab
# C2 policy trained with mixed condim=3/4
./sim2sim.sh --policy=policies/l0_v5_amp_10271_mjlab.onnx
# Original MLP trained with symmetric XML and uniform condim=3
./sim2sim.sh --policy=policies/l0_v5_amp_10272_mjlab_no_torsional_friction.onnx
```

Both files retain the deployed 360-input / 21-output interface and single inference,
without additional mirror averaging. Each adjacent JSON records the training run,
deployment timestamp and SHA256. These fixed files are independent of subsequent
training exports. Both commands use the default deployment XML; append
`-- --xml=src/assets/robots/luvbotic_l0/xmls/l0_deploy_symmetric.xml` for the symmetric model.

The repository includes `model_8200.pt` and its `model_8200.onnx` under
`logs/rsl_rl/l0_flat_amp/2026-10-26_19-18-25_v5_original_motions/`.
This ONNX contains observation normalization and the original single-inference MLP
(360 inputs, 21 outputs), without mirror averaging. Run this saved policy directly:

```bash
./sim2sim.sh --policy=logs/rsl_rl/l0_flat_amp/2026-10-26_19-18-25_v5_original_motions/model_8200.onnx
```

```bash
# Visualize a trained checkpoint (ONNX export is on by default)
python scripts/play.py l0_flat_amp \
  --checkpoint-file logs/rsl_rl/l0_flat_amp/<run_dir>/model_<iter>.pt

# MuJoCo sim2sim deployment with a gamepad (requires: pip install onnxruntime).
# sim2sim.sh exports a 21-DoF deployment ONNX from the latest checkpoint, then
# runs the viewer. The policy is 12-DoF (legs); the deploy ONNX wraps it to a
# 21-DoF interface (12 leg actions + 9 upper-body held at default via fixed PD),
# matching LeggedLab. The robot model is the 21-DoF xmls/l0_deploy.xml.
bash sim2sim.sh                                 # latest run, latest checkpoint
bash sim2sim.sh --checkpoint=model_<iter>.pt
bash sim2sim.sh --record                        # record a video
bash sim2sim.sh --roll-window=20 --roll-csv=/tmp/hip_roll.csv  # optional trace export
# Or do it manually:
python scripts/export_onnx.py --task=l0_flat_amp     # -> <run>/amp_policy_deploy.onnx
python scripts/sim2sim_l0.py --policy=logs/rsl_rl/l0_flat_amp/<run>/amp_policy_deploy.onnx
```

Sim2sim shows actual left/right hip roll and yaw joint angles (degrees, last 10
simulation seconds) in separate plots: roll at the bottom left, yaw at the bottom
right. Both use blue for left, orange for right, with original joint signs
preserved. Window mean, standard deviation, RMS and peak-to-peak angles are shown
separately at the top right. Use `--no-roll-plot` to hide both overlays. On exit,
the full-run hip roll and yaw angle/velocity plots appear first and statistics are
printed. `--roll-csv` saves both pairs of hip joint angles and velocities, alongside the
existing base roll, body-local angular velocity about X, timestamps and commands.
With `--record`, hip signals are also available in the left/right leg position
and velocity arrays in `data.npz`; base roll signals remain available separately.

## Repository structure

```
src/assets/robots/luvbotic_l0/   L0 MJCF (12 DoF) + l0_constants.py + EntityCfg
src/assets/motions/luvbotic_l0/amp_symmetric_turn/   Flat-task experts (8 clips)
src/tasks/amp_loco/amp_env_cfg.py   LeggedLab-parity task factory make_amp_env_cfg()
src/tasks/amp_loco/config/l0/       L0 env_cfgs / rl_cfg + task registration
src/tasks/amp_loco/mdp/             observations / rewards / terminations / curriculum / events / l0_symmetry
src/tasks/amp_loco/rl/              AMP runner wrapper + ONNX exporter
rsl_rl/                             local AMP stack fork (amp_ppo / AMPDiscriminator / runner / motion_loader)
scripts/                           train / play / list_envs / export_onnx / sim2sim_l0
sim2sim.sh                         export 21-DoF deploy ONNX + launch sim2sim viewer
src/assets/robots/luvbotic_l0/xmls/l0_deploy.xml   21-DoF sim2sim model (deploy-only)
mjlab_patch/                       required observation_manager patch
```

## Key invariants

- `n_actuators == policy out_dim == len(min_normalized_std) == AMP joint columns == 12`.
- AMP observation dim `== 48 (per step) × 3 (history) == 144` (asserted at runner init).
- AMP joint/anchor column order is kept consistent (`preserve_order=True`) between the env
  observation terms and the `AMPLoader`, so policy and expert AMP observations align.

## Acknowledgements

- [Legged Lab / LeggedLab_AMP] — the L0 AMP training recipe this project ports.
- [unitreerobotics/unitree_rl_mjlab](https://github.com/unitreerobotics/unitree_rl_mjlab) — mjlab inspiration.
- [Open-X-Humanoid/TienKung-Lab](https://github.com/Open-X-Humanoid/TienKung-Lab) — rsl_rl AMP reference.

## Strict bilateral C2 experiment

Run `./train.sh` in the mjlab environment. The actor/critic architecture matches `v5_c2_friction02_12_condim34`; this default flat recipe uses symmetric XML, uniform foot condim=3, sliding friction 0.2–1.2, 4096 environments and seed 42. Physical joint/motor randomization is paired across sides and central COM lateral offset is zero. State, command and noise distributions remain reflection-invariant without constraining the robot to identical leg poses.

AMP uses an invariant discriminator, symmetry-preserving normalization and exactly paired expert samples. `amp_symmetric_turn` replaces the walk1_subject5 pair with the requested turn_around_001 pair and rebuilds foot anchors using symmetric V5 FK. Its manifest records source hashes. Historical deployment policies and rough-task data are retained. See README_zh.md for validation commands.
