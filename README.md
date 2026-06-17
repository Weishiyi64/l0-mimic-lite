# KungFuAthlete L0_V2

[![Project Page](https://img.shields.io/badge/Project-Homepage-green?style=for-the-badge&logo=googlechrome)](https://kungfuathletebot.github.io/)
&nbsp;
[![arXiv](https://img.shields.io/badge/arXiv-Preprint-red?style=for-the-badge&logo=arxiv)](https://arxiv.org/abs/2602.13656)
&nbsp;
[![Dataset](https://img.shields.io/badge/Dataset-Data-blue?style=for-the-badge&logo=dataverse)](https://drive.google.com/drive/folders/1ZntW9jPA-BXxttvCWlKQsSbmXt91fSsh?usp=sharing)

This repository is an **L0_V2 development branch based on the original KungFuAthlete training code**. It keeps the Unitree RL Mjlab / BeyondMimic-style training stack, but the current practical workflow is focused on L0_V2 mimic training, L0_V2 motion conversion, foot-contact cleanup, play, and sim2sim.

The original KungFuAthlete project, dataset, GVHMR/GMR retargeting pipeline, and media are documented on the [project page](https://kungfuathletebot.github.io/). Large local motion files (`*.pkl`, `*.npz`) and generated videos are intentionally ignored by git.

## What Is Included

```text
unitree_rl_mjlab/
├── scripts/
│   ├── train.py
│   ├── play.py
│   ├── pkl_to_npz_l0_v2.py
│   ├── stabilize_foot_contact_l0_v2.py
│   ├── sim2sim_l0_v2.py
│   └── list_envs.py
├── src/assets/robots/l0_v2/
│   ├── l0_v2_constants.py
│   └── xmls/
├── src/assets/motions/l0_v2/
└── src/tasks/tracking/config/l0_v2/
```

## Installation

```bash
conda create -n unitree_rl_mjlab python=3.11
conda activate unitree_rl_mjlab
sudo apt install -y libyaml-cpp-dev libboost-all-dev libeigen3-dev libspdlog-dev libfmt-dev

cd unitree_rl_mjlab
pip install -e .
```

For lower-level dependency details, see the upstream [Unitree RL Mjlab setup guide](https://github.com/unitreerobotics/unitree_rl_mjlab/blob/main/doc/setup_en.md).

## Prepare L0_V2 Motion

L0_V2 mimic training uses tracking-ready `.npz` motion files under:

```text
unitree_rl_mjlab/src/assets/motions/l0_v2/
```

If the motion comes from GMR, place the generated `.pkl` there. A current local example is:

```text
src/assets/motions/l0_v2/ground_1308_l0_v1_with_head.pkl
```

The GMR PKL is expected to contain:

```python
{
  "fps": int,
  "root_pos": np.ndarray,      # (T, 3)
  "root_rot": np.ndarray,      # (T, 4), xyzw by default
  "dof_pos": np.ndarray,       # (T, 21), L0_V2 MuJoCo joint order
  "contact_mask": np.ndarray,  # optional, (T, 2), left/right foot contact
}
```

Convert GMR PKL to the L0_V2 training NPZ:

```bash
cd unitree_rl_mjlab

python scripts/pkl_to_npz_l0_v2.py \
  --input-file src/assets/motions/l0_v2/ground_1308_l0_v1_with_head.pkl \
  --output-name ground_1308_l0_v1_with_head.npz \
  --output-fps 50
```

The converter replays the retargeted robot motion through MuJoCo forward kinematics and writes joint states plus body poses/velocities for the tracking `MotionLoader`.

## Fix Foot Contact

If a retargeted or policy-recorded NPZ has planted feet that float or tilt, run the foot-contact stabilizer before using it as a reference:

```bash
python scripts/stabilize_foot_contact_l0_v2.py \
  --in-file src/assets/motions/l0_v2/ground_1308_mimic_recorded.npz \
  --out-file src/assets/motions/l0_v2/ground_1308_mimic_recorded_footfix.npz
```

The stabilizer preserves real swing phases. During stance, it solves leg IK so the foot link is grounded and flat while preserving the original XY placement and yaw.

## Train

For pure L0_V2 tracking-only mimic training, use `L0_V2_mimic_wo_estimation`:

```bash
cd unitree_rl_mjlab

python scripts/train.py L0_V2_mimic_wo_estimation \
  --motion-file=src/assets/motions/l0_v2/ground_1308_l0_v1_with_head.npz \
  --env.scene.num-envs=8192 \
  --env.commands.motion.sampling-mode=adaptive \
  --env.observations.actor.nan-policy=sanitize \
  --env.observations.critic.nan-policy=sanitize \
  --agent.logger=tensorboard \
  --agent.max-iterations=30000 \
  --agent.run-name=mimic_woest
```

View logs:

```bash
tensorboard --logdir logs/rsl_rl/l0_v2_tracking
```

List available L0_V2 tasks:

```bash
python scripts/list_envs.py --keyword L0_V2
```

## Registered Tasks

Current L0_V2 tasks:

| Task ID | Use |
| ------- | --- |
| `L0_V2_mimic` | Pure mimic / tracking-only task with full actor observations. |
| `L0_V2_mimic_wo_estimation` | Pure mimic with reduced actor observations for deployment-oriented training. |
| `L0_V2-Stage-I` | Stage I recovery + coarse tracking, full actor observations. |
| `L0_V2-Stage-I-wo_estimation` | Stage I with reduced actor observations. |
| `L0_V2-Stage-II` | Stage II tracking/recovery continuation, full actor observations. |
| `L0_V2-Stage-II-wo_estimation` | Stage II with reduced actor observations. |
| `L0_V2-Stage-III` | Stage III flat-ground stabilization, full actor observations. |
| `L0_V2-Stage-III-wo_estimation` | Stage III flat-ground stabilization with reduced actor observations. |
| `L0_V2-Stage-III-Distill` | Stage III distillation task. |
| `L0_V2-Checkpoint` | Checkpoint/debug entry with reduced actor observations and relaxed constraints. |

Legacy G1 tasks kept from the original KungFuAthlete code:

| Task ID |
| ------- |
| `Unitree-G1-Tracking` |
| `Unitree-G1-Tracking-No-State-Estimation` |
| `Unitree-G1-Tracking-Standing` |
| `Unitree-G1-1307-Stage-I` |
| `Unitree-G1-1307-Stage-II` |
| `Unitree-G1-1307-Stage-III` |
| `Unitree-G1-1307-Checkpoint` |

## Play

Use the same task ID used for training:

```bash
cd unitree_rl_mjlab

python scripts/play.py L0_V2_mimic_wo_estimation \
  --motion-file=src/assets/motions/l0_v2/ground_1308_l0_v1_with_head.npz \
  --checkpoint-file=logs/rsl_rl/l0_v2_tracking/<run_dir>/model_<iter>.pt \
  --num-envs=1 \
  --device=cuda:0 \
  --no-terminations \
  --viewer=native
```

Playback exports split deployment ONNX files:

```text
logs/rsl_rl/temp/exported/policy.onnx
logs/rsl_rl/temp/exported/motion.onnx
```

## Sim2Sim

Use the split actor/reference ONNX pair exported by `play.py`:

```bash
cd unitree_rl_mjlab

python scripts/sim2sim_l0_v2.py \
  --policy-path=logs/rsl_rl/temp/exported/policy.onnx \
  --motion-path=logs/rsl_rl/temp/exported/motion.onnx \
  --xml-path=src/assets/robots/l0_v2/xmls/l0_v2_sim2sim.xml \
  --init-mode=motion_start \
  --duration-s=60 \
  --tn-limits \
  --no-target-rate-limit \
  --viewer
```

Useful options:

| Option | Meaning |
| ------ | ------- |
| `--viewer` | Open an interactive MuJoCo viewer. |
| `--record` | Save an MP4 under `logs/l0_v2_mujoco_eval` unless `--video-path` is set. |
| `--start-step=<n>` | Start tracking from motion frame `n`. |
| `--show-ghost` | Overlay the reference motion as a translucent ghost. |
| `--tn-limits` | Clip torques by the L0_V2 torque-speed curves. |
| `--plot-heatmap` | Save per-joint torque-vs-speed heatmaps. |

The current L0_V2 setup uses explicit TN-curve motor limits. For the closest match to training, keep `--tn-limits --no-target-rate-limit`.

## Safety

High-dynamic mimic policies can produce unstable behavior and high actuator stress. Validate in simulation before any hardware deployment.

## Acknowledgement

This L0_V2 development repository builds on:

- [KungFuAthlete](https://kungfuathletebot.github.io/)
- [GVHMR](https://github.com/zju3dv/GVHMR)
- [GMR](https://github.com/YanjieZe/GMR)
- [Unitree RL Mjlab](https://github.com/unitreerobotics/unitree_rl_mjlab)

## Citation

If you use the original KungFuAthlete project or dataset, please cite:

```bibtex
@article{lei2026kungfuathletebot,
  author  = {Zhongxiang Lei and Lulu Cao and Xuyang Wang and Tianyi Qian and Jinyan Liu and Xuesong Li},
  title   = {A Kung Fu Athlete Bot That Can Do It All Day: Highly Dynamic, Balance-Challenging Motion Dataset and Autonomous Fall-Resilient Tracking},
  year    = {2026},
  eprint  = {2602.13656},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO}
}
```
