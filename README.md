# KungfuAthlete

[![Project Page](https://img.shields.io/badge/Project-Homepage-green?style=for-the-badge&logo=googlechrome)](https://kungfuathletebot.github.io/)
&nbsp;
[![arXiv](https://img.shields.io/badge/arXiv-Preprint-red?style=for-the-badge&logo=arxiv)](https://arxiv.org/abs/2602.13656)
&nbsp;
[![YouTube](https://img.shields.io/badge/YouTube-Video-red?style=for-the-badge&logo=youtube)](https://youtu.be/8v2pAaRQcPw)
&nbsp;
[![Bilibili](https://img.shields.io/badge/Bilibili-Video-orange?style=for-the-badge&logo=bilibili)](https://www.bilibili.com/video/BV1xJZCBrE4d/)
&nbsp;
[![Dataset](https://img.shields.io/badge/Dataset-Data-blue?style=for-the-badge&logo=dataverse)](https://drive.google.com/drive/folders/1ZntW9jPA-BXxttvCWlKQsSbmXt91fSsh?usp=sharing)

> **What this repository contains.** This repo is the **training/development code** for KungFuAthlete, built on the open-source **[unitree_rl_mjlab](https://github.com/unitreerobotics/unitree_rl_mjlab)** framework from Unitree Robotics. It provides the tracking / fall-recovery RL tasks, training and play scripts, evaluation and sim2sim tools, and the released checkpoints for the **Unitree G1 (1307 Tai Chi)** and **L0_V2** robots.
>
> The full motion **dataset**, the GVHMR→GMR **retargeting/height-adjustment pipeline**, and the project media (cover, demo GIFs) are distributed separately via the [project page](https://kungfuathletebot.github.io/) and the [dataset link](https://drive.google.com/drive/folders/1ZntW9jPA-BXxttvCWlKQsSbmXt91fSsh?usp=sharing); they are not part of this code tree.

## Dataset Overview

The dataset originates from athletes’ **daily martial arts training videos**, totaling **197 video clips**.
Each clip may consist of multiple merged segments. We apply **automatic temporal segmentation**, resulting in **1,726 sub-clips**, ensuring that most segments avoid abrupt transitions that could introduce excessive motion discontinuities.

All sub-clips are processed using **GVHMR** for motion capture, followed by **GMR-based reorientation**.
After filtering and post-processing, the final dataset contains **848 motion samples**, primarily reflecting routine training activities.

Due to substantial noise in the source videos, the dataset has undergone multiple rounds of manual screening and meticulous per-sample refinement. While minor imperfections may still remain in certain samples, we ensure that the vast majority satisfy the requirements for reliable motion tracking.

> **Project Status: Active Development with Ready Ground Subset**
> Model training is currently under active development.
> The **Ground** subset of the dataset is largely complete and ready for training.
> The **Jump** subset still has minor imperfections due to video source limitations. Most samples have been carefully screened, though training performance may vary.
> Your feedback and suggestions are greatly appreciated.

## Open-Source Status

Todo checklist:

- [x] Dataset
- [x] Height-Adjusted Code
- [x] Training Code
- [x] 1307(Tai Chi) Fall Recovery Checkpoint
- [x] Real Deployment
- [ ] More Data

## Dataset Category Distribution

| Category       | Count  | Example Subcategories                                       |
| -------------- | ------ | ----------------------------------------------------------- |
| Daily Training | 624    | Training(624)                                               |
| Saber / Sword  | 111    | Saber(50), Sword(37), Southern Saber(15), Tai Chi Sword(9)  |
| Fist           | 98     | Long Fist(69), Tai Chi Fist(21), Southern Fist(8)           |
| Staff          | 90     | Staff Technique(90)                                         |
| Skills         | 69     | Side Flip(35), Air Spin(18), Lotus Swing(13), Backflip(3)   |


| Category | Total | Subcategory          | Count |
| -------- | ----- | --------------------| ----- |
| Ground   | 822   | Daily Training       | 550   |
|          |       | Fist                | 93    |
|          |       | Saber / Sword        | 99    |
|          |       | Staff               | 80    |
| Jump     | 170   | Daily Training       | 74    |
|          |       | Fist                | 5     |
|          |       | Saber / Sword        | 12    |
|          |       | Skills              | 69    |
|          |       | - Side Flip          | 35    |
|          |       | - Air Spin           | 18    |
|          |       | - Lotus Swing        | 13    |
|          |       | - Backflip           | 3     |
|          |       | - Other Skills       | 0     |
|          |       | Staff               | 10    |

### Notes

* The dataset consists of **992 motion samples** in total, divided into **Ground (822)** and **Jump (170)** categories.
* **Daily Training** accounts for the largest proportion, with **624 samples** across both ground and jump motions, mainly reflecting basic routine movements.
* Ground motions include **Fist (93), Saber / Sword (99)**, and **Staff (80)**; jump motions include a small number of **Fist (5), Saber / Sword (12)**, and **Staff (10)** techniques.
* **Skill-based movements** only exist in jump motions, totaling **69 samples**, focusing on high-difficulty acrobatics such as **Side Flip (35), Air Spin (18), Lotus Swing (13)**, and **Backflip (3)**.
* Weapon-related motions only contain overall movement sequences and do not include detailed weapon or hand operations (to be updated in future versions).

---

## Motion Statistics Comparison

All metrics are averaged over the entire dataset.

| Dataset                    | Joint Vel. | Body Lin. Vel. | Body Ang. Vel. | Average Frames   |
| -------------------------- | ---------- | -------------- | -------------- | -------- |
| LAFAN1                     | 0.00142    | 0.00021        | 0.01147        | 10749.23 |
| PHUMA                      | 0.00120    | 0.00440        | -0.00131       | 169.59   |
| AMASS                      | 0.00048    | -0.00568       | 0.00903        | 370.65   |
| **KungFuAthlete (Ground)** | -0.00199   | 0.01057        | 0.04034        | 577.68   |
| **KungFuAthlete (Jump)**   | 0.02384    | 0.05297        | 0.18017        | 397.21   |

---

## Ground vs. Jump Subsets

We divide the dataset based on the presence of jumping motions:

* **KungFuAthlete (Ground)**
  Contains non-jumping actions, emphasizing:

  * Continuous ground-based power generation
  * Rapid body rotations
  * Weapon manipulation and stance transitions

* **KungFuAthlete (Jump)**
  Includes high-dynamic aerial motions such as:

  * Somersaults
  * Cartwheels
  * Other acrobatic jumps

### Key Observations

* The **Jump subset** exhibits the **highest joint velocity, body linear velocity, and angular velocity** among all compared datasets.
* The **Ground subset**, while excluding jumps, still shows significantly higher dynamics than natural motion datasets (e.g., LAFAN1, AMASS).
* Compared to PHUMA and AMASS, which focus on daily activities and walking motions, **KungFuAthlete demonstrates stronger non-stationarity, larger motion amplitudes, and more challenging transient dynamics**, even at comparable or higher frame rates.

### ⚠️ Safety Warning

> The *Jump* subset is intended for studying the upper limits of humanoid motion. Direct training or deployment on real robots without strict safety constraints may lead to serious hardware damage.

## Pipeline

KungfuAthlete's data pipeline (run with the separately distributed retargeting tooling, see the [project page](https://kungfuathletebot.github.io/)):

```
[Video] → Cut by scene → GVHMR → [GVHMR-Pred (smplh)] → GMR → [Robot Motion (qpos)] → Artificial Selection → Height-Adjusted → [KungfuAthlete]
```

For jump-type motions, the GVHMR root often drifts in height over time. An **extreme-point correction (height-adjustment) method** corrects the root height before retargeting. Ground-type motions do not require height adjustment.

### Supported Robots

| Robot | ID | DOF |
|-------|-----|-----|
| Unitree G1 | `unitree_g1` | 29 |

See [GMR README](https://github.com/YanjieZe/GMR) for the full list of retargeting-supported robots.

## Data Format

The released dataset (see the [dataset link](https://drive.google.com/drive/folders/1ZntW9jPA-BXxttvCWlKQsSbmXt91fSsh?usp=sharing)) provides GVHMR predictions, GMR robot qpos, and BeyondMimic-ready training files.

### GVHMR pred

```python
# gvhmr_pred.pt
{
  "smpl_params_global":
  {
    "body_pose": torch.Tensor,    # (N, 63)
    "betas": torch.Tensor,    # (N, 10)
    "global_orient": torch.Tensor,    # (N, 3)
    "transl": torch.Tensor,    # (N, 3)
  }
  "smpl_params_incam":
  ...
}
```

If you intend to perform motion retargeting to other robotic platforms, or to employ alternative retargeting methodologies, please use the SMPL-H files provided in the `collection_gvhmr` directory of the dataset.

### GMR qpos (`org_smoothed/`)

```python
# robot_qpos.npz
{
  "fps": array(30),
  "qpos": np.ndarray,    # (N, 36) 36 = 3(position xyz) + 4(quaternion wxyz) + 29(DOF)
}
```

### For BeyondMimic (`org_smoothed_mj/`)

All motion files under `org_smoothed_mj/` are stored in NumPy `.npz` format and contain time-sequential kinematic data for Unitree G1 training. Each file represents a single motion clip sampled at `fps` Hz and includes joint-level states and rigid-body states expressed in the **world coordinate frame** (quaternion format: xyzw; units: meters, radians, m/s, rad/s).

```python
motion_clip = {
    "fps": np.array([50]),               # Frame rate (Hz)
    "joint_pos": np.ndarray,             # Shape (T, 36), joint DoF positions (rad)
    "joint_vel": np.ndarray,             # Shape (T, 35), joint angular velocities (rad/s)
    "body_pos_w": np.ndarray,            # Shape (T, 53, 3), rigid body positions in world frame (m)
    "body_quat_w": np.ndarray,           # Shape (T, 53, 4), rigid body orientations in world frame (xyzw)
    "body_lin_vel_w": np.ndarray,        # Shape (T, 53, 3), rigid body linear velocities (m/s)
    "body_ang_vel_w": np.ndarray,        # Shape (T, 53, 3), rigid body angular velocities (rad/s)
    "joint_names": np.ndarray,           # Shape (29,), controllable joint names (ordered)
    "body_names": np.ndarray,            # Shape (53,), rigid body names (ordered, includes head_link)
}
```

Here, `T` denotes the number of frames in the motion clip.

## Download Dataset

You can obtain the KungfuAthlete dataset through **[this link](https://drive.google.com/drive/folders/1ZntW9jPA-BXxttvCWlKQsSbmXt91fSsh?usp=sharing)** and use it directly for your robot training. We provide GVHMR pred data and pre-cleaned **g1** robot qpos data.

The KungfuAthlete dataset is constructed from publicly available high-dynamic videos, which undergo GVHMR action extraction, GMR retargeting, and data cleaning. The dataset is divided into two types: **Ground** and **Jump**. Ground indicates that there is always one foot on the ground during the entire motion, while Jump indicates that both feet leave the ground during motion.

## Project Structure

This code tree:

```
docs/                                      # Project notes / design summaries
README.md
LICENSE
unitree_rl_mjlab/                          # Unitree RL Mjlab training code (the main package)
├── setup.py
├── models/                                # Released checkpoints
│   └── 1307/                              # 1307 Tai Chi: 1307.pt, policy.onnx, policy.onnx.data
├── motion/                                # Raw / intermediate motion sources
├── scripts/                               # Training, play, eval, sim2sim, conversion scripts
│   ├── train.py
│   ├── play.py
│   ├── qpos_to_npz.py                     # G1 qpos → tracking NPZ
│   ├── qpos_to_npz_l0_v2.py               # L0_V2 qpos → tracking NPZ
│   ├── eval_l0_v2_stage3_checkpoint.py    # L0_V2 checkpoint evaluation
│   ├── sim2sim_l0_v2.py                   # L0_V2 sim2sim (split policy/motion ONNX)
│   └── list_envs.py                       # List registered tasks
└── src/
    ├── assets/                            # Robot models and tracking-ready motion NPZ files
    └── tasks/                             # Registered tracking / mimic / recovery tasks
```

> The GVHMR→GMR retargeting tooling (`retarget/`, GMR submodule, height-adjustment scripts) and the project media are distributed separately and are **not** included in this code tree.

## Training with Unitree RL Mjlab (BeyondMimic-style) <a id="code"></a>

The overall training framework is designed for **high dynamic motion** rather than a single predefined action. Motion data are first converted into robot-specific tracking-ready representations, then trained through a three-stage reinforcement learning curriculum for coarse tracking and fall recovery, tracking precision, and robustness.

### 1. Installation

Use the following command to create a virtual environment:

```bash
conda create -n unitree_rl_mjlab python=3.11
conda activate unitree_rl_mjlab
sudo apt install -y libyaml-cpp-dev libboost-all-dev libeigen3-dev libspdlog-dev libfmt-dev
cd unitree_rl_mjlab
pip install -e .
```

If you encounter any issues during installation, please refer to [the installation documentation for Unitree RL Mjlab](https://github.com/unitreerobotics/unitree_rl_mjlab/blob/main/doc/setup_en.md).

### 2. Prepare Motion Files

We provide a **ready-to-use** 1307 motion file (`src/assets/motions/g1/1307.npz`) for direct training.

To use other motions, convert qpos files (from the downloaded dataset) into NPZ training files:

```bash
cd unitree_rl_mjlab
python scripts/qpos_to_npz.py \
  --input-file org_smooth/ground_smoothed/1307/1307.npz \
  --output-name 1307.npz
```

### 3. Training (Unitree G1 — 1307 Tai Chi)

After confirming the NPZ file is prepared, you can launch training. For detailed training parameters, please refer to [Unitree RL Mjlab](https://github.com/unitreerobotics/unitree_rl_mjlab/blob/main/README.md#22-training).

Our training is divided into **three stages**:

- Stage 1: Enable the policy to roughly track motions and acquire basic fall recovery capabilities.
  ```bash
  python scripts/train.py Unitree-G1-1307-Stage-I --motion_file=src/assets/motions/g1/1307.npz --env.scene.num-envs=8192 --env.commands.motion.sampling-mode=adaptive
  ```
- Stage 2: Improve the precision of motion tracking for the policy.
  ```bash
  python scripts/train.py Unitree-G1-1307-Stage-II --motion_file=src/assets/motions/g1/1307.npz --env.scene.num-envs=8192 --env.commands.motion.sampling-mode=adaptive --agent.resume=True
  ```
- Stage 3: Enhance the robustness of the policy to reduce the likelihood of falling.
  ```bash
  python scripts/train.py Unitree-G1-1307-Stage-III --motion_file=src/assets/motions/g1/1307.npz --env.scene.num-envs=8192 --env.commands.motion.sampling-mode=adaptive --agent.resume=True
  ```

### 4. Training (L0_V2)

For L0_V2, first convert the L0_V2 qpos motion into the tracking-ready NPZ format if needed:

```bash
cd unitree_rl_mjlab
python scripts/qpos_to_npz_l0_v2.py \
  --input-file motion/l0_v2/dance1_subject2_cleaned.npz \
  --output-name dance1_subject2_cleaned.npz
```

The L0_V2 setup uses explicit TN-curve motor actuators and, for deployment-oriented runs, the `wo_estimation` actor observations (which remove `motion_anchor_pos_b` and `base_lin_vel` from the actor input). The explicit TN motor actuator clips PD torque by `min(constant_effort_limit, TN_curve(abs(joint_vel)))`. Set up shared variables first:

```bash
cd unitree_rl_mjlab

MOTION_FILE="src/assets/motions/l0_v2/dance1_subject2_feet_ground_best_mjlab_footlock_smooth.npz"
NUM_ENVS=8192
```

**Stage 1** trains recovery + coarse tracking from scratch:

```bash
python scripts/train.py L0_V2-Stage-I-wo_estimation \
  --motion-file="${MOTION_FILE}" \
  --env.scene.num-envs="${NUM_ENVS}" \
  --env.commands.motion.sampling-mode=adaptive \
  --agent.logger=tensorboard \
  --agent.max-iterations=30000 \
  --agent.run-name=stage1
```

For pure tracking-only mimic training without fall-recovery resets or recovery rewards, use `L0_V2_mimic_wo_estimation`. It keeps the reduced actor observation and turns on the training-side sim2real actuator robustness path:

```bash
python scripts/train.py L0_V2_mimic_wo_estimation \
  --motion-file="${MOTION_FILE}" \
  --env.scene.num-envs="${NUM_ENVS}" \
  --env.commands.motion.sampling-mode=adaptive \
  --env.observations.actor.nan-policy=sanitize \
  --env.observations.critic.nan-policy=sanitize \
  --agent.logger=tensorboard \
  --agent.max-iterations=30000 \
  --agent.run-name=mimic_woest
```

**Stage 2** continues from a Stage 1 checkpoint and improves mixed recovery/tracking behavior. Set `STAGE1_RUN` to the Stage 1 run directory name under `logs/rsl_rl/l0_v2_tracking/`:

```bash
STAGE1_RUN="<stage1_run_dir_name>"

python scripts/train.py L0_V2-Stage-II-wo_estimation \
  --motion-file="${MOTION_FILE}" \
  --env.scene.num-envs="${NUM_ENVS}" \
  --env.commands.motion.sampling-mode=adaptive \
  --env.observations.actor.nan-policy=sanitize \
  --env.observations.critic.nan-policy=sanitize \
  --agent.logger=tensorboard \
  --agent.max-iterations=30000 \
  --agent.resume=True \
  --agent.load-run="${STAGE1_RUN}" \
  --agent.load-checkpoint=model_<iter>.pt \
  --agent.run-name=stage2
```

**Stage 3** is the flat-ground deployment stabilization task. `L0_V2-Stage-III-wo_estimation` keeps the Stage 2 mixed recovery/tracking reset setup, keeps `wo_estimation` and explicit TN motor limits, removes push/terrain randomization, and strengthens smooth-target/action plus root-settling penalties:

```bash
STAGE2_RUN="<stage2_run_dir_name>"

python scripts/train.py L0_V2-Stage-III-wo_estimation \
  --motion-file="${MOTION_FILE}" \
  --env.scene.num-envs="${NUM_ENVS}" \
  --env.commands.motion.sampling-mode=adaptive \
  --env.observations.actor.nan-policy=sanitize \
  --env.observations.critic.nan-policy=sanitize \
  --agent.logger=tensorboard \
  --agent.algorithm.learning-rate=3.0e-5 \
  --agent.max-iterations=5000 \
  --agent.resume=True \
  --agent.load-run="${STAGE2_RUN}" \
  --agent.load-checkpoint=model_<iter>.pt \
  --agent.run-name=stage3 \
  --resume-optimizer=False
```

Use TensorBoard to view the curves:

```bash
tensorboard --logdir logs/rsl_rl/l0_v2_tracking
```

The canonical L0_V2 registry contains two mimic tasks, three stages with full and `wo_estimation` actor variants, a distillation task, and a checkpoint/debug entry:

| Purpose | Task ID |
| ------- | ------- |
| Pure mimic / tracking-only | `L0_V2_mimic` |
| Pure mimic + sim2real training (reduced actor) | `L0_V2_mimic_wo_estimation` |
| Stage 1 full actor | `L0_V2-Stage-I` |
| Stage 1 reduced actor | `L0_V2-Stage-I-wo_estimation` |
| Stage 2 full actor | `L0_V2-Stage-II` |
| Stage 2 reduced actor | `L0_V2-Stage-II-wo_estimation` |
| Stage 3 full actor | `L0_V2-Stage-III` |
| Stage 3 reduced actor | `L0_V2-Stage-III-wo_estimation` |
| Stage 3 distillation | `L0_V2-Stage-III-Distill` |
| Debug/checkpoint entry | `L0_V2-Checkpoint` |

You can check the available L0_V2 tasks with:

```bash
python scripts/list_envs.py --keyword L0_V2
```

## Released Models

Model path: `unitree_rl_mjlab/models/`

* **1307** — Tai Chi sequence (~5 minutes continuous motion): `models/1307/1307.pt`, `models/1307/policy.onnx`, `models/1307/policy.onnx.data`

#### ⚠️ Safety Notice

> ⚠️ **Deployment to physical hardware involves inherent risks.**
> Although these policies demonstrate fall-resilient behavior in simulation, real-world execution may lead to unexpected dynamics, instability, or hardware stress.
> Users are strongly advised to conduct careful validation in simulation before deploying to real robots. We assume no responsibility for any potential hardware damage resulting from improper use or deployment.

## Inference (Play)

### Unitree G1 — 1307

To visualize policy behavior in MuJoCo:

```bash
cd unitree_rl_mjlab
python scripts/play.py Unitree-G1-1307-Checkpoint \
  --motion_file=src/assets/motions/g1/1307.npz \
  --checkpoint_file=models/1307/1307.pt
```

### L0_V2

Use the same task ID that was used for training the checkpoint. For reduced-actor checkpoints, use the `wo_estimation` tasks:

| Stage | Play task |
| ----- | --------- |
| Stage 1 | `L0_V2-Stage-I-wo_estimation` |
| Stage 2 | `L0_V2-Stage-II-wo_estimation` |
| Stage 3 | `L0_V2-Stage-III-wo_estimation` |

Example (replace the task id, run directory, and checkpoint as needed):

```bash
cd unitree_rl_mjlab
python scripts/play.py L0_V2-Stage-II-wo_estimation \
  --motion-file=src/assets/motions/l0_v2/dance1_subject2_feet_ground_best_mjlab_footlock_smooth.npz \
  --checkpoint-file=logs/rsl_rl/l0_v2_tracking/<run_dir>/model_<iter>.pt \
  --num-envs=1 \
  --device=cuda:0 \
  --no-terminations \
  --viewer=native
```

Trained tracking playback also exports G1-style split deployment ONNX files:

```text
unitree_rl_mjlab/logs/rsl_rl/temp/exported/policy.onnx
unitree_rl_mjlab/logs/rsl_rl/temp/exported/motion.onnx
```

### L0_V2 Evaluation

Use the Python evaluator for checkpoint metrics. The `clean` mode removes perturbation events and terminations for tracking-quality measurement:

```bash
python scripts/eval_l0_v2_stage3_checkpoint.py \
  --task-id=L0_V2-Stage-III-wo_estimation \
  --motion-file=src/assets/motions/l0_v2/dance1_subject2_cleaned.npz \
  --checkpoint-file=logs/rsl_rl/l0_v2_tracking/<run_dir>/model_<iter>.pt \
  --out-dir=logs/l0_v2_eval/<run_dir>_clean \
  --mode=clean \
  --num-envs=64 \
  --steps=500 \
  --device=cuda:0
```

Use `robust` mode to keep the robustness events from the task config (set `--mode=robust`).

### L0_V2 Sim2Sim

Use `scripts/sim2sim_l0_v2.py` with the split policy/reference ONNX layout. `policy.onnx` contains the actor and deployment metadata; `motion.onnx` contains the reference motion sampled by `time_step`. Running `scripts/play.py` on a trained tracking checkpoint writes this split pair under `logs/rsl_rl/temp/exported/`.

```bash
cd unitree_rl_mjlab

POLICY_ONNX="logs/rsl_rl/temp/exported/policy.onnx"
MOTION_ONNX="logs/rsl_rl/temp/exported/motion.onnx"
XML_PATH="src/assets/robots/l0_v2/xmls/l0_v2_sim2sim.xml"
```

Motion-start sim2sim, matching the current TN-motor training setup:

```bash
python scripts/sim2sim_l0_v2.py \
  --policy-path="${POLICY_ONNX}" \
  --motion-path="${MOTION_ONNX}" \
  --xml-path="${XML_PATH}" \
  --init-mode=motion_start \
  --duration-s=60 \
  --tn-limits \
  --no-target-rate-limit \
  --viewer
```

Recovery-state sim2sim, also with TN limits:

```bash
python scripts/sim2sim_l0_v2.py \
  --policy-path="${POLICY_ONNX}" \
  --motion-path="${MOTION_ONNX}" \
  --xml-path="${XML_PATH}" \
  --init-mode=recovery_state \
  --recovery-init-file=src/assets/motions/l0_v2/robot_init_states_8192.pth \
  --recovery-state-id=0 \
  --duration-s=60 \
  --tn-limits \
  --no-target-rate-limit \
  --viewer
```

To compare against a looser sim2sim without TN-curve clipping, remove `--tn-limits`.

Common sim2sim options:

| Option | Meaning |
| ------ | ------- |
| `--viewer` | Open an interactive MuJoCo viewer. |
| `--record` | Save an MP4 under `logs/l0_v2_mujoco_eval` unless `--video-path` is set. |
| `--motion-path=<path>` | Use a separate reference-motion ONNX with actor-only `policy.onnx`. Omit this for legacy bundled motion-policy ONNX files. |
| `--init-mode=motion_start` | Start from the reference motion frame, with small noise. |
| `--init-mode=recovery_state` | Start from a sampled recovery initial state in `robot_init_states_8192.pth`. |
| `--recovery-state-id=<id>` | Use a deterministic recovery state instead of sampling one. |
| `--start-step=<n>` | Start tracking from motion frame `n`. |
| `--duration-s=<seconds>` | Run for a wall-clock motion duration; otherwise `--max-steps` is used. |
| `--show-ghost` | Overlay the reference motion as a translucent ghost in viewer/recording. |
| `--no-target-rate-limit` | Disable target joint-position rate limiting and use the policy target directly. |
| `--tn-limits` | Clip torques by the L0_V2 TN torque-speed curves instead of constant per-joint torque limits. |
| `--plot-heatmap` | Save per-joint torque-vs-speed heatmaps after the sim2sim run. |

The L0_V2 sim2sim controller is torque based. The policy output is converted to target joint positions, a PD controller computes actuator torques, and those torques are written to MuJoCo `<motor>` actuators. Use `--tn-limits --no-target-rate-limit` to match the current training distribution most closely.

### Real and Simulation Deployment (Same as Unitree RL Mjlab)

You can use the motion file `1307.npz`, together with the policy files `policy.onnx` and `policy.onnx.data`, for both real and simulation deployment.

For detailed deployment instructions and code, please refer to [Unitree RL Mjlab](https://github.com/unitreerobotics/unitree_rl_mjlab/blob/main/README.md#4-real-deployment).

## Video Source and Acknowledgement

**Xie Yuanhang** is an athlete of the **Guangxi Wushu Team**, a **National-Level Elite Athlete of China**, and holds the rank of **Chinese Wushu 6th Duan**. He achieved **third place in the Wushu Taolu event at the 10th National Games of the People’s Republic of China**. His video content systematically covers a wide range of **International Wushu Competition Taolu**, including Changquan, Nanquan, weapon routines, and Taijiquan (including Taijijian).

We would like to express our **special and sincere gratitude to Xie Yuanhang** for granting permission to use his video materials for **research and academic purposes**.

🔗 **Personal Homepage (Bilibili):** [https://space.bilibili.com/1475395086](https://space.bilibili.com/1475395086)

本项目所使用的视频素材主要来源于谢远航教练/运动员在其个人平台公开发布的系列武术训练与竞赛示范视频。谢远航系广西武术队运动员，国家级运动健将，中国武术六段，并曾获得中华人民共和国第十届运动会武术套路项目第三名。其视频内容系统覆盖国际武术竞赛套路中的长拳、南拳、器械及太极拳（剑）等多个项目，动作规范、节奏清晰，具有较高的专业性与示范价值。

在此，我们特别鸣谢谢远航先生对本项目的大力支持与授权，允许我们基于其公开视频素材进行整理、处理与研究使用。本数据集仅用于科研与学术目的。

## Acknowledgement

This project builds upon the following excellent open-source projects:

* [GVHMR](https://github.com/zju3dv/GVHMR): 3D human mesh recovery from video
* [GMR](https://github.com/YanjieZe/GMR): general motion retargeting framework
* [Unitree RL Mjlab](https://github.com/unitreerobotics/unitree_rl_mjlab): A lightweight, modular framework for RL robotics research and sim-to-real deployment.

We gratefully acknowledge these projects, upon which this dataset and training pipeline are built. GVHMR recovers 3D human motion directly in a gravity-aligned reference frame, enabling physically consistent motion reconstruction from raw training videos. GMR is used for motion reorientation and normalization. Unitree RL Mjlab is a comprehensive humanoid robotics framework for training and deploying reinforcement learning policies on humanoid robots. Without these open-source projects, large-scale processing of in-the-wild martial arts videos and the open release of this dataset would not have been feasible.

## License

This project depends on third-party libraries with their own licenses. Please review these licenses before use.

## Citation

If you use this project in your research, please consider citing:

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
