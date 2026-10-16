# L0 Mimic-Lite：从 BVH 到训练、ONNX 和 sim2sim

本项目为 **L0 V5、21 个关节**训练动作跟踪策略。原 L0 V2 WBC checkpoint 仅作为网络初始化；新训练默认使用 V5 动力学、电机限幅和 `l0_v5_wbc_pd` 上肢位置控制兼容配置。训练和 play 使用 MJLab，部署验证使用独立 MuJoCo + ONNX Runtime。本文面向第一次接触项目的人，命令以 **Linux + Bash + NVIDIA GPU** 为主；Windows 可做 BVH 转换和独立 sim2sim，训练建议在 Linux 服务器运行。

本文对应 `luvbotics/l0_mimic-lite` 的 `devel-sc` 分支，基于私人维护仓库的 `delvel-sc` 分支发布，早期开发基于 `devel_zsj`。仓库提供代码、配置、机器人模型和环境构建脚本；`dataset/`、`checkpoints/` 及实验产物由 Git 和 Docker 构建上下文排除，需要在本机另行准备。本文示例使用本地已有的 `dataset/ACT-*/` BVH/NPZ 和 `checkpoints/base_o47xcbco/checkpoint_10000.pt`。复现历史 run 还需要对应数据集、完整配置和 GPU/随机种子记录。

阅读顺序：[环境准备](#2-准备代码和环境) → [BVH 与数据集](#3-bvh--npz--训练数据集) → [Stage 1](#4-stage-1训练基础策略) → [Stage 2](#5-stage-2分层pace-与-star) → [Stage 3 / 2.5](#6-可选微调stage-3-与-stage-25) → [play / eval](#7-play-和-eval) → [ONNX 导出](#8-导出策略-onnx-与参考-motion-onnx) → [sim2sim 与录像](#9-sim2sim-与参考影子录像)。

已有基础模型、希望针对自己的动作微调时，先读以下本地指南（使用已配置的 `active_adaption` conda 环境）：

- [本地 Conda 环境构建](docs/beginner/本地conda环境构建文档.md)：Python 3.12、依赖安装和项目注册。
- [Docker 环境构建](docs/beginner/docker环境构建文档.md)：公开 CUDA 基础镜像、本地构建与数据挂载。
- [环境安装包索引与版本审计](docs/beginner/local-mjlab/README.md)：安装脚本用途、约束版本及迁移说明。
- [项目工作流与当前文件定位](docs/beginner/project-review.md)：入口、阶段选择、已有文件和前置条件。
- [各脚本功能与接口说明](docs/beginner/scripts-guide.md)：逐项解释数据、训练、评测、部署及历史实验脚本。
- [命令行参数完整参考](docs/beginner/cli-reference.md)：入口、实际帮助输出、Python 参数默认值及 Hydra 配置查询方式。
- [交付范围与核验记录](docs/beginner/delivery-check.md)：仓库内容、外部数据/模型依赖、检查命令和验证边界。
- [Dataset 各动作的任务 YAML](docs/beginner/action-tasks.md)：7 条动作的 Task 命名、继承关系与单文件选择。
- [预训练模型微调完整流程](docs/beginner/pretrained-finetune.md)：集成数据检查、训练、TensorBoard、前后评测、导出、打包及交互式 sim2sim；ACT-0002、ACT-0003 已完成训练验证。
- [可选早停、择优与冒烟检查](docs/beginner/early-stopping-and-selection.md)：默认关闭，覆盖当前 Task 全部训练动作；统一 latest 模型入口、严格加载和历史模型恢复。
- [批量训练、绘图与验证](docs/beginner/batch-training-validation.md)：1500 次预算限制、批量控制参数、真实模型来源、结果复用及部分失败重试。
- [Emotion 分组逐动作微调](docs/beginner/emotion-batch-finetune.md)：两批互补分组、每动作从 base 独立训练、5000 次预算与平台期早停；配置、完整参数和运行指令。

## 1. 完整流程与阶段含义

```mermaid
flowchart TD
    A[Blender L0 BVH] --> B[50 fps NPZ]
    B --> C[manifest.json + motions/ 训练数据集]
    C --> D[Stage 1 基础策略]
    D --> E[评测并生成 mastered / challenging 分层]
    E --> F[Stage 2 PACE / STAR]
    F --> G[可选 Stage 2.5 固定下肢参考]
    F --> H[可选 Stage 3 Blender 全身跟踪]
    D --> I[play / eval]
    F --> I
    G --> I
    H --> I
    I --> J[策略 ONNX + 同名 YAML]
    B --> K[参考 motion ONNX]
    J --> L[部署包]
    K --> L
    L --> M[MuJoCo sim2sim + 参考影子视频]
```

**已有兼容 `.pt` checkpoint 时，完成环境和数据准备后可直接进入第 7 节；已有策略 `.onnx` 及同名 `.yaml` 时，可从第 8.2 节进入 sim2sim。**ONNX 不能代替 `.pt` 用于恢复训练或 MJLab 的 `play.py`。

| 名称 | 学什么 / 做什么 | 主要入口 |
| --- | --- | --- |
| Stage 1 | 下肢跟踪 motion，上身跟踪平滑随机目标，建立基础控制能力 | `train.py` + `tracking-base-l0` |
| Stage 2 | PACE 保持已掌握片段的能力，STAR 加强困难片段 | `stratify_l0_motions.py`、`tracking-pace-star-l0` |
| Stage 2.5 | 固定下肢参考；每个 episode 的上身目标以 50% 概率选随机目标、50% 选 Blender motion | `scripts/stage25/` |
| Stage 3 | 使用 Blender motion 的全部 21 个关节进行全身跟踪微调 | `cfg/stage3_blender.yaml` |
| play / eval | 在训练环境中观察或评测 `.pt` checkpoint | `play.py` / `eval.py` |
| sim2sim | 导出的 ONNX 策略在独立 MuJoCo 中执行参考 motion | `scripts/deploy/sim2sim.sh` |

Stage 2.5 和 Stage 3 是从 Stage 2 出发的不同分支，**不要求先 2.5 再 3**。Stage 1 的 PPO-ROA `train → adapt → finetune` 是其内部三个阶段，不要与项目的 Stage 1/2/3 混淆。

## 2. 准备代码和环境

### 2.1 Linux 主机

需要 NVIDIA 驱动、Docker，以及能使用 `--device nvidia.com/gpu=0` 的 NVIDIA Container Toolkit/CDI 配置。每次 GPU 作业前检查 `nvidia-smi`，选择没有其他计算任务的 GPU。

```bash
git clone --branch devel-sc https://github.com/luvbotics/l0_mimic-lite.git
cd l0_mimic-lite
git rev-parse HEAD
nvidia-smi
```

该仓库当前为私有，克隆需要访问权限。此前维护版本位于 `NewYeYeah/l0-mimic-lite-maintenance` 的 `delvel-sc` 分支；注意两处分支名的拼写不同。新机器可按[当前 Docker 安装指南](docs/beginner/docker环境构建文档.md)从公开 CUDA 镜像构建。下文的 `docker/mjlab/build.sh` 是另一条历史环境构建路径：镜像名默认 `l0-mimic-lite-mjlab:2.3.2`，需要名为 `isaaclab:2.3.2` 的基础镜像，或原环境基础镜像归档；已有镜像也可直接启动：

```bash
TAR_PATH=/absolute/path/to/isaaclab-2.3.2.tar bash docker/mjlab/build.sh
```

基础镜像缺失时，`build.sh` 加载归档，并将其中的 `127.0.0.1:5000/nvidia/isaac-lab:2.3.2` 标记为 `isaaclab:2.3.2`。其他归档需先正确标记；Dockerfile 的 `FROM` 固定为 `isaaclab:2.3.2`。构建会下载系统/Python 依赖；运行期使用本地模型和动作资产。

镜像使用 Python 3.12、PyTorch 2.10、MJLab 1.3.0、Warp 1.12.0，具体依赖见 [pyproject.toml](pyproject.toml) 和 [Docker 环境配置](docker/mjlab/pyproject.toml)。`docker/mjlab/vendor/` 已提供 `any4hdmi`、`mjhub` 源码。

### 2.2 启动容器并设置路径

在**主机仓库根目录**执行，把动作路径换成真实绝对路径：

```bash
export REPO="$PWD"
export MOTIONS=/absolute/path/to/motions
export WARP_CACHE="$REPO/.cache/warp"
mkdir -p "$MOTIONS" "$WARP_CACHE"
GPU=0 bash docker/mjlab/run.sh bash
```

仓库挂载到 `/workspace/l0_mimic-lite`，动作目录在容器内保持相同绝对路径。`GPU=0,1` 可暴露两张卡，容器内编号通常从 0 开始。`run.sh` 的默认目录来自原作者机器，新机器应显式设置上面的变量。

进入**容器后**，以下示例均从仓库根目录运行。设置本次实验路径，后续章节沿用这些变量：

```bash
cd /workspace/l0_mimic-lite
set -euo pipefail
export ROOT="$PWD"
export DATA=/absolute/path/to/motions
export EXP="$ROOT/projects/mimic-lite/experiments/$(date +%Y%m%d)_bvh_reproduce"
export MODEL="$ROOT/l0_v5_description/mjcf/l0.xml"
export SIM_MODEL="$ROOT/l0_v5_description/mjcf/l0.xml"
export BVH="$DATA/motion_luvbot"
export NPZ="$DATA/motion_luvbot_npz_50fps"
export L0_TRAIN_DATASET="$DATA/motion_luvbot_dataset"
mkdir -p "$EXP/records" "$EXP/configs" "$EXP/videos" "$EXP/onnx"
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 MIMIC_LITE_LOCAL_ASSETS_ONLY=1
export MUJOCO_GL=egl
aa-discover-projects
aa-project enable mimic_lite
python -c 'import torch, mujoco, mjlab; print("CUDA:", torch.cuda.is_available(), "MuJoCo:", mujoco.__version__)'
git rev-parse HEAD > "$EXP/records/source_commit.txt"
python -m pip freeze > "$EXP/records/python_packages.txt"
```

`DATA` 应与主机挂载的 `MOTIONS` 一致。新终端/容器中需重新设置变量。首次运行会生成 FK/Warp 缓存，通常较慢。

## 3. BVH → NPZ → 训练数据集

### 3.1 转换为 50 fps NPZ

转换器针对**已按 L0 骨架导出的 Blender BVH**：单位为米、Z 轴向上；`base` 为浮动基座，可直接作为根节点，也可位于静止单位根节点 `__0` 下；存在与模型一致的 21 个关节节点。已知拼写 `left_eblow_roll_joint` 按名称映射为 `left_elbow_roll_joint` 并写入报告，两种拼写同时出现时拒绝转换。位置通道已经包含 `OFFSET`，非基座节点不应带额外平移动画，旋转按通道顺序解释。普通人体 BVH 应先做机器人重定向。

```bash
python projects/mimic-lite/scripts/convert_l0_bvh_to_npz.py \
  --input "$BVH" --output "$NPZ" --model "$MODEL" --fps 50
```

从旧 V2 骨架高度迁移到 V5 时，首帧落地通常需要约 0.116 m 的固定
基座高度修正。此时应显式增加 `--max-root-z-shift 0.15`；默认 0.02 m
安全阈值保持不变，避免普通转换静默接受异常骨架。

`--input` 可以是单个 BVH 或目录，目录模式不递归。脚本只依赖 NumPy 和 MuJoCo，使用 CPU；已有同名输出时拒绝覆盖。

```text
motion_luvbot_npz_50fps/
├── L0_hello1.npz
├── ...
├── reports/L0_hello1.json
└── conversion_summary.json
```

NPZ 含 `qpos[T,28]`、`qvel[T,27]`、`joint_pos[T,21]`、`joint_vel[T,21]`、`joint_names`、`fps`、`time_s`、根位置和 `wxyz` 四元数，以及源文件和模型 XML 哈希。旋转用 SLERP，关节角展开后插值；**保留原动作速度**，末帧时间最多有半个目标帧的舍入差。

每段仅施加一次固定的基座高度偏移，使首帧最低脚底位于地面。多轴旋转投影到机器人单轴关节，超限角度保留、不自动裁剪；报告记录超限量和投影偏差。转换成功不代表已通过接触可行性或策略跟踪验证。

Windows 下若 MuJoCo 无法打开中文模型路径，把完整 `l0_v5_description/` 放到 ASCII 路径，再用 `--model D:/.../l0_v5_description/mjcf/l0.xml` 指定。

### 3.2 制作训练数据集

**sim2sim 的 motion 导出可直接读取单个 NPZ；训练配置需要包含 `manifest.json` 的数据集根目录。**

```bash
python projects/mimic-lite/scripts/convert_l0_v2_qpos_dataset.py \
  "$NPZ" "$L0_TRAIN_DATASET" --mjcf "$MODEL"
```

```text
motion_luvbot_dataset/
├── manifest.json          # 模型、关节顺序、0.02 s timestep
└── motions/
    ├── L0_hello1.npz
    └── ...
```

打包脚本将训练 NPZ 精简为 `qpos`，其余由 manifest 和 FK 提供。输入应统一为 50 fps；它不会替混合帧率输入逐个重采样。输出目录应是新目录，正常流程不需要 `--overwrite`。

原数据若有经过验证的 `foot_contact` 等字段，后续需要它们时，生成 manifest 后保留完整 NPZ：

```bash
cp "$NPZ"/*.npz "$L0_TRAIN_DATASET/motions/"
```

复制不会生成标签。**BVH 转换器不生成 `foot_contact`**，这影响 Stage 3 历史配方；不要给跳跃动作统一填“双脚接触”。

### 3.3 注册自己的 motion 配置

```bash
cat > projects/mimic-lite/cfg/task/motion/l0/my_bvh.yaml <<'YAML'
# @package task.command
motion_cfgs:
  my_bvh:
    path: ${oc.env:L0_TRAIN_DATASET}
    weight: 1.0
    full_motion: true
YAML
```

后续使用 `task/motion=l0/my_bvh`。原有 `l0/filtered_v1` 混合四个历史数据集，默认路径在 `/data/home/zsj/motions/`；克隆代码不会下载数据。复现原训练集需准备相同数据并修改路径，用 7 个短动作训练出的策略不等同于原大数据集策略。

## 4. Stage 1：训练基础策略

每次 GPU 作业前检查 `nvidia-smi`。示例默认一张卡、每卡 4096 个环境；显存不足先降低环境数。主线是 PPO-ROA `train → adapt → finetune`，随后转换为 Stage 2 可加载的 student。

```bash
COMMON=(task=tracking-base-l0 task/motion=l0/my_bvh backend=mjlab
        task.num_envs=4096 wandb.mode=offline)
```

### 4.1 先做 16 环境 × 2 次更新检查

```bash
nvidia-smi
python projects/mimic-lite/scripts/train.py "${COMMON[@]}" \
  +exp=ppo_roa/train task.num_envs=16 total_iters=2 \
  checkpoint_interval=2 upload_interval=2 wandb.mode=disabled \
  hydra.run.dir="$EXP/stg1_smoke" 2>&1 | tee "$EXP/records/stg1_smoke.log"
```

应看到环境初始化、两次更新完成，以及 `$EXP/stg1_smoke/checkpoint_latest.pt`。这只验证流程。再用计划环境数做两次更新，确认显存容量后正式训练。

### 4.2 train：8500 次更新

```bash
python projects/mimic-lite/scripts/train.py "${COMMON[@]}" \
  +exp=ppo_roa/train total_iters=8500 \
  hydra.run.dir="$EXP/stg1_train" 2>&1 | tee "$EXP/records/stg1_train.log"
export STG1_TRAIN_CKPT="$(readlink -f "$EXP/stg1_train/checkpoint_latest.pt")"
```

此阶段同时训练 teacher 和 student。上身随机目标幅度随课程增加，后续要接续**实际达到的幅度**，不能无条件填写 1.0。定义读取当前阶段日志的函数：

```bash
read_scale() {
  python - "$1" <<'PY'
import re, sys
from pathlib import Path
values = re.findall(r'(?:alpha_pos|position_scale)=([0-9.]+)', Path(sys.argv[1]).read_text())
if not values:
    raise SystemExit('没有找到课程幅度，请检查对应阶段的完整日志')
print(values[-1])
PY
}
export SCALE="$(read_scale "$EXP/records/stg1_train.log")"
```

### 4.3 adapt：500 次更新

```bash
python projects/mimic-lite/scripts/train.py "${COMMON[@]}" \
  +exp=ppo_roa/adapt total_iters=500 \
  checkpoint_path="$STG1_TRAIN_CKPT" checkpoint_load_mode=transfer \
  task.command.position_scale_start="$SCALE" \
  hydra.run.dir="$EXP/stg1_adapt" 2>&1 | tee "$EXP/records/stg1_adapt.log"
export STG1_ADAPT_CKPT="$(readlink -f "$EXP/stg1_adapt/checkpoint_latest.pt")"
export SCALE="$(read_scale "$EXP/records/stg1_adapt.log")"
```

### 4.4 finetune：1000 次更新

```bash
python projects/mimic-lite/scripts/train.py "${COMMON[@]}" \
  +exp=ppo_roa/finetune total_iters=1000 \
  checkpoint_path="$STG1_ADAPT_CKPT" checkpoint_load_mode=transfer \
  task.command.position_scale_start="$SCALE" \
  hydra.run.dir="$EXP/stg1_finetune" 2>&1 | tee "$EXP/records/stg1_finetune.log"
export STG1_CKPT="$(readlink -f "$EXP/stg1_finetune/checkpoint_latest.pt")"
export SCALE="$(read_scale "$EXP/records/stg1_finetune.log")"
printf '%s\n' "$STG1_CKPT" "$SCALE" > "$EXP/records/stg1_result.txt"
```

### 4.5 转换 student checkpoint

PPO-ROA 保存 `encoder_student` / `actor_student`，Stage 2 普通 PPO 需要对应的 `actor`。使用专用转换入口，不要仅重命名：

```bash
export STUDENT_CKPT="$EXP/stg1_student.pt"
python projects/mimic-lite/scripts/convert_roa_student_checkpoint.py \
  task=tracking-base-l0 task/motion=l0/my_bvh backend=mjlab \
  src_checkpoint="$STG1_CKPT" output_path="$STUDENT_CKPT" \
  task.num_envs=16 hydra.run.dir="$EXP/convert_student"
```

**可选单阶段路线：**`+exp=ppo/train` 直接训练 `roa_student` 结构的普通 PPO actor，默认 4000 次更新，不需上述转换；其 Stage 2 使用 `stratify_l0` + `ppo/pace_star`。三阶段路线使用 `stratify_l0_roa` + `ppo/pace_star_roa` 系列。两者分别使用 `command` 和 `command_short` 输入，接续时保留对应架构与 normalization。

### 4.6 输出、恢复与多卡

`hydra.run.dir` 下保存 `.hydra/`、`cfg.yaml`、本地指标和 `checkpoint_latest.pt` 链接。实际 checkpoint 通常在该运行的 `wandb/.../files/` 中，用 `readlink -f` 获取路径，复制时保留配置和日志。

| `checkpoint_load_mode` | 用途 |
| --- | --- |
| `transfer` | 开始新阶段，加载权重，去掉优化器、更新进度和 PACE 状态 |
| `resume` | 接续同阶段已有状态；ROA 与普通 PPO 的保存项不同 |
| `eval` | play / eval / export，加载推理所需状态 |

`total_iters` 是**本次启动执行的循环次数**。resume 恢复内部进度，但不表示“到这个全局编号停止”；新阶段使用独立目录，不要仅凭 checkpoint 文件名推断训练总量。

多卡先以 `GPU=0,1` 启动容器，再使用：

```bash
python -m torch.distributed.run --nproc_per_node=2 --master_port=29501 \
  projects/mimic-lite/scripts/train.py "${COMMON[@]}" \
  +exp=ppo_roa/train total_iters=8500 hydra.run.dir="$EXP/stg1_train_ddp"
```

`task.num_envs` 是每 rank 的数量，两卡 × 4096 = 8192 个总环境。GPU 数、环境数、初始化和种子都需记录。

## 5. Stage 2：分层、PACE 与 STAR

### 5.1 生成分层文件

```bash
export ROLE_MAP="$EXP/motion_roles.json"
python projects/mimic-lite/scripts/stratify_l0_motions.py \
  --config-name stratify_l0_roa \
  task=tracking-pace-star-l0 task/motion=l0/my_bvh backend=mjlab \
  checkpoint_path="$STUDENT_CKPT" stage1_upper_position_scale="$SCALE" \
  motion_role_output="$ROLE_MAP" stratify_trials=5 task.num_envs=256 \
  hydra.run.dir="$EXP/stratify" 2>&1 | tee "$EXP/records/stratify.log"
```

默认按 10 秒片段评测 5 次，结合完成度与脚端误差生成 `mastered` / `challenging`。角色文件绑定数据集、片段长度和评测策略；修改数据后应重新生成。

**数据太少或全部属于同一类时可能报错。**应增加有代表性的动作，或使用已有兼容 Stage 2 checkpoint 接续后续工作。不要为启动训练手工把一半动作标为困难。

### 5.2 PACE 预热：500 次更新

```bash
STG2_COMMON=(task=tracking-pace-star-l0 task/motion=l0/my_bvh backend=mjlab
             +exp=ppo/pace_star_roa_balanced task.num_envs=4096 wandb.mode=offline
             task.command.motion_role_path="$ROLE_MAP"
             task.command.stage2_upper_position_scale="$SCALE")
python projects/mimic-lite/scripts/train.py "${STG2_COMMON[@]}" \
  checkpoint_path="$STUDENT_CKPT" checkpoint_load_mode=transfer \
  algo.star_enabled=false total_iters=500 checkpoint_interval=100 upload_interval=100 \
  hydra.run.dir="$EXP/stg2_pace" 2>&1 | tee "$EXP/records/stg2_pace.log"
export PACE_CKPT="$(readlink -f "$EXP/stg2_pace/checkpoint_latest.pt")"
```

### 5.3 PACE + STAR：继续 5000 次更新

```bash
python projects/mimic-lite/scripts/train.py "${STG2_COMMON[@]}" \
  checkpoint_path="$PACE_CKPT" checkpoint_load_mode=resume \
  algo.star_enabled=true total_iters=5000 \
  hydra.run.dir="$EXP/stg2_star" 2>&1 | tee "$EXP/records/stg2_star.log"
export STG2_CKPT="$(readlink -f "$EXP/stg2_star/checkpoint_latest.pt")"
```

先比较预热前后对已掌握动作的保留情况，再做长训练。这里的迭代数是配方示例；复现历史 `checkpoint_10000` 要读取那次运行的 `cfg.yaml` 与启动记录，恢复更新数、课程和数据。

| 配方 | 用途 |
| --- | --- |
| `ppo/pace_star` | 单阶段 Stage 1 actor 的 Stage 2 |
| `ppo/pace_star_roa` | 转换后的 PPO-ROA student 的 Stage 2 |
| `ppo/pace_star_roa_balanced` | 调整困难片段采样、脚端抬升和支撑多边形奖励 |
| `ppo/pace_star_roa_jump_dynamics_curriculum_mirror` | 镜像、跳跃课程及接触标签相关实验配方 |
| `ppo/pace_star_roa_mirror_heighttracking` | 镜像配方加对称脚高跟踪，见 [Stage 3 说明](docs/stage3-blender.md) |

镜像语义和角色文件要求见 [Stage 2 reference mirror](docs/stage2-reference-mirror.md)。更换配方时同时检查数据标签要求。

## 6. 可选微调：Stage 3 与 Stage 2.5

### 6.1 Stage 3：有接触标签的历史配方

Stage 3 跟踪全部 21 个参考关节，关闭 PACE/STAR 和镜像，冻结 rollout normalization，默认训练 500 次更新。独立配置为 `stage3_blender.yaml`，不需再传 `+exp`。

此配方要求每个 `motions/*.npz` 含 `qpos`、`joint_pos`、`fps` 和 **`foot_contact[T,2]`**（左脚、右脚，0/1）。标签用于飞行奖励、飞行片段采样和分相位 root-Z 终止，不能仅关闭 `require_reference_contact_mask` 就绕过。

```bash
export L0_BLENDER_MOTIONS="$L0_TRAIN_DATASET"
export L0_STAGE2_CHECKPOINT="$STG2_CKPT"
export L0_EXPERIMENT_ROOT="$ROOT/projects/mimic-lite/experiments"
python projects/mimic-lite/scripts/train.py --config-name stage3_blender \
  task.num_envs=16 total_iters=2 checkpoint_interval=2 upload_interval=2 \
  wandb.mode=disabled hydra.run.dir="$EXP/stg3_smoke"
python projects/mimic-lite/scripts/train.py --config-name stage3_blender \
  task.num_envs=4096 hydra.run.dir="$EXP/stg3_train" \
  2>&1 | tee "$EXP/records/stg3_train.log"
export STG3_CKPT="$(readlink -f "$EXP/stg3_train/checkpoint_latest.pt")"
```

历史验证初始化为 `k16190jj/checkpoint_10000.pt`，SHA256 为 `b85469dba25d4fe66489f4dbda547d284fa18fb2a8ec3a67e3b30ca6423a7dca`。此 checkpoint 和原 45 条 Blender 动作不随 Git 提供。奖励变体见 [docs/stage3-blender.md](docs/stage3-blender.md)。

### 6.2 只有新 BVH、没有接触标签时

普通 BVH 数据可先做**不依赖接触标签的全身跟踪微调**。下面生成本地变体：关闭依赖标签的飞行奖励/采样，root-Z 改用普通误差门限；能从运动学推断参考接触的奖励保留。它用于自己的数据，不等同于历史 Stage 3 实验。

先设置 6.1 中的三个 `L0_*` 环境变量，再执行：

```bash
python - <<'PY'
import os
from pathlib import Path
from omegaconf import OmegaConf
root, exp = Path(os.environ['ROOT']), Path(os.environ['EXP'])
cfg = OmegaConf.load(root / 'projects/mimic-lite/cfg/stage3_blender.yaml')
cfg.task.command.require_reference_contact_mask = False
cfg.task.command.reference_contact_key = None
cfg.task.command.flight_acquisition_fraction = 0.0
for name in ('flight_root_z', 'flight_root_vz', 'flight_common_clearance'):
    cfg.task.reward.loco[name].enabled = False
cfg.task.termination.root_z_error = {
    '_target_': 'cum_body_z_error', 'body_names': 'base_link',
    'min_steps': 10, 'threshold': 0.08,
}
OmegaConf.save(cfg, exp / 'configs/stage3_bvh.yaml')
PY
python projects/mimic-lite/scripts/train.py \
  --config-path "$EXP/configs" --config-name stage3_bvh \
  task.num_envs=16 total_iters=2 checkpoint_interval=2 upload_interval=2 \
  wandb.mode=disabled hydra.run.dir="$EXP/stg3_bvh_smoke"
python projects/mimic-lite/scripts/train.py \
  --config-path "$EXP/configs" --config-name stage3_bvh \
  task.num_envs=4096 hydra.run.dir="$EXP/stg3_bvh_train" \
  2>&1 | tee "$EXP/records/stg3_bvh_train.log"
export STG3_CKPT="$(readlink -f "$EXP/stg3_bvh_train/checkpoint_latest.pt")"
```

跳跃等动作需要历史配方的飞行约束时，应补充经检查的接触标签，再使用 6.1。

### 6.3 Stage 2.5：固定下肢参考、混合上身跟踪

Stage 2.5 从兼容 Stage 2 初始化，生成膝弯曲 0/15/30/45/60 度的五组参考；实际 12 个下肢关节仍由策略控制。每个 episode 独立选择随机上身目标或 Blender 上身 motion。

**当前 `build_data.py` 固定检查 45 条原始 motion，输出 225 条。**`--source` 是直接包含 45 个完整 NPZ 的目录，每个 NPZ 必须含 `qpos`、`fps=50`；不能传入只有 7 条的目录，或被精简为仅 `qpos` 的目录。

```bash
export STAGE25_SOURCE=/absolute/path/to/45_blender_npz
export STANCE_DATA="$DATA/stage25_stance_data"
python projects/mimic-lite/scripts/stage25/build_data.py \
  --model "$MODEL" --source "$STAGE25_SOURCE" --output "$STANCE_DATA"
```

历史 manifest 和启动器绑定了原服务器路径。下面修正模型路径、生成本地配置，然后使用统一的 `train.py`：

```bash
python - <<'PY'
import json, os
from pathlib import Path
from omegaconf import OmegaConf
root, exp = Path(os.environ['ROOT']), Path(os.environ['EXP'])
stance = Path(os.environ['STANCE_DATA'])
for knee in (0, 15, 30, 45, 60):
    path = stance / f'knee_{knee:02d}/manifest.json'
    manifest = json.loads(path.read_text())
    manifest['mjcf'] = os.environ['MODEL']
    path.write_text(json.dumps(manifest, indent=2))
cfg = OmegaConf.load(root / 'projects/mimic-lite/scripts/stage25/finetune.yaml')
cfg.checkpoint_path = os.environ['STG2_CKPT']
cfg.task.command.motion_cfgs = {
    f'pose_{k}': {'path': str(stance / f'knee_{k:02d}'), 'weight': .2, 'full_motion': True}
    for k in (0, 15, 30, 45, 60)
}
# 当前普通 PPO 使用此字段；历史 freeze_vecnorm 字段在普通 PPO 中被忽略。
cfg.algo.freeze_rollout_vecnorm = True
cfg.wandb.id = None
cfg.wandb.mode = 'offline'
cfg.hydra.run.dir = str(exp / 'stg25_train')
OmegaConf.save(cfg, exp / 'configs/stage25_local.yaml')
PY
python projects/mimic-lite/scripts/train.py \
  --config-path "$EXP/configs" --config-name stage25_local \
  task.num_envs=16 total_iters=2 checkpoint_interval=2 upload_interval=2 \
  wandb.mode=disabled hydra.run.dir="$EXP/stg25_smoke"
python projects/mimic-lite/scripts/train.py \
  --config-path "$EXP/configs" --config-name stage25_local \
  task.num_envs=4096 total_iters=1000 hydra.run.dir="$EXP/stg25_train" \
  2>&1 | tee "$EXP/records/stg25_train.log"
export STG25_CKPT="$(readlink -f "$EXP/stg25_train/checkpoint_latest.pt")"
```

这是适配当前代码与路径的方式，显式冻结字段和每卡环境数应记入新实验。原服务器审计/两卡启动流程及历史设置见 [Stage 2.5 README](projects/mimic-lite/scripts/stage25/README.md)。其 `run.sh` 固定 GPU 6/7 和原路径，新机器不要直接照搬。

## 7. play 和 eval

### 7.1 从选中的 checkpoint 恢复配置

`checkpoint_path=...` **只指定加载权重，不会自动替换传入的任务配置**。不同阶段的网络输入、normalization 和数据配置不同，建议先从实际 checkpoint 提取配置，再选择本次 motion。

```bash
export CKPT="$STG2_CKPT"  # 可换成 STG3_CKPT、STG25_CKPT 或已有 .pt 的绝对路径
python - <<'PY'
import os
from pathlib import Path
import torch
from omegaconf import OmegaConf
exp = Path(os.environ['EXP'])
state = torch.load(os.environ['CKPT'], map_location='cpu', weights_only=False)
cfg = OmegaConf.create(OmegaConf.to_container(state['cfg'], resolve=True))
OmegaConf.set_struct(cfg, False)
cfg.checkpoint_path = os.environ['CKPT']
cfg.checkpoint_load_mode = 'eval'
cfg.task.num_envs = 1
cfg.headless = cfg.app.headless = True
cfg.app.enable_cameras = True
cfg.task.enable_cameras = True
cfg.task.command.start_from_zero = True
cfg.task.command.motion_cfgs = {
    'preview': {'path': os.environ['L0_TRAIN_DATASET'], 'weight': 1.0, 'full_motion': True}
}
# 本次 play 观察 BVH 全身目标，而非训练时的随机上身目标。
cfg.task.command.use_motion_upper_body = True
cfg.task.command.upper_motion_probability = 1.0
for key, value in [('motion_role_path', None), ('reference_mirror_augmentation', False),
                   ('flight_acquisition_fraction', 0.0)]:
    if key in cfg.task.command:
        cfg.task.command[key] = value
for key in ('pace_enabled', 'star_enabled'):
    if key in cfg.algo:
        cfg.algo[key] = False
cfg.export_policy = False
cfg.export_only = False
cfg.render_seconds = 10
cfg.render_path = str(exp / 'videos/play.mp4')
cfg.hydra = {'job': {'chdir': True}, 'run': {'dir': str(exp / 'play')}}
OmegaConf.save(cfg, exp / 'configs/playback.yaml')
PY
```

历史配置若要求接触标签，预览数据也必须有这些字段。**用无标签 BVH 预览历史 Stage 3 或依赖标签的 Stage 2 checkpoint 时**，再执行下面的适配；使用原标注数据时跳过。该操作只调整本次预览的参考采样、奖励和终止条件，保留策略权重与输入结构：

```bash
python - <<'PY'
import os
from pathlib import Path
from omegaconf import OmegaConf
path = Path(os.environ['EXP']) / 'configs/playback.yaml'
cfg = OmegaConf.load(path)
for key, value in [('require_reference_contact_mask', False), ('reference_contact_key', None),
                   ('flight_acquisition_fraction', 0.0)]:
    if key in cfg.task.command:
        cfg.task.command[key] = value
for name in ('flight_root_z', 'flight_root_vz', 'flight_common_clearance'):
    if name in cfg.task.reward.loco:
        cfg.task.reward.loco[name].enabled = False
root_z = cfg.task.termination.get('root_z_error', {})
if 'phase' in str(root_z.get('_target_', '')):
    cfg.task.termination.root_z_error = {
        '_target_': 'cum_body_z_error', 'body_names': 'base_link',
        'min_steps': 10, 'threshold': 0.08,
    }
OmegaConf.save(cfg, path)
PY
```

checkpoint 不保存当前代码的机器人 PD 实现，仍需核对资产版本。

### 7.2 录制 play 视频

```bash
python projects/mimic-lite/scripts/play.py \
  --config-path "$EXP/configs" --config-name playback
```

输出 `$EXP/videos/play.mp4`。多个动作时环境按配置抽样；只看一个文件，在 `playback.yaml` 的 `task.command.motion_cfgs.preview` 下增加 `filenames: [L0_hello1.npz]`。

有桌面环境时可用 `headless=false app.headless=false render_seconds=0` 交互式 play。`docker/mjlab/run.sh` 不自动配置 X11 转发，远程服务器优先无窗口录像。

### 7.3 固定步数 eval

```bash
python projects/mimic-lite/scripts/eval.py \
  --config-path "$EXP/configs" --config-name playback \
  task.num_envs=256 ++eval_steps=1000 \
  ++eval_output="$EXP/eval_rollout.pt" \
  ++eval_summary_output="$EXP/eval_summary.json" hydra.run.dir="$EXP/eval"
```

这是固定步数 rollout，不等于逐个动作、等次数的完整评测。结合完成度、终止原因、身体/关节/手端误差和视频判断，不要只看奖励均值。

## 8. 导出策略 ONNX 与参考 motion ONNX

### 8.1 策略和同名 YAML

沿用从实际 checkpoint 提取的配置：

```bash
python projects/mimic-lite/scripts/play.py \
  --config-path "$EXP/configs" --config-name playback \
  export_policy=true export_only=true task.num_envs=1 \
  ++export_name_suffix=reproduce hydra.run.dir="$EXP/export"
```

输出位置固定为：

```text
projects/mimic-lite/scripts/exports/<task.name>/
├── policy-<wandb_run_id>-<checkpoint编号>-reproduce.onnx
└── policy-<wandb_run_id>-<checkpoint编号>-reproduce.yaml
```

以终端打印路径为准。两文件必须一起保留，YAML 包含关节顺序、PD、action scale 和参考配置。当前实现保存这两个文件，不要把脚本旧注释中的 traced `.pt` 当成必需输出。

### 8.2 统一 `command_short` 名称

当前部署打包器接受 `policy[399] + command[240] → action[21]`。若原生导出使用 `command_short`，在副本中适配名称并验证数值一致。先指定实际导出文件：

现有旧 PD Stage 2 验证策略为 **`o47xcbco/checkpoint_10000`**。若已取得它的 `checkpoint_10000.onnx` 和 `checkpoint_10000.yaml`，直接将下面的 `POLICY` 指向该 ONNX；无需重做第 7 节或第 8.1 节。该模型不随 Git 分发，ONNX 的 SHA256 为 `b1ae9fcc7532f71f48419885d41a93439661020bc808497c6fa6edc7408b3933`，同名 YAML 的 SHA256 为 `1cd3583d19ce606fc0c4854816f161453c4ac2bc21931d8213cc51a2530041fb`。

```bash
export POLICY=/absolute/path/to/exported/policy-run-checkpoint-reproduce.onnx
python - "$POLICY" "$EXP/onnx/policy.onnx" <<'PY'
from pathlib import Path
import shutil, sys
import numpy as np
import onnx
import onnxruntime as ort
src, dst = map(Path, sys.argv[1:])
model = onnx.load(str(src))
names = {v.name for v in model.graph.input}
assert names in ({'policy', 'command'}, {'policy', 'command_short'}), names
if 'command_short' in names:
    for value in list(model.graph.input) + list(model.graph.value_info):
        if value.name == 'command_short':
            value.name = 'command'
    for node in model.graph.node:
        for i, name in enumerate(node.input):
            if name == 'command_short':
                node.input[i] = 'command'
onnx.checker.check_model(model)
onnx.save(model, str(dst))
shutil.copy2(src.with_suffix('.yaml'), dst.with_suffix('.yaml'))
a = ort.InferenceSession(str(src), providers=['CPUExecutionProvider'])
b = ort.InferenceSession(str(dst), providers=['CPUExecutionProvider'])
rng = np.random.default_rng(42)
for _ in range(32):
    feed = {v.name: rng.standard_normal(v.shape).astype(np.float32) for v in a.get_inputs()}
    adapted = {('command' if k == 'command_short' else k): v for k, v in feed.items()}
    np.testing.assert_array_equal(a.run(None, feed)[0], b.run(None, adapted)[0])
print('POLICY_INPUT_ALIAS_PARITY_PASS')
PY
```

这只是接口名称适配，不修改权重。若输入维度不同，应检查导出架构，不能靠改名修复。

### 8.3 参考 NPZ → motion ONNX

```bash
export MOTION_NPZ="$NPZ/L0_hello1.npz"  # 换成要执行的动作
python projects/mimic-lite/scripts/deploy/export_motion_to_onnx.py \
  --motion-file "$MOTION_NPZ" --model "$MODEL" --target-fps 50 \
  --policy-config "$EXP/onnx/policy.yaml" \
  --output-path "$EXP/onnx/reference_motion.onnx"
```

策略 ONNX 是控制器；motion ONNX 是参考轨迹。换动作时重新导出 motion，并重新生成部署包。
V5 的 MJCF 关节顺序与策略 ABI 不同，`--policy-config` 会按名称把 motion 的关节字段重排为策略顺序；不要省略。

## 9. sim2sim 与参考影子录像

### 9.1 打包部署文件

部署 shell 默认找仓库内另一个 venv，因此显式指定当前 Python：

```bash
export MIMIC_LITE_PYTHON="$(command -v python)"
export BUNDLE="$EXP/deploy/L0_hello1"
bash projects/mimic-lite/scripts/deploy/prepare_monolithic_deploy.sh \
  "$EXP/onnx/policy.onnx" "$EXP/onnx/reference_motion.onnx" "$BUNDLE"
```

| 输出文件 | 用途 |
| --- | --- |
| `policy.onnx` | `obs[1,560] → actions[1,21]`，包括参考索引与观测适配 |
| `motion.onnx` | 部署参考/时钟接口 |
| `rl_config.yaml` | 关节顺序、PD、action scale、频率 |
| `native_policy_deploy.onnx` | 两输入策略中间产物 |
| `native_motion_deploy.onnx` | 独立仿真与影子显示使用的完整参考 |

打包器从策略同名导出 YAML 按关节名读取并重排 PD、默认关节角和 action scale，不再内置旧 V2 PD。V5 bundle 因此使用实际导出策略的 V5 增益；任何关节缺失、重复或正则多重匹配都会直接拒绝打包。

核对本次 PD 和动作缩放：

```bash
python - "$EXP/onnx/policy.yaml" "$BUNDLE/rl_config.yaml" <<'PY'
import re, sys
import numpy as np
import yaml
with open(sys.argv[1]) as f: source = yaml.safe_load(f)
with open(sys.argv[2]) as f: deployed = yaml.safe_load(f)['RobotCfg']
names = deployed['joint_order_isaac']
assert names == source['joint_names_simulation']
policy_names = source['policy_joint_names']
np.testing.assert_allclose(deployed['action_scale'],
    [source['action_scale'][policy_names.index(n)] for n in names], atol=1e-6)
for src_key, dst_key in [('joint_kp', 'kps'), ('joint_kd', 'kds')]:
    expected = []
    for name in names:
        matches = [v for pattern, v in source[src_key].items() if re.fullmatch(pattern, name)]
        assert len(matches) == 1, (name, matches)
        expected.append(matches[0])
    np.testing.assert_allclose(deployed[dst_key], expected, atol=1e-6, rtol=1e-6)
print('PD_AND_ACTION_SCALE_PASS')
PY
```

### 9.2 执行完整动作并录像

```bash
DURATION=$(python - "$BUNDLE/native_motion_deploy.onnx" <<'PY'
import onnx, sys
metadata = {p.key: p.value for p in onnx.load(sys.argv[1]).metadata_props}
print(metadata['duration_s'])
PY
)
bash projects/mimic-lite/scripts/deploy/sim2sim.sh deploy \
  --policy "$BUNDLE/policy.onnx" --config "$BUNDLE/rl_config.yaml" \
  --reference-motion "$BUNDLE/native_motion_deploy.onnx" \
  --model "$SIM_MODEL" --duration "$DURATION" \
  --physics-dt 0.005 --action-delay 0 --action-alpha 1 \
  --tn-motor --seed 42 --no-randomization --headless --no-realtime \
  --record --record-path "$EXP/videos/L0_hello1_sim2sim_ghost.mp4" \
  --record-width 1280 --record-height 720 \
  --reference-ghost --reference-ghost-color 0.15 0.75 1.0 0.35 \
  2>&1 | tee "$EXP/records/L0_hello1_sim2sim.log"
```

视频 50 fps，白色为实际执行，青色半透明为参考。`--no-realtime` 加速计算，不改变播放速度。机器人从参考首帧姿态和速度初始化；独立测试多个动作不等于验证动作切换。

日志含根高度、倾角、上下身关节误差、手端误差等。`SIM2SIM_PASS` 仅表示程序完成，**不代表达到跟踪质量阈值**。原版 runner 将本控制步参考与推进后的实际状态比较，存在一控制周期（20 ms）的时间差；原始统计不应与离线按时间戳对齐的指标直接混用。

有桌面时，可将 `--headless --no-realtime` 换成 `--no-headless --realtime`。测试训练中的延迟、平滑与扰动，可另开一组 `--randomization` 实验，保留确定性结果作对照。

### 9.3 逐个测试整个目录

策略只准备一次，每个动作分别导出参考、打包和录像：

```bash
mkdir -p "$EXP/deploy" "$EXP/videos/batch" "$EXP/records/batch"
for motion in "$NPZ"/*.npz; do
  name=$(basename "$motion" .npz)
  bundle="$EXP/deploy/$name"
  python projects/mimic-lite/scripts/deploy/export_motion_to_onnx.py \
    --motion-file "$motion" --model "$MODEL" --target-fps 50 \
    --output-path "$EXP/onnx/${name}_motion.onnx"
  bash projects/mimic-lite/scripts/deploy/prepare_monolithic_deploy.sh \
    "$EXP/onnx/policy.onnx" "$EXP/onnx/${name}_motion.onnx" "$bundle"
  duration=$(python -c 'import onnx,sys; print({p.key:p.value for p in onnx.load(sys.argv[1]).metadata_props}["duration_s"])' \
    "$bundle/native_motion_deploy.onnx")
  bash projects/mimic-lite/scripts/deploy/sim2sim.sh deploy \
    --policy "$bundle/policy.onnx" --config "$bundle/rl_config.yaml" \
    --reference-motion "$bundle/native_motion_deploy.onnx" --model "$SIM_MODEL" \
    --duration "$duration" --physics-dt 0.005 --action-delay 0 --action-alpha 1 \
    --tn-motor --seed 42 --no-randomization --headless --no-realtime \
    --record --record-path "$EXP/videos/batch/${name}_ghost.mp4" \
    --record-width 1280 --record-height 720 --reference-ghost \
    2>&1 | tee "$EXP/records/batch/${name}.log"
done
```

Windows 无 Bash 时，可依次直接调用 `export_motion_to_onnx.py`、`prepare_robot_deploy_onnx.py`、`build_monolithic_robot_policy.py`、`validate_monolithic_sim2sim.py`，用各自 `--help` 查看参数。模型遵守第 3 节的 ASCII 路径说明，训练和独立 sim2sim 的 XML 不要混淆。

## 10. 常见问题与复查记录

| 现象 | 优先检查 |
| --- | --- |
| 启动时加载了错误的机器人 / 尝试下载模型 | 显式指定 L0 task，启用 `mimic_lite`，保留本地资产环境变量 |
| 找不到 `/data/home/zsj/...` | 历史 motion、manifest 或 Stage 2.5 路径尚未替换 |
| `Manifest not found` | 训练路径应指向数据集根目录，不是裸 NPZ 目录或 `motions/` |
| 缺少 `foot_contact` | 使用已标注数据，或按 6.2 选无标签变体 |
| Stage 2 缺少一类角色 | 检查数据覆盖与 Stage 1 能力，重新分层，不伪造标签 |
| checkpoint 模块加载失败 | 核对 PPO-ROA / PPO、输入名称、维度、load mode；不要忽略加载警告 |
| 部署拒绝 `command_short` | 按 8.2 适配导出副本并做数值校验 |
| PD 检查不通过 | checkpoint 导出 YAML 与资产或部署关节集合不一致，先核对实际导出配置 |
| 没有参考影子 | 使用 `deploy`、`native_motion_deploy.onnx` 和 `--reference-ghost` |
| GUI / EGL 错误 | 先用 headless；录像仍需要可用 OpenGL/EGL 和容器设备暴露 |
| 视频停在末帧 | 超过时长后参考钳制到末帧，从 motion 元数据读取 `duration_s` |

保留代码提交号、完整命令、`cfg.yaml`、输入 BVH/NPZ 哈希、模型 XML、初始化 checkpoint、角色 JSON、训练日志、ONNX/YAML、sim2sim 日志和视频。`.pt` 含 Python 配置对象，仅加载可信来源的 checkpoint。

CPU 转换测试：

```bash
python -m unittest discover -s projects/mimic-lite/tests -p 'test_l0_bvh_conversion.py' -v
```

在完整 MJLab 环境中，训练命令附加 `--cfg job --resolve` 可先检查 Hydra 配置而不启动训练；之后仍需 16 环境 × 2 次更新的运行检查。静态配置通过不等于训练成功。

## 11. 仓库入口索引

| 目录 / 文件 | 内容 |
| --- | --- |
| `projects/mimic-lite/cfg/` | task、motion、algo 与阶段配方 |
| `projects/mimic-lite/mimic_lite/assets/l0_v5.py` | V5 机器人与执行器配置，含兼容 PD、回退配置、限幅和 TN 曲线 |
| `l0_v5_description/` | V5 URDF、MJCF、网格、电机参数和验证报告 |
| `projects/mimic-lite/mimic_lite/tasks/` | 指令、观测、奖励、终止、motion 数据加载 |
| `projects/mimic-lite/mimic_lite_learning/` | PPO、PPO-ROA、PACE/STAR 等算法 |
| `projects/mimic-lite/scripts/` | 转换、训练、play、eval、分层 |
| `projects/mimic-lite/scripts/deploy/` | ONNX 导出、打包、sim2sim |
| `projects/mimic-lite/scripts/stage25/` | Stage 2.5 历史配方、数据构建和验证 |
| `projects/mimic-lite/experiments/` | 本地实验输出，Git 忽略 |
| `docker/mjlab/` | 构建/启动脚本和 vendored 依赖 |

工作区可能存在 `run_l0_*.sh` 等本地一次性启动器，它们被 Git 忽略，干净克隆中不保证存在。本文使用已提交的脚本和配置。
