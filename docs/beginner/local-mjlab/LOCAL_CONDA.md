# 方案 A：Ubuntu 本机 Conda 原生环境（不使用 Docker）

## 1. 环境前提

推荐 Ubuntu 22.04 / 24.04 x86_64、NVIDIA 独显和可正常工作的 NVIDIA 驱动。若是 Ubuntu 20.04，Conda Python 3.12 通常可绕过系统自带 Python 3.8，但旧系统库、驱动和编译工具链可能存在额外兼容性问题，不能保证与新系统完全一致。**不要求主机预装 CUDA Toolkit 12.8**：PyTorch 的 cu128 wheel 自带多数运行时库；如果 Warp JIT 报编译或 NVRTC 错误，再检查驱动及 CUDA 编译工具链。

当前使用的主要版本：Python 3.12、PyTorch 2.10.0 cu128、MJLab 1.3.0、Warp 1.12.0、MuJoCo 3.7.0、MuJoCo Warp 3.7.0.1；TorchRL 0.11.1 与 TensorDict 0.11.0 作为新增的配对约束，避免不受控升级。上述核心版本详见 [`constraints.txt`](../../../deployment/local_mjlab/constraints.txt)。

本项目原有 `.python-version` 是 `3.11`，但 `projects/mimic-lite/pyproject-mjlab.toml` 明确设置 `requires-python = "==3.12.*"`，故这里以 **Python 3.12** 为准。

### 1.1 驱动与系统库

```bash
nvidia-smi
lsb_release -a
uname -m
# 检查 Driver Version；建议使用与 CUDA 12.8 完整兼容的 NVIDIA 570+ 驱动分支。

sudo apt-get update
sudo apt-get install -y \
  git curl ca-certificates build-essential cmake ffmpeg \
  libgl1 libegl1 libgles2 libopengl0 libglib2.0-0 \
  libglfw3 libx11-6 libxext6 libsm6 libgomp1
```

> `nvidia-smi` 的 `CUDA Version` 是驱动对 CUDA API 的兼容上限提示，不等于当前 Conda 环境里安装的 PyTorch CUDA 版本。不要因这两个数字不同就重装驱动。

## 2. 创建独立 Conda 环境

项目应在你解压或克隆得到的**源码根目录**执行。本文用 `$ROOT` 表示这个目录；不要将 ZIP 文件本身当作工作目录。

```bash
cd /path/to/l0_mimic-lite-devel_zsj
export ROOT="$PWD"

# 若已有同名环境且准备删除，确认其中没有独立的重要文件后再执行：
# conda env remove -n active_adaption
conda create -n active_adaption python=3.12 pip -y
conda activate active_adaption

python -V            # Python 3.12.x
which python         # 应位于 .../envs/active_adaption/bin/python
```

**不建议**仅克隆现有 `mjlab` 环境后直接当作最终环境：旧环境可能已安装不兼容的 TorchRL、Warp 或 CUDA wheel。需要克隆时，仍必须在激活新环境后执行下一节安装与版本验证。

## 3. 安装依赖（根目录 TOML + 子项目 TOML + vendored 源码）

```bash
cd "$ROOT"
bash deployment/local_mjlab/install_python.sh
```

安装器具体顺序：

1. 检查 Python 3.12，安装 `uv`；
2. 从 PyTorch 官方 cu128 索引安装 `torch==2.10.0`；
3. 安装根目录 `pyproject.toml` 的 **`active_adaptation[mjlab]` extra**，包含 MJLab 1.3.0、Warp 1.12.0 等；
4. 安装仓库内 `docker/mjlab/vendor/mjhub` 源码与动作处理等补充依赖；
5. 对 vendored `any4hdmi` 和 `projects/mimic-lite` 使用 `--no-deps` 本地可编辑安装：二者的依赖在前面已安装，避免再次从 GitHub `main` 拉取不确定版本；
6. 执行 `pip check` 和核心包版本检查，并核验 `torch.version.cuda == "12.8"`。

该安装方式**不会安装** `active_adaptation[isaaclab]` / Isaac Sim，因为项目默认训练后端是 `backend=mjlab`。首次安装需要访问 PyPI、PyTorch wheel 站点；并非离线安装。

### 3.1 注册 mimic_lite

```bash
bash deployment/local_mjlab/register_project.sh
```

此步骤有必要：框架动态读取 `.cache/projects.json` 判断项目是否启用。缓存保存了绝对路径，所以代码从其他机器拷贝、Conda 环境变更之后，应重新注册；脚本会先备份旧 manifest 再重建。

### 3.2 环境验证

```bash
export MIMIC_LITE_LOCAL_ASSETS_ONLY=1
export HF_HUB_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
export MUJOCO_GL=egl

python deployment/local_mjlab/verify_env.py --require-gpu --check-model --strict
python -m pip check
python -m unittest discover -s projects/mimic-lite/tests \
  -p 'test_l0_bvh_conversion.py' -v
```

检查重点：`torch.cuda.is_available()` 应为 `true`；存在 `mimic_lite` 的 environment 与 learning 注册；MuJoCo 能加载 L0 XML，维度应为 `nq=28,nv=27`。以上验证仍不足以证明 PPO 的整条运行链路正常。

若暂时没有 GPU、仅需要转换 BVH，可用 `--check-model --strict`（去掉 `--require-gpu`）。

## 4. 准备本地数据（不要直接沿用服务器路径）

此 ZIP 中没有可训练的 `.bvh`、`.npz` 或 `.pt` checkpoint。准备自己的文件，例如：

```text
$ROOT/
├── dataset/
│   ├── ACT-0001/
│   │   └── action_a.bvh
│   ├── npz_50fps/               # 转换生成
│   └── train_dataset/           # 转换生成，带 manifest.json
└── checkpoints/
    └── base/
        └── checkpoint_xxxx.pt  # 若已有，单独复制进来
```

设置路径并转换（BVH 必须已重定向到该项目 L0 21 关节骨架；普通人体 BVH 不能直接拿来训练）：

```bash
cd "$ROOT"
export MODEL="$ROOT/projects/mimic-lite/mimic_lite/assets/l0_v2/xmls/l0_v2.xml"
export BVH="$ROOT/dataset/ACT-0001"
export NPZ="$ROOT/dataset/npz_50fps"
export L0_TRAIN_DATASET="$ROOT/dataset/train_dataset"
mkdir -p "$NPZ"

python projects/mimic-lite/scripts/convert_l0_bvh_to_npz.py \
  --input "$BVH" --output "$NPZ" --model "$MODEL" --fps 50

python projects/mimic-lite/scripts/convert_l0_v2_qpos_dataset.py \
  "$NPZ" "$L0_TRAIN_DATASET" --mjcf "$MODEL"
```

注意：`convert_l0_bvh_to_npz.py` 的目录输入只读该目录**直接子项**的 BVH，不递归。若动作位于多个 `ACT-*` 子目录，应逐个输入或先汇集到一个目录。输出已存在时脚本可能拒绝覆盖，请使用新输出目录。训练时给的是 `train_dataset` **根目录**，不是 `npz_50fps`、`train_dataset/motions`。

安装包已提供 `projects/mimic-lite/cfg/task/motion/l0/local_dataset.yaml`：

```yaml
# @package task.command
motion_cfgs:
  local_dataset:
    path: ${oc.env:L0_TRAIN_DATASET}
    weight: 1.0
    full_motion: true
```

该 YAML 通过环境变量读取当前数据集路径。**无需每次手动编辑配置**，训练时使用 `task/motion=l0/local_dataset`。

不要直接使用历史的 `l0/filtered_v1`：它包含 `/data/home/zsj/motions/...` 绝对路径，这些数据并未打包。

## 5. 两次更新的训练 smoke test

```bash
cd "$ROOT"
mkdir -p "$ROOT/projects/mimic-lite/experiments/local_smoke"
python projects/mimic-lite/scripts/train.py \
  task=tracking-base-l0 task/motion=l0/local_dataset backend=mjlab \
  +exp=ppo_roa/train task.num_envs=16 total_iters=2 \
  checkpoint_interval=2 upload_interval=2 \
  wandb.mode=disabled \
  hydra.run.dir="$ROOT/projects/mimic-lite/experiments/local_smoke"
```

应看到可用的 16 个并行环境、两次训练更新及 checkpoint 文件。若正常，再根据显存逐步提高 `task.num_envs`，之后再进行正式训练。`+exp=ppo_roa/train` 是从零训练示例，**不是**自动从 ONNX 续训；针对特定动作接续训练还需要兼容的 `.pt` 权重、任务配方和 checkpoint 加载模式。

可用以下命令检查 Hydra 完整配置而不启动真实训练：

```bash
python projects/mimic-lite/scripts/train.py \
  task=tracking-base-l0 task/motion=l0/local_dataset backend=mjlab \
  +exp=ppo_roa/train task.num_envs=16 total_iters=2 \
  wandb.mode=disabled --cfg job --resolve > /tmp/mimic-lite-resolved.yaml
```

## 6. 可视化及环境记录

```bash
# 使用日志实际保存的 tensorboard 目录（具体路径取决于 hydra.run.dir）
tensorboard --logdir "$ROOT/projects/mimic-lite/experiments" --port 6006

python -m pip freeze > "$ROOT/projects/mimic-lite/experiments/local_packages.txt"
```

`pip freeze` 是本次安装的审计记录，不一定能当作跨机器可复用的 lockfile（其中可能包含可编辑源码的绝对路径）。

## 7. 本机常见故障

| 现象 | 可能原因/处理 |
| --- | --- |
| `ModuleNotFoundError: mjlab` | 只装了根项目的普通依赖，未装 `[mjlab]` extra；重新运行安装器 |
| `Unknown project 'mimic_lite'` | 缺少子项目可编辑安装或 `.cache/projects.json` 未注册；运行 `register_project.sh` |
| `torch.cuda.is_available() == False` | 驱动、NVIDIA GPU 不可用或装成 CPU wheel；检查 `nvidia-smi` 和 `torch.version.cuda` |
| `undefined symbol` / TorchRL 导入失败 | TorchRL/TensorDict/PyTorch ABI 不匹配；先核对 `constraints.txt` 的配对版本 |
| `libEGL.so` / 渲染失败 | 系统 OpenGL/EGL 依赖或 GPU 显卡驱动不完整；先 `MUJOCO_GL=egl`、`headless=true` |
| `Manifest not found` | 错把裸 NPZ 目录当成训练数据集根目录 |
| 找不到 `/data/home/zsj` | 仍在使用服务器 YAML 或 Stage 2.5 专有启动脚本，改成本地路径 |
| `foot_contact` 缺失 | 数据转换没有生成接触标签；不能不加区分地运行依赖标签的 Stage 3 配方 |

原仓库文档中的 Stage 2.5 `scripts/stage25/run.sh`、`prepare_runtime.py` 等绑定了原服务器绝对路径，需按主 README 相应章节迁移，不能直接复用。
