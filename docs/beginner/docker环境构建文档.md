# 方案 B：本机独立构建 Docker 镜像（不依赖服务器 Isaac Lab 镜像）

## 0. 与原仓库 Docker 的区别

原仓库 `docker/mjlab/Dockerfile`：

- `FROM isaaclab:2.3.2`，要求先在原服务器加载 Isaac Lab tar；
- `docker/mjlab/build.sh` 默认读取 `/data/home/zsj/images/isaaclab-2.3.2.tar`；
- `docker/mjlab/run.sh` 默认 GPU 3、源代码 `/data/home/zsj/l0_mimic-lite`、动作 `/data/home/zsj/motions`，且使用 NVIDIA CDI 的 `--device nvidia.com/gpu=...` 风格。

**本方案全新文件在 `deployment/local_mjlab/`，不会覆盖以上历史文件。**

```text
本机源码 + 本机公开 CUDA 基础镜像
               |
               v
 nvidia/cuda:12.8.1-devel-ubuntu24.04
               |
               v
   Python 3.12 + Torch cu128 + MJLab 1.3.0
               |
               v
    本机源码 + vendored mjhub/any4hdmi
               |
               v
       l0-mimic-lite:local-cu128
```

并没有使用 Isaac Sim/Isaac Lab 的镜像或运行时。本方案针对 `backend=mjlab`；若后续需要 `backend=isaaclab`，需另行安装 Isaac Sim/Isaac Lab 环境，不能拿这份镜像直接运行 Isaac Lab 任务。

## 1. 主机条件与 Docker GPU Runtime

主机要求 Linux x86_64、NVIDIA GPU/驱动、Docker Engine，以及 NVIDIA Container Toolkit。驱动建议采用与 CUDA 12.8 完整兼容的 570+ 分支，具体取决于驱动发行版和内核。镜像的 CUDA Toolkit 版本是 12.8.1，与主机是否安装 `nvcc` 无关（主机只需要有效的 GPU 驱动）。

先检查：

```bash
nvidia-smi
docker version
docker info | grep -E 'Runtimes|Default Runtime'
```

**若已可用 `docker run --gpus all ... nvidia-smi`，跳过以下 Toolkit 安装过程。**

Ubuntu / Debian 官方 NVIDIA Toolkit 安装流程：

```bash
sudo apt-get update
sudo apt-get install -y ca-certificates curl gnupg2

curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
  | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
  | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
  | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list

sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

预检（会拉取一个很小的公开 CUDA base，仅验证容器 GPU 访问）：

```bash
docker run --rm --gpus all nvidia/cuda:12.8.1-base-ubuntu24.04 nvidia-smi
```

提示：普通非 root Docker 使用需由管理员配置用户权限。请勿为了运行 Python 脚本而开放 Docker Socket 给不可信用户；`docker` 组实际具有接近宿主机 root 的权限。若 `docker` 权限不足，可以由管理员使用 `sudo docker ...`，但需要同步修改本包 `build.sh/run.sh` 对 docker 的调用；请避免无差别地使用 `sudo chmod 666 /var/run/docker.sock`。

## 2. 从本机源码构建镜像

需要能够访问 Docker Hub / PyPI / PyTorch 官方 wheel 源，并具备足够磁盘空间（CUDA devel 基础镜像本身体积较大，加上 PyTorch GPU wheel 和编译缓存可能需要数十 GB 空间）。**构建不是纯离线过程。**

```bash
cd /path/to/l0_mimic-lite-devel_zsj
export ROOT="$PWD"

# Dockerfile FROM 使用公开 nvidia/cuda 镜像，完全不读取服务器 tar。
IMAGE_NAME=l0-mimic-lite:local-cu128 \
  bash deployment/local_mjlab/build.sh

docker images l0-mimic-lite
```

脚本等价于：

```bash
docker build --progress=plain \
  -f deployment/local_mjlab/Dockerfile \
  -t l0-mimic-lite:local-cu128 .
```

构建完成后若希望保存一个可以在其他 GPU 主机导入的镜像归档，可使用：

```bash
# 可选，压缩镜像归档通常体积较大
docker save l0-mimic-lite:local-cu128 | gzip > l0-mimic-lite-local-cu128.tar.gz

# 在另一台主机导入：
docker load -i l0-mimic-lite-local-cu128.tar.gz
```

目标主机仍然必须具备 NVIDIA 驱动、Docker 和 NVIDIA Container Toolkit。这个归档由你自己本地构建产生，与原服务器镜像无关。

默认公开基础镜像是 `nvidia/cuda:12.8.1-devel-ubuntu24.04`，不用设置 `BASE_IMAGE=isaaclab:2.3.2`。如有明确理由可用 `CUDA_BASE=...` 修改 Dockerfile 的基础镜像，但要确认带 CUDA 12.8 和 Python 3.12 可安装性；本包未验证其他镜像组合。

### 2.1 项目 Dockerfile 的实际安装行为

`install_python.sh` 在 `/opt/active_adaption` venv 中安装，按顺序完成：

- Torch 2.10.0 **cu128** 官方 wheel；
- `active_adaptation[mjlab]`、MJLab、MuJoCo、MuJoCo Warp、Warp 及其 Python 依赖；
- `docker/mjlab/vendor/mjhub`、`docker/mjlab/vendor/any4hdmi` 本地源码；
- `projects/mimic-lite` 本地源码；
- 版本校验 + `pip check`。

**不访问服务器 Git/Registry，且不安装 Isaac Sim。**

Docker 构建完成后，一般不需要在容器里再次执行 `pip install`；如项目源码发生变化，要重新运行 `build.sh` 以得到新的可复现镜像。

## 3. 启动：镜像代码 + 主机数据分离

本方案**默认不绑定整个代码仓库**，因为原仓库 `.cache/projects.json` 记录项目安装路径，Conda 和 Docker 之间共享该缓存会造成项目导入路径错误。镜像中已带有构建时的源码；运行时仅挂载下面的可变路径。

| 主机路径（默认） | 容器路径 | 说明 |
| --- | --- | --- |
| `$ROOT/dataset` | `/workspace/data` | 原始 BVH、处理后 NPZ、manifest 数据集 |
| `$ROOT/checkpoints` | `/workspace/l0_mimic-lite/checkpoints` | 已有 `.pt`、模型导出等 |
| `$ROOT/outputs` | `/workspace/l0_mimic-lite/outputs` | Hydra 默认 outputs |
| `$ROOT/projects/mimic-lite/experiments` | 镜像同路径 | 训练 run、TensorBoard、评估、录像 |
| `$ROOT/.cache/docker_home` | `/workspace/container-home` | Warp、Hugging Face 等用户缓存 |

示例：

```bash
cd "$ROOT"
mkdir -p dataset checkpoints outputs projects/mimic-lite/experiments

# 默认全部 GPU；也可 GPU=0 或 GPU=0,1
GPU=0 DATA_DIR="$ROOT/dataset" \
  IMAGE_NAME=l0-mimic-lite:local-cu128 \
  bash deployment/local_mjlab/run.sh bash
```

进入后：

```bash
pwd                                # /workspace/l0_mimic-lite
which python                       # /opt/active_adaption/bin/python
nvidia-smi
python deployment/local_mjlab/verify_env.py --require-gpu --check-model --strict
```

环境变量 `GPU` 支持 `all`、`0`、`0,1`、`none`，`GPU=none` 用于无 GPU 的静态诊断，不可用于真实 MJLab GPU 训练。Docker Engine 使用 `--gpus` 选择设备，**不需要**服务器上原脚本采用的 CDI `--device nvidia.com/gpu=3`。

如果数据在其他硬盘，如 `/mnt/ssd/robot_motions`，无需拷贝：

```bash
DATA_DIR=/mnt/ssd/robot_motions GPU=0 \
  bash deployment/local_mjlab/run.sh bash
# 容器内仍统一访问 /workspace/data
```

## 4. 容器内 BVH 转换 / 训练试运行

容器内执行以下命令。假设主机数据目录 `dataset/ACT-0001/` 直接含有已按 L0 重定向的 BVH；若只有普通人体 BVH，必须先完成骨架重定向。

```bash
cd /workspace/l0_mimic-lite
export ROOT="$PWD"
export MODEL="$ROOT/projects/mimic-lite/mimic_lite/assets/l0_v2/xmls/l0_v2.xml"
export BVH=/workspace/data/ACT-0001
export NPZ=/workspace/data/npz_50fps
export L0_TRAIN_DATASET=/workspace/data/train_dataset
mkdir -p "$NPZ"

python projects/mimic-lite/scripts/convert_l0_bvh_to_npz.py \
  --input "$BVH" --output "$NPZ" --model "$MODEL" --fps 50
python projects/mimic-lite/scripts/convert_l0_v2_qpos_dataset.py \
  "$NPZ" "$L0_TRAIN_DATASET" --mjcf "$MODEL"
```

镜像已包含新增的 `projects/mimic-lite/cfg/task/motion/l0/local_dataset.yaml`：

```yaml
# @package task.command
motion_cfgs:
  local_dataset:
    path: ${oc.env:L0_TRAIN_DATASET}
    weight: 1.0
    full_motion: true
```

`run.sh` 默认把 `/workspace/data/train_dataset` 写入环境变量 `L0_TRAIN_DATASET`，因此**无需临时编辑或重新构建镜像来更换数据集路径**。若训练集放在数据挂载目录的其他子目录，可通过 `CONTAINER_DATASET=/workspace/data/你的目录` 调整。

以下是容器内两次 PPO 更新的 smoke test：

```bash
cd /workspace/l0_mimic-lite
export EXP="$PWD/projects/mimic-lite/experiments/local_smoke"
mkdir -p "$EXP"
python projects/mimic-lite/scripts/train.py \
  task=tracking-base-l0 task/motion=l0/local_dataset backend=mjlab \
  +exp=ppo_roa/train task.num_envs=16 total_iters=2 \
  checkpoint_interval=2 upload_interval=2 wandb.mode=disabled \
  hydra.run.dir="$EXP"
```

使用 `--cfg job --resolve` 可以先只验证任务配置，随后再执行真实训练。

为了避免上述“配置加入镜像必须重建”的限制，也可以在容器中使用一个**完整复制的 Hydra 配置目录**并手动指定路径；不建议只创建一个不完整的目录就切换 `--config-path`，因为训练主配置找不到。

## 5. TensorBoard 与模型/产物持久化

训练输出设为 `/workspace/l0_mimic-lite/projects/mimic-lite/experiments/...` 时，对应宿主机目录会保留日志、checkpoint、录像。容器退出后镜像不变，这些挂载目录不会被删除。

在宿主机的 Conda 环境（或装有 TensorBoard 的其他 Python 环境）运行：

```bash
tensorboard --logdir "$ROOT/projects/mimic-lite/experiments" --port 6006
# 浏览器访问 http://127.0.0.1:6006
```

也可以在容器中运行 TensorBoard，但要在 `run.sh` 中映射端口 `-p 6006:6006` 并监听 `--host 0.0.0.0`。当前脚本默认不开放端口，适用于无 GUI 的训练/保存视频场景。

## 6. 常见问题与边界

| 现象 | 处理建议 |
| --- | --- |
| `FROM isaaclab:2.3.2` 找不到 | 用错了历史 `docker/mjlab/build.sh`；改用 `deployment/local_mjlab/build.sh` |
| `could not select device driver "" with capabilities: [[gpu]]` | 未安装或未配置 NVIDIA Container Toolkit，先执行第 1 节 GPU probe |
| `CUDA driver version is insufficient` | 主机 NVIDIA 驱动过旧，与 cu128/CUDA 12.8 不兼容 |
| `torch` 是 CPU wheel | 镜像内 `torch.version.cuda` 不为 12.8；重新构建检查 wheel 下载源 |
| `PermissionError` 写入 `.cache` | 检查宿主机 bind volume UID/GID 和目录权限；不要让前次 `sudo docker` 产生的 root-owned 文件阻塞普通用户 |
| 镜像内看不到主机新增 YAML | 默认源码烘焙在镜像中。`local_dataset.yaml` 已预置，其他新增配置后仍需重新 build |
| 容器退出后训练文件没了 | 将 `hydra.run.dir` 指向挂载的 `experiments` 或 `outputs`，不要写到未挂载的 `/tmp` |
| 缺少训练 checkpoint | 镜像不包含外部 `.pt`；ONNX 仅是推理表示，不能替代训练权重 |
| `foot_contact` 缺失 | 不是环境问题，需要训练数据标注或调整 Stage 3 配方 |
| EGL/OpenGL 初始化失败 | `run.sh` 已设置 `graphics` GPU capability；确认主机驱动支持 EGL、优先 headless，桌面窗口另需 X11/Wayland 配置 |

对于实时编辑代码并马上在容器中测试的开发工作流，可以另外设计“源码热挂载”版本，但必须确保容器与宿主机的 `.cache/projects.json`、可编辑安装位置和缓存目录隔离，不能直接沿用本方案简单地加一个 `-v $ROOT:/workspace/l0_mimic-lite`。

## 7. 官方参考

- [PyTorch 历史版本安装命令](https://pytorch.org/get-started/previous-versions/)：2.10.0 的 cu128 官方 wheel。
- [MJLab 1.3.0](https://pypi.org/project/mjlab/1.3.0/)：PyPI 版本与 `requires_dist`。
- [NVIDIA Container Toolkit 安装](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide/)：GPU Runtime 的标准安装/配置。
- [NVIDIA CUDA 12.8 Release Notes](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-toolkit-release-notes/index.html)：驱动兼容与版本要求。
- [Docker `--gpus` 选项](https://docs.docker.com/reference/cli/docker/container/run/)：GPU 选择方式。
