# L0 Mimic-Lite：无服务器镜像的环境安装包

**适用源码**：基于 `devel_zsj` 开发的 `delvel-sc` 分支；用于 **L0 V2 + MJLab** 的 BVH 转换、PPO/PPO-ROA 训练、play/eval、ONNX 和 sim2sim。环境脚本位于 `deployment/local_mjlab/`，说明文档集中于 `docs/beginner/`。仅针对 Linux x86_64 + NVIDIA GPU 训练进行设计。

**两条安装路径（任选其一）**：

- [`LOCAL_CONDA.md`](LOCAL_CONDA.md)：本机 Conda `active_adaption`，直接调试和训练。
- [`DOCKER_BUILD.md`](DOCKER_BUILD.md)：仅使用公开 NVIDIA CUDA 基础镜像，在本机从源码生成独立 Docker 镜像；**不依赖** `isaaclab:2.3.2` 或 `/data/home/zsj/images/isaaclab-2.3.2.tar`。
- [`AUDIT_NOTES.md`](AUDIT_NOTES.md)：源码依据、关键版本、历史路径、常见风险与缺失资产。

## 文件说明

| 文件 | 用途 |
| --- | --- |
| `constraints.txt` | 核心依赖上限/确切版本；不是完整 lockfile |
| `install_python.sh` | 共用 Python 安装器（Conda / Docker venv） |
| `register_project.sh` | 重建**本机**注册缓存，启用 `mimic_lite` |
| `verify_env.py` | Python、torch CUDA、导入、项目注册及 MuJoCo XML 检验 |
| `Dockerfile` | 从 `nvidia/cuda:12.8.1-devel-ubuntu24.04` 直接构建 |
| `build.sh` | 从仓库根目录构建镜像 |
| `run.sh` | 选择 GPU，映射数据/输出，按本机 UID/GID 运行 |
| `entrypoint.sh` | 容器内自动重新发现并注册项目 |

## 30 秒路径索引

在**项目根目录**执行（安装包同时包含 `projects/mimic-lite/cfg/task/motion/l0/local_dataset.yaml`，供两种环境统一读取本地数据）：

```bash
# A. Conda（先创建并激活 Python 3.12 环境）
bash deployment/local_mjlab/install_python.sh
bash deployment/local_mjlab/register_project.sh
python deployment/local_mjlab/verify_env.py --require-gpu --check-model --strict

# B. Docker（先安装 Docker + NVIDIA Container Toolkit）
bash deployment/local_mjlab/build.sh
GPU=all DATA_DIR="$PWD/dataset" bash deployment/local_mjlab/run.sh bash
# 容器内：
python deployment/local_mjlab/verify_env.py --require-gpu --check-model --strict
```

**请勿直接使用原有 `docker/mjlab/build.sh`：**它需要原服务器镜像和服务器路径。

环境就绪后，请按照仓库根目录 [`README.md`](../../../README.md) 第 3—9 节的数据转换、训练、play、导出和 sim2sim 流程继续；本安装包不创建虚假的训练数据或 `.pt` checkpoint。

## 验证边界

已对本包进行脚本语法、文件路径、版本约束及源码一致性静态检查。由于制作环境没有 NVIDIA GPU/Docker daemon，**未实际完成镜像构建、GPU 编译或 PPO 训练**。必须在目标机器完成 `verify_env.py` 和 16 环境 × 2 次更新的 smoke test，才能将其判定为训练可用。
