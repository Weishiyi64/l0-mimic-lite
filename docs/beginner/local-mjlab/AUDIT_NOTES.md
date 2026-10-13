# 环境配置审计说明（来自用户提供的源码快照）

## 审阅文件

- `.python-version`：写 `3.11`，属于仓库泛用 Python 版本提示；
- 根 `pyproject.toml`：`active_adaptation`，`requires-python >=3.10`，基础依赖及 `mjlab`/`isaaclab` extras；其中 `mjlab = ["mjlab==1.3.0", "torch==2.10.*", "warp-lang==1.12.0"]`；
- `projects/mimic-lite/pyproject.toml`：`mimic-lite` 注册到 `active_adaptation.projects` 和 `active_adaptation.learning`，依赖 GitHub `main` 的 `mjhub` 与 `any4hdmi`；
- `projects/mimic-lite/pyproject-mjlab.toml`：`requires-python==3.12.*`，使用 `active_adaptation[mjlab]`；
- `docker/mjlab/pyproject.toml`：原服务器端单独 `uv` 项目、Torch cu128 源和 vendored 依赖绝对路径；
- `docker/mjlab/{Dockerfile,build.sh,run.sh}`：依赖 `isaaclab:2.3.2`、服务器 `/data/home/zsj`、CDI GPU 设备选择；
- `docker/mjlab/vendor/{mjhub,any4hdmi}/pyproject.toml`：本地可用的完整源码与其依赖；`any4hdmi` 仍指向 GitHub `main`，需避免重复求解远程直接 URL；
- `active_adaptation/{cli.py,project_loading/discovery.py,project_loading/manifest.py}`：项目依靠 `.cache/projects.json` 记录 Python 包**绝对路径**并显式启用；
- `projects/mimic-lite/scripts/{train.py,convert_l0_bvh_to_npz.py,convert_l0_v2_qpos_dataset.py}`：Hydra、TorchRL、MJLab 训练与 CPU 转换路径；
- `projects/mimic-lite/cfg/{train.yaml,task/motion/l0/filtered_v1.yaml}`：默认 `backend=mjlab`、`device=cuda`，W&B 默认 online，历史动作数据路径硬编码；
- `projects/mimic-lite/scripts/stage25`：历史 K0504/GPU 6,7/绝对路径脚本不能原样迁移；
- 根 `README.md`：Stage 1、2、2.5、3、play/eval、ONNX、sim2sim 的实际流程与资产前提。

## 主动修正的环境问题

1. **舍弃 Isaac Lab 镜像继承**：新 Dockerfile 基于公开 CUDA 12.8.1 镜像，适用于项目的 MJLab 路线；不会提供 Isaac Sim 后端。
2. **统一 Python 3.12**：与 MJLab 项目配置一致，避免仓库 `.python-version` 与子项目运行环境不一致。
3. **固定关键依赖**：项目原始 `pyproject` 只有部分约束。新增 `torchrl 0.11.1/tensordict 0.11.0`、`mujoco 3.7.0/mujoco-warp 3.7.0.1`，防止安装时直接拉取与 MJLab 1.3.0 API 有漂移风险的最新版。属于部署基线选择，不意味着已完成全部 ABI 与运行验收。
4. **阻断动态 Git-main 安装**：先安装 vendored `mjhub`，再 `--no-deps` 安装 vendored `any4hdmi` 和 `mimic-lite`；若有人手动执行未修改的 `pip install -e projects/mimic-lite`，可能重新解析远端 `main`。
5. **分离 Docker 与 Conda 注册状态**：镜像内独立 `.cache/projects.json`；宿主环境需使用 `register_project.sh` 重建并启用。
6. **实验数据外置**：原仓库快照不含 `.bvh`、`.npz`、`.pt` 和 `.onnx`；它们需要另外拷贝或生成。Docker 默认只挂载数据、checkpoint、outputs、experiments。
7. **保留 `MIMIC_LITE_LOCAL_ASSETS_ONLY=1`**：使 `mimic_lite/assets/__init__.py` 只加载 L0 相关资产，避免非 L0 任务潜在的远程模型需求。

## 未验证事项

- 该交付环境没有目标用户 GPU 与可运行的 Docker daemon，未执行完整 pip 下载、GPU kernel 编译、MJLab 环境 reset/step、`train.py` 迭代训练或镜像实际 build。
- 库的**全部**传递依赖未生成带哈希的完全锁定文件。即使核心版本固定，未来 PyPI 依赖更新仍可能改变安装结果。完成本机验收后建议保存镜像 digest、`python -m pip freeze`、`python -m pip check` 和 smoke test 日志。
- 原生 Ubuntu 20.04 的 glibc / EGL / 编译工具兼容性需在用户机器检查；新的 Ubuntu 22.04 / 24.04 更优先。
- 历史 `.pt` checkpoints 与当前模型结构、输入维度、PD 参数、训练阶段是否可兼容加载，不能仅凭 TOML 判定。已有 `.onnx` + `.yaml` 只能用于对应部署/推理链路，不能直接作为 PPO `checkpoint_path`。

8. **新增本地 motion 配置**：`projects/mimic-lite/cfg/task/motion/l0/local_dataset.yaml` 使用 `${oc.env:L0_TRAIN_DATASET}`，原 Conda 与 Docker 命令都通过环境变量切换数据集，规避历史服务器绝对路径。
