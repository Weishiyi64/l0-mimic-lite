# L0 Mimic-Lite

L0 Mimic-Lite 是一个面向 L0 人形机器人的动作模仿训练项目。它在 MuJoCo / MJLab 中根据参考动作训练控制策略，主要用于全身动作跟踪、策略评测以及后续部署导出。

项目基于 PyTorch、Hydra 和 `active_adaptation`，当前默认使用：

- 任务：`tracking-base-l0`
- 动作集：`l0/filtered_v1`
- 仿真后端：`mjlab`

## 主要功能

- 使用 PPO 训练 L0 全身动作跟踪策略
- 支持普通 MLP、ROA student 以及 PPO-ROA 训练方式
- 支持 PACE / STAR 困难动作再训练
- 支持策略回放、批量评测和 ONNX 部署导出
- 使用 Hydra 管理任务、动作集、算法和实验配置

## 基本任务

| Task | 机器人 | 用途 |
| --- | --- | --- |
| `tracking-base-l0` | L0 V2 | L0 的基础动作模仿任务，也是当前默认训练任务 |
| `tracking-pace-star-l0` | L0 V2 | 在基础策略上针对困难动作进行 PACE / STAR 训练 |
| `tracking-base` | Unitree G1 | 通用 G1 动作模仿基础任务 |
| `tracking-base-atom` | Atom01 | Atom01 动作模仿基础任务 |

L0 任务常用的动作配置有：

- `l0/filtered_v1`：默认的 L0 训练动作集
- `l0/dance1_subject2`：单独的舞蹈动作集
- `l0/mixture`：L0 混合动作集

日常开发主要使用前两个 L0 task；G1 和 Atom01 task 作为基础实现与其他机器人配置保留在项目中。

## 目录结构

```text
projects/mimic-lite/
├── cfg/                  # Hydra 配置
├── mimic_lite/           # 任务、观测、奖励和机器人相关实现
├── mimic_lite_learning/  # PPO 等训练逻辑
├── scripts/              # 训练、回放、评测和转换入口
├── tests/                # 测试
└── experiments/          # 本地实验记录（不提交训练产物）

docker/mjlab/             # MJLab 容器环境
```

## 运行环境

推荐使用项目提供的 MJLab Docker 镜像：

```bash
GPU=0 bash docker/mjlab/run.sh bash
```

容器会挂载代码仓库、动作数据目录和 Warp 缓存。相关路径可以通过 `REPO`、`MOTIONS` 和 `WARP_CACHE` 环境变量覆盖。

## 运行示例

所有命令均从仓库根目录执行。

### 基础训练

下面的命令使用默认 L0 动作集训练单阶段 PPO：

```bash
python projects/mimic-lite/scripts/train.py \
  task=tracking-base-l0 \
  task/motion=l0/filtered_v1 \
  +exp=ppo/train \
  backend=mjlab \
  task.num_envs=8192 \
  wandb.mode=offline
```

### 小规模冒烟

修改代码后，可以先用少量环境和迭代检查配置加载、环境初始化和训练循环：

```bash
python projects/mimic-lite/scripts/train.py \
  task=tracking-base-l0 \
  task/motion=l0/filtered_v1 \
  +exp=ppo/train \
  backend=mjlab \
  task.num_envs=16 \
  total_iters=2 \
  wandb.mode=disabled
```

### 回放策略

```bash
CKPT=/path/to/checkpoint.pt

python projects/mimic-lite/scripts/play.py \
  task=tracking-base-l0 \
  task/motion=l0/filtered_v1 \
  +exp=ppo/train \
  backend=mjlab \
  checkpoint_path="$CKPT" \
  task.num_envs=4
```

### 评测策略

```bash
CKPT=/path/to/checkpoint.pt

python projects/mimic-lite/scripts/eval.py \
  task=tracking-base-l0 \
  task/motion=l0/filtered_v1 \
  +exp=ppo/train \
  backend=mjlab \
  checkpoint_path="$CKPT" \
  task.num_envs=512
```

### 切换任务或动作集

Hydra 参数可以直接替换。例如，使用单独的 L0 舞蹈动作集进行冒烟：

```bash
python projects/mimic-lite/scripts/train.py \
  task=tracking-base-l0 \
  task/motion=l0/dance1_subject2 \
  +exp=ppo/train \
  backend=mjlab \
  task.num_envs=16 \
  total_iters=2 \
  wandb.mode=disabled
```

PACE / STAR 使用 `task=tracking-pace-star-l0`。该任务需要由基础策略生成的动作分层结果，因此不作为独立的零输入示例。

## 常用入口

| 用途 | 入口 |
| --- | --- |
| 训练 | `projects/mimic-lite/scripts/train.py` |
| 回放 | `projects/mimic-lite/scripts/play.py` |
| 评测 | `projects/mimic-lite/scripts/eval.py` |
| 动作分层 | `projects/mimic-lite/scripts/stratify_l0_motions.py` |
| ROA checkpoint 转换 | `projects/mimic-lite/scripts/convert_roa_student_checkpoint.py` |

配置位于 `projects/mimic-lite/cfg/`。训练数据、checkpoint、W&B 日志和其他实验产物不保存在 Git 仓库中。

## 测试

```bash
python -m unittest discover -s projects/mimic-lite/tests -p 'test_*.py' -v
```
