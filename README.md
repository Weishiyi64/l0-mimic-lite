# L0 Mimic-Lite

L0 人形机器人动作模仿训练仓库。在 MuJoCo（`mjlab`）里用参考动作训练策略，支持单阶段 PPO、三阶段 PPO-ROA，以及 PACE/STAR 的第二阶段续训。

默认任务是 `tracking-base-l0`，默认动作集是 `l0/filtered_v1`。

## 环境准备

推荐在镜像 `l0-mimic-lite-mjlab:2.3.2` 里运行。从仓库根目录启动容器：

```bash
GPU=0,1 bash docker/mjlab/run.sh bash
```

容器会挂载本仓库，并默认开启离线资产模式：

```bash
export HF_HUB_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
export MIMIC_LITE_LOCAL_ASSETS_ONLY=1
```

之后所有命令都在仓库根目录执行。

## 训练

### 单阶段 PPO

默认 actor 是 `roa_student`（encoder 看 `policy` 和 `command`）：

```bash
python projects/mimic-lite/scripts/train.py \
  task=tracking-base-l0 \
  task/motion=l0/filtered_v1 \
  +exp=ppo/train \
  backend=mjlab \
  total_iters=10000 \
  task.num_envs=8192 \
  wandb.mode=offline
```

单 MLP huge（无 encoder）：

```bash
python projects/mimic-lite/scripts/train.py \
  task=tracking-base-l0 \
  task/motion=l0/filtered_v1 \
  +exp=ppo/train_huge \
  backend=mjlab \
  total_iters=10000 \
  task.num_envs=8192 \
  wandb.mode=offline
```

多卡时用 `torch.distributed.run`，每卡环境数自行均分，例如两卡、全局 8192：

```bash
python -m torch.distributed.run --nproc_per_node=2 --master_port=29500 \
  projects/mimic-lite/scripts/train.py \
  task=tracking-base-l0 \
  task/motion=l0/filtered_v1 \
  +exp=ppo/train \
  backend=mjlab \
  total_iters=10000 \
  task.num_envs=4096 \
  wandb.mode=offline
```

### 三阶段 PPO-ROA

Teacher 蒸馏 student，再 adapt / finetune。训练阶段默认 8500 轮：

```bash
python projects/mimic-lite/scripts/train.py \
  task=tracking-base-l0 \
  task/motion=l0/filtered_v1 \
  +exp=ppo_roa/train \
  backend=mjlab \
  task.num_envs=8192 \
  wandb.mode=offline
```

后续阶段把 `+exp` 换成 `ppo_roa/adapt` 或 `ppo_roa/finetune`，并用 `checkpoint_path` 接上上一阶段。

冒烟测试可以先把环境数和轮数改小：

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

## 第二阶段（PACE / STAR）

第二阶段用来在 Stage-I 已经掌握的动作上继续学困难片段，默认仍是实验配置。

1. 用 Stage-I checkpoint 分层，生成 role map。
2. 按 `transfer` 载入 Stage-I，先跑一段只开 PACE 的 warmup。
3. 选好 warmup checkpoint 后按 `resume` 打开 STAR 继续训。

### 分层

```bash
python projects/mimic-lite/scripts/stratify_l0_motions.py \
  task=tracking-pace-star-l0 \
  task/motion=l0/filtered_v1 \
  backend=mjlab \
  checkpoint_path=/path/to/stage1.pt \
  checkpoint_load_mode=eval \
  stage1_upper_position_scale=1.0 \
  motion_role_output=/path/to/motion_roles.json \
  stratify_trials=5 \
  task.num_envs=256
```

参考动作按 10 秒一段切开（50 Hz 下 500 步）。只有完成率不低于 `0.8` 且每帧较差一侧足端的局部位置误差 RMS 严格小于 `0.06 m` 才记为 mastered；足端 RMS 大于等于 `0.06 m` 或完成率不足时记为 challenging，供 PACE+STAR 后续重点训练。阈值可分别用 `mastered_completion_threshold` 和 `mastered_foot_endpoint_error_threshold` 调整。`stage1_upper_position_scale` 必须填 Stage-I 结束时的上肢 scale，不要用配置初值。

huge / ROA student 分别用：

```text
--config-name stratify_l0_huge
--config-name stratify_l0_roa
```

三阶段 PPO-ROA 的 student 不能直接送进 `mimic_lite_ppo`，先转换：

```bash
python projects/mimic-lite/scripts/convert_roa_student_checkpoint.py \
  src_checkpoint=/path/to/roa_student.pt \
  output_path=/path/to/roa_student_mimic_lite.pt
```

### 复现当前单阶段 ROA + 6 cm 足端分层 + polygon-CoM 配置

当前 `8mpelr4h` 实验从原生单阶段 ROA student 开始，不使用三阶段
PPO-ROA checkpoint 转换。先训练 Stage-I 10000 updates：

```bash
python -m torch.distributed.run \
  --nproc_per_node=2 \
  --master_port=29771 \
  projects/mimic-lite/scripts/train.py \
  task=tracking-base-l0 \
  task/motion=l0/filtered_v1 \
  +exp=ppo/train \
  backend=mjlab \
  total_iters=10000 \
  task.num_envs=8192 \
  checkpoint_interval=1000 \
  upload_interval=1000 \
  wandb.mode=offline \
  wandb.name=l0-roa-single-stage1-10k-current-rewards \
  'wandb.tags=[roa_student,stage1,single_stage,current_rewards]' \
  hydra.run.dir=/absolute/path/to/experiment/runs/stage1
```

取得 `checkpoint_10000.pt` 后，先按当前 6 cm 规则运行固定五次分层：

```bash
python projects/mimic-lite/scripts/stratify_l0_motions.py \
  --config-name stratify_l0 \
  task=tracking-pace-star-l0 \
  task/motion=l0/filtered_v1 \
  backend=mjlab \
  checkpoint_path=/absolute/path/to/checkpoint_10000.pt \
  stage1_upper_position_scale=1.00 \
  motion_role_output=/absolute/path/to/motion_roles_roa_student.json \
  stratify_trials=5 \
  task.num_envs=256 \
  hydra.run.dir=/absolute/path/to/experiment/runs/stratify
```

用原生单阶段 checkpoint 进行 PACE 500：

```bash
python -m torch.distributed.run \
  --nproc_per_node=2 \
  --master_port=29772 \
  projects/mimic-lite/scripts/train.py \
  task=tracking-pace-star-l0 \
  task/motion=l0/filtered_v1 \
  +exp=ppo/pace_star \
  backend=mjlab \
  checkpoint_path=/absolute/path/to/checkpoint_10000.pt \
  +checkpoint_load_mode=transfer \
  task.command.motion_role_path=/absolute/path/to/motion_roles_roa_student.json \
  task.command.stage2_upper_position_scale=1.00 \
  task.reward.loco.single_support_com._target_=mimic_lite.single_support_polygon_com_exp \
  task.reward.loco.single_support_com.weight=2.0 \
  task.reward.loco.single_support_com.sigma=0.08 \
  task.reward.loco.single_support_com.tolerance=0.0 \
  task.reward.loco.feet_slip.enabled=false \
  algo.star_enabled=false \
  total_iters=500 \
  task.num_envs=8192 \
  checkpoint_interval=100 \
  upload_interval=100 \
  wandb.mode=offline \
  wandb.name=l0-roa-student-stage2-pace-polygon-com \
  'wandb.tags=[roa_student_stage2,pace,polygon_com]' \
  hydra.run.dir=/absolute/path/to/experiment/runs/pace
```

最后从 PACE `checkpoint_500.pt` 按 resume 模式运行 STAR 5000：

```bash
python -m torch.distributed.run \
  --nproc_per_node=2 \
  --master_port=29772 \
  projects/mimic-lite/scripts/train.py \
  task=tracking-pace-star-l0 \
  task/motion=l0/filtered_v1 \
  +exp=ppo/pace_star \
  backend=mjlab \
  checkpoint_path=/absolute/path/to/pace/checkpoint_500.pt \
  +checkpoint_load_mode=resume \
  task.command.motion_role_path=/absolute/path/to/motion_roles_roa_student.json \
  task.command.stage2_upper_position_scale=1.00 \
  task.reward.loco.single_support_com._target_=mimic_lite.single_support_polygon_com_exp \
  task.reward.loco.single_support_com.weight=2.0 \
  task.reward.loco.single_support_com.sigma=0.08 \
  task.reward.loco.single_support_com.tolerance=0.0 \
  task.reward.loco.feet_slip.enabled=false \
  algo.star_enabled=true \
  total_iters=5000 \
  task.num_envs=8192 \
  checkpoint_interval=1000 \
  upload_interval=1000 \
  wandb.mode=offline \
  wandb.name=l0-roa-student-stage2-pace-star-5k-polygon-com \
  'wandb.tags=[roa_student_stage2,pace_star,polygon_com]' \
  hydra.run.dir=/absolute/path/to/experiment/runs/star_prod
```

这套命令直接复用原生 Stage-I checkpoint，以 `stratify_l0` 运行
`stratify_trials=5`，按完成率 `>=0.8` 且足端 RMS `<0.06 m` 判定 mastered，
然后使用 `+exp=ppo/pace_star` 训练。命令中的 `_target_` override 会把
`single_support_com` 替换成 `single_support_polygon_com_exp`，设置
`weight=2.0`、`sigma=0.08`、`tolerance=0.0`，并保持 `feet_slip=false`。
基础任务配置同时启用足底最低点抬腿奖励和摆动足接触惩罚。

复现训练还要求使用 `task/motion=l0/filtered_v1` 中配置的同一批动作数据，
并保证这些数据在目标设备上的路径可用。Git 仓库保存训练代码与配置，
不保存动作数据、训练 checkpoint、W&B 离线目录和生成的 role map。

### PACE warmup

```bash
python projects/mimic-lite/scripts/train.py \
  task=tracking-pace-star-l0 \
  task/motion=l0/filtered_v1 \
  +exp=ppo/pace_star \
  backend=mjlab \
  checkpoint_path=/path/to/stage1.pt \
  checkpoint_load_mode=transfer \
  task.command.motion_role_path=/path/to/motion_roles.json \
  task.command.stage2_upper_position_scale=1.0 \
  algo.star_enabled=false \
  total_iters=500 \
  task.num_envs=8192 \
  checkpoint_interval=100 \
  wandb.mode=offline
```

### 打开 STAR

```bash
python projects/mimic-lite/scripts/train.py \
  task=tracking-pace-star-l0 \
  task/motion=l0/filtered_v1 \
  +exp=ppo/pace_star \
  backend=mjlab \
  checkpoint_path=/path/to/pace.pt \
  checkpoint_load_mode=resume \
  task.command.motion_role_path=/path/to/motion_roles.json \
  task.command.stage2_upper_position_scale=1.0 \
  algo.star_enabled=true \
  total_iters=5000 \
  task.num_envs=8192 \
  wandb.mode=offline
```

对应配方：

| 配方 | Stage I | 分层 | Stage II |
| --- | --- | --- | --- |
| student | `+exp=ppo/train` | `stratify_l0` | `+exp=ppo/pace_star` |
| huge | `+exp=ppo/train_huge` | `stratify_l0_huge` | `+exp=ppo/pace_star_huge` |
| ROA student | `+exp=ppo_roa/train` | 转换后用 `stratify_l0_roa` | `+exp=ppo/pace_star_roa` |

## 回放与评测

```bash
python projects/mimic-lite/scripts/play.py \
  task=tracking-base-l0 \
  task/motion=l0/filtered_v1 \
  +exp=ppo/train \
  backend=mjlab \
  checkpoint_path=/path/to/checkpoint.pt \
  checkpoint_load_mode=eval \
  task.num_envs=4
```

```bash
python projects/mimic-lite/scripts/eval.py \
  task=tracking-base-l0 \
  task/motion=l0/filtered_v1 \
  +exp=ppo/train \
  backend=mjlab \
  checkpoint_path=/path/to/checkpoint.pt \
  checkpoint_load_mode=eval
```

## Checkpoint 加载

`checkpoint_load_mode` 决定恢复哪些状态：

| 模式 | 用途 | 恢复内容 |
| --- | --- | --- |
| `transfer` | Stage-I 转入 Stage-II | 只恢复 actor、critic、VecNorm |
| `resume` | 继续同一段训练 | 完整训练状态，包括 optimizer 和 PACE |
| `eval` | 分层、回放、评测 | 只加载策略权重 |

新训的 Stage-I checkpoint 进入第二阶段时用 `transfer`。PACE 再开 STAR 时用 `resume`。

## 测试

```bash
python -m unittest discover -s projects/mimic-lite/tests -p 'test_*.py' -v
```
