# MimicLite 中文说明

## 环境配置

克隆 `active-adaptation` 仓库和 MimicLite 项目：

```bash
git clone -b dev/hdmi https://github.com/Agent-3154/active-adaptation.git
cd active-adaptation
git clone https://github.com/EGalahad/mimic-lite projects/mimic-lite
```

创建 uv 虚拟环境目录并安装依赖：

```bash
mkdir -p venv/mjlab
cp projects/mimic-lite/pyproject-mjlab.toml venv/mjlab/pyproject.toml

mkdir -p venv/isaaclab
cp projects/mimic-lite/pyproject-isaaclab.toml venv/isaaclab/pyproject.toml
```

此时仓库结构应类似：

```text
active-adaptation/
├── venv/
│   ├── mjlab/
│   │   └── pyproject.toml
│   └── isaaclab/
│       └── pyproject.toml
├── active_adaptation/
├── projects/
│   └── mimic-lite/
└── scripts/
```

刷新项目发现信息：

```bash
uv --project venv/mjlab run aa-discover-projects
```

该命令会生成项目注册表 `.cache/projects.json`。打开该文件，确认两个 MimicLite 条目均已启用。

设置环境变量：

```bash
export WANDB_API_KEY=<your_wandb_api_key>
export HF_TOKEN=<your_huggingface_token>
```

训练 motion 数据集可在 [any4hdmi Hugging Face 合集](https://huggingface.co/collections/elijahgalahad/any4hdmi)中获取。数据集转换和验证工具位于 [`EGalahad/any4hdmi`](https://github.com/EGalahad/any4hdmi)。

如果机器人资产和 motion 已经保存在本地，可设置离线模式，训练和回放不需要连接 Hugging Face：

```bash
export HF_HUB_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
```

## 已发布的 Checkpoint

已发布的 checkpoint 包含三种训练4,000轮的 PPO 策略，训练时间基于 RTX 4090 GPU。

| 策略 | Actor隐藏层 | 并行环境数 | Checkpoint | 训练时间 |
| --- | --- | ---: | --- | ---: |
| MimicLite-Huge | `[1024, 1024, 1024]` | `32 × 8192` | [`xua2csee`](https://wandb.ai/elijahgalahad/mimic_lite/runs/xua2csee) | 3小时30分钟 |
| MimicLite-Base | `[256, 256, 256]` | `8 × 8192` | [`iij0q0b5`](https://wandb.ai/elijahgalahad/mimic_lite/runs/iij0q0b5) | 2小时57分钟 |
| MimicLite-Small | `[128, 128, 128]` | `4 × 8192` | [`zb9e19ih`](https://wandb.ai/elijahgalahad/mimic_lite/runs/zb9e19ih) | 3小时00分钟 |

训练时间来源：Huge [`55ie49o5`](https://wandb.ai/elijahgalahad/mimic_lite/runs/55ie49o5)、Base [`07k900hl`](https://wandb.ai/elijahgalahad/mimic_lite/runs/07k900hl) 和 Small [`akq50h1n`](https://wandb.ai/elijahgalahad/mimic_lite/runs/akq50h1n)。

## 训练

运行单阶段 PPO：

```bash
bash scripts/launch_ddp.sh 0,1,2,3,4,5,6,7 projects/mimic-lite/scripts/train.py venv/mjlab \
  task=tracking-base task/motion=g1/mixture +exp=ppo/train backend=mjlab
```

推荐的 PPO 默认配置使用可部署的 encoder-decoder student、Muon、BF16/DDP、`5 epochs × 8 minibatches`、actor联合梯度裁剪值4，以及从第500轮到第3500轮由 `0.008` 降到 `0.002` 的 entropy。Rollout和训练模块编译默认关闭：RP1析因消融实验发现两个编译分支的 tracking曲线都更差，而关闭编译并使用联合梯度裁剪时可达到 PPO-ROA teacher的效果。

通过 module配置选择 actor观测模式：

- 默认直接 student：`+exp=ppo/train`。Encoder使用 `policy` 和 `command`，不使用特权 actor观测。
- 特权 teacher诊断：增加 `algo/ppo/module=roa_teacher`。Encoder使用 `priv`，actor同时使用 `policy`。
- 原始单 MLP actor：使用普通 module，例如 `algo/ppo/module=large`，它直接使用 `actor_in_keys`。

除非通过新的受控训练消融重新验证，否则保持：

```text
algo.compile=false
algo.compile_rollout=false
algo.compile_train_modules=false
```

BF16和DDP已分别完成验证，建议保持启用。

### L0 Stage-II PACE/STAR 训练与复现

Stage-II 当前仍是**实验流程，不可直接宣布为可部署版本**。最早一次直接进行
5,000 轮 PACE+STAR 的训练使用了 5 个 PPO epoch、统一 `1e-7` 学习率、
`clip_param=0.2`，并从第 0 轮开始启用 STAR。该次训练最终 KL 漂移到 `0.08`，
body-orientation 终止率达到 `98.3%`，手端、头部、身体姿态和根部姿态均明显退化。
这次早期失败 run 不能代表当前修正版 Stage-II。

后续 v2 使用了当前 `ppo/pace_star` 中的保守优化设置，但实际训练链路不是简单的
“Stage-I 后直接训练 STAR”，而是：

```text
Stage-I 训练 10,000 轮
  → 5-trial、10 秒 clip 严格分层
  → PACE-only 预训练 500 轮，每 100 轮保存 checkpoint
  → 固定 panel 评测并选择 checkpoint 200
  → STAR activation smoke 与双卡 smoke
  → 从 checkpoint 200 完整续训双卡 PACE+STAR 5,000 轮
  → retention audit 与困难动作评测
```

PACE-only 是一个模型选择阶段，并不是默认使用第 500 轮。历史固定 panel 上，
checkpoint 100/200/300/400/500 的成功数分别为 14/16/14/15/12，因此选择了
checkpoint 200。随后恢复其 actor、critic、optimizer、冻结的 Stage-I reference
actor、PACE EMA/consolidation weight、difficulty scores 和 iteration，再开启 STAR。

#### 历史 v2 artifact 清单

路径不能证明 artifact 来源。比较或继续训练前必须核对内容哈希。

| 项目 | 历史值 |
| --- | --- |
| Git commit | `d0baeee60e60dc42a6106e1b801bf74f5f4360af` |
| 容器镜像 | `l0-mimic-lite-mjlab:2.3.2` |
| 容器 image ID | `sha256:75b9c4e15ce15bd76db49dd61727c206472a4350c3f7767a2ec7c4749f4e1b11` |
| Stage-I checkpoint SHA256 | `f93db1fba597cb9b71b4161bf5fec65364636df85c0321152b379b8ad70b5beb` |
| 严格 role map SHA256 | `f57a14fb89fc255180263d18253d32b0cd81a20c27fa33745a531b2bd91dc8a8` |
| 选中的 PACE checkpoint 200 SHA256 | `cf8a53ca807f663bcd49f109b183cf674708269bc91df0ccc70af710c6a483da` |
| 最终 PACE+STAR checkpoint 5000 SHA256 | `83f0bf481b8b791ebc4e54ec2758926508c93d131652a8757540966cd335f0bb` |
| PACE warmup offline run | `1arvttav` |
| PACE+STAR production offline run | `3wv7m2ts` |
| role map | format 2、50 Hz、500-step clip、5 trials、scale `1.0` |
| 正式训练并行度 | 2 ranks、每 rank 4,096 环境、全局 8,192 环境 |

这些 checkpoint 和 role map 是外部 artifact，不在 Git 中。后续必须把它们与 motion
dataset manifest 一起放入不可变存储，不能只依赖上面的历史路径。

以下所有命令都从 `active-adaptation` 仓库根目录执行，并使用[环境配置](#环境配置)中
创建的 `venv/mjlab` uv project。

#### 当前提交中的 Stage-II 关键配置

下面的命令加载 `cfg/exp/ppo/pace_star.yaml`。manifest commit 对应的关键值为：

| 配置组 | 当前值 |
| --- | --- |
| Rollout/update | `train_every=24`、2 PPO epochs、4 minibatches |
| Optimizer | Muon；actor LR `1e-5`、critic LR `3e-4` |
| Actor 自适应 LR | desired KL `0.01`、范围 `1e-7` 到 `3e-5`、early-stop multiplier `2.0` |
| PPO | clip `0.1`、max grad norm `1.0`、gamma `0.99`、lambda `0.95` |
| 精度/entropy | AMP 关闭；entropy 固定为 `0.005` |
| PACE | base `0.3`、gain `5.0`、目标 acquisition ratio `0.6`、EMA beta `0.99`、冻结 VecNorm |
| STAR | 默认关闭；`star_start_update=0`；启用时 top-k ratio `0.10`、resample ratio `0.10` |

PACE consolidation loss 先对 29 个 action 维的平方误差求和，再对有效 consolidation
sample 求平均，reduction 顺序与 PACE Eq. (15) 一致。当前 STAR resample ratio 是每个
acquisition minibatch 的实验性 `10%`，而 PACE+STAR Eq. (28) 规定的是 `25%`。比较时
必须明确这个差异；将其改为 `0.25` 应作为一项消融实验，不能悄悄改变历史 v2 配方。

`star_start_update` 允许在同一次 Stage-I 到 Stage-II 训练中，先保持 STAR 关闭、
只跑一段 PACE 窗口。历史 v2 仍然使用独立的 PACE-only 任务，并显式写
`algo.star_enabled=false`；延迟启动的单次训练不能当成同一条 lineage。

#### Checkpoint 加载模式

加载 checkpoint 时必须指定 `checkpoint_load_mode`：

| 模式 | 默认配置 | 恢复内容 |
| --- | --- | --- |
| `transfer` | Stage-I 转入 Stage-II warmup | 只恢复 actor、critic 和 VecNorm |
| `resume` | `cfg/train.yaml` | 完整训练状态，包括 optimizer 和 PACE |
| `eval` | `eval`、`play`、`stratify_l0` | 只加载策略权重，不恢复 optimizer/PACE |

缺少 `policy` 会立即失败。新训练的 Stage-I checkpoint 转入 Stage-II 必须使用
`checkpoint_load_mode=transfer`，否则 Stage-I optimizer 会覆盖 Stage-II 的保守
actor 学习率。PACE 到 STAR 的 activation 是 `resume`。

#### L0 混合上肢特权残差

`tracking-base-l0` 现在为 `left_elbow_roll_link`、`right_elbow_roll_link` 和
`neck_roll_link` 增加四组特权残差。motion npz 不保存这些 body，目标位姿由现有
hybrid 臂/颈关节 FK 得到。PPO-ROA teacher encoder 是叠加式的：
`policy + command + priv`。开启 `teacher_use_priv=true` 时不再丢掉 command，
因为 command 携带 L0 上肢课程使用的未来关节目标。

共享 tracking 任务的 root-position 奖励改为 `body_pos_exp`，不再使用 200-step
窗口 XY 位移。L0 Stage-II 的 root-position 课程门槛可通过
`root_position_score_threshold=null` 关闭。

#### 备选 Stage-I / Stage-II 配方

这些是已提交的配置，不是历史 v2 配方的替代：

| 配方 | Stage I | 分层 | Stage II |
| --- | --- | --- | --- |
| 历史 student | `+exp=ppo/train` | `stratify_l0` | `+exp=ppo/pace_star` |
| 单 MLP huge | `+exp=ppo/train_huge` | `--config-name stratify_l0_huge` | `+exp=ppo/pace_star_huge` |
| PPO-ROA student | `+exp=ppo_roa/train`（`total_iters=8500`） | 先转换，再 `--config-name stratify_l0_roa` | `+exp=ppo/pace_star_roa` |

三阶段 PPO-ROA checkpoint 不能直接载入 `mimic_lite_ppo`。先转换 student：

```bash
uv --project venv/mjlab run python \
  projects/mimic-lite/scripts/convert_roa_student_checkpoint.py \
  src_checkpoint=/absolute/path/to/roa_student.pt \
  output_path=/absolute/path/to/roa_student_mimic_lite.pt
```

转换脚本把 `encoder_student` / `actor_student` 映射到
`algo/ppo/module=ppo_roa_student`，并写出不含 optimizer/PACE 的 transfer
checkpoint。

#### 1. 训练 Stage-I

历史 Stage-I 使用以下 Hydra overrides：

```bash
uv --project venv/mjlab run python projects/mimic-lite/scripts/train.py \
  task=tracking-base-l0 \
  task/motion=l0/filtered_v1 \
  +exp=ppo/train \
  backend=mjlab \
  total_iters=10000 \
  wandb.mode=offline
```

从 curriculum 日志中记录最终上肢 `position_scale`。历史值是 `1.0`。当前 checkpoint
只保存配置初值 `task.command.position_scale_start`，没有保存运行结束时的 scale，
不能把配置初值当成最终值。

从新训练的 Stage-I checkpoint 启动 Stage-II 时，必须按 `transfer` 加载。历史
Stage-I checkpoint 没有 optimizer state，当时只是碰巧近似 transfer。

#### 2. 生成严格 role map

分层器沿 reference motion 时间轴每 10 秒切一段，即 50 Hz 下每段 500 steps；这不是
对 29 维机器人 action 进行分解。每个 clip 从自身起点开始评测 5 次，完成率不低于
`0.8` 为 mastered，否则为 challenging。

```bash
STAGE1_CKPT=/absolute/path/to/stage1_checkpoint_10000.pt
ROLE_MAP=/absolute/path/to/motion_roles_stage1_strict.json

uv --project venv/mjlab run python \
  projects/mimic-lite/scripts/stratify_l0_motions.py \
  task=tracking-pace-star-l0 \
  task/motion=l0/filtered_v1 \
  backend=mjlab \
  checkpoint_path="$STAGE1_CKPT" \
  checkpoint_load_mode=eval \
  stage1_upper_position_scale=1.0 \
  motion_role_output="$ROLE_MAP" \
  stratify_trials=5 \
  task.num_envs=256

sha256sum "$STAGE1_CKPT" "$ROLE_MAP"
```

必须检查 format version 2、`target_fps=50`、`clip_steps=500`、mastered/challenging
均非空、每个 clip 正好 5 次试验、区间无 gap/overlap、完整覆盖数据集且指标有限。
当前 role map 只记录 checkpoint 路径而没有记录其 SHA256；schema 修复前必须人工
核对 checkpoint 与 role map 哈希。

#### 3. PACE-only warmup

使用单 rank、8,192 个环境，显式关闭 STAR，并每 100 轮保存一次：

```bash
uv --project venv/mjlab run python projects/mimic-lite/scripts/train.py \
  task=tracking-pace-star-l0 \
  task/motion=l0/filtered_v1 \
  +exp=ppo/pace_star \
  backend=mjlab \
  checkpoint_path="$STAGE1_CKPT" \
  checkpoint_load_mode=transfer \
  task.command.motion_role_path="$ROLE_MAP" \
  task.command.stage2_upper_position_scale=1.0 \
  algo.star_enabled=false \
  total_iters=500 \
  task.num_envs=8192 \
  checkpoint_interval=100 \
  upload_interval=100 \
  wandb.mode=offline
```

对 checkpoint 100、200、300、400、500 使用完全相同的固定 panel 和更大规模
Stage-I-mastered retention set。新实验不能固定选择 checkpoint 200；200 只是历史
run 的最优点。选择条件至少应包含：指标全部有限、mastered retention 不超过明确
退化阈值，并至少有一个 challenging clip 改善。选择 receipt 应保存 panel clip IDs、
trial 数、seed、逐 clip 结果、所选 checkpoint/Stage-I/role-map SHA256、Git commit 和
容器 image ID。

#### 4. STAR activation 与 DDP smoke

`PACE_CKPT` 指向 gate 选出的 warmup checkpoint。这一步是 resume：必须恢复 optimizer、
冻结的 Stage-I reference actor、PACE state、difficulty scores 和 iteration。

```bash
PACE_CKPT=/absolute/path/to/gate_selected_pace_checkpoint.pt

# 单卡 50 轮 activation smoke
uv --project venv/mjlab run python projects/mimic-lite/scripts/train.py \
  task=tracking-pace-star-l0 task/motion=l0/filtered_v1 \
  +exp=ppo/pace_star backend=mjlab \
  checkpoint_path="$PACE_CKPT" \
  checkpoint_load_mode=resume \
  task.command.motion_role_path="$ROLE_MAP" \
  task.command.stage2_upper_position_scale=1.0 \
  algo.star_enabled=true total_iters=50 task.num_envs=8192 \
  checkpoint_interval=50 upload_interval=50 wandb.mode=disabled
```

要求所有指标有限，`star/selected_pairs`、`star/selected_fragments` 和 STAR pool 均非零，
KL/clamp ratio 正常且 checkpoint 加载没有警告。然后保持全局 8,192 环境执行双卡
2 轮 smoke：

```bash
MASTER_PORT=29500  # 使用空闲端口
uv --project venv/mjlab run python -m torch.distributed.run \
  --nproc_per_node=2 --master_port="$MASTER_PORT" \
  projects/mimic-lite/scripts/train.py \
  task=tracking-pace-star-l0 task/motion=l0/filtered_v1 \
  +exp=ppo/pace_star backend=mjlab \
  checkpoint_path="$PACE_CKPT" \
  checkpoint_load_mode=resume \
  task.command.motion_role_path="$ROLE_MAP" \
  task.command.stage2_upper_position_scale=1.0 \
  algo.star_enabled=true total_iters=2 task.num_envs=4096 \
  checkpoint_interval=2 upload_interval=2 wandb.mode=disabled
```

#### 5. 双卡 PACE+STAR 5k 正式训练

启动前检查 GPU 占用。每 rank 使用 4,096 环境，两 rank 保持全局 rollout batch 为
8,192：

```bash
sha256sum \
  projects/mimic-lite/mimic_lite_learning/ppo.py \
  projects/mimic-lite/mimic_lite/tasks/progressive_l0.py \
  "$ROLE_MAP" "$PACE_CKPT"

MASTER_PORT=29500  # 使用空闲端口
uv --project venv/mjlab run python -m torch.distributed.run \
  --nproc_per_node=2 --master_port="$MASTER_PORT" \
  projects/mimic-lite/scripts/train.py \
  task=tracking-pace-star-l0 task/motion=l0/filtered_v1 \
  +exp=ppo/pace_star backend=mjlab \
  checkpoint_path="$PACE_CKPT" \
  checkpoint_load_mode=resume \
  task.command.motion_role_path="$ROLE_MAP" \
  task.command.stage2_upper_position_scale=1.0 \
  algo.star_enabled=true \
  total_iters=5000 task.num_envs=4096 \
  checkpoint_interval=1000 upload_interval=1000 \
  wandb.mode=offline
```

历史 v2 最终 checkpoint 的 `last_iter=15197`、`num_updates=5200`、actor LR 为
`3e-5`、critic LR 为 `3e-4`。这些只是历史 artifact 描述，不能作为新随机训练必须
精确达到的验收值。

#### 6. Retention 与困难动作评测

Stage-I、选中的 PACE checkpoint 和最终 PACE+STAR checkpoint 必须使用相同 trial 数、
clip 定义、seed、termination 配置和固定 panel。至少报告：

- 完整 Stage-I-mastered retention，而不只是小型 gate panel；
- 普通难度动作 retention；
- 每个 clip 的完成率和 termination counts；
- improved/unchanged/regressed clip 数；
- root/body/joint/hand/head tracking 指标；
- KL、clamp ratio、critic explained variance、PACE consolidation loss 和所有 STAR
  activation/pool 指标。

视频只能作为补充，不能替代指标审计。历史 gate 只覆盖小 panel，而且选中的
checkpoint 仍列出部分 regressed clips，因此它不能证明完整 Stage-I-mastered 集合零遗忘。

#### 当前复现边界与必须修复的问题

clean clone 的 `d0baeee` 包含算法和单元测试，但不包含历史 checkpoint、role map、
dataset manifest、gate runner 和 receipt。因此当前只能支持算法级重跑，不能独立证明
历史结果。新的结果在宣布可信或可部署前必须完成：

加载模式过滤已经落地（`transfer` 丢弃 optimizer/PACE；`resume` 完整恢复；缺少
`policy` 立即失败）。剩余必须修复的问题是：

1. 版本化 checkpoint schema，保存运行态 curriculum metadata，并用 SHA256 绑定
   role map、PACE checkpoint、dataset manifest 和 receipts。
2. 修正 KL 时序：pre-step gate 可阻断更新，post-step 重新 forward 并记录真实最大 KL。
3. DDP difficulty 使用 per-bin failure sum/count 全局聚合后只做一次 EMA，不能平均各
   rank 已更新的 EMA。
4. 区分完整训练 role map 与 filtered diagnostic panel；panel 可为子集或单角色，但
   必须绑定 parent role-map SHA256。
5. 用少量稳定、纳入 Git 的 gate/receipt runner 替代历史一次性 shell 脚本；production
   必须强制校验 retention、STAR activation、DDP smoke 和 provenance receipts。
6. 统一 full 与 gradient-accumulation PPO update 语义，或者继续禁止 PACE 使用
   `grad_accum_steps != 1`。
7. 明确目标是复现历史 v2（STAR resampling 为 `10%`），还是忠实实现论文 Eq. (28)
   （acquisition minibatch 的 `25%`），并把选择写入 experiment receipt。

每次 smoke 或正式训练前运行：

```bash
uv --project venv/mjlab run python -m unittest discover \
  -s projects/mimic-lite/tests -p 'test_*.py' -v
```

每个 `motion_cfgs` 条目都可单独控制数据划分和运行时存储：

- `shard: true`：每个分布式 rank获得互不重叠且按motion对齐的数据子集，默认为 `false`。
- `full_motion: true`：将当前可见数据集完整保存在GPU内存中；为 `false` 时使用持久窗口池和异步预取。

默认 G1 mixture仅对完整 SONIC数据集启用 sharding。

回放 PPO checkpoint：

```bash
uv --project venv/mjlab run projects/mimic-lite/scripts/play.py \
  task=tracking-base task/motion=g1/lafan \
  +exp=ppo/train algo/ppo/module=huge \
  task.num_envs=4 task.termination.root_pos_error.enabled=false \
  checkpoint_path=run:elijahgalahad/mimic_lite/xua2csee
```

## L0 V2 Tracking Base训练

使用本地资产和本地 motion训练 L0 V2：

```bash
HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 \
python projects/mimic-lite/scripts/train.py \
  task=tracking-base-l0 \
  task/motion=l0/filtered_v1 \
  +exp=ppo/train \
  backend=mjlab \
  task.num_envs=8192 \
  total_iters=20000 \
  wandb.mode=disabled
```

运行少量环境和少量迭代的冒烟测试：

```bash
HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 \
python projects/mimic-lite/scripts/train.py \
  task=tracking-base-l0 \
  task/motion=l0/filtered_v1 \
  +exp=ppo/train \
  backend=mjlab \
  task.num_envs=16 \
  total_iters=2 \
  wandb.mode=disabled
```

如果 shell中存在旧 IsaacLab Python alias，应先取消：

```bash
unalias python 2>/dev/null || true
hash -r
```

或者始终显式使用：

```bash
venv/mjlab/.venv/bin/python
```

## L0 V2 ONNX导出与部署工具

本仓库增加了一套不修改现有 ROS2部署 C++代码的 L0 V2部署流程。

### 部署 ABI

原始 MimicLite策略使用两个输入：

```text
policy  [1,399]
command [1,240]
    ↓
action  [1,21]
```

现有机器人部署控制器只绑定一个扁平输入。因此部署版本将 motion lookup、历史选择、`projected_gravity`重建、`command[240]`生成和原始策略合并到一个 ONNX中：

```text
obs [1,560]
    ↓
policy.onnx
    ↓
actions [1,21]
```

控制器使用以下选择性历史帧：

```text
[0, -1, -2, -3, -4, -8, -16]
```

单帧80维观测布局：

```text
motion command/time carrier   8
anchor orientation            6
base angular velocity         3
relative joint position      21
joint velocity               21
previous action              21
总计                         80
```

最终输入大小为：

```text
80 × 7 = 560
```

### 从 NPZ导出 motion ONNX

将 NPZ motion导出为带 joint/body名称、FPS和帧数元数据的 ONNX：

```bash
venv/mjlab/.venv/bin/python \
  projects/mimic-lite/scripts/deploy/export_motion_to_onnx.py \
  --motion-file active_adaptation/assets/motions/l0_v2_train_filtered_v1/cmu_12_03.npz
```

默认输出：

```text
projects/mimic-lite/motion_onnx_cfg/cmu_12_03.onnx
```

接口：

```text
time_step [1,1]
  → joint_pos       [1,21]
  → joint_vel       [1,21]
  → body_pos_w      [1,B,3]
  → body_quat_w     [1,B,4]
  → body_lin_vel_w  [1,B,3]
  → body_ang_vel_w  [1,B,3]
```

### 从 checkpoint导出原始 policy

使用 `play.py` 导出原始 MimicLite policy ONNX及其 YAML：

```bash
HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 \
venv/mjlab/.venv/bin/python projects/mimic-lite/scripts/play.py \
  task=tracking-base-l0 \
  task/motion=l0/filtered_v1 \
  +exp=ppo/train \
  backend=mjlab \
  task.num_envs=1 \
  checkpoint_path=/path/to/checkpoint_20000.pt \
  export_policy=true \
  export_only=true
```

导出目录：

```text
projects/mimic-lite/scripts/exports/L0V2TrackBase/
```

### 一键生成部署 ONNX包

运行：

```bash
projects/mimic-lite/scripts/deploy/prepare_monolithic_deploy.sh \
  projects/mimic-lite/scripts/exports/L0V2TrackBase/policy-4v9tf3q3-20000.onnx \
  projects/mimic-lite/motion_onnx_cfg/cmu_12_03.onnx \
  projects/mimic-lite/scripts/exports/L0V2TrackBase/deploy_bundle
```

输出：

```text
deploy_bundle/
├── policy.onnx
├── motion.onnx
├── rl_config.yaml
├── native_policy_deploy.onnx
└── native_motion_deploy.onnx
```

真正部署需要：

```text
policy.onnx
motion.onnx
rl_config.yaml
```

`native_*` 是用于数值对照和问题排查的中间模型。

一键脚本会自动执行：

- policy固定 batch维度；
- opset转换为18；
- motion部署ABI规范化；
- 将 motion数据嵌入 monolithic policy；
- 生成单输入560维部署图；
- 生成对应 `rl_config.yaml`；
- ONNX checker检查；
- ONNX Runtime加载及ABI检查；
- 保留原始输入模型，不覆盖源文件。

该脚本适用于相同 ABI 的 L0 V2 Tracking Base策略：21个关节、`policy[399]`、`command[240]`以及相同的历史和未来帧offset。如果训练任务的观测结构发生变化，需要同步更新构建脚本。

### Jetson TensorRT转换

TensorRT engine必须在目标 Jetson或完全一致的 JetPack、TensorRT和GPU环境中生成：

```bash
/usr/src/tensorrt/bin/trtexec \
  --onnx=policy.onnx \
  --saveEngine=policy.trt \
  --fp16 \
  --memPoolSize=workspace:2048

/usr/src/tensorrt/bin/trtexec \
  --onnx=motion.onnx \
  --saveEngine=motion.trt \
  --fp16 \
  --memPoolSize=workspace:1024
```

在 Jetson Orin、TensorRT 10.3、CUDA 12.6上的验证结果：

```text
motion_clock：解析、构建、反序列化、推理全部通过
policy_monolithic：解析、构建、反序列化、推理全部通过
policy平均GPU推理时间约0.398 ms
motion平均GPU推理时间约0.034 ms
```

### ROS2部署目录

```text
legged_deploy/policy/l0_v2/<策略名>/
├── policy.onnx
├── policy.trt
├── motion.onnx
├── motion.trt
└── rl_config.yaml
```

`rl_config.yaml`中名称必须对应：

```yaml
policy_name: "policy"
motion_name: "motion"
```

该配置已经通过当前 `rl_controller`的实际配置解析、维度检查、TensorRT加载和 motion预计算验证。部署日志应包含：

```text
RL_imitation: policy '<策略名>' loaded OK
Policy created successfully, entering spinUntilShutdown
```

### Sim2Sim：原始策略

原始双输入 MimicLite策略：

```bash
bash projects/mimic-lite/scripts/deploy/sim2sim.sh native \
  --policy /path/to/native_policy.onnx \
  --motion /path/to/native_motion.onnx \
  --no-headless
```

### Sim2Sim：部署策略可视化

使用和 ROS2部署一致的单输入 monolithic策略：

```bash
bash projects/mimic-lite/scripts/deploy/sim2sim.sh deploy \
  --policy projects/mimic-lite/scripts/exports/L0V2TrackBase/policy.onnx \
  --config projects/mimic-lite/scripts/exports/L0V2TrackBase/rl_config_monolithic.yaml \
  --reference-motion projects/mimic-lite/motion_onnx_cfg/cmu_12_03-deploy.onnx \
  --duration 20 \
  --no-randomization \
  --no-headless \
  --realtime
```

一直运行到手动关闭 MuJoCo窗口：

```bash
bash projects/mimic-lite/scripts/deploy/sim2sim.sh deploy \
  --policy projects/mimic-lite/scripts/exports/L0V2TrackBase/policy.onnx \
  --config projects/mimic-lite/scripts/exports/L0V2TrackBase/rl_config_monolithic.yaml \
  --reference-motion projects/mimic-lite/motion_onnx_cfg/cmu_12_03-deploy.onnx \
  --duration 0 \
  --no-randomization \
  --no-headless \
  --realtime
```

带随机化和速度扰动：

```bash
bash projects/mimic-lite/scripts/deploy/sim2sim.sh deploy \
  --policy projects/mimic-lite/scripts/exports/L0V2TrackBase/policy.onnx \
  --config projects/mimic-lite/scripts/exports/L0V2TrackBase/rl_config_monolithic.yaml \
  --reference-motion projects/mimic-lite/motion_onnx_cfg/cmu_12_03-deploy.onnx \
  --duration 20 \
  --randomization \
  --seed 42 \
  --no-headless \
  --realtime
```

### Sim2Sim视频录制

增加 `--record` 后，视频默认按时间戳保存到：

```text
projects/mimic-lite/sim2sim_save/sim2sim-YYYYMMDD-HHMMSS.mp4
```

同时打开 MuJoCo窗口并录制：

```bash
bash projects/mimic-lite/scripts/deploy/sim2sim.sh deploy \
  --policy projects/mimic-lite/scripts/exports/L0V2TrackBase/policy.onnx \
  --config projects/mimic-lite/scripts/exports/L0V2TrackBase/rl_config_monolithic.yaml \
  --reference-motion projects/mimic-lite/motion_onnx_cfg/cmu_12_03-deploy.onnx \
  --duration 20 \
  --no-randomization \
  --no-headless \
  --realtime \
  --record
```

指定输出文件名和分辨率：

```bash
bash projects/mimic-lite/scripts/deploy/sim2sim.sh deploy \
  --policy projects/mimic-lite/scripts/exports/L0V2TrackBase/policy.onnx \
  --config projects/mimic-lite/scripts/exports/L0V2TrackBase/rl_config_monolithic.yaml \
  --reference-motion projects/mimic-lite/motion_onnx_cfg/cmu_12_03-deploy.onnx \
  --duration 20 \
  --no-randomization \
  --no-headless \
  --realtime \
  --record \
  --record-path projects/mimic-lite/sim2sim_save/cmu_12_03.mp4 \
  --record-width 1920 \
  --record-height 1080
```

录制帧率与策略频率一致，当前配置为50 FPS。使用 `--headless --record` 可以不打开窗口，仅离屏录制。

已完成的验证包括：

```text
原始策略数值等价验证
ONNX Runtime验证
Jetson TensorRT parser及FP16 engine验证
TensorRT实际推理验证
MuJoCo闭环Sim2Sim验证
多随机种子、摩擦变化、初始状态和根速度扰动验证
ROS2 rl_controller配置与模型初始化验证
```

## 故障排查

### IsaacLab Warp缓存

如果 IsaacLab错误地加载 Isaac Sim自带的 Warp，而不是虚拟环境中的 `warp-lang`，请清理 Omni Warp缓存后重试：

```bash
rm -rf venv/isaaclab/.venv/lib/python3.11/site-packages/isaacsim/extscache/omni.warp*
rm -rf venv/isaaclab/.venv/lib/python3.11/site-packages/isaacsim/kit/data/Kit/Isaac-Sim/5.1/exts/3/omni.warp*
```

### MJLab与 MuJoCo兼容问题

如果 MJLab训练在导入 `mujoco_warp` 时出现类似 `mujoco.mjtEnableBit.mjENBL_MULTICCD`不存在的错误，环境可能解析到了 `mujoco>=3.8`。请固定 `mujoco<3.8` 并重新同步环境：

```bash
uv --project venv/mjlab add 'mujoco<3.8'
uv --project venv/mjlab sync
```

## 引用

如果 MimicLite对你的研究有帮助，请引用：

```bibtex
@misc{mimiclite2026,
  author       = {{RoboParty Lab Team}},
  title        = {MimicLite: Efficient and Effective General Humanoid Motion Tracking},
  year         = {2026},
  howpublished = {\url{https://github.com/EGalahad/mimic-lite}},
  note         = {Technical report: \url{https://github.com/Roboparty/MimicLite/blob/main/mimic-lite.pdf}}
}
```
