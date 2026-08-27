# L0 Mimic-Lite

本仓库是 L0 动作模仿训练 fork，基于 `active-adaptation` + `projects/mimic-lite`。
当前只维护这一份中文 README。默认任务是 `tracking-base-l0`，motion 是
`l0/filtered_v1`，仿真后端是 `mjlab`。

Stage-II（PACE/STAR）仍是实验流程，不能直接当可部署结果。

## 当前现状（2026-08-27）

分支：`devel_zsj`

| 状态 | Commit / 文件 | 内容 |
| --- | --- | --- |
| 已推送 | `d516be9` | checkpoint 加载模式、hybrid 上肢 priv、huge / ROA Stage-II 适配 |
| 本地已提交未推送 | `e686ec8` | 实验记录改到 `projects/mimic-lite/experiments/` |
| 工作区未提交 | `ppo_roa.py` | teacher encoder **改回只看 priv**，与 8/27 三阶段实验一致 |

已落地、可直接用的代码：

- `checkpoint_load_mode=transfer|resume|eval`
- L0 hybrid 上肢特权残差（左右肘、颈部 FK）
- `star_start_update`：同一次训练里可先只跑 PACE
- huge MLP 与 PPO-ROA student 的独立 Stage-I / 分层 / Stage-II 配置
- ROA student → `mimic_lite_ppo` 的转换脚本

当前远端在跑或刚开的实验（记录在 `projects/mimic-lite/experiments/`）：

| 实验 | 配方 | 说明 |
| --- | --- | --- |
| `2026-08-26_l0_roa_student_stage1_10k` | `+exp=ppo/train` | 单阶段 roa_student，10k |
| `2026-08-26_l0_roa_three_stage_stage1` | `+exp=ppo_roa/train` | 三阶段 ROA，train 8500 |
| `2026-08-26_l0_roa_stage2` | convert + `pace_star_roa` | ROA student 的独立 Stage-II |
| `2026-08-27_l0_huge_stage1_10k` | `+exp=ppo/train_huge` | 单 MLP huge，10k，GPU 5,6 |
| `2026-08-27_l0_roa_three_stage_stage1` | `+exp=ppo_roa/train` | 加上 hybrid priv；teacher 为 priv-only |

## 目录

```text
l0_mimic-lite/
├── active_adaptation/          # 环境与 checkpoint 加载
├── projects/mimic-lite/
│   ├── cfg/                    # 任务、算法、分层配置
│   ├── mimic_lite/             # 观测、奖励、command
│   ├── mimic_lite_learning/    # PPO / PPO-ROA
│   ├── scripts/                # train / stratify / convert
│   ├── tests/
│   └── experiments/            # 本地实验记录，不进 Git
└── README.md                   # 本文件
```

实验记录只放 `projects/mimic-lite/experiments/<日期>_<实验名>/`，不要放进
`projects/hdmi/`。

## 任务与观测

L0 上肢课程用 hybrid 随机关节，motion npz 没有肘/颈这些 body。priv 里现在有：

- 未来 root 的位置和姿态
- 下肢 tracking body 的未来 pos/ori 残差（`t` 和 `t+1`）
- 新增 hybrid 上肢残差：`left_elbow_roll_link`、`right_elbow_roll_link`、`neck_roll_link`

这些是 heading 坐标系下的 `ref - robot` 残差，不是绝对未来位姿。

Root 奖励用世界系 `body_pos_exp` / `body_ori_exp`。课程门槛大约是：

- 上肢 0.70、下肢 0.65、root_pos 0.50、root_ori 0.55、failure 0.30

PPO-ROA teacher：当前工作区是 G1 风格 **只看 priv**。`d516be9` 曾改成
`policy + command + priv`，本地又改了回去，还没提交。

## Checkpoint 加载

加载 checkpoint 时必须指定模式：

| 模式 | 默认配置 | 恢复内容 |
| --- | --- | --- |
| `transfer` | Stage-I → Stage-II warmup | 只恢复 actor、critic、VecNorm |
| `resume` | `cfg/train.yaml` | 完整训练状态，含 optimizer 和 PACE |
| `eval` | eval / play / stratify | 只加载权重 |

缺少 `policy` 会立即失败。新训的 Stage-I 转入 Stage-II 必须用 `transfer`，
否则 Stage-I 的学习率会覆盖 Stage-II 的保守设置。PACE 再开 STAR 是 `resume`。

## 三条配方

这些是已提交配置，不是互相替代：

| 配方 | Stage I | 分层 | Stage II |
| --- | --- | --- | --- |
| 历史 student | `+exp=ppo/train` | `stratify_l0` | `+exp=ppo/pace_star` |
| 单 MLP huge | `+exp=ppo/train_huge` | `--config-name stratify_l0_huge` | `+exp=ppo/pace_star_huge` |
| PPO-ROA student | `+exp=ppo_roa/train`（8500） | 先转换，再 `stratify_l0_roa` | `+exp=ppo/pace_star_roa` |

三阶段 PPO-ROA checkpoint 不能直接载入 `mimic_lite_ppo`，先转换 student：

```bash
python projects/mimic-lite/scripts/convert_roa_student_checkpoint.py \
  src_checkpoint=/path/to/roa_student.pt \
  output_path=/path/to/roa_student_mimic_lite.pt
```

## 常用命令

在仓库根目录、mjlab 容器内执行。本地资产已就绪时：

```bash
export HF_HUB_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
```

### Stage I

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

huge 把 `+exp=ppo/train` 换成 `+exp=ppo/train_huge`。
三阶段 ROA 用 `+exp=ppo_roa/train`，默认 8500 / 500 / 1000。

从 curriculum 日志记录最终上肢 `position_scale`，不要用配置初值代替。

### 分层

```bash
python projects/mimic-lite/scripts/stratify_l0_motions.py \
  task=tracking-pace-star-l0 \
  task/motion=l0/filtered_v1 \
  backend=mjlab \
  checkpoint_path="$STAGE1_CKPT" \
  checkpoint_load_mode=eval \
  stage1_upper_position_scale=1.0 \
  motion_role_output="$ROLE_MAP" \
  stratify_trials=5 \
  task.num_envs=256
```

沿时间轴每 10 秒切一段（50 Hz 下 500 steps）。完成率 ≥ 0.8 为 mastered。

### Stage II：PACE warmup

```bash
python projects/mimic-lite/scripts/train.py \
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
  wandb.mode=offline
```

### Stage II：PACE+STAR

从 gate 选出的 PACE checkpoint `resume`，再开 STAR。双卡时每 rank 4096 环境，
保持全局 8192：

```bash
python -m torch.distributed.run --nproc_per_node=2 --master_port=29500 \
  projects/mimic-lite/scripts/train.py \
  task=tracking-pace-star-l0 \
  task/motion=l0/filtered_v1 \
  +exp=ppo/pace_star \
  backend=mjlab \
  checkpoint_path="$PACE_CKPT" \
  checkpoint_load_mode=resume \
  task.command.motion_role_path="$ROLE_MAP" \
  task.command.stage2_upper_position_scale=1.0 \
  algo.star_enabled=true \
  total_iters=5000 \
  task.num_envs=4096 \
  wandb.mode=offline
```

历史 v2 的 Stage-II 配方：`train_every=24`、2 PPO epoch、Muon、actor LR `1e-5`、
desired KL `0.01`、clip `0.1`、STAR resample `10%`（论文 Eq. 28 是 `25%`）。
Stage-II 默认仍关闭 STAR。

## 测试

```bash
python -m unittest discover -s projects/mimic-lite/tests -p 'test_*.py' -v
```

## 还没做完

1. Checkpoint schema 版本化，保存运行态 curriculum，并用 SHA256 绑定 role map。
2. KL 时序：pre-step 可阻断更新，post-step 记录真实最大 KL。
3. DDP difficulty 先按 bin 汇总 failure，再做一次全局 EMA。
4. 区分完整训练 role map 和 diagnostic panel。
5. 用稳定的 gate/receipt runner 替代一次性 shell。
6. 统一 full / gradient-accumulation PPO，或继续禁止 PACE 使用 `grad_accum_steps != 1`。
7. 明确 Stage-II 目标是复现历史 v2（STAR 10%）还是论文 Eq. 28（25%）。

历史 v2 的 checkpoint 和 role map 不在 Git 里。当前只能做算法级重跑，不能独立证明那次结果。
