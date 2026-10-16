# Emotion 分组逐动作独立微调

两批都从 `checkpoints/base_o47xcbco/checkpoint_10000.pt` 开始，每个 NPZ 单独训练一个模型。动作间不传递权重、优化器或早停历史；每个动作只有一次正式微调，前置的 16 环境 × 2 次更新 smoke 不作为正式初始化模型。

2026-10-16 的 `3e-5` 单动作对照及 checkpoint 比较见本文末尾。原有两批冻结配置继续使用 `1e-5`；对照通过独立入口启动，不能直接改写 ready 目录里的配置。

## 分组与配置

实际数据根目录是 `dataset/emotions/`。2026-10-15 检查结果：

| 批次 | 分组 | 原 BVH 动作数 | 本次训练动作数 |
| --- | --- | ---: | ---: |
| primary | affectionate、angry、calm、curious、excited | 25 | 22 |
| remaining | fearful、sad、satisfied | 19 | 18 |

- 第一批：[配置](../../projects/mimic-lite/cfg/recipes/l0_emotions_primary.yaml)、[batch_train_emotions_primary.sh](../../projects/mimic-lite/scripts/batch_train_emotions_primary.sh)。
- 第二批：[配置](../../projects/mimic-lite/cfg/recipes/l0_emotions_remaining.yaml)、[batch_train_emotions_remaining.sh](../../projects/mimic-lite/scripts/batch_train_emotions_remaining.sh)。按第一批五组的补集选择，额外排除只保存转换报告的 `conversion_retries` 目录；准备新批次时包含新增动作组。
- [共用配置](../../projects/mimic-lite/cfg/recipes/l0_emotions_finetune.yaml)继承已调整的 [ACT0002 从 base 微调配方](../../projects/mimic-lite/cfg/recipes/l0_act0002_adaptive_from_base.yaml)。

按 2026-10-15 的最新安排，**今天明确排除四个暂时无法训练的动作，运行其余 22＋18 个动作**：第一批排除 `curious/L0_strange_new_1`、`curious/L0_strange_new_2`、`curious/L0_strange_new_3`，第二批排除 `sad/L0_sad_10`。前三个存在骨架/坐标约定不匹配，最后一个存在肩部平移；原始文件保留。

两份配方的 `batch.exclude_motions` 按 `组名/动作名` 精确匹配，不带扩展名，同时从 NPZ 训练选择和 BVH 缺失检查中排除，并记录在 `batch_plan.json` 的 `excluded_motions` 中。以后即使补齐 NPZ，也不会自动加入；修复后应移除对应排除项，再准备新批次。其他未排除动作仍严格检查，缺失或无效输入会阻止正式训练。

## 每个动作的训练设置

| 设置 | 值 |
| --- | --- |
| 初始化 | 同一 base PT，`checkpoint_load_mode=transfer`，严格核对权重加载 |
| 后端 / 环境数 / 种子 | MJLab / 8192 / 42；16-GiB RTX 4080 使用 `--num-envs 4096` |
| 最大预算 | 5000 次优化更新；无额外墙钟时间截断 |
| Actor 初始 LR / 范围 | `3e-5`（等于上限）/ `[1e-6, 3e-5]` |
| Critic LR | 固定 `1e-4` |
| `desired_kl` / PPO KL 停止倍数 | `1.5e-3` / `2.0` |
| 定期评测 | 每 50 次更新，64 环境，种子 `[42,123,2026]`，从开头覆盖完整动作 |
| 早停 / 模型择优 | 均开启 |
| 达标 / 评分回撤早停 | 均关闭 |
| 平台期 | 从 2000 次开始有资格；连续 12 次评测未比历史进展锚点改善至少 0.5% 时停止 |
| 异常保护 | 异常终止率超过 10%，连续 2 次评测，仍可提前退出；保留非有限值和执行错误保护 |
| 模型择优 | 完成率至少 98%、异常终止率至多 2%；手/头端点回撤容忍 5%；严重单动作评分回撤仍可拒绝候选 |
| 保存 / 日志 | 每 50 次保存；W&B offline、TensorBoard、`metrics.jsonl` 和训练控制记录 |

平台期使用独立历史进展锚点，不要求候选通过手/头端点择优条件。达到 2000 次不会直接退出；异常保护也不受该资格限制。KL 参数是反馈阈值和 PPO 内部停止条件，不是观测 KL 的硬上下界。

任务沿用已有单动作配方的**全身 motion 跟踪**：下肢、手臂、颈部都跟随 NPZ，`upper_motion_probability=1`、`rewind_prob=0`，关闭 PACE/STAR，冻结 rollout 的观测归一化更新。保留观测/动作 ABI、执行器、随机化和网络结构。该微调任务不改变 Stage-I 默认的上身随机目标任务。

奖励保持当前单动作恢复配方：下肢位置跟踪权重 1、sigma 0.15，下肢软限位比例 0.99；固定 `single_support_com=1`、`swing_foot_contact=4`，`reward_weight_schedule=[]`，无标注的 flight 奖励仍不启用。两批只替换动作与名称，不另加奖励课程。接触奖励在新动作上可能生效，不能沿用 ACT0002 的“不活跃”结论；需结合上下肢误差、手/头端点、接触项、完成率和终止原因验收。

## 当前两批的运行指令

两条入口自动激活本机 `active_adaption` Conda 环境，保留三个离线资产变量；每动作先检查 GPU 空闲，运行短 smoke，再次检查 GPU 后正式训练。同一 GPU 上串行运行两批：

```bash
cd /home/luvbot/SC/l0_mimic-lite
BATCH_STAMP=$(date +%Y%m%d_%H%M%S)

bash projects/mimic-lite/scripts/batch_train_emotions_primary.sh \
  --gpu 0 \
  --batch-root "$PWD/projects/mimic-lite/experiments/${BATCH_STAMP}_emotions_primary" \
&& bash projects/mimic-lite/scripts/batch_train_emotions_remaining.sh \
  --gpu 0 \
  --batch-root "$PWD/projects/mimic-lite/experiments/${BATCH_STAMP}_emotions_remaining"
```

每个未排除的 NPZ 产生一个任务；同组重复动作名、过期 BVH 转换或不匹配的模型哈希会报错。检查 50 Hz、规范关节顺序、有限 qpos 与归一化根四元数，再复制 NPZ 到实验目录并生成 manifest，不改动 dataset。之后 dataset 的变化不会混入已准备批次。

正式训练的完整逐更新标量统一写入
`<batch-root>/tensorboard/<情绪组>/<动作名>/`，smoke 日志保留在各动作自己的
`smoke/tensorboard/`，不会混入正式曲线。批次运行后只需启动一次：

```bash
tensorboard --logdir "$BATCH_ROOT/tensorboard" --host 127.0.0.1 --port 6007
```

TensorBoard 的 Runs 列表会显示 `fearful/L0_AfraidToLeave` 等对应动作名，可选择任意或全部动作叠加比较同名曲线。

只训练一个动作时，用精确的 `组名/动作名` 选择，不带扩展名。例如 V5
`L0_AfraidToLeave`：

```bash
python projects/mimic-lite/scripts/train_emotion_batch.py \
  --recipe l0_emotions_remaining \
  --motion fearful/L0_AfraidToLeave \
  --num-envs 4096 \
  --dataset-root "$PWD/dataset/emotions_v5" \
  --base-pt "$PWD/checkpoints/base_o47xcbco/checkpoint_10000.pt" \
  --gpu 0 \
  --batch-root "$PWD/projects/mimic-lite/experiments/$(date +%Y%m%d_%H%M%S)_v5_afraid_to_leave_4096"
```

只准备、查看清单而不启动 GPU：

```bash
bash projects/mimic-lite/scripts/batch_train_emotions_primary.sh \
  --prepare-only --batch-root "$PWD/projects/mimic-lite/experiments/$(date +%Y%m%d_%H%M%S)_emotions_primary"
```

`--prepare-only` 可以记录尚不完整的清单，并生成已有动作的配置；不把未排除的缺失动作视为通过。修改排除清单或修复缺失动作后须用**新目录**重新准备，旧快照不会自动更新。完整清单可用同一入口的 `--run-prepared --batch-root <已有完整批次>` 启动。该模式核对 base、输入和配置哈希，使用记录中的路径；`--base-pt` / `--dataset-root` 仅在新准备时生效。

已完成动作凭结果记录和模型哈希跳过；存在未完成 `train/` 时拒绝覆盖或自动 resume。默认执行错误即停止批次。重训或改变配置请准备新实验。

本机今天已准备好排除版输入快照，可直接使用下列命令，无需再次准备：

```bash
cd /home/luvbot/SC/l0_mimic-lite
bash projects/mimic-lite/scripts/batch_train_emotions_primary.sh \
  --gpu 0 --run-prepared \
  --batch-root projects/mimic-lite/experiments/20261015_emotions_primary_ready \
&& bash projects/mimic-lite/scripts/batch_train_emotions_remaining.sh \
  --gpu 0 --run-prepared \
  --batch-root projects/mimic-lite/experiments/20261015_emotions_remaining_ready
```

## 完整入口参数

两个 shell 原样转发给 [train_emotion_batch.py](../../projects/mimic-lite/scripts/train_emotion_batch.py)，分别预设对应 `--recipe`。

| 参数 | 默认值 / 作用 |
| --- | --- |
| `--help` | 显示完整参数 |
| `--recipe` | Python 必填：`l0_emotions_primary` / `l0_emotions_remaining`；shell 已设置 |
| `--gpu` | `0`，单个物理 GPU 编号或 UUID；不与其他计算进程重叠 |
| `--batch-root` | `experiments/<时间戳>_emotions_primary` 或 `_emotions_remaining`；新准备拒绝已有目录 |
| `--dataset-root` | 仓库的 `dataset/emotions`，其下一级为组 |
| `--base-pt` | 仓库的 `checkpoints/base_o47xcbco/checkpoint_10000.pt`，必须兼容当前完整配方 |
| `--motion` | 可选的精确 `组名/动作名`；只准备并训练这一个动作 |
| `--num-envs` | 正式训练环境数；配方默认 8192，smoke 始终使用 16；本机 RTX 4080 已实测需覆盖为 4096 |
| `--prepare-only` | 仅 CPU 输入检查、快照、完整配置及待补清单 |
| `--run-prepared` | 必须指定 `--batch-root`；与 `--prepare-only` 互斥 |

环境变量 `CONDA_SH` / `CONDA_ENV` 默认分别为 `/home/luvbot/miniconda3/etc/profile.d/conda.sh` / `active_adaption`。训练预算在配方中设置，不继承其他批次的预算环境变量。

```text
<batch>/
├── batch_plan.json                 # 组、动作、明确排除项、待补 BVH、输入/配置/base 哈希
├── records/                       # 公共配置、commit、工作区状态、启动指令
├── inputs/<group>/<motion>/       # 固定 NPZ、manifest、可用的转换报告
└── <group>/<motion>/
    ├── configs/{finetune,evaluation}.yaml
    ├── configs/preparation.json
    ├── records/{smoke,train}.log
    ├── records/training_outcome.json
    ├── smoke/
    └── train/                     # best/last/latest、指标、早停评测
```

批量验证已支持 `tracking-emotion-*` 准备记录，既有 ACT 行为保持一致：

```bash
bash projects/mimic-lite/scripts/validate_all_pretrained_finetune.sh \
  --experiments-dir /absolute/path/to/emotions_batch --gpu 0 --checkpoint best
```

没有有效 best 时明确失败，不回退 latest。训练结束的 latest 遵从既有择优逻辑，last 保留真实末尾状态。正式模型仍需完整评价和 sim2sim 验收。

## 本轮交付检查

`projects/mimic-lite/experiments/20261015_emotions_delivery_check/` 是修改排除项前的检查记录，清单仍保留 3 / 1 个待补动作，不能用于本次正式启动。当前排除版已另行准备为 `projects/mimic-lite/experiments/20261015_emotions_primary_ready/` 和 `20261015_emotions_remaining_ready/`，分别包含 22 / 18 个训练任务、3 / 1 个明确排除项，未排除的缺失动作数均为 0。使用新目录或这两个 ready 目录运行，不复用旧的不完整清单。

排除逻辑及报告目录处理通过当前全部 10 项 emotion CPU 测试。40 个动作的训练/评测配置逐项对比上一版，除输出及快照路径外完全一致，单动作评测清单也通过检查；结果见两个 ready 目录的 `records/exclusion_verification.json`。本次另在空闲 GPU 0 上用第一批 `L0_Hugme` 做 16 环境 × 2 次更新、W&B disabled 的短 smoke，正常优化并保存有限 checkpoint；只在这次 smoke 中关闭训练控制，正式配置保持原有早停设置。命令和结果在第一批 `records/exclusion_smoke.json`，未启动正式训练。

8 项新增 CPU 回归、43 项训练控制回归、17 项批量验证模拟均通过。40 份完整配置已通过 Hydra 解析与单动作评测清单检查，两个不完整清单都确认在 GPU 启动前拒绝正式训练。

各批次选择一个代表动作，在 GPU 0 空闲时执行 16 环境 × 2 次更新、W&B disabled 的 smoke，并保留完整的三个种子 × 64 环境评测：

| 动作 | 完成率 / 进度 | 异常终止率 | 末次关节 MAE | 最佳迭代 |
| --- | --- | --- | --- | --- |
| affectionate/L0_Hugme | 100% / 1.0 | 0 | 0.03991 rad | 0 |
| sad/L0_sad_9 | 100% / 1.0 | 0 | 0.03772 rad | 2 |

均完成 rollout、优化和有限 checkpoint 保存，以 `budget_exhausted` 结束两次更新；所有种子的首轮终止原因为动作正常结束。best/last 的实体副本保留在各动作 `records/checkpoints/`，总记录见检查目录下 `verification.json`。未启动 5000 次正式训练，未测试本轮 4096 环境容量或全部动作的长期行为；部署接口未变，未重跑导出/sim2sim。这些 smoke 结果不能证明收敛。

可复查命令（先激活项目 Python 环境）：

```bash
export PYTHONPATH="$PWD/projects/mimic-lite:$PWD${PYTHONPATH:+:$PYTHONPATH}"
python -m unittest discover -s projects/mimic-lite/tests -p test_emotion_batch.py -v
python -m unittest discover -s projects/mimic-lite/tests -p test_training_control.py -v
python projects/mimic-lite/scripts/test_validate_all.py

# 先检查 nvidia-smi；第二批代表动作替换配置与输出目录即可。
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 MIMIC_LITE_LOCAL_ASSETS_ONLY=1
export MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=0
CHECK="$PWD/projects/mimic-lite/experiments/20261015_emotions_delivery_check"
python projects/mimic-lite/scripts/train.py \
  --config-path "$CHECK/primary/affectionate/L0_Hugme/configs" --config-name finetune \
  task.num_envs=16 total_iters=2 checkpoint_interval=2 upload_interval=2 wandb.mode=disabled \
  hydra.run.dir="$PWD/projects/mimic-lite/experiments/$(date +%Y%m%d_%H%M%S)_emotions_smoke"
```

## 3e-5 单动作对照与 checkpoint 比较

入口为 `scripts/train_emotion_lr_trial.sh`，调用同目录 `train_emotion_lr_trial.py`。
它读取一个已完成动作的配置及实际 `train/cfg.yaml`，复制冻结的动作输入，从该实验原来的 base 重新 transfer。
学习参数覆盖 `algo.policy_lr=3e-5`、`algo.adaptive_lr_max=3e-5`，并按 2026-10-16 的后续要求将
`training_control.eval_every_iters=100`、`patience_evals=6`，平台期等待跨度仍约 600 次更新。
覆盖文件是 `cfg/recipes/l0_emotion_lr_trial.yaml`；其余沿用源实验，包括 5000 次预算、种子、奖励、critic、KL 和早停资格。
保存间隔仍为 50；择优仅发生在实际评测的 checkpoint 上，不会自动补评中间模型。
减少评测也降低了异常评测保护的检查频率，但训练过程的非有限值保护仍逐轮执行。
由于评测频率同时变化，与原实验对比时应区分优化速度、评测开销和 best 候选密度，不能将全部耗时差归因于 LR。
新实验使用独立目录，原 batch 的配置、结果和哈希清单保持不变。

```bash
cd /home/luvbot/SC/l0_mimic-lite
OLD="$PWD/projects/mimic-lite/experiments/20261015_emotions_primary_ready/affectionate"
TRIAL="$PWD/projects/mimic-lite/experiments/20261016_emotions_lr3e5/affectionate/L0_act_cute_2"

# 准备一次。已有 trial_plan.json 时直接使用下方 --run-prepared。
bash projects/mimic-lite/scripts/train_emotion_lr_trial.sh --prepare-only \
  --source-experiment "$OLD/L0_act_cute_2" --experiment-root "$TRIAL" \
  --compare-experiment "$OLD/L0_Hugme" \
  --compare-experiment "$OLD/L0_act_cute_1" \
  --compare-experiment "$OLD/L0_act_cute_2" \
  --compare-experiment "$OLD/L0_act_cute_3" \
  --compare-experiment "$OLD/L0_act_cute_7"

# GPU 空闲、列表内动作都已完成时运行；依次执行 smoke、比较、正式训练。
bash projects/mimic-lite/scripts/train_emotion_lr_trial.sh \
  --run-prepared --experiment-root "$TRIAL" --gpu 0
```

参数完整列表：

| 参数 | 默认值 / 行为 |
| --- | --- |
| `--source-experiment` | 准备时必填，已完成的源动作实验目录 |
| `--experiment-root` | 默认 `experiments/<timestamp>_<motion>_lr3e5`；运行已有计划时必填 |
| `--compare-experiment` | 可重复；正式训练前要比较的已完成动作，准备时冻结列表；默认空 |
| `--gpu` | `0`，物理 GPU 编号或 UUID；每个 GPU 阶段启动前要求无计算任务 |
| `--prepare-only` | 仅 CPU 准备，不运行训练或评测 |
| `--run-prepared` | 校验输入与配置哈希，运行已有计划；与 prepare-only 互斥 |
| `--after-experiment` | 可选，等待当前动作正常结束；必须与 batch-pid、run-prepared 同用 |
| `--batch-pid` | 可选，旧 `train_emotion_batch.py` 调度器 PID；只暂停调度器，当前训练子进程继续运行；本次任务退出后恢复旧调度器 |
| `-h / --help` | 参数帮助 |

排队方式在普通运行指令后添加 `--after-experiment "$OLD/L0_act_cute_7" --batch-pid <实际调度器PID>`。
程序校验 PID 对应的入口、batch 根目录及训练子进程 cwd；不向训练进程发送暂停信号。
`records/queue_status.json` 记录等待、执行、完成或失败状态。不要启动第二个相同任务。
调度器恢复后记录旧动作结果，继续原来的 `1e-5` 冻结计划；对照不会自动推广参数。
使用后台进程运行时，应把输出重定向到新实验的 `records/queue.log` 并记录 PID。

训练入口先运行 16 环境、2 次更新、W&B disabled 的 smoke 并核对 checkpoint 有限性，
再按列表串行比较，全部成功后才开始正式训练。任一阶段失败会停止本次任务；不会覆盖已有正式训练。
训练日志是 `records/train.log`，比较报告是 `comparisons/<序号>_<动作>.json`。

独立比较入口为 `scripts/compare_motion_checkpoints.py`。激活项目环境并设置 PYTHONPATH 后：

```bash
python projects/mimic-lite/scripts/compare_motion_checkpoints.py \
  --experiment "$OLD/L0_act_cute_2" \
  --output "$TRIAL/comparisons/manual_cute2.json" --gpu 0
```

| 参数 | 默认值 / 行为 |
| --- | --- |
| `--experiment` | 必填，已完成单动作实验目录 |
| `--output` | 必填，新 JSON 路径；拒绝覆盖已有报告 |
| `--before` | `2000`，早期 best 的更新数上限，含该轮；按真实入选历史选取 |
| `--seeds` | `31415 27182 16180`，空格分隔；要求唯一且不与训练择优种子重合 |
| `--num-envs` | `64`，每个种子的评测环境数 |
| `--gpu` | `0`，启动时必须空闲 |
| `-h / --help` | 参数帮助 |

比较 base（第 0 轮实际初始模型）、前 2000 轮 best、最终 best 和 last。
四个模型分别进行确定性首 episode 完整动作评测，报告根部、身体、关节、手/头、接触、进度和终止原因。
在早期 best 和最终 best 驱动的轨迹上，将同一份原始观测分别输入所有模型，各自使用自己的冻结归一化。
按轨迹驱动模型和种子分别报告双向 KL、均值项、方差项、逐关节 KL 和动作均值差。
KL 是原始高斯分布的 21 维求和后观测平均，不能与单次 PPO 更新阈值直接比较。
动作差乘实际 action scale 后以 rad 报告，位于执行器延迟和平滑之前；它不是独立闭环轨迹差。
最终 best 与早期 best 相同会得到零 KL，仍通过 last 判断后期漂移。
报告 `complete=true` 才表示全部评测成功。仅 KL 大不能证明学到了更好的动作，应结合留出种子的物理指标。
