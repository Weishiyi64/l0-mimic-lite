# Dataset 动作任务配置

根目录 `dataset/` 有 6 个编号、7 条已转换的动作。每条动作对应一个 `cfg/task/tracking-act-<编号>[-动作区分]-l0.yaml`，遵循现有 `tracking-base-l0.yaml` 的小写、连字符和机器人后缀命名方式。ACT-0004 有两条不同动作，因此分别设置 `respect` 和 `standup`，不默认混采。

## 动作与任务名称

| 编号 | 原始 BVH 和对应 NPZ 的名称 | Task 名称与配置文件 |
| --- | --- | --- |
| ACT-0002 | `L0_hello1` | [tracking-act-0002-l0](../../projects/mimic-lite/cfg/task/tracking-act-0002-l0.yaml) |
| ACT-0003 | `L0_hello2` | [tracking-act-0003-l0](../../projects/mimic-lite/cfg/task/tracking-act-0003-l0.yaml) |
| ACT-0004 | `L0_RespectHolle` | [tracking-act-0004-respect-l0](../../projects/mimic-lite/cfg/task/tracking-act-0004-respect-l0.yaml) |
| ACT-0004 | `L0_standup_fromsquatting` | [tracking-act-0004-standup-l0](../../projects/mimic-lite/cfg/task/tracking-act-0004-standup-l0.yaml) |
| ACT-0010 | `L0_jump_holle` | [tracking-act-0010-l0](../../projects/mimic-lite/cfg/task/tracking-act-0010-l0.yaml) |
| ACT-0015 | `L0_BowHolle` | [tracking-act-0015-l0](../../projects/mimic-lite/cfg/task/tracking-act-0015-l0.yaml) |
| ACT-0023 | `L0_holle_excited` | [tracking-act-0023-l0](../../projects/mimic-lite/cfg/task/tracking-act-0023-l0.yaml) |

选择任务时不带 `.yaml` 后缀。例如 `task=tracking-act-0002-l0`。其内部日志名称为 `L0V2TrackACT0002`，不是文件名。实验目录另行使用日期和编号，例如 `20261012_ACT-0002_finetune`。

## 配置继承与语义

```text
tracking-base.yaml
  └─ tracking-base-l0.yaml                  L0 机器人、观测、奖励与控制接口
       └─ tracking-motion-l0.yaml           全身 motion、随机起点、无失败回绕
            └─ tracking-act-0002-l0.yaml    ACT-0002 路径和单文件白名单
```

[tracking-motion-l0.yaml](../../projects/mimic-lite/cfg/task/tracking-motion-l0.yaml) 是共用父任务，不单独选择它训练。它用 `override motion: l0/single_motion` 替换继承的 G1 motion 配置为 [l0/single_motion.yaml](../../projects/mimic-lite/cfg/task/motion/l0/single_motion.yaml)，然后由叶任务填写唯一数据源，避免 G1/历史动作被合并进新训练集。

在 `# @package task` 的任务文件内，使用相对组名 `motion`，与父任务 `motion: g1/lafan` 的默认项匹配。原先的 `override /task/motion` 会被解析为 `task/motion@task.task.motion`，导致七个动作共用同一个合成错误。环境使用的 `l0/local_dataset.yaml` 保留原样；它包含通用数据源，不能作为逐动作任务的空配置，否则会与叶任务的数据合并。

保留基础 L0 的观测、21 关节、action scale、PD、延迟、平滑、物理步长、奖励与终止配置。明确变化是：`use_motion_upper_body=true`、`upper_motion_probability=1.0`，让上肢和颈部也跟随记录动作；训练从随机帧开始，`rewind_prob=0.0`，不再按之前失败回绕。基础 Stage-I 的随机上肢语义保持不变。

任务只定义环境与动作，不能指定源模型的网络架构。微调使用[准备脚本](../../projects/mimic-lite/scripts/prepare_l0_motion_finetune.py)读取源 `.pt` 配置，并合入任务的动作选择和模式；它保留源模型观测、网络、控制设置及其余奖励/终止，关闭旧 PACE/STAR、镜像和标签依赖功能。因此 `task_resolved.yaml` 是基础任务继承结果，实际训练的 `finetune.yaml` 则保留源 checkpoint 的接口；两者不应被当成完全相同的环境配方。不能仅运行默认 PPO 加 `checkpoint_path=...` 就认为架构兼容。

## 已有 NPZ 如何被训练加载

每个 `dataset/ACT-*/manifest.json` 将当前目录声明为训练数据集。`motions_subdir: "."` 表示读取目录内的 NPZ，无需再建 `motions/` 或复制动作文件；BVH 不参与训练加载。Task 的 `filenames` 白名单只选择对应的单个 NPZ，尤其防止 ACT-0004 的两个动作混采。

manifest 使用 0.02 秒 timestep、28 维 qpos（7 维根姿态加 21 关节）和资产中的 canonical 关节顺序；MJCF 使用相对于动作目录的本地路径。元数据按用户提供的“正确转换后的 50 fps L0 NPZ”约定撰写，本次未运行 NPZ 检查。将来执行准备脚本时会检查 qpos、帧率、关节字段（存在时）、有限值和根四元数，并拒绝格式不符的数据。

任务路径使用 `${oc.env:L0_DATASET_ROOT}`，运行前设置绝对路径：

```bash
export L0_DATASET_ROOT=/home/luvbot/SC/l0_mimic-lite/dataset
```

搬迁仓库后设置新路径即可，manifest 的模型相对路径仍有效。不使用依赖当前 Hydra 工作目录的相对数据路径。

ACT-0010 只提供基础全身跟踪任务，不声称已经适配起跳、飞行与着地质量。它不要求人工接触标签，也未启用历史 Stage 3 的飞行奖励/采样。需要该配方时应补充经验证的接触标签，单独做飞行阶段评价，而不是给所有帧填“双脚接触”。

## 切换到其他动作

按照[ACT-0002 完整流程](pretrained-finetune.md)准备环境和路径，把 `TASK` 换成表中的另一个名称，并为该动作创建新的 `EXP`：

```bash
export TASK=tracking-act-0015-l0
export EXP="$ROOT/projects/mimic-lite/experiments/$(date +%Y%m%d)_ACT-0015_finetune"
python projects/mimic-lite/scripts/prepare_l0_motion_finetune.py \
  --task "$TASK" --checkpoint "$BASE_PT" \
  --dataset-root "$ROOT/dataset" --output-dir "$EXP"
```

ACT-0004 两条动作使用不同实验名，如 `ACT-0004_respect_finetune` 和 `ACT-0004_standup_finetune`。每个动作都独立从同一基础模型初始化，除非有意设计连续微调；不要自动用上一动作的 checkpoint 替换基础模型。

[CPU 配置检查](../../projects/mimic-lite/tests/test_l0_local_motion_tasks.py)已在 `active_adaption` 环境通过，覆盖七个任务的继承接口、单文件选择、manifest 和关节顺序，并确认不依赖通用的 `L0_TRAIN_DATASET` 变量。尚未运行模型准备、GPU smoke 或训练；正式使用前仍需完成后续检查。
