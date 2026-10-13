# 可选早停、模型择优与冒烟检查

对应 `projects/mimic-lite/scripts/train.py` 的普通 PPO、L0 V2 单阶段训练。两个开关默认都是 `false`；旧配置没有 `training_control` 节点时也保持关闭。支持范围由本次 Task 的真实训练动作决定，适用于已有 ACT Task 以及采用相同 L0 跟踪接口的多动作 Task。多阶段算法配方会显式拒绝启用，避免混用阶段间的验证状态。PPO-ROA 先通过现有转换入口转普通 PPO 再微调；off-policy 训练入口尚未接入此功能。

本文实现参考本机 `~/SC/L0_MimicLite_ACT0002_早停条件方案.md`。阈值是可配置的工程起点，需针对动作质量校准。本次按用户要求未执行测试；下面的命令是交付后的手动检查入口。

## 1 默认与明确启用

原有训练及 validate 命令继续使用。新微调准备脚本会把两个开关重置为关闭，即使源 PT 或参数覆盖文件保存了开启状态。训练 Bash 脚本只有正式训练阶段读取 `--early-stop` / `--select-best`，smoke 与容量检查始终关闭。

| early_stop | select_best | 正式训练结束方式与 latest |
| --- | --- | --- |
| false | false | 原训练预算与保存逻辑，latest 为末尾 PT，不生成控制模块产物 |
| false | true | 固定预算、周期择优，结束时 latest 指向最佳有效验证 PT |
| true | false | 可因达标、平台期或退化提前结束，latest 指向最后有限训练状态 |
| true | true | 可提前结束，latest 指向最佳有效验证 PT |

任意一个开关打开都会增加独立验证。开启后遇到 NaN/Inf 或独立评测失败会结束并报告错误，保留已有有限 checkpoint。

```bash
export ROOT="$PWD"
export EXP="$ROOT/projects/mimic-lite/experiments/$(date +%Y%m%d)_ACT0002_control"
bash projects/mimic-lite/scripts/train_pretrained_finetune.sh \
  --task tracking-act-0002-l0 --exp "$EXP" \
  --total-iters 6000 --num-envs 1024 --capacity-num-envs 1024 \
  --early-stop true --select-best true --gpu 0
```

优先级仍为 CLI > 环境变量 > 脚本默认值。`EARLY_STOP`、`SELECT_BEST` 默认 `false`；切换实验前清除遗留环境变量或明确传两个 `false`。自定义 YAML 参数文件使用绝对路径传给 `--control-config`，该文件只覆盖参数，启用开关以 CLI / 环境变量为准。

已有完整 Hydra 配置可以直接启动（先完成环境激活、项目注册、离线资产变量设置和 GPU 空闲检查，见微调指南）：

```bash
python projects/mimic-lite/scripts/train.py \
  --config-path "$EXP/configs" --config-name finetune \
  ++training_control.early_stop=true ++training_control.select_best=true \
  hydra.run.dir="$EXP/train"
```

`++` 兼容旧配置缺少该节点的情况。训练入口仅在明确开启时补齐控制参数默认值，不改已有 Task 的观测、动作、奖励或 hybrid 参考语义。

## 2 当前 Task 的全动作评测

从 `task.command.motion_cfgs` 展开本次参与训练的本地数据，复用 any4hdmi 的路径和文件选择逻辑。支持数据集根目录、子目录、NPZ 路径以及 `filenames` 和相对于数据集根目录的文本 `filenames_path`；每个文本行对应一个相对 NPZ 文件名，允许空行和 `#` 注释。重复动作去重，缺失文件直接报错。

当前要求动作与 50 Hz 策略同速、至少两帧，记录帧数与文件 SHA256。`training_control/panel.json` 固定动作清单，ID 格式为 `<数据集目录名>/<相对 NPZ 路径>`。不同数据集须有可区分的目录名。不加入当前 Task 未选择的动作，不因训练采样权重较小而省略某个动作。

现有 `train_pretrained_finetune.sh` 的准备和 validate 流程保持单动作约定。多动作 Task 通过完整 Hydra 配置启动 `train.py`，控制模块覆盖其中全部动作；多动作的最终批量导出、部署验收需使用原有相应入口，单动作 validate 的范围没有扩大。

训练初始化先评测一次作为基线；随后在优化更新完成后，每隔配置的更新次数评测，并在预算最后一次更新补评。每个片段和种子重新建立独立环境，确定性策略、从动作开始处执行完整首个 episode，使用相同物理随机化及完整随机上肢难度。评测在子进程中进行，训练暂停等待，不重置训练环境，也不消耗训练进程随机状态。会同时占用训练与评测环境的显存，`eval_num_envs` 可调小。

评测保留训练 reference 分区、观测、动作缩放、延迟、滤波与执行器参数；只固定评测采样、关闭自适应采样并把评测奖励调度冻结到最终值。随机种子在环境构造前设置，覆盖启动随机化；逐项核对实际加载的 actor 和观测归一化权重，加载跳过或不一致时拒绝评分。DDP 的评测与停止判定由主 rank 执行并向其他 rank 同步；该路径尚未实测。

首个 episode 的终止帧在自动 reset 前采集，后续 episode 不参与评分。每个环境先按实际步数计算均值，再汇总环境和种子。记录：

- 身体局部平均位置误差 `body_pos_mean_m`、根节点位置误差 `root_pos_mean_m`，单位 m。
- 关节平均绝对角误差 `joint_pos_mae_rad`、身体局部姿态角误差 `body_ori_mean_rad`，单位 rad。
- 双手末端位置、双手朝向、头部朝向物理误差，以及可用的脚接触数量。
- 严格完成率、异常终止率、未完成率、真实总帧数为分母的进度，以及所有终止原因，包括 `root_z_error`。

只有 `motion_timeout` 且没有同时触发其他原因才算正常完成。`root_pos_error` 即使配置成 timeout 也归入异常；短评测未演完动作不会显示完整完成率或满进度。完成率取各种子最小值，异常率取最大值，避免某个种子的失败被均值掩盖。

原有 `eval.py` 的 summary 和 validate 产物保持原逻辑；自动判定使用新增独立评测器的首 episode 物理指标，不直接读取原 summary 的 `success_rate` 或奖励 EMA。

## 3 评分与停止条件

每个动作的四项物理误差分别除以其初始化基线，再按默认权重 `0.4 / 0.3 / 0.2 / 0.1` 汇总，最后对全部动作等权平均。评分越小越好；分母下限为 `1e-6`，避免基线误差为零。训练 return、PPO loss 和 explained variance 不作为择优主分数。

候选必须在每个动作上满足完成率 ≥98%、异常率 ≤2%，并且双手/头部误差相对此前最佳有效模型不退化超过 5%，才能更新 best。触及单动作异常退化门槛的候选也不替换 best，防止更新参照后掩盖连续退化。没有此前有效模型时，端点约束与初始基线比较。核心评分严格下降就更新 best；“有效改善”则需相对最近有效改善锚点超过 1%，多次小改善可以累计达到这个标准。

`target_met` 还要求每个动作的四项误差分别不超过下表。完成、安全、端点条件按动作检查，不以全部动作均值代替。

| 目标指标 | 默认门槛 |
| --- | --- |
| 身体局部平均位置误差 | 0.015 m |
| 关节平均绝对角误差 | 0.065 rad |
| 身体局部姿态误差 | 0.085 rad |
| 根节点平均位置误差 | 0.060 m |

平台期判定资格必须同时满足：

1. 累计优化更新数 ≥ `min_iters`，默认 300。
2. 已启用奖励项的最后实际权重变化结束，再经过 `reward_settle_iters`，默认 200。`[[3500, 2], [10000, 2]]` 的末尾重复值不会把资格推迟到 10200；现有足部调度最早为 3700。没有实际调度变化时不加此等待。
3. 实际存在随机上肢参考时，原始课程 `position_scale ≥ .999` 且稳定 `random_curriculum_settle_iters`，默认 200。100% motion 上肢任务跳过此项。
4. 若启用 PACE/STAR，必须显式配置 `distribution_ready_iter`，在最后有效分布变化之后才启动平台期计数。不能推断未来自适应变化已经结束。

尚未具备平台期资格时仍评测和择优，patience 不累计。短预算保留原调度时可能只有择优而不会触发平台期早停。训练器不会自动删除奖励调度来促成早停。

| `status.json` 的 reason | 含义 |
| --- | --- |
| `target_met` | 已有资格，连续 3 次全部目标达标，且连续 3 次没有 ≥1% 的有效改善 |
| `plateau` | 已有资格，连续 5 次无有效改善；检查 `target_met` 字段，停滞不代表质量达标 |
| `validation_regression` | 任意动作异常率 >10% 或物理分数比此前最佳退化 >25%，连续 2 次；不等待课程成熟 |
| `nonfinite` | 动作、参数、梯度、核心损失或评测物理指标出现 NaN/Inf；返回错误，保留已有有限状态 |
| `evaluation_error` | 评测失败、超时或输入不兼容；返回错误，查看独立评测日志 |
| `budget_exhausted` | 用完本次 `total_iters` 追加更新预算 |

现有 PPO 的 KL minibatch 早停保持原义，与整个训练任务停止无关。

## 4 覆盖参数

默认参数源为 `projects/mimic-lite/cfg/train.yaml` 中的 `training_control`。可创建自己的文件，如 `$ROOT/docs/beginner/my-control.yaml`（下方只是内容示例，不会自动创建或启用）：

```yaml
training_control:
  eval_every_iters: 100
  eval_num_envs: 64
  eval_seeds: [42, 123, 2026]
  eval_timeout_s: 1800
  min_iters: 300
  reward_settle_iters: 200
  random_curriculum_settle_iters: 200
  patience_evals: 5
  target_consecutive_evals: 3
  min_rel_improvement: 0.01
  completion_rate_min: 0.98
  abnormal_termination_rate_max: 0.02
  endpoint_regression_max: 0.05
  thresholds:
    body_pos_mean_m: 0.015
    joint_pos_mae_rad: 0.065
    body_ori_mean_rad: 0.085
    root_pos_mean_m: 0.060
  # 按实际 panel.json 的 ID 配置，仅覆盖该动作的指定物理门槛。
  motion_thresholds:
    "ACT-0010/L0_jump_holle.npz":
      body_pos_mean_m: 0.025
      root_pos_mean_m: 0.080
```

此例是跳跃动作配置，应选对应 Task 或删除该动作条目；未知 ID 会报错。数值为演示值，尚未经动作验证。将文件通过 `--control-config "$ROOT/docs/beginner/my-control.yaml"` 传入，并明确开启所需功能。准备后的 `finetune.yaml` 开关仍为 false，正式训练实际开关记录在 `train/cfg.yaml` 和 PT 的 cfg 内。Hydra 直接启动时也可逐项覆盖，例如 `++training_control.eval_num_envs=16`。

## 5 产物、validate 与 resume

外层仍使用微调指南的目录结构，原入口不变。启用后仅在 `train/` 内增加：

```text
train/
├── checkpoint_latest.pt       # validate / 导出 / 部署的统一入口
├── checkpoint_best.pt         # 最优有效验证状态；无有效候选时不存在
├── checkpoint_last.pt         # 最后有限训练状态
└── training_control/
    ├── panel.json
    ├── evaluation_config.yaml
    ├── history.jsonl
    ├── status.json
    ├── baseline/              # 或匹配旧状态时的 resume/
    │   ├── evaluation.log
    │   └── report.json
    └── iteration_<累计更新数>/
        ├── evaluation.log
        └── report.json
```

latest 在运行结束时选择 best 或 last；无有效 best 时回退 last，`selected_kind` 明确记录。正常停止保存实际累计更新数对应的快照；非有限停止不把已损坏状态覆盖到 last。`actual_iteration` 表示停止时更新进度，非有限停止时 last 可能更早，以 checkpoint 内的迭代数为准。PT 仍含原 `policy`、`env`、`cfg`、优化器状态，启用时附加 `training_control` 元数据。应保留链接指向的 W&B 实际文件。

```bash
bash projects/mimic-lite/scripts/validate_pretrained_finetune.sh --exp "$EXP"
```

该命令无需读取控制状态或传额外标志。它验证 latest 指向的实际模型，生成相同格式的评价、录像、ONNX 和 bundle。MuJoCo 原生窗口交互参数继续见[微调指南第 10.1 节](pretrained-finetune.md#101-mujoco-原生窗口交互式-sim2sim)。若要额外验证末尾状态，直接指定 `--tuned-pt "$EXP/train/checkpoint_last.pt"`，不必替换 latest 文件。

接续最后训练状态时，按微调指南第 13 节提取配置，但把 `RESUME_PT` 设为源实验的 `train/checkpoint_last.pt`，用新目录并显式重新开启需要的控制选项。选 latest/best 是从较早择优状态续训，不等同于接续末尾状态。

启用控制且 `checkpoint_load_mode=resume` 时恢复新增 PT 的累计进度和课程尺度、课程窗口。动作清单、哈希、Task、算法及控制参数指纹一致时继续使用原基线、最佳记录和 patience；变化时重新建立评测基线与判定记录。匹配续训还需保留旧 best 实际文件；丢失时显式报错，不能用 last 冒充旧 best。旧 PT 没有附加状态时重新建基线。关闭控制或使用 transfer 不恢复新增课程状态，沿用原语义。不恢复完整仿真、rollout 或 RNG，因此不承诺逐步复现中断前轨迹。

## 6 手动冒烟脚本（本次未执行）

入口 `projects/mimic-lite/scripts/smoke_training_control.sh`。默认 16 个训练环境、2 次更新、W&B disabled，两个开关始终默认 false。默认运行检查旧末尾 checkpoint 和没有新增控制产物：

```bash
bash projects/mimic-lite/scripts/smoke_training_control.sh \
  --task tracking-act-0003-l0 --gpu 0
```

明确指定测试开关才检查启用路径。每条命令使用自动生成的独立实验目录，也可传新的绝对 `--exp`：

```bash
# CPU 回归 + 择优，无正常条件下的提前停止。
bash projects/mimic-lite/scripts/smoke_training_control.sh \
  --gpu 0 --cpu-tests --select-best true

# 只检查早停，latest 必须等于 last。
bash projects/mimic-lite/scripts/smoke_training_control.sh \
  --gpu 0 --early-stop true

# 联合路径，并额外执行未改动的 validate / 导出 / 打包 / sim2sim。
bash projects/mimic-lite/scripts/smoke_training_control.sh \
  --gpu 0 --early-stop true --select-best true --validate
```

启用路径使用明确的短测试配方：2 个评测环境、单个固定种子、每次更新评测、冻结奖励调度、放宽安全门槛并用单次 patience 触发平台期。该设置仅用于确认训练可以初始化、rollout、优化、提前结束并保存与链接；不能证明生产阈值有效或动作质量达标，不应复制到正式训练。

脚本会激活指定 Conda 环境、注册项目、保留三个离线变量，启动前检查 GPU 并拒绝已有计算任务。提供 `--base-pt`、`--dataset-root`、`--conda-sh`、`--conda-env`，基础 PT 和数据需另行准备。日志位于 `$EXP/records/`；有限 checkpoint、latest/best/last 关系及早停原因由脚本检查。`--validate` 是显式选择的额外完整验收。

仅运行 CPU 回归可在已激活并注册的环境中执行：

```bash
python -m unittest discover -s projects/mimic-lite/tests -p 'test_training_control*.py' -v
```

回归用例覆盖完整动作选择、每动作安全门槛、评分与 patience、手/头退化、调度资格、首个 episode 终止与短时长进度、课程恢复和标准 checkpoint 链接。没有启动仿真或 GL。此次未执行上述命令，运行结果与动作质量仍待后续实测。
