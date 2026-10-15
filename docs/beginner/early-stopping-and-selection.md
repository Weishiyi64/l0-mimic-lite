# 可选早停、模型择优与冒烟检查

对应 `projects/mimic-lite/scripts/train.py` 的普通 PPO、L0 V2 单阶段训练。两个开关默认都是 `false`；旧配置没有 `training_control` 节点时也保持关闭。支持范围由本次 Task 的真实训练动作决定，适用于已有 ACT Task 以及采用相同 L0 跟踪接口的多动作 Task。多阶段算法配方会显式拒绝启用，避免混用阶段间的验证状态。PPO-ROA 先通过现有转换入口转普通 PPO 再微调；off-policy 训练入口尚未接入此功能。

本文实现参考本机 `~/SC/L0_MimicLite_ACT0002_早停条件方案.md`。阈值是可配置的工程起点，需针对动作质量校准。2026-10-14 的审阅、批量工作流和检查命令见[批量训练、绘图与验证](batch-training-validation.md)。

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
  --total-iters 500 --num-envs 4096 --capacity-num-envs 4096 \
  --early-stop true --select-best true --gpu 0
```

以上只演示通用开关；保留原调度时，500 次预算内可择优或因异常退化停止，但无法触发平台期停止。针对已诊断的 ACT-0002 后期退化，使用第 8 节的专用配方。优先级仍为 CLI > 环境变量 > 脚本默认值。`EARLY_STOP`、`SELECT_BEST` 默认 `false`；切换实验前清除遗留环境变量或明确传两个 `false`。自定义 YAML 参数文件使用绝对路径传给 `--control-config`，该文件只覆盖 `training_control`，不能用它设置 `algo.policy_lr` / `algo.critic_lr` 或任务奖励调度；启用开关以 CLI / 环境变量为准。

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

候选必须在每个动作上满足完成率 ≥98%、异常率 ≤2%，并且双手/头部误差相对此前最佳有效模型不退化超过 5%，才能更新 best。触及单动作异常退化门槛的候选也不替换 best，防止更新参照后掩盖连续退化。没有此前有效模型时，端点约束与初始基线比较。通过这些条件且核心评分严格下降才更新 best。

平台期和模型择优使用独立的候选资格与参照。择优比较此前有效 best，并检查全部质量约束；平台期只要求每个动作满足完成/安全条件，核心评分相对独立进展锚点改善超过 `min_rel_improvement`（默认 1%）就更新锚点并清零停滞计数。即使候选因手/头门槛或某个动作相对 best 的评分回撤被拒绝选优，它仍可提供核心指标继续学习的证据。平台期只需保存进展分数，不额外复制一套 checkpoint；该状态随训练 checkpoint 保存。

多次小改善可累计；资格开放前也更新进展锚点。比较对象是历史实质进展，不是上一轮或滑动窗口中的较差模型，因此从低谷反弹到旧水平不会重置 patience。候选始终不合格且核心误差后来真正停滞时，仍可触发 plateau，latest 保留此前有效 best。`endpoint_ok` 和 `meaningful_improvement` 记录在评测历史及 TensorBoard，避免把选优拒绝误读为没有学习进展。核心分数改善不能证明每个关节都改善，最终仍须检查逐动作、逐关节与端点证据。

`target_met` 还要求每个动作的四项误差分别不超过下表。完成、安全、端点条件按动作检查，不以全部动作均值代替。

`training_control.stop_on_target=false` 只关闭 `target_met` 停止分支，仍记录是否达标和连续达标次数，保留平台、严重回撤与非有限停止。默认 `true` 保持旧配方行为；探索性续训配方显式关闭，不能用“已达工程目标”代替验证后续学习能力。

`training_control.stop_on_score_regression=false` 关闭评分回撤的独立停止分支，仍保留该回撤对 best 候选的拒绝条件，以及平台期、异常终止和非有限停止。默认或缺少此参数时为 `true`，保留旧配置的评分回撤停止行为。无需把回撤容忍度改到 100%，也不需要在确认平台期后再打开评分回撤停止：确认平台期本身即可停止。`score_regressed`、`abnormal_regressed` 分别记录在 history；TensorBoard 对应 `selection/score_regressed`、`early_stop/abnormal_regressed`，能区分“误差回撤但继续观察”和“异常终止保护”。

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
| `target_met` | `stop_on_target=true`，已有资格，连续 3 次全部目标达标，且连续 3 次没有 ≥1% 的核心进展 |
| `plateau` | 已有资格，连续 5 次无满足完成/安全要求的核心进展；端点拒绝本身不等于停滞，停止也不代表质量达标 |
| `validation_regression` | 任意动作异常率 >10%，或在 `stop_on_score_regression=true` 时物理分数比此前最佳退化 >25%，连续 2 次；不等待课程成熟 |
| `nonfinite` | 动作、参数、梯度、核心损失或评测物理指标出现 NaN/Inf；返回错误，保留已有有限状态 |
| `evaluation_error` | 评测失败、超时或输入不兼容；返回错误，查看独立评测日志 |
| `training_error` | 训练步骤发生异常；返回错误，保留此前有限 checkpoint |
| `time_budget` | `max_train_seconds>0` 时达到时长预算，在优化更新边界退出；不再启动下一次独立评测 |
| `budget_exhausted` | 用完本次 `total_iters` 追加更新预算 |

现有 PPO 的 KL minibatch 早停保持原义，与整个训练任务停止无关。

## 4 覆盖参数

默认参数源为 `projects/mimic-lite/cfg/train.yaml` 中的 `training_control`。可创建自己的文件，如 `$ROOT/docs/beginner/my-control.yaml`（下方只是内容示例，不会自动创建或启用）：

```yaml
training_control:
  stop_on_target: true
  stop_on_score_regression: true
  max_train_seconds: 0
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

该命令无需读取控制状态或传额外标志。它验证 latest 指向的实际模型，生成相同格式的评价、录像、ONNX 和 bundle。单次与批量验证均支持 `--checkpoint latest|best|last`；不传保持原行为。单次显式指定此参数与 `--tuned-pt` 互斥，并覆盖环境变量 `TUNED_PT`；best/last 缺失时不会退回 latest。完整示例见[单次验证](pretrained-finetune.md#使用示例)与[批量验证](batch-training-validation.md#4-批量验证复用和部分失败)。MuJoCo 原生窗口交互参数继续见[微调指南第 10.1 节](pretrained-finetune.md#101-mujoco-原生窗口交互式-sim2sim)。若要额外验证末尾状态，可传 `--checkpoint last` 或原有 `--tuned-pt "$EXP/train/checkpoint_last.pt"`，不必替换 latest 文件。

接续最后训练状态时，按微调指南第 13 节提取配置，但把 `RESUME_PT` 设为源实验的 `train/checkpoint_last.pt`，用新目录并显式重新开启需要的控制选项。选 latest/best 是从较早择优状态续训，不等同于接续末尾状态。

启用控制且 `checkpoint_load_mode=resume` 时恢复新增 PT 的累计进度和课程尺度、课程窗口。动作清单、哈希、Task、算法及控制参数指纹一致时继续使用原基线、最佳记录和 patience；变化时重新建立评测基线与判定记录。匹配续训还需保留旧 best 实际文件；丢失时显式报错，不能用 last 冒充旧 best。旧 PT 没有附加状态时重新建基线。关闭控制或使用 transfer 不恢复新增课程状态，沿用原语义。不恢复完整仿真、rollout 或 RNG，因此不承诺逐步复现中断前轨迹。

## 6 手动冒烟脚本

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

回归用例覆盖完整动作选择、每动作安全门槛、评分与 patience、手/头退化、调度资格、首个 episode 终止与短时长进度、课程恢复和标准 checkpoint 链接。CPU 用例不启动仿真或 GL。审阅新增了批量参数传递、来源失效、历史 best 恢复和实际绘图检查；生产动作质量仍须单独验收。

## 7 1500 次预算、加载和恢复说明

保留原有效奖励调度时，1500 次更新小于最早的平台期资格点 3700，因此不会发生 `target_met` / `plateau` 早停；择优、非有限检查和异常退化停止仍执行。训练器会打印预算无法覆盖资格的提示，不自动修改奖励或降低成熟条件。可以增加预算，或在验证奖励项确实不激活后另建明确冻结调度的独立配方；不能仅调低 `min_iters` 来绕过原奖励调度。

启用控制后，在基线保存前逐项核对实际加载的 actor、critic、归一化及已存在的 GAE/value_norm 状态，避免 loader 的 warning 被当成成功加载。单次验证也显式开启严格加载。普通旧训练入口没有开启控制或 `strict_checkpoint_loading` 时保留原加载语义。

独立评测期间训练环境仍占显存。评测/启用控制的加载使用 CPU 暂存 checkpoint，避免把不需要的优化器张量额外加载到 GPU。`training_control.eval_min_free_gpu_mb` 默认 4096，评测前释放空闲 Torch 缓存并检查可用显存；不足时报 `evaluation_error`，保留有限状态。可减少训练环境、评测环境或显式调整此门槛。报告每种子的 `gpu_peak_allocated_mb` 仅覆盖 Torch 分配，不代表 MuJoCo/Warp/驱动的总峰值。

新 best 实体文件使用 `checkpoint_best_<累计更新数>.pt`，公开入口仍为 `checkpoint_best.pt`。每个评测快照保存本次判定后的计数，并记录对应 best 的独立路径、文件名和 SHA256；不会指向后来覆盖的版本。恢复 last/历史快照时需保留其关联 best；目录搬迁后可从同目录 best 文件恢复。旧版本可变 best 若已被覆盖且迭代不符会明确报错，需要选择仍成套保留的快照或从 best 自身续训，不会默默采用后来的模型。

`status.json` 增加 `start_iteration`、`configured_budget`、`actual_updates`、`last_iteration`，分别区分续训起点、本次预算、本次实际更新数和最后有限模型的更新数。`actual_iteration` 是累计进度，非有限停止时可能大于最后有限模型的迭代数。

匹配指纹还包含评分/观测评测实现、普通 PPO、机器人资产、dataset manifest 和其 MJCF 的哈希，避免同配置下模型或评测定义改变后复用旧分数。旧版指纹在升级后会重新建立基线。分布构造或优化器在返回动作/损失前抛出的异常，也会保留已保存有限状态；非有限数值记为 `nonfinite`，其他训练异常记为 `training_error`，返回错误供批量流程记录失败。

## 8 ACT-0002 后期退化后的保守微调配方

### 8.1 依据与适用范围

本节针对 `batch_20261013_222313_3534567/tracking-act-0002-l0` 的同一份 `L0_hello1.npz`。历史日志在约 500 次后开始恶化；同 seed、64 环境的完整首 episode 复评中，PT-500 / PT-1000 / PT-1500 的下肢平均关节误差为 2.01° / 3.27° / 6.95°，PT-500 到 PT-1500 的总奖励也下降。记录与图表在 `projects/mimic-lite/experiments/20261014_ACT0002_ppo_diagnosis/`（本地产物，不随 Git 分发）。因此采用 PT-500 作为已知较好起点，最多追加 300 次更新；不从已退化的 latest 继续长训。

这是**从 PT-500 加载权重、重新建立优化器的 transfer 微调**。Actor、Critic 和观测归一化沿用该模型；不恢复其优化器动量、旧学习率和旧更新计数。新实验的第 0 次对应初始化的 PT-500，`total_iters=300` 是最多再训练 300 次，不是训练到原实验编号 300。若使用 resume，优化器恢复可能覆盖新学习率，本节命令不能直接改成 resume。

| 参数 | 本配方 | 选择理由 |
| --- | --- | --- |
| `algo.policy_lr` / `adaptive_lr_max` | `5e-6` / `5e-6` | 原 Actor 很快从 `1e-5` 升到 `3e-5` 并长期保持；同时降低初值与上限，避免重新升回旧值 |
| `algo.adaptive_lr_min` | `1e-6` | 保留高 KL 时进一步降学习率的空间 |
| `algo.critic_lr` | `1e-4` | 原值 `3e-4`；保守降低价值网络更新幅度，日志没有证明 critic 数值发散 |
| `total_iters` / `task.num_envs` | `300` / `4096` | 上限约 2949 万环境步；`train_every=24`，预算按优化更新计 |
| `eval_every_iters` / `min_iters` | `25` / `100` | 从初始化即择优；第 100 次起具备平台期判定资格 |
| `patience_evals` / `min_rel_improvement` | `4` / `0.005` | 连续 4 次没有相对改善至少 0.5% 则平台期停止 |
| `target_consecutive_evals` | `3` | 连续 3 次全部达标且无有效改善时停止；达标也不会立即停 |
| `emergency.relative_score_regression` / `consecutive_evals` | `0.10` / `2` | 任意动作评分比此前 best 恶化 >10%，连续两次便停止，且该候选不替换 best |

PPO clip、KL、熵系数、网络、物理随机化、上下肢 motion 参考、训练跟踪奖励权重均沿用原模型。唯一奖励调度调整是把 `single_support_com` / `swing_foot_contact` 分别固定为原调度第 500 次节点的 `1.0` / `4.0`，并清空这两个调度。原 1500 次日志中这两项全程为零，参考动作全程双支撑；本动作上冻结它们不改变已观察到的奖励贡献，并使 `last_reward_change=0`。默认控制器只检查调度配置，不会根据奖励日志自动判断“不激活”；不冻结时，哪怕把 `min_iters` 改成 100，仍要等到 3700。**此处理不能照搬到存在摆腿或单支撑的其他动作。**

择优评分改为身体位置 / 全关节 MAE / 身体姿态 / 根位置 = `0.2 / 0.4 / 0.3 / 0.1`，误差目标改为 `0.010 m / 0.040 rad / 0.070 rad / 0.040 m`。增加关节和姿态的评分占比，不修改 PPO 训练奖励。保留完成率 ≥98%、异常率 ≤2%、手/头相对此前 best 退化不超过 5% 的约束。当前实现只支持这四个评分字段，`joint_pos_mae_rad` 是 **21 关节平均**，不能添加未实现的 `lower_joint_mae` 或最差关节门槛来冒充下肢硬保护；最终仍需单独检查腿部和逐关节误差。

### 8.2 准备可直接运行的配置

以下 Bash 代码按顺序在同一终端执行。默认新目录拒绝复用；重复实验时更换 `EXP`。`--control-config` 不支持算法学习率，所以在 CPU 准备完成后显式修改两份 YAML，再用 `train.py` 启动。

```bash
cd /home/luvbot/SC/l0_mimic-lite
source /home/luvbot/miniconda3/etc/profile.d/conda.sh
conda activate active_adaption
export PYTHONPATH="$PWD/projects/mimic-lite:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 MIMIC_LITE_LOCAL_ASSETS_ONLY=1
export CUDA_VISIBLE_DEVICES=0 MUJOCO_GL=egl
export L0_DATASET_ROOT="$PWD/dataset"
export EXP="$PWD/projects/mimic-lite/experiments/$(date +%Y%m%d)_ACT0002_pt500_lr_control_1500epoch"
SOURCE_EXP="$PWD/projects/mimic-lite/experiments/batch_20261013_222313_3534567/tracking-act-0002-l0"

mapfile -t INIT_MATCHES < <(
  compgen -G "$SOURCE_EXP/train/wandb/offline*/files/checkpoint_500.pt"
)
[[ ${#INIT_MATCHES[@]} -eq 1 ]] || { echo 'PT-500 必须唯一匹配'; exit 1; }
export INIT_PT="${INIT_MATCHES[0]}"
[[ ! -e "$EXP" ]] || { echo "请更换已有目录 EXP=$EXP"; exit 1; }

python projects/mimic-lite/scripts/prepare_l0_motion_finetune.py \
  --task tracking-act-0002-l0 --checkpoint "$INIT_PT" \
  --dataset-root "$L0_DATASET_ROOT" --output-dir "$EXP" \
  --num-envs 4096 --total-iters 4000

python - <<'PY'
import os
from pathlib import Path
from omegaconf import OmegaConf

folder = Path(os.environ['EXP']) / 'configs'
overrides = OmegaConf.create({
    'seed': 42,
    'checkpoint_interval': 100,
    'upload_interval': 100,
    'algo': {
        'policy_lr': 5e-6, 'critic_lr': 1e-4,
        'adaptive_lr_min': 1e-6, 'adaptive_lr_max': 5e-6,
    },
    'task': {
        'reward_weight_schedule': [],
        'reward': {'loco': {
            'single_support_com': {'weight': 1.0},
            'swing_foot_contact': {'weight': 4.0},
        }},
    },
    'training_control': {
        'early_stop': False, 'select_best': False,
        'eval_every_iters': 100, 'eval_num_envs': 1024,
        'eval_seeds': [42, 123, 2026],
        'min_iters': 1500, 'patience_evals': 5,
        'target_consecutive_evals': 3, 'min_rel_improvement': 0.005,
        'completion_rate_min': 0.98, 'abnormal_termination_rate_max': 0.02,
        'endpoint_regression_max': 0.05,
        'score_weights': {
            'body_pos_mean_m': 0.2, 'joint_pos_mae_rad': 0.4,
            'body_ori_mean_rad': 0.3, 'root_pos_mean_m': 0.1,
        },
        'thresholds': {
            'body_pos_mean_m': 0.010, 'joint_pos_mae_rad': 0.040,
            'body_ori_mean_rad': 0.070, 'root_pos_mean_m': 0.040,
        },
        'motion_thresholds': {},
        'emergency': {
            'abnormal_termination_rate': 0.10,
            'relative_score_regression': 0.10, 'consecutive_evals': 2,
        },
    },
})
for name in ('finetune', 'evaluation'):
    cfg = OmegaConf.merge(OmegaConf.load(folder / f'{name}.yaml'), overrides)
    assert cfg.task.command.use_motion_upper_body
    assert cfg.task.command.upper_motion_probability == 1.0
    assert not cfg.algo.pace_enabled and not cfg.algo.star_enabled
    OmegaConf.save(cfg, folder / f'{name}.yaml')
    print(name, 'actor_lr=', cfg.algo.policy_lr, 'critic_lr=', cfg.algo.critic_lr,
          'actor_lr_max=', cfg.algo.adaptive_lr_max)
PY

mkdir -p "$EXP/records"
python projects/mimic-lite/scripts/train.py \
  --config-path "$EXP/configs" --config-name finetune --cfg job --resolve \
  > "$EXP/records/finetune_resolved.yaml"
```

核对 `finetune_resolved.yaml`：`checkpoint_path` 是指定 PT-500、`checkpoint_load_mode=transfer`、任务是 ACT-0002、`backend=mjlab`、`total_iters=300`，两个控制开关在准备阶段仍为 false。`algo.lr` 可能保留旧值，但 PPO 在显式设置 `policy_lr` / `critic_lr` 时分别使用后两者；实际启动后再核对 `actor/lr`、`critic/lr` 日志。

### 8.3 检查与正式训练

每次启动前检查所选物理 GPU；下面只支持单张卡。容量检查同时启用真实的 64 环境、三种子独立评测，验证训练与评测共存时仍有默认 4096 MiB 显存余量。

```bash
set -o pipefail
check_gpu() {
  nvidia-smi || return 1
  local gpu_uuid jobs
  gpu_uuid=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=uuid --format=csv,noheader) || return 1
  jobs=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader) || return 1
  [[ "$gpu_uuid" == GPU-* && "$gpu_uuid" != *$'\n'* ]] || return 1
  [[ "$jobs" != *"$gpu_uuid"* ]] || { echo 'GPU 存在计算任务，请等待空闲'; return 1; }
}

# 标准 smoke：16 环境、2 次更新。
check_gpu && python projects/mimic-lite/scripts/train.py \
  --config-path "$EXP/configs" --config-name finetune \
  task.num_envs=16 total_iters=2 checkpoint_interval=2 upload_interval=2 \
  training_control.early_stop=false training_control.select_best=false \
  wandb.mode=disabled hydra.run.dir="$EXP/smoke" \
  2>&1 | tee "$EXP/records/smoke.log"

# 正式规模容量检查：初始化评测 + 两次更新 + 末尾评测。
check_gpu && python projects/mimic-lite/scripts/train.py \
  --config-path "$EXP/configs" --config-name finetune \
  task.num_envs=4096 total_iters=2 checkpoint_interval=2 upload_interval=2 \
  training_control.early_stop=true training_control.select_best=true \
  wandb.mode=disabled hydra.run.dir="$EXP/capacity" \
  2>&1 | tee "$EXP/records/capacity.log"
```

两次检查均须成功，按微调指南第 5 节确认 checkpoint 有限，并查看 `capacity/training_control/status.json`、基线和末尾 `report.json`。容量检查只有 2 次更新，因此提示无法达到 `min_iters=100` 是预期行为；它检查实际加载、rollout、优化、评测与 best/last/latest 保存，不验证平台期触发或生产动作质量。失败时先处理日志中的原因，再运行下面的正式命令；正式训练始终从原 PT-500 初始化。

```bash
check_gpu && python projects/mimic-lite/scripts/train.py \
  --config-path "$EXP/configs" --config-name finetune \
  training_control.early_stop=true training_control.select_best=true \
  wandb.mode=offline hydra.run.dir="$EXP/train" \
  2>&1 | tee "$EXP/records/train.log"
```

`reward_ready_iteration` 应为 0，`earliest_static_iteration` 应为 100。初始化基线本身通过有效性检查时也会保存为 best；若没有更好的有效模型，训练结束选择第 0 次是正确结果，不应强行接受较晚 checkpoint。`plateau` 只说明停止改善，`budget_exhausted` 只说明预算用完，都不等价于质量达标。`validation_regression` 时应使用 best 复验，而不是继续训练 last。

### 8.4 最终验证与适用边界

```bash
bash projects/mimic-lite/scripts/validate_pretrained_finetune.sh \
  --exp "$EXP" --gpu "$CUDA_VISIBLE_DEVICES" --seed 42
```

默认 `base_*` 是本次初始化 PT-500，`tuned_*` 是择优后的 latest。记录实际停止更新数、best 更新数、`reason`、`target_met`，并查看下肢跟踪、右髋 yaw / pitch、右膝、手/头及 sim2sim 视频。择优 score 的归一化基线是 PT-500，因此不能直接与从原基础模型初始化的另一实验 score 比数值，应比较物理误差。

2026-10-14 已按本节命令完成 29 项训练控制 CPU 测试、16 环境 × 2 次更新 smoke，以及 4096 环境 × 2 次更新容量检查；容量检查包含初始化和末尾的 64 环境、三种子真实评测。两个阶段实际日志均为 Actor `5e-6`、Critic `1e-4`，保存模型张量均有限，`reward_ready_iteration=0`、`earliest_static_iteration=100`，best/last/latest 保存正常。记录位于 `projects/mimic-lite/experiments/20261014_ACT0002_pt500_lr_control/records/`，该目录的 `configs/` 已准备好，正式 `train/` 尚未启动。W&B disabled 检查的 checkpoint 实体可能位于 `/tmp/wandb/`，长期留存前应复制实际文件；正式训练使用 offline。

这些学习率、预算和门槛是根据已测退化提出的保守起点，完整 300 次配方的收益需由正式训练与部署验收确认。若当前动作内容、参考接触相位、训练环境数或初始化模型改变，重新校准；尤其不能靠放宽手/头门槛或只看完成率来宣布下肢已恢复。

## 9 ACT-0002：从恢复批次 latest 做 transfer，验证自适应学习率

配置文件为 [`l0_act0002_adaptive_continue.yaml`](../../projects/mimic-lite/cfg/recipes/l0_act0002_adaptive_continue.yaml)。它通过 Hydra 继承已提交的 [`l0_act0002_recovery_source.yaml`](../../projects/mimic-lite/cfg/recipes/l0_act0002_recovery_source.yaml)，该文件冻结了恢复批次 ACT0002 的完整配置，并以 `L0_REPO_ROOT` 参数化原本机路径。干净克隆不再需要历史 `train/cfg.yaml`。初始化仍默认使用恢复批次的 `train/checkpoint_latest.pt`，必须另行提供这个外部模型或用 `checkpoint_path=/absolute/path/model.pt` 覆盖。2026-10-15 核对时 latest 指向 `checkpoint_best_900.pt`，不是最后的 1200 次模型。完整任务配置（奖励、单动作选择、观测、网络和执行器）与源实验保持相同，不另外传 `task/motion=l0/filtered_v1`。启动时记录 latest 的真实路径与哈希，避免以后链接改变后混淆来源。

| 参数 | 本次设置 |
| --- | --- |
| 加载方式 | `transfer`，加载 actor/critic 和归一化状态；优化器、训练及早停计数重新初始化 |
| Actor 初始 LR / 范围 | `5e-6` / `[1e-6, 1e-5]` |
| Critic LR | `1e-4` |
| `desired_kl` / KL 小批次早停倍数 | `1.5e-3` / `2.0` |
| 环境数 / 本次训练预算 | 4096 / 最多 3500 次；新实验从 0 计数 |
| `stop_on_target` | `false`，保留目标达标日志 |
| 评测 | 每 50 次，64 环境，种子 `[42,123,2026]` |
| 平台资格 / patience | 新实验 `min_iters=1200` / 12 次评测 |
| 有意义改善 | 相对核心进展锚点超过 0.5% |
| 端点选优门槛 | 沿用 5%；只影响选优与达标，不直接抹掉核心进展 |
| 评分回撤停止 | `stop_on_score_regression=false`；>10% 的候选仍不能替换 best |
| 异常终止保护 | 任意动作异常率 >10%，连续两次，全程有效 |

这是在已有动作模型上开始一个新的 transfer 微调实验。新优化器使用配置中的 Actor `5e-6`、Critic `1e-4`，不恢复旧动量或旧学习率；训练迭代、PPO 更新数和早停计数从 0 开始。初始化时重新评测加载的 latest，建立本次归一化评分基线。3500 是预算上限，平台期或异常终止保护仍可提前结束，`target_met` 和单纯评分回撤不会结束训练。

从仓库根目录执行以下完整命令。先做两轮 smoke，再从源实验 latest 启动正式 transfer 训练；两阶段分别检查 GPU，无空闲卡就退出。每次更换新的输出目录。

```bash
cd /home/luvbot/SC/l0_mimic-lite
source /home/luvbot/miniconda3/etc/profile.d/conda.sh
conda activate active_adaption
set -euo pipefail
export L0_REPO_ROOT="$PWD"
export L0_CONTINUE_EXP="$PWD/projects/mimic-lite/experiments/$(date +%Y%m%d_%H%M%S)_ACT0002_adaptive_transfer"
export PYTHONPATH="$PWD/projects/mimic-lite:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 MIMIC_LITE_LOCAL_ASSETS_ONLY=1
export CUDA_VISIBLE_DEVICES=0 MUJOCO_GL=egl
[[ ! -e "$L0_CONTINUE_EXP" ]]
mkdir -p "$L0_CONTINUE_EXP/records"

check_gpu() {
  nvidia-smi || return 1
  local uuid jobs
  uuid=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=uuid --format=csv,noheader) || return 1
  jobs=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader) || return 1
  [[ "$uuid" == GPU-* && "$uuid" != *$'\n'* && "$jobs" != *"$uuid"* ]] || {
    echo '所选 GPU 无法确认空闲，停止启动' >&2
    return 1
  }
}
train=(python projects/mimic-lite/scripts/train.py
  --config-path ../cfg/recipes --config-name l0_act0002_adaptive_continue)

git rev-parse HEAD > "$L0_CONTINUE_EXP/records/source_commit.txt"
git status --short > "$L0_CONTINUE_EXP/records/source_status.txt"
git diff > "$L0_CONTINUE_EXP/records/source.patch"
cp projects/mimic-lite/cfg/recipes/l0_act0002_adaptive_continue.yaml "$L0_CONTINUE_EXP/records/recipe.yaml"
source_latest="$L0_REPO_ROOT/projects/mimic-lite/experiments/20261014_210122_batch_lower_recovery/tracking-act-0002-l0/train/checkpoint_latest.pt"
readlink -f "$source_latest" > "$L0_CONTINUE_EXP/records/initial_checkpoint.txt"
sha256sum "$(readlink -f "$source_latest")" > "$L0_CONTINUE_EXP/records/initial_checkpoint.sha256"
"${train[@]}" --cfg job --resolve > "$L0_CONTINUE_EXP/records/finetune_resolved.yaml"

check_gpu
"${train[@]}" task.num_envs=16 total_iters=2 checkpoint_interval=1 upload_interval=1 \
  wandb.mode=disabled training_control.eval_every_iters=1 \
  training_control.eval_num_envs=2 'training_control.eval_seeds=[42]' \
  hydra.run.dir="$L0_CONTINUE_EXP/smoke" \
  2>&1 | tee "$L0_CONTINUE_EXP/records/smoke.log"

check_gpu
"${train[@]}" 2>&1 | tee "$L0_CONTINUE_EXP/records/train.log"
```

smoke 的预期是 `start_iteration=0`、`actual_updates=2`、`actual_iteration=2`、`reason=budget_exhausted`，checkpoint 有限。它不证明正式训练稳定。正式运行输出在 `$L0_CONTINUE_EXP/train/`，选优后的 `checkpoint_latest.pt` 与可恢复的 `checkpoint_last.pt` 分别保留。

观察 `actor/kl_max`（实际驱动调节的最大小批次 KL）、`actor/kl`（小批次均值）、`actor/lr`（调节后供下一轮使用）、`actor/kl_early_stop` 和 `actor/minibatches_executed`。`[7.5e-4,3e-3]` 是最大 KL 的 LR 不调整区间，不是硬边界。以固定三种子评测的身体/根节点/全关节及手头误差、完成率和异常率检验收益；score 以本次初始化模型为新基线，不能直接与原实验 score 比较。若长期压在 LR 下限且频繁 KL 早停，或物理跟踪变差，即使没有 NaN 也不能判定参数可用。可用同一起点另跑上限仍为 `5e-6`、`desired_kl=0.01` 的对照，保持 transfer 加载方式和修复后的早停规则一致。

2026-10-15 已通过 37 项训练控制与 12 项 PPO 训练 CPU 回归，并将两个 ACT-0004 的既有评测历史回放至 650 次：保持原 5% 端点选优门槛时，不再因仍在改善的核心误差触发假平台。旧 resume 版本曾完成 16 环境、2 次更新 smoke（900→902），记录保留在本地 `projects/mimic-lite/experiments/20261015_ACT0002_adaptive_continue_smoke/records/verification.json`；该历史记录不能代替当前 transfer 配方的验证。

同日早先已验证 transfer 版本：配置解析确认 latest、3500 次预算和 `min_iters=1200`；实际加载后的 actor/critic、观测及价值归一化张量与源模型一致，Muon/AdamW 优化器状态为空，初始更新计数为 0、LR 为 `5e-6/1e-4`。16 环境 × 2 次更新 GPU smoke 从 0→2 正常完成，停止原因 `budget_exhausted`，保存的模型和优化器张量有限。历史记录位于 `projects/mimic-lite/experiments/20261015_ACT0002_adaptive_transfer_smoke/records/verification.json`。随后正式运行 `20261015_144811_ACT0002_adaptive_continue` 在 450 次因评分回撤退出，best 仍为初始化模型；当时评分回撤早停尚未关闭。新规则与复验边界见第 11 节。

## 10 ACT-0002：从 base checkpoint 开始，初始 LR 等于上限

[`l0_act0002_adaptive_from_base.yaml`](../../projects/mimic-lite/cfg/recipes/l0_act0002_adaptive_from_base.yaml) 与第 9 节的 latest 版本使用相同 ACT-0002 恢复任务、奖励和优化器参数范围。初始化模型、Actor 初始 LR、预算与最早平台判断迭代不同，当前实际配置如下。完整任务来源已随 `l0_act0002_recovery_source.yaml` 提交，仍须另行提供 ACT0002 数据与 base PT。

| 参数 | 从 latest 微调 | 从 base 微调 |
| --- | --- | --- |
| 初始化 | 恢复批次 ACT-0002 `train/checkpoint_latest.pt` | `checkpoints/base_o47xcbco/checkpoint_10000.pt` |
| 加载方式 | `transfer` | `transfer` |
| Actor 初始 LR | `5e-6` | `${algo.adaptive_lr_max}`，当前为 `1e-5` |
| Actor LR 范围 / Critic LR | `[1e-6,1e-5]` / `1e-4` | 相同 |
| KL 目标 / 小批次早停倍数 | `1.5e-3` / `2.0` | 相同 |
| 新实验预算 / 环境数 | 3500 次 / 4096 | 5000 次 / 4096 |
| 平台判断 | 从第 1200 次起，12 次评测，改善门槛 0.5% | 从第 2000 次起，其余相同 |
| 达标早停 | `stop_on_target=false` | 相同 |
| 评分回撤早停 | `stop_on_score_regression=false` | 相同 |

Actor 初值直接引用上限，修改 `algo.adaptive_lr_max` 时会同步改变初值；KL 过高仍可从第一轮开始降 LR，不强行维持高 LR。两份配方均从 0 开始新优化器和早停计数。学习率控制参数更新幅度，不是动作探索噪声；现有规则按 KL 上下调节，不保证随训练单调下降。沿用固定 `entropy_coef_start=entropy_coef_end=0.005` 和 `load_noise_scale=null`，继承各初始化模型的策略标准差。LR 下限非零不等于探索幅度有同样的下限，应同时观察 `actor/mean_std`、逐关节 `actor_std/*`、熵和真实跟踪误差。这次不额外修改熵目标或噪声。

以下命令包含配置留档、两轮 smoke 和正式启动。GPU 有计算任务就退出，待 GPU 空闲后再运行。正式训练始终从 base checkpoint 初始化，不使用 smoke 的输出。

```bash
cd /home/luvbot/SC/l0_mimic-lite
source /home/luvbot/miniconda3/etc/profile.d/conda.sh
conda activate active_adaption
set -euo pipefail
export L0_REPO_ROOT="$PWD"
export L0_BASE_EXP="$PWD/projects/mimic-lite/experiments/$(date +%Y%m%d_%H%M%S)_ACT0002_base_lrmax"
export PYTHONPATH="$PWD/projects/mimic-lite:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 MIMIC_LITE_LOCAL_ASSETS_ONLY=1
export CUDA_VISIBLE_DEVICES=0 MUJOCO_GL=egl

check_gpu() {
  nvidia-smi || return 1
  local uuid jobs
  uuid=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=uuid --format=csv,noheader) || return 1
  jobs=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader) || return 1
  [[ "$uuid" == GPU-* && "$uuid" != *$'\n'* && "$jobs" != *"$uuid"* ]] || {
    echo '所选 GPU 无法确认空闲，停止启动' >&2
    return 1
  }
}
check_gpu
[[ ! -e "$L0_BASE_EXP" ]]
mkdir -p "$L0_BASE_EXP/records"
train=(python projects/mimic-lite/scripts/train.py
  --config-path ../cfg/recipes --config-name l0_act0002_adaptive_from_base)
git rev-parse HEAD > "$L0_BASE_EXP/records/source_commit.txt"
git status --short > "$L0_BASE_EXP/records/source_status.txt"
git diff > "$L0_BASE_EXP/records/source.patch"
cp projects/mimic-lite/cfg/recipes/l0_act0002_adaptive_from_base.yaml "$L0_BASE_EXP/records/recipe.yaml"
sha256sum "$L0_REPO_ROOT/checkpoints/base_o47xcbco/checkpoint_10000.pt" > "$L0_BASE_EXP/records/initial_checkpoint.sha256"
"${train[@]}" --cfg job --resolve > "$L0_BASE_EXP/records/finetune_resolved.yaml"

check_gpu
"${train[@]}" task.num_envs=16 total_iters=2 checkpoint_interval=1 upload_interval=1 \
  wandb.mode=disabled training_control.eval_every_iters=1 \
  training_control.eval_num_envs=2 'training_control.eval_seeds=[42]' \
  hydra.run.dir="$L0_BASE_EXP/smoke" \
  2>&1 | tee "$L0_BASE_EXP/records/smoke.log"

check_gpu
"${train[@]}" 2>&1 | tee "$L0_BASE_EXP/records/train.log"
```

2026-10-15 早先完成了 CPU 配置解析、真实 base checkpoint 的模块形状/有限性及 transfer 状态过滤检查，并验证从 `lr_max` 开始时调节器的增减分支和上下限，历史记录位于 `projects/mimic-lite/experiments/20261015_ACT0002_base_lrmax_configcheck/verification.json`。随后正式运行 `20261015_151544_ACT0002_base_lrmax` 使用 5000 次预算、`min_iters=2000`，但在 1200 次触发评分回撤早停，best 为 1100 次。两份配方同时改变了初始化模型与初始 LR，不能把最终性能差异单独归因于初始 LR；若要隔离 LR 效果，应在同一 base checkpoint 上再对照 `algo.policy_lr=5e-6`。

## 11 允许回撤继续训练，以明确条件退出

两份 ACT-0002 配方现在明确使用：

```yaml
training_control:
  early_stop: true
  select_best: true
  stop_on_target: false
  stop_on_score_regression: false
  eval_every_iters: 50
  patience_evals: 12
  min_rel_improvement: 0.005
```

每次只做一份固定种子评测，同一报告分别用于严格择优和独立的平台期进展判断。不新增模型池或额外评测。普通跟踪回撤不能单独结束训练；异常率 >10% 连续两次、非有限值或评测错误仍停止。正常停止条件是预算耗尽，或成熟后连续 12 次评测没有超过历史进展锚点 0.5% 的改善。反复退步再恢复到旧水平不会重置计数；只有新的实质进展会重置。

base 配方保留当前 5000 次预算、`min_iters=2000`；latest 配方保留 3500 / 1200。若其他成熟条件已满足且之后完全没有有效进展，最早分别在 2550 / 1750 次触发平台期停止。12 次评测覆盖约 600 次更新的观察预算，首尾评测点间隔为 550 次。评分回撤阈值和端点阈值仍约束 best，不必为了延长训练放宽模型质量要求。

旧 base 运行在 1100、1150、1200 次的评分依次为 0.55399、0.63524、0.61565（越低越好），后两次相对 best 回撤约 14.67%、11.13%；完成率均为 100%，异常率均为 0%。1200 次已有部分恢复，但数据到此结束，不能断言之后必然恢复，也不能据此宣称收敛。分离平台期候选解决“无法入选 best 就被当作停滞”的耦合；关闭评分回撤独立停止才解决这次 1200 次退出。

检验这次假设，优先用第 10 节命令在新目录从同一 base 重跑，保持奖励、LR、环境数和种子不变。观察完整的固定评测误差曲线、完成率、异常率以及 best 是否继续改善；需要核对运动本身时，再对实际 best/last 做录像与逐关节轨迹检查。平台期表示当前规则下没有足够的新进展，持续劣化也可能被归为停滞；预算耗尽仅表示到了上限，两者均不证明运动质量合格或优化已经严格收敛。稳定而缓慢的持续改善可以一直训练到预算。

若改为从旧 `checkpoint_last.pt` 恢复，变更控制配置/实现会使控制指纹失配，重新建立评分基线与择优记录；不会自动继承旧 1100 次 best 的比较历史。旧实验与 best 应独立保留，不能混用两轮归一化 score。

2026-10-15 本次通过 43 项训练控制 CPU 测试、5 项验证模型选择测试；回放两次 ACT-0002 的既有评测历史，新规则不再在 450 / 1200 次因评分回撤停止，best 分别仍为 0 / 1100。16 环境、2 次更新、W&B disabled 的 GPU smoke 已完成初始化、rollout、优化、独立评测与保存，停止原因为 `budget_exhausted`。命令、真实评测、历史回放和 checkpoint 有限性检查留档在 `projects/mimic-lite/experiments/20261015_ACT0002_plateau_selection_check/records/`。尚未启动新的完整训练，因此没有 1200 次之后恢复或收敛的证据；此次未改部署接口，未重跑导出或 sim2sim。
