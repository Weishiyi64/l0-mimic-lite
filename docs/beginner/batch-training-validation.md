# 批量训练、TensorBoard 绘图与验证

对应 `devel-sc` 分支的普通 PPO/L0 通用工作流，继承私人维护仓库 `delvel-sc` 的实现。通用批量入口保留准备配置中的 Task、奖励、观测、执行器和优化配置；早停、择优均默认关闭。默认七个已有动作、4096 环境、1500 次更新，批量验证默认串行。另有显式修改奖励和预算的[专用恢复批次配方](pretrained-finetune.md#157-七任务共享总时间预算的专用配方)。脚本中的“训练完成”表示工作流完成并保存有限模型，不表示动作质量达标。完整入口参数见[命令行参考](cli-reference.md)。

## 1 环境与批量训练

Emotion 新批次使用独立的 [两批逐动作微调入口](emotion-batch-finetune.md)，每动作 5000 次、显式开启平台期早停和择优；不使用本页通用七任务入口的 1500 次默认值。批量验证兼容两类准备记录。

在仓库根目录执行，数据和基础 PT 由本机提供：

```bash
source /home/luvbot/miniconda3/etc/profile.d/conda.sh
conda activate active_adaption
export MIMIC_LITE_PYTHON="$(command -v python)"
export BATCH="$PWD/projects/mimic-lite/experiments/batch_$(date +%Y%m%d_%H%M%S)"

# 只打印选择和命令，仍默认关闭控制。
bash projects/mimic-lite/scripts/train_all_pretrained_finetune.sh \
  --batch-root "$BATCH" --gpu 0 --dry-run

# 原预算下开启择优，保留原奖励调度。
bash projects/mimic-lite/scripts/train_all_pretrained_finetune.sh \
  --batch-root "$BATCH" --gpu 0 --early-stop false --select-best true
```

`--num-envs` / `--total-iters` 可显式覆盖默认值；不会从终端遗留的同名环境变量继承这两个预算。`--early-stop` / `--select-best` 默认 false，也支持同名环境变量 `EARLY_STOP` / `SELECT_BEST`。CLI 优先。`--control-config` / `CONTROL_CONFIG` 传评测参数 YAML，文件内容见[早停指南](early-stopping-and-selection.md#4-覆盖参数)。内置 smoke 和容量检查继续关闭控制。

正式 4096 环境仍需独立确认容量；原集成脚本容量检查默认 256，不能证明 4096 可运行。可设置 `CAPACITY_NUM_ENVS=4096` 检查正式规模。启用独立评测还需要额外显存。

**1500 次预算的限制：** 原启用奖励项最后实际变化为 3500，再加 200 稳定更新，平台期/目标达标最早在累计 3700 次后判定。新微调 transfer 从 0 开始，因此 1500 内不会触发这两类早停；最优模型选择、NaN/Inf 和异常退化检查仍运行。控制器会打印资格超出预算的提示，不自动改奖励。

保留原调度并希望启用平台期早停时，可以增加预算，例如：

```bash
bash projects/mimic-lite/scripts/train_all_pretrained_finetune.sh \
  --batch-root "$BATCH" --gpu 0 --total-iters 6000 \
  --early-stop true --select-best true \
  --control-config /absolute/path/control.yaml
```

使用新目录运行不同配方。短配方必须先核验无效奖励项，再在独立完整配置中明确冻结调度；仅降低 `min_iters` / 缓冲期不能绕过奖励成熟条件。本次审阅没有改变奖励配方。

## 2 模型选择与批量记录

评分以初始化基线归一化四项实际物理误差，权重身体位置 .4、关节 MAE .3、身体姿态 .2、根位置 .1，再对 Task 全部动作等权平均。每个动作都检查完成率、安全性和手/头端点退化，严重单动作退化不能被总均值改善掩盖。有效改善阈值默认 1%，平台期 patience 默认 5 次独立评测；默认达标早停要求目标及无有效改善连续 3 次。`root_pos_error` 即使是 timeout 也属于异常，短评测不算完成。

启用控制时：

- `train/checkpoint_latest.pt` 是 validate/部署默认读取的模型，结束时选择 best 或 last。
- `train/checkpoint_best.pt` 指向最佳有效验证实体；不等于所有动作已经满足目标误差门槛。
- `train/checkpoint_last.pt` 指向末尾有限状态，接续末尾训练应选它。
- `checkpoint_best_<累计更新数>.pt` 保留不可覆盖的 best 版本，历史快照引用其对应版本和 SHA256。
- `train/training_control/status.json` 区分累计 `actual_iteration`、本次 `actual_updates`、`configured_budget`、`best_iteration`、`last_iteration` 和停止原因。

启用控制在原始预训练 PT 加载后、基线保存前严格核对实际状态。单次验证也严格加载，模块跳过或不一致会报错，不能把重存后的随机/部分权重当作基线。旧普通训练入口默认加载语义保留；可显式设置 `++strict_checkpoint_loading=true`。

批量目录包含：

```text
batch_<日期时间>/
├── logs/
│   ├── <task>.log
│   └── <task>.request.json
├── batch_events.tsv
└── <task>/
    ├── .batch_train_success       # JSON：请求、哈希、实际停止和模型关系
    ├── records/training_outcome.json
    ├── configs/
    ├── smoke/
    ├── capacity/
    └── train/
```

只有请求参数、基础 PT、数据/配置/实现来源和模型关系仍匹配才跳过成功实验。旧文本 marker 或修改过的请求不会直接复用。`--continue-on-error` 允许处理其余动作；默认失败后停止。

`--retry-incomplete` 把旧目录移至 `<task>.incomplete_<日期时间>_<pid>` 再重新微调，修复被搬迁的内部绝对链接并保留旧结果；**不是 resume**。真正 resume 按[微调指南第 13 节](pretrained-finetune.md#13-resume-已有实验继续训练)，保留历史快照关联的 best 文件。新格式支持从搬迁后同目录的 best 恢复；旧可变 best 被覆盖且迭代不符会显式拒绝，需要选择仍成套保留的版本。

## 3 单次验证与绘图

```bash
export EXP="$BATCH/tracking-act-0002-l0"
bash projects/mimic-lite/scripts/validate_pretrained_finetune.sh --exp "$EXP" --gpu 0

# 独立 CPU 绘图，可在已有验证产物后重跑。
bash projects/mimic-lite/scripts/validate_pretrained_finetune.sh --exp "$EXP" --plots-only

# 绘图命令直接指定实际模型来源；不会改动 latest 链接。
python projects/mimic-lite/scripts/plot_pretrained_finetune.py \
  --exp "$EXP" --tuned-pt "$EXP/train/checkpoint_last.pt" --smooth-window 11 --pdf
```

验证的 `--tuned-pt` 同时传给绘图、eval、play 和 export。开始时固定模型实际路径，保存 `records/validation_manifest.json`；结束时核对来源没有变化并记录产物哈希。manifest 的 `status=complete` 表示流程与来源检查完成，仍需人工审阅指标和视频。

默认绘图使用真实 `train/cfg.yaml` 或 TensorBoard 配置；`--require-config` 不允许拿准备配置冒充实际运行配置。原有 reward、learning、optimization 图和 CSV 保留。奖励日志已经加权，不二次乘权重；训练 EMA 不等同于独立评测。

控制运行新增：

```text
analysis/
├── model_selection.json            # 实际选定文件、哈希和各模型关系
├── training_control_history.csv    # 独立评测决策和 patience
├── selection_motion_metrics.csv    # 各动作物理误差与完成/异常率
├── training_selection.png          # 评分、选定迭代、资格及每动作证据
├── analysis_summary.json
└── run_overview.csv
```

报告明确区分停止迭代与选定迭代，支持 best、last 和历史文件覆盖。没有 checkpoint 或没有控制历史的老 TensorBoard 目录仍可绘制已有曲线；缺失来源不会被猜成成功。

单次验证遇到已有 GPU 产物会保护旧目录并报错；使用新验证目录或下节批量恢复。`--plots-only` 可以原地更新 CPU 图表，更新后 manifest 的绘图哈希可能失效，属于需要重新确认的来源变化。

## 4 批量验证、复用和部分失败

```bash
bash projects/mimic-lite/scripts/validate_all_pretrained_finetune.sh \
  --experiments-dir "$BATCH" --dry-run

bash projects/mimic-lite/scripts/validate_all_pretrained_finetune.sh \
  --experiments-dir "$BATCH" --gpus 0 --jobs 1

# 保留中断或来源不符的原结果，在新恢复目录完整重跑。
bash projects/mimic-lite/scripts/validate_all_pretrained_finetune.sh \
  --experiments-dir "$BATCH" --gpus 0 --jobs 1 --retry-partial

# 显式验证每个实验的 best；先检查选择，再执行。
bash projects/mimic-lite/scripts/validate_all_pretrained_finetune.sh \
  --experiments-dir "$BATCH" --checkpoint best --dry-run
bash projects/mimic-lite/scripts/validate_all_pretrained_finetune.sh \
  --experiments-dir "$BATCH" --checkpoint best --gpus 0 --jobs 1 --retry-partial
```

两个验证入口均支持 `--checkpoint latest|best|last`。不传时沿用原有行为：批量选择 latest，单次验证继续接受 `--tuned-pt` / `TUNED_PT`，否则选择 latest。单次显式 `--checkpoint` 覆盖环境变量 `TUNED_PT`，与命令行 `--tuned-pt` 互斥。best 使用训练控制器的 `train/checkpoint_best.pt`，不重新择优；缺失或链接失效时不退回 latest。批量将该实验列为 INVALID，没有符合条件的实验则退出。只有 best 的实验也可用 `--checkpoint best` 验证，无需 latest。

复用检查使用所选模型的实际路径和 SHA256。已有 latest 验证不能冒充另一个 best 的结果；如果 latest 与 best 实际指向同一文件且其他来源一致，则允许复用。切换到不同模型后，原结果按既有规则列为 PARTIAL，用 `--retry-partial` 在独立恢复目录验证。脚本实现哈希也是来源的一部分，更新验证代码后旧结果可能需要重新验证。

按 `configs/preparation.json` 扫描实际 Task，要求评价配置和选定 PT 存在；排除恢复目录、调度日志和训练归档目录。仅复用同时满足以下条件的结果：

1. manifest 完整，base/tuned 实体路径及 SHA256、motion、准备/评价配置、执行实现、seed、绘图参数和数据仍匹配。
2. summary、bundle、sim2sim 证据、录像以及所需绘图来源/产物哈希仍匹配。
3. 恢复结果还必须匹配**当前原实验**来源，不能仅因恢复目录文件存在就复用。

没有 manifest 的历史验证、修改过的 checkpoint、同路径被覆盖的模型、配置/seed 变化和损坏产物均不直接跳过。默认把有部分产物的实验列为 PARTIAL 并返回未解决状态；加 `--retry-partial` 写入 `.validate_all_recovery/<批次>/<原相对目录>/`，复制配置并引用原 `train/`，原指标、视频和 bundle 不被覆盖。失败恢复本身可以再用该选项重试，每次使用新恢复目录。

日志在 `.validate_all_runs/<批次>/logs/`，`summary.tsv` 记录来源目录、输出目录、GPU、退出码和状态。`--fail-fast` 在首次失败后停止启动新任务，已启动任务完成；默认处理其余任务。Ctrl+C/TERM 清理各 worker 的进程组。只有来源及产物检查通过才写成功标记。全部结果可复用时不查询 GPU。

## 5 GPU 调度与内存

默认 `--jobs 1`。显式共享示例：

```bash
bash projects/mimic-lite/scripts/validate_all_pretrained_finetune.sh \
  --experiments-dir "$BATCH" --gpus 0,1 --jobs auto \
  --slot-mb 8192 --reserve-mb 4096 --retry-partial
```

auto 最多本批次每卡 2 个、总共 4 个 worker，按可用显存和估计预算准入，每阶段仍执行单次验证的 `--min-free-gpu-mb` 检查（默认 4096）。新增 GPU UUID 调度锁，避免两个批量调度器重复计算同一张卡的容量；另有每实验锁，防止重复写同一来源。调度锁不是显存预留，也不能控制未参与锁的其他程序，峰值安全仍需实测。

控制评测与训练环境同时占用显存；加载改为 CPU 暂存以避免重复的优化器 CUDA 张量。`training_control.eval_num_envs` 默认 64，`eval_min_free_gpu_mb` 默认 4096。减少训练/评测环境或释放其他任务解决不足，不为每个 checkpoint 自动改变评测规模，保持结果可比。每种子报告 Torch 峰值分配，MuJoCo/Warp 总峰值不在此数值内。

批量来源检查需要 PyYAML；优先使用 `MIMIC_LITE_PYTHON` 或当前 Python，当前 Python 缺依赖时使用原有 `CONDA_SH` / `CONDA_ENV` 激活配置。dry-run 不启动 CUDA 作业、不生成实验产物。

共享批量 `--control-config` 应使用通用阈值或空 `motion_thresholds`；带单动作 ID 的覆盖文件只适用于包含该 ID 的 Task，其他 Task 会拒绝未知 ID。不同动作的专用门槛可分别调用单动作入口，不静默丢弃可能拼错的覆盖项。

## 6 审阅检查命令

```bash
bash -n projects/mimic-lite/scripts/train_all_pretrained_finetune.sh \
  projects/mimic-lite/scripts/train_pretrained_finetune.sh \
  projects/mimic-lite/scripts/validate_pretrained_finetune.sh \
  projects/mimic-lite/scripts/validate_all_pretrained_finetune.sh
python -m unittest discover -s projects/mimic-lite/tests -p 'test_training_control*.py' -v
python -m unittest discover -s projects/mimic-lite/tests -p 'test_pretrained_workflows.py' -v
python projects/mimic-lite/scripts/test_validate_all.py
```

CPU/模拟检查覆盖原评分和严格完成定义、1500 预算资格、历史 best 恢复、预训练模块核对、七动作参数传递和实际停止、真实 TensorBoard 绘图、模型/配置/seed/产物失效、恢复目录、串行/并行准入和进程清理。模拟 validator 和 GPU 不执行实际训练。GPU 冒烟使用专用新实验目录，必须再次检查 GPU 占用；短测试配方的放宽阈值不能用于生产验收。

### 2026-10-14 审阅结果

- 五个相关 Bash 入口语法及 Python AST、`git diff --check` 通过。
- 联合 CPU 回归 83 项通过，包含训练控制、批量/绘图、GPU preflight、原生 ONNX、环境清理、奖励调度、单体配置、ROA 转换、动作 Task 和 PACE/STAR。原奖励调度测试在联合运行时重复设置 backend 的问题已通过初始化保护修复。
- `test_validate_all.py` 的 13 个模拟场景通过，包含旧来源失效、恢复、返回零但产物未完成、不同 seed/绘图条件、共享 GPU 准入、跨调度器锁和中断清理。
- RTX 4080 上的默认关闭冒烟完成 16 环境/2 更新，并验证没有新增控制产物；启用配方与异常保护冒烟均完成初始化、独立评测、优化和有限保存。
- 启用的短测试在第 1 次更新因 `plateau` 结束，best/latest 指向第 0 次基线，last 为第 1 次；CPU/绘图记录与实际链接一致。此配方固定奖励、单种子、单次 patience，仅验证机制。
- 最终选定模型完成 64 环境 eval、录像、原生导出、输入别名/PD/缩放核对、打包及确定性 sim2sim。sim2sim 113 个控制步通过，根位置 RMSE 为约 0.00624 m；抽查起始、中间、末尾帧显示站立稳定、机器人与参考影子接近。

本地产物：`projects/mimic-lite/experiments/20261014_review_legacy_smoke/`、`20261014_review_control_smoke/`、`20261014_review_control_guard_smoke/`。最终目录的 `records/validation_manifest.json` 为 complete，来源匹配检查通过，批量 dry-run 显示 COMPLETE。2 个评测环境的 Torch 峰值约 105.65 MiB，不能据此外推 64/4096 环境的 GPU 总峰值。

未执行七动作各 4096 环境/1500 次的完整生产重训，因本次是代码审阅和小规模机制检查；未执行真实多 GPU/DDP，当前主机只有一张 RTX 4080。相应调度路径由模拟检查覆盖，生产动作阈值和泛化仍需单独校准。修改未自动提交或推送。

### 修改文件索引

| 范围 | 文件 |
| --- | --- |
| 训练与加载 | `active_adaptation/helpers.py`；`projects/mimic-lite/cfg/train.yaml`；`scripts/train.py`；`scripts/eval_training_control.py`；`mimic_lite_learning/training_control.py`、`training_control_runtime.py` |
| 批量、验证与绘图 | `scripts/train_all_pretrained_finetune.sh`、`validate_pretrained_finetune.sh`、`validate_all_pretrained_finetune.sh`、`plot_pretrained_finetune.py`；新增共享 `scripts/experiment_state.py` |
| 回归检查 | `tests/test_pretrained_workflows.py`；`scripts/test_validate_all.py`；`tests/test_reward_weight_schedule.py` |
| 文档 | `README.md`；`docs/beginner/pretrained-finetune.md`、`early-stopping-and-selection.md`、`scripts-guide.md`、本指南 |

表中的 `scripts/`、`tests/`、`mimic_lite_learning/` 均相对于 `projects/mimic-lite/`。修改保留已有批量脚本及文档增补，不更改原奖励/优化默认配方。
