# 命令行参数完整参考

本文按当前代码的实际 `--help` 输出核对，覆盖主线数据转换、准备、训练包装、验证、绘图、部署与来源记录入口。用途、前置条件和产物见[脚本指南](scripts-guide.md)，连续操作见[完整微调流程](pretrained-finetune.md)。运行命令均从仓库根目录开始；先激活已安装项目的 Python 环境。

## 如何查询参数

新增 emotion 入口 `batch_train_emotions_primary.sh` / `batch_train_emotions_remaining.sh` 共用 `train_emotion_batch.py`。完整参数表、默认值和配置见 [Emotion 入口参数](emotion-batch-finetune.md#完整入口参数)。包括 `--recipe`、`--gpu`、`--batch-root`、`--dataset-root`、`--base-pt`、`--motion`、`--num-envs`、`--prepare-only`、`--run-prepared`；两个 shell 已预设 recipe。`--motion` 按 `组名/动作名` 精确选择一个动作；`--num-envs` 只覆盖正式训练规模，smoke 固定为 16 环境。配方 `batch.exclude_motions` 可明确排除动作，其余缺失动作不会自动跳过。修改排除清单后需重新准备新批次。

单动作学习率对照入口 `train_emotion_lr_trial.sh` / `.py` 以及只读模型比较入口 `compare_motion_checkpoints.py` 的全部参数、排队方式和输出定义见 [3e-5 对照与 checkpoint 比较](emotion-batch-finetune.md#3e-5-单动作对照与-checkpoint-比较)。对照保留旧 batch，使用独立目录。

- argparse / Bash 使用 `--选项 值`。布尔开关有两类：`--early-stop false` 需要值；`--no-plots`、`--prepare-only` 等标志不带值。`--headless/--no-headless` 仅在该入口确实支持时使用。
- Hydra 使用 `键=值`；`--config-path` 相对该 Python 入口解析，绝对路径更明确；`--config-name` 不带 `.yaml`。`--cfg job --resolve` 只合成配置，不启动训练。
- 某些入口会在 YAML 前打印项目注册消息；重定向的 stdout 适合留档，复用配置时优先使用实际运行生成的 `cfg.yaml`，不要把注册消息当作配置键。
- Shell 入口通常是命令行覆盖环境变量再覆盖默认值；通用批量训练的 `--num-envs` / `--total-iters` 默认固定 4096 / 1500，不读取同名环境预算。专用恢复批次的训练值来自 CSV，不能混用两种批量入口参数。
- 下文 Python 默认值表来自各 `add_argument` 声明。`None` 表示未传，由后续逻辑决定或不启用；表达式中的 `ROOT/REPO_ROOT` 为仓库根、`PROJECT` 为 `projects/mimic-lite`。文件路径不存在时帮助仍可打印，帮助成功不等于作业前置条件已满足。
- GPU 运行前检查空闲设备并保留三个离线资产环境变量；集成验证另按每阶段显存检查允许共享 GPU。`--help` / `--print-config` / `--cfg job --resolve` 不执行 GPU 工作。

## Hydra 入口与配置

| 入口 | 默认配置（`projects/mimic-lite/cfg/`） | 主要用途 |
| --- | --- | --- |
| `train.py` | `train.yaml` | PPO / PPO-ROA 训练；普通 L0 显式选择 L0 Task、motion 和 mjlab |
| `train-off_policy.py` | `train.yaml` | 配合 off-policy 算法配方；不能直接接 PPO 权重 |
| `train_sequential.py` | `train_sequential.yaml` | `stages` 串行调度；阶段 script、overrides 与 GPU 数来自配置 |
| `play.py` | `play.yaml` | 播放 PT、录像与原生策略 ONNX 导出 |
| `eval.py` | `eval.yaml` | 固定步数 rollout；参数 `eval_steps`、`eval_output`、`eval_summary_output`；也可显式使用准备好的 evaluation 配置 |
| `convert_roa_student_checkpoint.py` | `convert_roa_student.yaml` | `src_checkpoint` → `dst_checkpoint`，转换 ROA student |
| `stratify_l0_motions.py` | `stratify_l0.yaml` | 固定评测并生成 `motion_role_output` |

```bash
python projects/mimic-lite/scripts/train.py \
  task=tracking-base-l0 task/motion=l0/filtered_v1 backend=mjlab \
  --cfg job --resolve
python projects/mimic-lite/scripts/train.py --help
```

完整配置键以 [cfg](../../projects/mimic-lite/cfg/) 及所选任务/算法 YAML 为准。常用覆盖项：

| 参数 | 含义与约束 |
| --- | --- |
| `checkpoint_path` / `checkpoint_load_mode` | PT 路径；`transfer` 重置优化器与训练计数，`resume` 恢复兼容状态，`eval` 用于评价；权重路径不会自动替换任务配置 |
| `total_iters` / `task.num_envs` | 本次优化更新预算 / 并行环境数；不是数据集 epoch 数 |
| `seed` / `device` / `backend` | 随机种子、逻辑设备、后端；L0 主线使用 mjlab |
| `hydra.run.dir` | 显式指定 `projects/mimic-lite/experiments/<日期>_<名称>/...` |
| `wandb.mode` | 冒烟 disabled，正式本地记录 offline |
| `algo.policy_lr` / `critic_lr` | Actor / Critic 初始学习率，具体值见算法与配方 |
| `algo.adaptive_lr_min` / `adaptive_lr_max` / `desired_kl` | Actor 自适应 LR 范围与调节目标；KL 不是硬限幅，Critic 不由该调节器更新 LR |
| `training_control.early_stop` / `select_best` | 默认 false；开启任一个后周期评测 |
| `training_control.stop_on_target` / `stop_on_score_regression` | 默认 true；ACT0002 新配方显式 false，关闭达标/评分回撤停止，保留平台期与异常终止保护 |
| `training_control.min_iters` / `patience_evals` / `min_rel_improvement` | 平台期最早资格、连续无进展次数、历史进展相对改善门槛；另受课程/奖励成熟条件约束 |
| `training_control.eval_every_iters` / `eval_num_envs` / `eval_seeds` | 评测间隔、环境数、固定种子列表；Hydra 列表可用引号保护，如 `'training_control.eval_seeds=[42,123,2026]'` |
| `training_control.max_train_seconds` | 默认 0 禁用；正数在更新边界检查，不保证严格整秒退出 |
| `export_policy` / `export_only` | play 导出策略；导出到 `scripts/exports/<task.name>/` |
| `render_seconds` / `render_path` | play 录像秒数及路径；0 无限播放不录像，新增键用 `++` |
| `headless` / `app.enable_cameras` / `task.enable_cameras` | 窗口及录像传感器开关，与所选完整配置保持一致 |

两份自适应配置使用 `--config-path ../cfg/recipes --config-name l0_act0002_adaptive_from_base` 或 `l0_act0002_adaptive_continue`。需要设置 `L0_REPO_ROOT` 以及 `L0_BASE_EXP` / `L0_CONTINUE_EXP`；基础任务快照已提交，外部 PT 与 dataset 需另行提供。完整启动命令见[早停指南第 9–10 节](early-stopping-and-selection.md#9-act-0002从恢复批次-latest-做-transfer验证自适应学习率)。

## 集成入口的关键差异

| 入口 | 默认或特殊行为 |
| --- | --- |
| 单动作训练 | 默认 ACT0003 / 500 次 / 4096 环境；内置 smoke 16×2，capacity 默认 256×2；正式开关由 CLI / 环境变量决定 |
| 通用批量训练 | 七任务，默认 1500 次 / 4096 环境；`--retry-incomplete` 归档后重新训练，不是 resume |
| 专用恢复批次 | `train_batch_lower_recovery.sh` 激活 Conda 后原样转发给同名 `.py`；CSV 默认 12.5 小时 / 每项 4000 次；`--check-tasks` 仅限 check-only，准备仍覆盖全部七项 |
| 单次验证 | `--exp` 需要准备好的 configs；未传新选项时保留原 `--tuned-pt` / `TUNED_PT` / latest 优先级；`--checkpoint` 与显式 `--tuned-pt` 互斥 |
| 批量验证 | 默认 latest；`--checkpoint best` 不回退；`--retry-partial` 在新恢复目录重跑；默认串行 |
| 验证打印配置 | `--print-config` 不检查所选 PT 存在性；实际启动检查，缺失即失败 |
| 部署位置参数 shell | `prepare_monolithic_deploy.sh` 要 3 个参数，`compare_action_scale_sim2sim.sh` 要 4 个；参数数量不对时打印 usage 并退出 2，无单独成功退出的 help 分支 |
| sim2sim 包装器 | `native` 与 `deploy` 分别转发到不同 runner；`MIMIC_LITE_PYTHON` 决定 Python，连帮助也需有效解释器路径 |

## convert_l0_bvh_to_npz.py

入口：[源码](../../projects/mimic-lite/scripts/convert_l0_bvh_to_npz.py)。

```text
usage: convert_l0_bvh_to_npz.py [-h] --input INPUT --output OUTPUT [--model MODEL] [--fps FPS]
                                [--max-root-z-shift MAX_ROOT_Z_SHIFT]

Convert Blender L0 robot BVHs to MuJoCo motion NPZ (50 Hz by default). Supports the L0 export
convention: animated base (optionally below identity __0), joint-named bones, metres, Z-up, and
position channels containing OFFSET. This is not a general human BVH retargeter. Preserves motion
speed and source hinge angles without clipping. Non-hinge BVH rotation components cannot be
represented by a robot hinge: their projection residuals are reported. This is not contact/OCP
certification or simulation.

options:
  -h, --help       show this help message and exit
  --input INPUT    One BVH or a directory of BVHs (non-recursive)
  --output OUTPUT  Output directory; existing motion files are rejected
  --model MODEL    L0 MJCF; defaults to the model shipped in this repository
  --fps FPS        Target frame rate; motion speed is preserved
  --max-root-z-shift MAX_ROOT_Z_SHIFT
                   Reject a larger absolute first-frame floor-alignment shift (metres; default: 0.02)
```

| 参数 | 默认值或要求 |
| --- | --- |
| `--input` | `必填` |
| `--output` | `必填` |
| `--model` | `<repo>/l0_v5_description/mjcf/l0.xml` |
| `--fps` | `50.0` |

## convert_l0_v2_qpos_dataset.py

入口：[源码](../../projects/mimic-lite/scripts/convert_l0_v2_qpos_dataset.py)。

```text
usage: convert_l0_v2_qpos_dataset.py [-h] --mjcf MJCF [--overwrite] source output

positional arguments:
  source
  output

options:
  -h, --help   show this help message and exit
  --mjcf MJCF
  --overwrite
```

| 参数 | 默认值或要求 |
| --- | --- |
| `source` | `位置参数，必填` |
| `output` | `位置参数，必填` |
| `--mjcf` | `必填` |
| `--overwrite` | `False` |

## prepare_l0_motion_finetune.py

入口：[源码](../../projects/mimic-lite/scripts/prepare_l0_motion_finetune.py)。

```text
usage: prepare_l0_motion_finetune.py [-h] --task TASK [--checkpoint CHECKPOINT]
                                     [--dataset-root DATASET_ROOT] --output-dir OUTPUT_DIR
                                     [--num-envs NUM_ENVS] [--total-iters TOTAL_ITERS]
                                     [--control-config CONTROL_CONFIG]

Prepare checkpoint-compatible configs for a tracking-act-* L0 motion task. CPU configuration
preparation only: does not initialize MJLab, train, evaluate, export, or modify the checkpoint or
motion files. Run train.py afterwards.

options:
  -h, --help            show this help message and exit
  --task TASK           tracking-act-0002-l0, etc.
  --checkpoint CHECKPOINT
  --dataset-root DATASET_ROOT
  --output-dir OUTPUT_DIR
                        Experiment root
  --num-envs NUM_ENVS
  --total-iters TOTAL_ITERS
  --control-config CONTROL_CONFIG
                        Optional training_control parameter YAML; both switches remain off
```

| 参数 | 默认值或要求 |
| --- | --- |
| `--task` | `必填` |
| `--checkpoint` | `REPO_ROOT / 'checkpoints/base_o47xcbco/checkpoint_10000.pt'` |
| `--dataset-root` | `REPO_ROOT / 'dataset'` |
| `--output-dir` | `必填` |
| `--num-envs` | `256` |
| `--total-iters` | `500` |
| `--control-config` | `None` |

## train_pretrained_finetune.sh

入口：[源码](../../projects/mimic-lite/scripts/train_pretrained_finetune.sh)。

```text
Usage: bash projects/mimic-lite/scripts/train_pretrained_finetune.sh [options]
CLI options override environment variables; otherwise built-in defaults apply.
  --task TASK                 TASK=tracking-act-0003-l0
  --dataset-root PATH         L0_DATASET_ROOT=<repo>/dataset
  --base-pt PATH              BASE_PT=<repo>/checkpoints/base_o47xcbco/checkpoint_10000.pt
  --exp PATH                  EXP=<repo>/projects/mimic-lite/experiments/<date>_<task>_finetune
  --gpu ID                    GPU_ID=0 (one physical GPU index or UUID)
  --seed N                    SEED=42
  --conda-sh PATH              CONDA_SH=/home/luvbot/miniconda3/etc/profile.d/conda.sh
  --conda-env NAME             CONDA_ENV=active_adaption
  --total-iters N             TOTAL_ITERS=500 (optimizer updates)
  --num-envs N                TRAIN_NUM_ENVS=4096
  --prep-num-envs N           PREP_NUM_ENVS=256
  --capacity-num-envs N       CAPACITY_NUM_ENVS=256
  --checkpoint-interval N     CHECKPOINT_INTERVAL=100
  --early-stop BOOL           EARLY_STOP=false (explicit true enables whole-run stopping)
  --select-best BOOL          SELECT_BEST=false (explicit true publishes the selected actor)
  --control-config PATH       Optional training_control parameter YAML
  --print-config              Print selected settings without activation or launch
  -h, --help                  Show help
Data selection comes from the task YAML; no action-ID lookup is used.
```

## train_all_pretrained_finetune.sh

入口：[源码](../../projects/mimic-lite/scripts/train_all_pretrained_finetune.sh)。

```text
Usage: bash train_all_pretrained_finetune.sh [options]

  --gpu ID                 Physical GPU index / UUID (default: 0)
  --seed N                 Random seed (default: 42)
  --batch-root PATH        Parent directory for all seven experiments
  --dataset-root PATH      Dataset directory (default: <repo>/dataset)
  --base-pt PATH           Pretrained PyTorch checkpoint
  --num-envs N             Default 4096; ignores inherited TRAIN_NUM_ENVS
  --total-iters N          Default 1500; original reward maturity may exceed this budget
  --early-stop BOOL        Default false (or EARLY_STOP); forwarded to formal training
  --select-best BOOL       Default false (or SELECT_BEST)
  --control-config PATH    Optional parameter YAML (or CONTROL_CONFIG)
  --dry-run                Check inputs and print commands; do not train
  --retry-incomplete       Archive a prior incomplete task directory and rerun it
  --continue-on-error      Try remaining tasks when one fails (default: stop)
  -h, --help               Show this message

TRAIN_NUM_ENVS=4096, TOTAL_ITERS=1500 are the defaults. All other training
settings come from train_pretrained_finetune.sh and source checkpoint.
Use CONDA_SH, CONDA_ENV, CAPACITY_NUM_ENVS, CHECKPOINT_INTERVAL, etc. to
apply the existing integrated script's optional environment overrides.
Reusing --batch-root skips tasks only when their completion marker, request,
source hashes and checkpoint files still match.
```

## train_batch_lower_recovery.py

入口：[源码](../../projects/mimic-lite/scripts/train_batch_lower_recovery.py)。

```text
usage: train_batch_lower_recovery.py [-h] [--gpu GPU] [--batch-root BATCH_ROOT]
                                     [--config-csv CONFIG_CSV] [--base-pt BASE_PT]
                                     [--dataset-root DATASET_ROOT] [--budget-hours BUDGET_HOURS]
                                     [--prepare-only | --check-only] [--check-tasks CHECK_TASKS]

Seven L0 fine-tunes from the ORIGINAL base PT, with a shared wall-time budget. Run through
train_batch_lower_recovery.sh for the configured Conda environment. All GPU work uses canonical
train.py. --prepare-only never launches the simulator; --check-only exercises two updates per
stage and never launches production training.

options:
  -h, --help            show this help message and exit
  --gpu GPU
  --batch-root BATCH_ROOT
  --config-csv CONFIG_CSV
  --base-pt BASE_PT
  --dataset-root DATASET_ROOT
  --budget-hours BUDGET_HOURS
                        Total including preparation/checks; default 12.5 from CSV
  --prepare-only
  --check-only
  --check-tasks CHECK_TASKS
                        Comma-separated subset for --check-only; default all seven
```

| 参数 | 默认值或要求 |
| --- | --- |
| `--gpu` | `'0'` |
| `--batch-root` | `PROJECT / 'experiments' / (time.strftime('%Y%m%d_%H%M%S') + '_batch_lower_recovery')` |
| `--config-csv` | `PROJECT / 'cfg/recipes/l0_batch_lower_recovery.csv'` |
| `--base-pt` | `ROOT / 'checkpoints/base_o47xcbco/checkpoint_10000.pt'` |
| `--dataset-root` | `ROOT / 'dataset'` |
| `--budget-hours` | `None` |
| `--prepare-only` | `False` |
| `--check-only` | `False` |
| `--check-tasks` | `None` |

## smoke_training_control.sh

入口：[源码](../../projects/mimic-lite/scripts/smoke_training_control.sh)。

```text
Usage: bash projects/mimic-lite/scripts/smoke_training_control.sh [options]
  --task TASK             Default: tracking-act-0003-l0
  --exp PATH              New absolute experiment directory (must not exist)
  --base-pt PATH          Default: <repo>/checkpoints/base_o47xcbco/checkpoint_10000.pt
  --dataset-root PATH     Default: <repo>/dataset
  --gpu ID                Default: 0 (single physical GPU index or UUID)
  --early-stop BOOL       Default: false; true exercises a forced plateau fixture
  --select-best BOOL      Default: false; true checks selected/latest and last links
  --cpu-tests             Also run focused CPU regression tests before GPU launch
  --validate              Also run the unchanged complete validation/export/sim2sim pipeline
  --conda-sh PATH         Default: /home/luvbot/miniconda3/etc/profile.d/conda.sh
  --conda-env NAME         Default: active_adaption
  -h, --help
Enabled-control smoke settings are deliberately relaxed, with reward schedules
frozen ONLY for this short fixture. They are not production acceptance thresholds.
```

## validate_pretrained_finetune.sh

入口：[源码](../../projects/mimic-lite/scripts/validate_pretrained_finetune.sh)。

```text
Usage: bash projects/mimic-lite/scripts/validate_pretrained_finetune.sh [options]
CLI options override environment variables; otherwise built-in defaults apply.
  --task TASK                 TASK=tracking-act-0003-l0 (default EXP selection only)
  --dataset-root PATH         L0_DATASET_ROOT=<repo>/dataset
  --base-pt PATH              BASE_PT; otherwise initialization PT from configs/finetune.yaml
  --exp PATH                  EXP=<repo>/projects/mimic-lite/experiments/<date>_<task>_finetune
  --gpu ID                    GPU_ID=0 (one physical GPU index or UUID)
  --min-free-gpu-mb N          MIN_FREE_GPU_MB=4096 (MiB required before each GPU stage)
  --seed N                    SEED=42
  --conda-sh PATH              CONDA_SH=/home/luvbot/miniconda3/etc/profile.d/conda.sh
  --conda-env NAME             CONDA_ENV=active_adaption
  --tuned-pt PATH              TUNED_PT=$EXP/train/checkpoint_latest.pt
  --checkpoint latest|best|last  Select EXP/train/checkpoint_<kind>.pt;
                               overrides TUNED_PT env, exclusive with --tuned-pt
  --print-config              Print selected settings without activation or launch
  --plots-only                Create CSV and figures without GPU validation
  --no-plots                  Skip training report generation
  --plot-window N             Causal curve smoothing, default 11 updates
  --plot-output PATH          Output directory, default EXP/analysis
  --plot-pdf                  Also render vector PDFs
  -h, --help                  Show help
Validation task and motion come from the experiment's configs/preparation.json.
```

## validate_all_pretrained_finetune.sh

入口：[源码](../../projects/mimic-lite/scripts/validate_all_pretrained_finetune.sh)。

```text
Usage:
  bash validate_all_pretrained_finetune.sh --experiments-dir DIR [options]

  --experiments-dir DIR   Recursively scan DIR for */configs/preparation.json
  --gpus 0,1              Physical NVIDIA GPU indices/UUIDs (default 0)
  --gpu 0                 Alias for --gpus (single GPU)
  --jobs 1|N|auto         Total concurrent validators (default 1: safest)
                         auto: at most 2 per GPU / 4 total, subject to VRAM checks
  --min-free-gpu-mb 4096  Mandatory free VRAM (MiB) for EVERY validator phase
  --slot-mb 8192          Auto admission budget per validator (MiB, default 8192)
  --reserve-mb 4096       Extra headroom before shared-GPU admission (MiB)
  --retry-partial         Rerun interrupted validations in separate recovery dirs;
                         original experiment/partial artifacts remain untouched
  --fail-fast             Stop starting new jobs after first failure (running jobs finish)
  --no-plots              Skip TensorBoard reporting if plot hook is installed
  --seed N                Default 42; included in reuse identity
  --plot-window N         Default 11; included in reuse identity
  --plot-pdf              Also render PDFs
  --checkpoint KIND       latest (default), best, or last; no fallback if missing
  --dry-run               List selection/results/commands; do not use GPU or modify files
  -h, --help              Show help

Eligible experiments need configs/preparation.json, configs/finetune.yaml,
configs/evaluation.yaml and train/checkpoint_<kind>.pt (default latest). Successful experiments
are skipped; partially validated experiments are skipped unless --retry-partial.

A 4096 MiB preflight check does NOT guarantee peak-memory safety.  --jobs auto
only uses conservative estimated GPU capacity and live free VRAM; for maximum
stability use the default --jobs 1.  Each subprocess runs the original validator
unchanged; GPU work, export, video, and optional plots remain inside it.
```

## plot_pretrained_finetune.py

入口：[源码](../../projects/mimic-lite/scripts/plot_pretrained_finetune.py)。

```text
usage: plot_pretrained_finetune.py [-h] [--exp EXP] [--log-dir LOG_DIR] [--config CONFIG]
                                   [--tuned-pt TUNED_PT] [--output OUTPUT]
                                   [--smooth-window SMOOTH_WINDOW] [--dpi DPI] [--pdf]
                                   [--require-config]

Reconstruct L0 Mimic-Lite training configuration and plot TensorBoard scalars. The
`reward.<group>/<term>` scalar is ALREADY weighted by Reward.compute(). Do not multiply by the
configured weight again. Disabled terms/groups still log; they must NOT enter the reconstructed
objective. Per-term EMA statistics are not exact synchronous means when masks or scheduled weights
differ. Dependencies (provided by the project's local Conda installer): numpy, pandas, matplotlib,
pyyaml, tensorboard Run: python projects/mimic-lite/scripts/plot_pretrained_finetune.py --exp
/abs/path/to/experiment python .../plot_pretrained_finetune.py --log-dir
/abs/path/to/train/tensorboard --config /abs/path/to/train/cfg.yaml --output /abs/path/to/analysis

options:
  -h, --help            show this help message and exit
  --exp EXP             Experiment root containing train/tensorboard (default: None)
  --log-dir LOG_DIR     TensorBoard event directory; overrides --exp (default: None)
  --config CONFIG       Actual train cfg.yaml; optional if stored in events (default: None)
  --tuned-pt TUNED_PT   Actual selected validation model; defaults to train/checkpoint_latest.pt
                        (default: None)
  --output OUTPUT       Output analysis directory (default EXP/analysis) (default: None)
  --smooth-window SMOOTH_WINDOW
                        Causal rolling-mean window (default: 11)
  --dpi DPI
  --pdf                 Also export vector PDF figures (default: False)
  --require-config      Fail if actual train cfg is unavailable (default: False)
```

| 参数 | 默认值或要求 |
| --- | --- |
| `--exp` | `None` |
| `--log-dir` | `None` |
| `--config` | `None` |
| `--tuned-pt` | `None` |
| `--output` | `None` |
| `--smooth-window` | `11`（源码常量 `DEFAULT_SMOOTH_WINDOW`） |
| `--dpi` | `160` |
| `--pdf` | `False` |
| `--require-config` | `False` |

## eval_training_control.py

入口：[源码](../../projects/mimic-lite/scripts/eval_training_control.py)。

```text
usage: eval_training_control.py [-h] --config CONFIG --panel PANEL --checkpoint CHECKPOINT
                                --output OUTPUT

Evaluate every configured training motion for opt-in checkpoint selection. This is a separate
process/environment; it cannot reset the training simulation or consume its RNG. Legacy eval.py
and validate_pretrained_finetune.sh are unchanged.

options:
  -h, --help            show this help message and exit
  --config CONFIG
  --panel PANEL
  --checkpoint CHECKPOINT
  --output OUTPUT
```

| 参数 | 默认值或要求 |
| --- | --- |
| `--config` | `必填` |
| `--panel` | `必填` |
| `--checkpoint` | `必填` |
| `--output` | `必填` |

## experiment_state.py

入口：[源码](../../projects/mimic-lite/scripts/experiment_state.py)。

```text
usage: experiment_state.py [-h] --exp EXP [--source SOURCE]
                           [--tuned-pt TUNED_PT | --checkpoint {latest,best,last}]
                           [--base-pt BASE_PT] [--seed SEED] [--no-plots]
                           [--plot-window PLOT_WINDOW] [--plot-pdf]
                           [--training-request TRAINING_REQUEST] [--task TASK]
                           [--dataset-root DATASET_ROOT] [--num-envs NUM_ENVS]
                           [--total-iters TOTAL_ITERS] [--early-stop {true,false}]
                           [--select-best {true,false}] [--control-config CONTROL_CONFIG]
                           {begin,finish,matches,outcome,train-request,train-marker,train-matches,relocate-links}

Model provenance shared by batch training, validation, and CPU reports. No simulator or torch
imports. Existing results without a matching manifest are unverified, never silently treated as
validation of the current model.

positional arguments:
  {begin,finish,matches,outcome,train-request,train-marker,train-matches,relocate-links}

options:
  -h, --help            show this help message and exit
  --exp EXP
  --source SOURCE
  --tuned-pt TUNED_PT
  --checkpoint {latest,best,last}
  --base-pt BASE_PT
  --seed SEED
  --no-plots
  --plot-window PLOT_WINDOW
  --plot-pdf
  --training-request TRAINING_REQUEST
  --task TASK
  --dataset-root DATASET_ROOT
  --num-envs NUM_ENVS
  --total-iters TOTAL_ITERS
  --early-stop {true,false}
  --select-best {true,false}
  --control-config CONTROL_CONFIG
```

| 参数 | 默认值或要求 |
| --- | --- |
| `action` | `位置参数，必填；可选 ('begin', 'finish', 'matches', 'outcome', 'train-request', 'train-marker', 'train-matches', 'relocate-links')` |
| `--exp` | `必填` |
| `--source` | `None` |
| `--tuned-pt` | `None` |
| `--checkpoint` | `None；可选 ('latest', 'best', 'last')` |
| `--base-pt` | `None` |
| `--seed` | `42` |
| `--no-plots` | `False` |
| `--plot-window` | `11` |
| `--plot-pdf` | `False` |
| `--training-request` | `None` |
| `--task` | `None` |
| `--dataset-root` | `None` |
| `--num-envs` | `4096` |
| `--total-iters` | `1500` |
| `--early-stop` | `'false'；可选 ('true', 'false')` |
| `--select-best` | `'false'；可选 ('true', 'false')` |
| `--control-config` | `None` |

## verify_l0_reference_mirror.py

入口：[源码](../../projects/mimic-lite/scripts/verify_l0_reference_mirror.py)。

```text
usage: verify_l0_reference_mirror.py [-h] --config CONFIG --output-dir OUTPUT_DIR

Verify doubled reference indexing against a resolved Stage-II motion set (CPU).

options:
  -h, --help            show this help message and exit
  --config CONFIG
  --output-dir OUTPUT_DIR
```

| 参数 | 默认值或要求 |
| --- | --- |
| `--config` | `必填` |
| `--output-dir` | `必填` |

## deploy/export_motion_to_onnx.py

入口：[源码](../../projects/mimic-lite/scripts/deploy/export_motion_to_onnx.py)。

```text
usage: export_motion_to_onnx.py [-h] --motion-file MOTION_FILE [--output-path OUTPUT_PATH]
                                [--model MODEL] [--target-fps TARGET_FPS]

Export one MimicLite NPZ clip as a standalone motion lookup ONNX.

options:
  -h, --help            show this help message and exit
  --motion-file MOTION_FILE
  --output-path OUTPUT_PATH
                        Output ONNX path (default: <repo>/projects/mimic-
                        lite/motion_onnx_cfg/<npz-name>.onnx).
  --model MODEL
  --target-fps TARGET_FPS
                        FPS used during training and by policy motion-step offsets.
```

| 参数 | 默认值或要求 |
| --- | --- |
| `--motion-file` | `必填` |
| `--output-path` | `None` |
| `--model` | `<repo>/l0_v5_description/mjcf/l0.xml` |
| `--target-fps` | `50.0` |

## deploy/prepare_robot_deploy_onnx.py

入口：[源码](../../projects/mimic-lite/scripts/deploy/prepare_robot_deploy_onnx.py)。

```text
usage: prepare_robot_deploy_onnx.py [-h] --policy POLICY --motion MOTION
                                    [--policy-output POLICY_OUTPUT]
                                    [--motion-output MOTION_OUTPUT] [--opset OPSET]

Prepare fixed-batch MimicLite ONNX artifacts for the ROS2 deploy adapter.

options:
  -h, --help            show this help message and exit
  --policy POLICY
  --motion MOTION
  --policy-output POLICY_OUTPUT
  --motion-output MOTION_OUTPUT
  --opset OPSET
```

| 参数 | 默认值或要求 |
| --- | --- |
| `--policy` | `必填` |
| `--motion` | `必填` |
| `--policy-output` | `None` |
| `--motion-output` | `None` |
| `--opset` | `18` |

## deploy/build_monolithic_robot_policy.py

入口：[源码](../../projects/mimic-lite/scripts/deploy/build_monolithic_robot_policy.py)。

```text
usage: build_monolithic_robot_policy.py [-h] --policy POLICY --policy-config POLICY_CONFIG
                                        --motion MOTION --policy-output POLICY_OUTPUT
                                        --motion-output MOTION_OUTPUT --config-output
                                        CONFIG_OUTPUT

Build a one-input MimicLite policy for the unchanged ROS2 imitation controller.

options:
  -h, --help            show this help message and exit
  --policy POLICY
  --policy-config POLICY_CONFIG
                        YAML emitted beside the source policy ONNX by scripts/play.py
  --motion MOTION
  --policy-output POLICY_OUTPUT
  --motion-output MOTION_OUTPUT
  --config-output CONFIG_OUTPUT
```

| 参数 | 默认值或要求 |
| --- | --- |
| `--policy` | `必填` |
| `--policy-config` | `必填` |
| `--motion` | `必填` |
| `--policy-output` | `必填` |
| `--motion-output` | `必填` |
| `--config-output` | `必填` |

## deploy/run_l0_v2_mimic_lite_onnx_mujoco.py

入口：[源码](../../projects/mimic-lite/scripts/deploy/run_l0_v2_mimic_lite_onnx_mujoco.py)。

```text
usage: run_l0_v2_mimic_lite_onnx_mujoco.py [-h] --policy POLICY [--config CONFIG] --motion MOTION
                                           [--model MODEL] [--provider {auto,cpu,cuda}]
                                           [--control-dt CONTROL_DT] [--physics-dt PHYSICS_DT]
                                           [--tn-motor | --no-tn-motor]
                                           [--duration DURATION] [--headless]
                                           [--realtime | --no-realtime]
                                           [--randomization | --no-randomization]
                                           [--reference-ghost | --no-reference-ghost]
                                           [--reference-ghost-color R G B A] [--seed SEED]

Run a native MimicLite L0 policy ONNX in standalone V5 MuJoCo.

options:
  -h, --help            show this help message and exit
  --policy POLICY       Policy ONNX from play.py
  --config CONFIG       Legacy deploy YAML; normally omitted because metadata is embedded in
                        policy ONNX
  --motion MOTION       Motion ONNX
  --model MODEL
  --provider {auto,cpu,cuda}
  --control-dt CONTROL_DT
  --physics-dt PHYSICS_DT
  --tn-motor, --no-tn-motor
                        Apply the L0 V5 training torque-speed envelopes
  --duration DURATION   Seconds; 0 runs until viewer closes/motion continues clamped
  --headless
  --realtime, --no-realtime
  --randomization, --no-randomization
  --reference-ghost, --no-reference-ghost
                        Overlay the reference pose as a translucent second robot in the viewer
  --reference-ghost-color R G B A
                        RGBA color for the reference ghost
  --seed SEED           Random seed; omitted uses fresh entropy on every run.
```

| 参数 | 默认值或要求 |
| --- | --- |
| `--policy` | `必填` |
| `--config` | `None` |
| `--motion` | `必填` |
| `--model` | `<repo>/l0_v5_description/mjcf/l0.xml` |
| `--provider` | `'auto'；可选 ('auto', 'cpu', 'cuda')` |
| `--control-dt` | `None` |
| `--physics-dt` | `None` |
| `--tn-motor` | `True` |
| `--duration` | `0.0` |
| `--headless` | `False` |
| `--realtime` | `True` |
| `--randomization` | `True` |
| `--reference-ghost` | `False` |
| `--reference-ghost-color` | `(0.15, 0.75, 1.0, 0.35)` |
| `--seed` | `None` |

## deploy/validate_monolithic_sim2sim.py

入口：[源码](../../projects/mimic-lite/scripts/deploy/validate_monolithic_sim2sim.py)。

```text
usage: validate_monolithic_sim2sim.py [-h] --policy POLICY --config CONFIG --reference-motion
                                      REFERENCE_MOTION [--model MODEL] [--duration DURATION]
                                      [--physics-dt PHYSICS_DT] [--action-delay ACTION_DELAY]
                                      [--action-alpha ACTION_ALPHA]
                                      [--min-action-delay MIN_ACTION_DELAY]
                                      [--max-action-delay MAX_ACTION_DELAY]
                                      [--min-action-alpha MIN_ACTION_ALPHA]
                                      [--max-action-alpha MAX_ACTION_ALPHA]
                                      [--tn-motor | --no-tn-motor] [--seed SEED]
                                      [--randomization | --no-randomization]
                                      [--headless | --no-headless] [--realtime | --no-realtime]
                                      [--record | --no-record] [--record-path RECORD_PATH]
                                      [--record-dir RECORD_DIR] [--record-width RECORD_WIDTH]
                                      [--record-height RECORD_HEIGHT]
                                      [--reference-ghost | --no-reference-ghost]
                                      [--reference-ghost-color R G B A]

Headless MuJoCo validation for the one-input ROS2 MimicLite policy.

options:
  -h, --help            show this help message and exit
  --policy POLICY
  --config CONFIG
  --reference-motion REFERENCE_MOTION
  --model MODEL
  --duration DURATION
  --physics-dt PHYSICS_DT
                        MuJoCo step; 0.005 matches native MimicLite/MJLab training
  --action-delay ACTION_DELAY
                        Fixed delay in physics substeps when randomization is disabled
  --action-alpha ACTION_ALPHA
                        Fixed per-substep action LPF coefficient when randomization is disabled
  --min-action-delay MIN_ACTION_DELAY
  --max-action-delay MAX_ACTION_DELAY
  --min-action-alpha MIN_ACTION_ALPHA
  --max-action-alpha MAX_ACTION_ALPHA
  --tn-motor, --no-tn-motor
                        Apply the L0 V2 training torque-speed envelopes
  --seed SEED
  --randomization, --no-randomization
  --headless, --no-headless
  --realtime, --no-realtime
  --record, --no-record
  --record-path RECORD_PATH
  --record-dir RECORD_DIR
  --record-width RECORD_WIDTH
  --record-height RECORD_HEIGHT
  --reference-ghost, --no-reference-ghost
                        Overlay the reference pose as a translucent second robot in recordings
  --reference-ghost-color R G B A
                        RGBA color for the reference ghost
```

| 参数 | 默认值或要求 |
| --- | --- |
| `--policy` | `必填` |
| `--config` | `必填` |
| `--reference-motion` | `必填` |
| `--model` | `<repo>/l0_v5_description/mjcf/l0.xml` |
| `--duration` | `5.0` |
| `--physics-dt` | `0.005` |
| `--action-delay` | `0` |
| `--action-alpha` | `1.0` |
| `--min-action-delay` | `1` |
| `--max-action-delay` | `3` |
| `--min-action-alpha` | `0.8` |
| `--max-action-alpha` | `1.0` |
| `--tn-motor` | `True` |
| `--seed` | `0` |
| `--randomization` | `False` |
| `--headless` | `True` |
| `--realtime` | `True` |
| `--record` | `False` |
| `--record-path` | `None` |
| `--record-dir` | `<repo>/projects/mimic-lite/sim2sim_save` |
| `--record-width` | `1280` |
| `--record-height` | `720` |
| `--reference-ghost` | `False` |
| `--reference-ghost-color` | `(0.15, 0.75, 1.0, 0.35)` |

## deploy/sim2sim.sh

入口：[源码](../../projects/mimic-lite/scripts/deploy/sim2sim.sh)。

```text
Usage:
  # Native two-input MimicLite policy (existing behavior)
  sim2sim.sh [native] --policy POLICY.onnx --motion MOTION.onnx [options]

  # Deployment-compatible one-input monolithic policy
  sim2sim.sh deploy \
    --policy policy.onnx \
    --config rl_config.yaml \
    --reference-motion native_motion_deploy.onnx \
    [--no-headless] [--realtime] [options]

Modes:
  native   Run the original policy[399] + command[240] ABI (default).
  deploy   Run obs[1,560] -> actions[1,21] exactly as prepared for ROS2 deploy.

The deploy mode uses the native MimicLite 0.005 s physics step and L0 V2 TN
motor torque-speed limits. With --no-randomization it uses deterministic direct
actions; with --randomization it samples the training action delay (1-3 physics
substeps) and smoothing (0.8-1.0). Pass --physics-dt/--action-delay/
--action-alpha/--no-tn-motor for an explicit deployment-side comparison.

Use '<mode> --help' for all runner-specific options.
```

## deploy/prepare_monolithic_deploy.sh

入口：[源码](../../projects/mimic-lite/scripts/deploy/prepare_monolithic_deploy.sh)。

```text
Build an unchanged-ROS2-controller deployment bundle from MimicLite ONNX files.

Usage:
  prepare_monolithic_deploy.sh POLICY.onnx MOTION.onnx OUTPUT_DIR

POLICY.yaml must be beside POLICY.onnx. Its exported policy_joint_names and
action_scale are validated and copied into the generated rl_config.yaml.

Output:
  OUTPUT_DIR/policy.onnx
  OUTPUT_DIR/motion.onnx
  OUTPUT_DIR/rl_config.yaml
  OUTPUT_DIR/native_policy_deploy.onnx   (two-input intermediate/reference)
  OUTPUT_DIR/native_motion_deploy.onnx   (motion intermediate/reference)

The generated TensorRT filenames expected by rl_config.yaml are:
  policy.trt
  motion.trt
```

## deploy/compare_action_scale_sim2sim.sh

入口：[源码](../../projects/mimic-lite/scripts/deploy/compare_action_scale_sim2sim.sh)。

```text
Compare the former hard-coded Holosoma action scale with the action scale
stored in a MimicLite policy export YAML.

Usage:
  compare_action_scale_sim2sim.sh POLICY.onnx POLICY.yaml MOTION.onnx OUTPUT_DIR

The monolithic policy is built once. Both deterministic MuJoCo runs use the
same policy, motion, seed, timing, TN motor model, and initial state; only the
action_scale in rl_config.yaml differs.
```

## 历史实验与非命令行模块

`deploy/monolithic_policy_config.py` 是导入模块，没有 CLI。`test_validate_all.py` 用 Python 直接执行 CPU 测试；`projects/mimic-lite/tests/` 使用 unittest。

`stage25/` 为固定历史实验，路径、输入数与 GPU 有硬编码，不能当作通用启动器。其 `run.sh` 子命令为 `prepare`、`smoke`、`capacity`、`train`、`verify <阶段>`，`pipeline.sh` 串行执行；`build_data.py` 接受 `--model`、`--source`、`--output`，其余检查脚本依赖固定实验目录。完整限定见[Stage 2.5 README](../../projects/mimic-lite/scripts/stage25/README.md)与[脚本指南](scripts-guide.md#stage-25-历史实验脚本)。
