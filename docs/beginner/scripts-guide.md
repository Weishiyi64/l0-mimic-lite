# L0 Mimic Lite 各脚本功能与接口说明

这里逐项说明 `projects/mimic-lite/scripts/` 内的脚本。当前仓库根目录没有 `scripts/`。已有 dataset NPZ 和基础 PT 时，按[ACT-0002 微调流程](pretrained-finetune.md)串起配置准备、训练、play、eval 和部署入口，无需重新转换动作。[各动作 Task](action-tasks.md)提供 7 条动作的选择；其余脚本用于新数据、特定算法或历史实验。

完整参数、默认值和实际帮助输出见[命令行参考](cli-reference.md)。当前交付范围与外部资产要求见[交付核验](delivery-check.md)。日常所说的 BVH→NPZ（bvh2npz）在本仓库对应 `convert_l0_bvh_to_npz.py`，没有单独的 `bvh2npz.py` 入口。

## 命令的两种写法

Hydra 脚本使用 `key=value`，例如 `task.num_envs=16`。`--config-name` 选择 YAML 文件名，不写扩展名；`--config-path` 指定其目录。已有键用 `key=value`，新增键用 `+key=value`，同时支持新增或覆盖用 `++key=value`。`--cfg job --resolve` 只打印合成后的配置，不进行训练，适合先检查路径。

普通 argparse 脚本使用 `--input ...` 等参数；用 `--help` 查看完整选项。部署 shell 常默认寻找仓库中的 venv，使用 conda 时必须设置 `MIMIC_LITE_PYTHON="$(command -v python)"`。

以下 `$MODEL` 指向训练 MJCF，`$EXP` 指向本次实验根目录，`$CFG` 指向生成的配置目录。定义方式见完整流程。执行 GPU 作业前检查 `nvidia-smi`，只选择无计算任务的 GPU；主机运行也保留三个离线资产环境变量。

## 动作准备

### convert_l0_bvh_to_npz.py

把一个 BVH 或一个目录中的 BVH 转为 50 fps 的参考 NPZ。只支持已重定向到 L0 机器人骨架的 Blender 导出，不会把任意人体骨架自动重定向。

支持直接以 `base` 为根，或在静止单位 `__0` 下放置 `base`。兼容已知拼写 `left_eblow_roll_joint`，按名称映射到规范的 `left_elbow_roll_joint`；两种拼写同时存在时拒绝转换。报告中的 `root_convention` 和 `joint_name_aliases` 记录采用的根约定与别名，输出仍保持规范关节顺序。

```bash
python projects/mimic-lite/scripts/convert_l0_bvh_to_npz.py \
  --input /absolute/path/L0_hello1.bvh --output "$EXP/npz" \
  --model "$MODEL" --fps 50
```

`--input` 目录模式不递归，嵌套 `ACT-*` 目录需分别处理。`--output` 是目录，拒绝覆盖同名动作。输出有 NPZ、`reports/<动作名>.json` 和 `conversion_summary.json`，包含角度越界和旋转投影等信息。使用 CPU，依赖 NumPy、MuJoCo；保留动作速度，但不会生成 `foot_contact` 标签。

### convert_l0_v2_qpos_dataset.py

把含 `joint_pos`、`root_pos`、`root_quat_w`、`fps` 的 NPZ 目录打包成训练数据集。

```bash
python projects/mimic-lite/scripts/convert_l0_v2_qpos_dataset.py \
  "$EXP/npz" "$EXP/dataset" --mjcf "$MODEL"
```

前两个参数是输入、输出目录，输出为 `manifest.json` 和 `motions/*.npz`。输出 NPZ 仅保存 `qpos`，不要把它当成保留全部字段的转换结果。需要完整字段时，在生成 manifest 后复制原 NPZ 到 `motions/`。要求输入具有统一 50 fps 和规范关节顺序；不会按每段输入帧率自动重采样。`--overwrite` 会删除整个既有输出目录，新手应使用新目录而不加该参数。

## 训练入口

### batch_train_emotions_primary.sh / batch_train_emotions_remaining.sh

分别选择 affectionate / angry / calm / curious / excited，以及其他组。共用 `train_emotion_batch.py`，从同一 base PT 为每个动作启动独立的标准 `train.py`；沿用最新从 base 配方的 5000 次预算、自适应 LR、平台期早停和择优设置。配方 `batch.exclude_motions` 明确排除本次不训练的动作；其余动作缺少 NPZ 就拒绝正式训练，输入复制到实验目录后固定，不修改 dataset。

`--prepare-only` 只准备配置，`--run-prepared --batch-root DIR` 运行完整清单；`--motion 组名/动作名` 可只训练一个精确动作；其余参数为 `--gpu`、`--batch-root`、`--dataset-root`、`--base-pt`。Python 入口另需 `--recipe`，shell 已分别设置。配置、四个明确排除动作、默认值及两批串行命令见 [Emotion 微调指南](emotion-batch-finetune.md)。

### prepare_l0_motion_finetune.py

将动作 Task 与真实基础 PT 的训练配置结合，生成可交给标准 `train.py` 的完整配置。它只做 CPU 文件检查与配置准备，不初始化仿真，也不训练或导出。

```bash
python projects/mimic-lite/scripts/prepare_l0_motion_finetune.py \
  --task tracking-act-0002-l0 \
  --checkpoint "$ROOT/checkpoints/base_o47xcbco/checkpoint_10000.pt" \
  --dataset-root "$ROOT/dataset" --output-dir "$EXP" \
  --num-envs 256 --total-iters 500
```

`--task` 是现有 `tracking-act-*` YAML 的文件名，不带扩展名；`--output-dir` 是实验根目录。其余参数可覆盖默认基础模型路径、数据根目录、256 环境与 500 次更新。Task 在内部引用的 `L0_DATASET_ROOT` 由脚本设为传入的绝对路径。

输出 `configs/base_resolved.yaml`、`task_resolved.yaml`、`finetune.yaml`、`evaluation.yaml` 和 `preparation.json`。拒绝覆盖已有准备文件；不修改原 PT 或 NPZ。检查 qpos、帧率、canonical manifest、有限值和源算法，保留源模型网络/观测/控制设置，只合入动作选择和全身目标等设置。关闭旧数据的 PACE/STAR、镜像与标签依赖；无标签情况下移除飞行 reward，因为仅设置 `enabled=false` 仍会计算统计。

只支持兼容普通 PPO；PPO-ROA 应先通过标准 student 转换入口处理。`--control-config PATH` 合入训练控制参数，但生成配置中的 `early_stop` / `select_best` 始终关闭，需在正式训练时明确开启。脚本的准备成功不等于权重已在环境中加载成功，必须随后做 16 环境、2 次更新的 smoke。已有运行记录见微调与早停指南，各动作仍需独立验收。

### train.py

主线 PPO/PPO-ROA 训练入口：创建仿真环境，采样 rollout，优化模型并保存 checkpoint。默认配置是 `cfg/train.yaml`，任务默认指向 G1，普通 L0 命令需显式选择 L0。

```bash
python projects/mimic-lite/scripts/train.py \
  task=tracking-base-l0 task/motion=l0/filtered_v1 backend=mjlab \
  task.num_envs=16 total_iters=2 wandb.mode=disabled \
  hydra.run.dir="$EXP/smoke"
```

上例要求历史 `filtered_v1` 数据路径实际存在。当前 ACT 动作通过 Task YAML 和准备脚本生成完整微调配置，不沿用这个历史数据命令。关键参数：`checkpoint_path` 选择 `.pt`；`checkpoint_load_mode=transfer` 开启新微调，过滤旧训练进度、优化器和 PACE 状态；`resume` 接续旧训练状态；`total_iters` 是本次更新次数，不是动作帧数；`task.num_envs` 是并行机器人数量。`checkpoint_interval`、`upload_interval` 都会触发保存，离线模式仍可能调用 W&B 的本地保存接口。

产物包括 `.hydra/`、`cfg.yaml`、离线/禁用模式的 `metrics.jsonl`、`tensorboard/` 和 `checkpoint_latest.pt` 链接。实际 checkpoint 可在 W&B 本地 run 子目录，使用最新链接定位。TensorBoard 默认启用；不是每个仿真步骤都会生成一个曲线点。

可选控制接口为 `training_control.early_stop=false` / `training_control.select_best=false`，均默认关闭，缺少节点的旧配置也保持原行为。开启任一功能后独立评测当前 Task 的全部训练动作；开启择优时结束后的 `checkpoint_latest.pt` 指向推荐验证模型，`checkpoint_last.pt` 保留末尾有限状态用于 resume。validate 无需区分训练模式。仅适用于普通 PPO、L0 V2 单阶段的该训练入口，参数和限定见[早停与择优指南](early-stopping-and-selection.md)。

`stop_on_target`、`stop_on_score_regression` 默认均为 true，前者控制达标停止，后者控制评分回撤停止；它们不是 `early_stop` 的替代开关。当前两份 ACT0002 自适应配方显式设为 false，保留平台期与异常终止保护。`max_train_seconds=0` 不限制时长，正数在更新边界检查。平台期进展与 best 资格分开，但共用独立评测报告，不额外启动评测。

### train_pretrained_finetune.sh 与 smoke_training_control.sh

微调 Bash 入口新增 `--early-stop BOOL`、`--select-best BOOL` 和 `--control-config PATH`，两项开关默认 false，覆盖参数不会自行打开开关；只有正式训练接入控制，内置 smoke 与容量检查保持关闭。该脚本仍按单动作 Task 准备配置，命令见[微调指南第 14 节](pretrained-finetune.md#14-可选早停与模型择优)。

新增独立冒烟入口 `bash projects/mimic-lite/scripts/smoke_training_control.sh`，默认 16 环境、2 次更新并关闭两项功能。明确指定 `--early-stop true` / `--select-best true` 才检查对应短配方；`--cpu-tests` 加入 focused CPU 回归，`--validate` 加入完整导出、打包及确定性 sim2sim。启用路径的放宽门槛仅是测试条件，不能用于生产质量验收。审阅检查入口见批量指南。

### 批量训练、绘图和批量验证

`train_all_pretrained_finetune.sh` 顺序启动七个已有 Task，默认 4096 环境、1500 更新，控制开关默认 false；显式传递控制参数，并保存真实停止信息和成套模型来源。`plot_pretrained_finetune.py` 读取实际 TensorBoard、训练 cfg 及控制历史，支持 `--tuned-pt` 标明验证选定的模型；原奖励图与 CSV 保留，新增择优图和模型来源 JSON。

`validate_pretrained_finetune.sh` 支持 `--plots-only`、`--no-plots`、`--plot-window`、`--plot-output`、`--plot-pdf`，正常验证固定模型实体、严格核对权重并保存来源 manifest。两个验证脚本都支持 `--checkpoint latest|best|last`，不传保持原行为；所选 best/last 缺失不回退。单次显式选择与 `--tuned-pt` 互斥，并覆盖环境变量 `TUNED_PT`。`validate_all_pretrained_finetune.sh` 对匹配模型和配置的结果复用，部分失败通过 `--retry-partial` 写入独立恢复目录；默认串行，显式允许 auto 并发，使用 GPU 调度锁和每阶段显存检查。所有命令和限定见[批量指南](batch-training-validation.md)。

### train_batch_lower_recovery.sh / .py

七个动作共享时间预算的专用批量训练入口，默认从原始 base PT 分别做 transfer。shell 激活 `CONDA_SH` / `CONDA_ENV` 并设置离线变量，把全部参数传给 Python；不能把它的选项传给通用 `train_all_pretrained_finetune.sh`。

参数为 `--gpu`、`--batch-root`、`--config-csv`、`--base-pt`、`--dataset-root`、`--budget-hours`、`--prepare-only`、`--check-only`、`--check-tasks`。后两种 only 模式互斥；`--check-tasks` 只限制 check-only 的 GPU 检查范围，准备阶段仍处理全部七个动作。每次要求新输出目录，失败后不会自动续跑。CSV 默认 12.5 小时、各 4000 次预算，保留该历史批次的达标/回撤早停设置，区别于新的 ACT0002 两份自适应配方。完整说明见[专用批量配方](pretrained-finetune.md#157-七任务共享总时间预算的专用配方)。

### experiment_state.py 与 test_validate_all.py

`experiment_state.py` 是集成脚本调用的来源记录工具，子命令为 `begin`、`finish`、`matches`、`outcome`、`train-request`、`train-marker`、`train-matches`、`relocate-links`；参数见命令行参考。它会读写 manifest / marker，日常优先运行集成入口，不手工伪造完成状态。

`test_validate_all.py` 是使用临时实验、假 GPU 与假验证器的 CPU 回归测试，运行 `python projects/mimic-lite/scripts/test_validate_all.py`，不启动真实评测或训练。

### eval_training_control.py

由启用控制的 `train.py` 自动调用的独立评测进程，读取完整训练配置、固定动作 panel 和真实候选 PT，输出首 episode 物理误差、严格完成率、异常原因和种子记录。其参数为 `--config`、`--panel`、`--checkpoint`、`--output`。一般无需手动启动；原 `eval.py` 和 validate 输出逻辑保持不变。

### train-off_policy.py

为 SAC、Fast SAC、Fast TD3 等带 replay buffer 的算法采样和训练，也读取 `cfg/train.yaml`，但要求选用相应的 off-policy 配方，例如 `cfg/exp/fast-sac/train.yaml` 对应的 `+exp=fast-sac/train`。关键采样参数是算法的 `collect_steps`，不同于 PPO 的 `train_every`。

输出 checkpoint、配置和训练日志。它不是加载 PPO `.pt` 后继续训练的替代入口，不能为了更快而直接更换算法。当前单动作 PPO 微调不使用它。

### train_sequential.py

按 `cfg/train_sequential.yaml` 中的 `stages` 顺序启动训练子进程，并将上阶段 checkpoint 传给后续阶段。`script` 选择被启动脚本，`nproc_per_node` 控制进程数，`tag` 控制标识。默认有多卡设置，应先检查所有使用的 GPU。

输出放在指定 Hydra 目录的 `stages/` 子目录。适合熟悉阶段配方后串联 PPO-ROA 流程，单动作微调用一次 `train.py` 更容易排错。跨算法阶段需要兼容 checkpoint，不能靠顺序调度器自动转换。

### convert_roa_student_checkpoint.py

把 PPO-ROA 的 `encoder_student` / `actor_student` 转为普通 PPO 可加载的 student 结构，保留必要的 normalization。

```bash
python projects/mimic-lite/scripts/convert_roa_student_checkpoint.py \
  task=tracking-base-l0 task/motion=l0/filtered_v1 backend=mjlab \
  src_checkpoint=/absolute/path/roa.pt dst_checkpoint="$EXP/student.pt" \
  hydra.run.dir="$EXP/convert_student"
```

读取 `cfg/convert_roa_student.yaml`。实际需使用与源模型匹配的 motion、网络和任务配置；详见根 README 第 4.5 节。该转换创建环境和目标网络，不是简单重命名，也不是 ONNX 转 PT。转换前检查 GPU 占用。

## 观察与评价

### play.py

加载 `.pt` 在训练环境中播放，也负责标准策略 ONNX 导出。默认读取 `cfg/play.yaml`，但单动作流程使用从实际 checkpoint 生成的完整 YAML。

```bash
python projects/mimic-lite/scripts/play.py \
  --config-path "$CFG" --config-name evaluation \
  task.num_envs=1 render_seconds=10 ++render_path="$EXP/videos/play.mp4" \
  hydra.run.dir="$EXP/play"
```

`render_seconds>0` 录制有限长度视频；`0` 是不录像的无限播放循环，需要手动停止。有桌面才使用 `headless=false`。无窗口录像还需启用 `app.enable_cameras` 和 `task.enable_cameras`。

导出使用 `export_policy=true export_only=true`。输出固定在 `scripts/exports/<task.name>/`，包含 `.onnx` 和同名 `.yaml`，不会自动写入 Hydra run 目录。`++export_name_suffix=...` 区分产物；以终端打印的路径为准。ONNX 不能继续训练。

### eval.py

固定步数的 checkpoint 评测，输出 TensorDict `.pt` 和 JSON 汇总。

```bash
python projects/mimic-lite/scripts/eval.py \
  --config-path "$CFG" --config-name evaluation \
  task.num_envs=64 ++eval_steps=1000 \
  ++eval_output="$EXP/eval/rollout.pt" \
  ++eval_summary_output="$EXP/eval/summary.json" \
  hydra.run.dir="$EXP/eval/run"
```

结果包含进度、episode 结束情况、奖励统计和部分终止原因。固定步数可能截断长动作，多动作数据集也不保证等次数覆盖每个动作。当前 `success_rate` 把 `motion_timeout` 和 `root_pos_error` 都计入，因此不能直接当作严格动作完成率。汇总查不到对应误差统计键时会填 0，不能解释为完美跟踪；统计值还受该项 weight 影响。误差组 `_enabled_=false` 表示不加入优化奖励，已有项仍会计算统计，评价时不要改变组开关导致 critic 维度变化。

### stratify_l0_motions.py

为 PACE/STAR 按动作片段试验并分类，输出 mastered/challenging 分层 JSON。读取 `cfg/stratify_l0.yaml`，要求 `tracking-pace-star-l0` 的 command 接口。

```bash
python projects/mimic-lite/scripts/stratify_l0_motions.py \
  task=tracking-pace-star-l0 task/motion=l0/filtered_v1 backend=mjlab \
  checkpoint_path=/absolute/path/student.pt motion_role_output="$EXP/roles.json" \
  stage1_upper_position_scale="$SCALE" \
  hydra.run.dir="$EXP/stratify"
```

`$SCALE` 必须是源模型实际达到的上肢课程幅度，读取方式见根 README 第 4.2 节。重要参数还有 `stratify_trials`、`stratify_clip_seconds` 和 mastery 阈值。分层文件关联当前数据、片段和模型，换成自己的动作后应重新生成。普通单动作微调不需要此步骤。

### verify_l0_reference_mirror.py

验证参考动作镜像与关节/身体映射，读取配置并生成验证产物。

```bash
python projects/mimic-lite/scripts/verify_l0_reference_mirror.py \
  --config /absolute/path/resolved.yaml --output-dir "$EXP/mirror_check"
```

配置必须提供有效的 `task.command.motion_cfgs` 和 `motion_role_path` 分层文件。该入口在 CPU 上验证，不能替代实际模型的跟踪评价；当前流程不启用镜像。

## 部署与独立仿真

### deploy/export_motion_to_onnx.py

单个 NPZ 转参考 motion ONNX，包含时序、关节参考和由机器人模型计算的身体状态。

```bash
python projects/mimic-lite/scripts/deploy/export_motion_to_onnx.py \
  --motion-file "$EXP/npz/L0_hello1.npz" --model "$MODEL" \
  --target-fps 50 --output-path "$EXP/onnx/reference_motion.onnx"
```

输入是完整转换 NPZ，输出是参考动作，不是策略。换动作必须重新导出参考并重新打包。

### deploy/prepare_robot_deploy_onnx.py

将原生策略/动作转换成部署所需的 ONNX 中间文件，包括图接口兼容处理。主要参数为 `--policy`、`--motion`、`--policy-output`、`--motion-output` 和 `--opset`。由下面的标准包装 shell 自动调用，通常不用手工执行。它不会修复不兼容的网络维度或错误动作缩放。

### deploy/build_monolithic_robot_policy.py

构建控制器需要的一输入策略图和动作图，并生成 `rl_config.yaml`。参数为 `--policy`、`--policy-config`、`--motion`、`--policy-output`、`--motion-output`、`--config-output`。从同名导出 YAML 按关节名读取并重排 PD、默认关节角和 action scale；motion ONNX 也按元数据中的关节名重排为控制器顺序。由标准包装 shell 调用。

### deploy/monolithic_policy_config.py

供打包器导入的辅助模块，不是独立命令行程序。读取并按控制器关节名解析 action scale、PD 和默认关节角，拒绝缺失、重复、非有限、非法增益或正则多重匹配。遇到其校验错误应核对导出 YAML，不要绕过断言。

### deploy/prepare_monolithic_deploy.sh

规范打包入口，接受三个位置参数：策略 ONNX、参考 ONNX、输出目录。

```bash
export MIMIC_LITE_PYTHON="$(command -v python)"
bash projects/mimic-lite/scripts/deploy/prepare_monolithic_deploy.sh \
  "$EXP/onnx/policy.onnx" "$EXP/onnx/reference_motion.onnx" "$EXP/bundle"
```

要求策略同名 YAML 存在。生成 `policy.onnx`、`motion.onnx`、`rl_config.yaml` 和两个 `native_*_deploy.onnx` 中间文件。部署策略接口为 `obs[1,560] → actions[1,21]`，与原生双输入接口不同。它不生成 TensorRT engine；配置中的 `.trt` 文件名只是后续预期文件名。打包器从 YAML 复制实际策略的 PD、默认角和 action scale，仍应按根 README 第 9.1 节逐项核对。

### deploy/sim2sim.sh

规范独立仿真入口。`native` 模式运行原生双输入策略；`deploy` 模式运行控制器部署图。前者使用 `--motion`，后者使用 `--config` 和 `--reference-motion`，不可混用。

```bash
bash projects/mimic-lite/scripts/deploy/sim2sim.sh deploy \
  --policy "$EXP/bundle/policy.onnx" --config "$EXP/bundle/rl_config.yaml" \
  --reference-motion "$EXP/bundle/native_motion_deploy.onnx" \
  --duration 10 --headless --no-realtime --no-randomization
```

上例仅是接口示例，完整测试应使用动作真实时长。`--no-realtime` 只改变计算速度，`--duration` 是仿真秒数。录像和参考影子参数见完整流程。每次 launch 前检查 GPU 占用。

### deploy/run_l0_v2_mimic_lite_onnx_mujoco.py

`sim2sim.sh native` 调用的原生 runner，输入 `--policy` 和 `--motion`；可选 `--provider auto|cpu|cuda`、`--model`、`--control-dt`、`--physics-dt`、`--duration`。传入 `--reference-ghost` 后，MuJoCo viewer 会同时显示白色策略机器人和青色半透明参考机器人；`--reference-ghost-color R G B A` 可调整颜色。标准原生接口是 `policy[399] + command[240] → action[21]`。通常通过 shell 调用；它与 monolithic runner 的录像和参数集合不同，应分别查看 `native --help`、`deploy --help`。

### deploy/validate_monolithic_sim2sim.py

`sim2sim.sh deploy` 调用的验证 runner。要求 `--policy`、`--config`、`--reference-motion`；支持 `--record-path`、`--reference-ghost`、`--action-delay`、`--action-alpha`、`--tn-motor`、随机化和显示选项。输出视频和根高度、倾角、关节、手端等统计。

`SIM2SIM_PASS` 表示程序运行完成，不等于动作质量合格。当前原始误差统计存在约一个控制周期的参考/实际时间差，比较时应使用同一口径。

### deploy/compare_action_scale_sim2sim.sh

分别使用历史硬编码缩放与导出缩放进行成对测试，输出 bundle、两组录像、日志和比较 CSV，可用 ffmpeg 生成并排视频。

```bash
bash projects/mimic-lite/scripts/deploy/compare_action_scale_sim2sim.sh \
  "$EXP/onnx/policy.onnx" "$EXP/onnx/policy.yaml" \
  "$EXP/onnx/reference_motion.onnx" "$EXP/scale_compare"
```

用于诊断缩放导致的行为差异；标准流程直接使用经核对的导出缩放。需要当前 Python 的 `MIMIC_LITE_PYTHON`，开始前检查 GPU。

## Stage 2.5 历史实验脚本

这组脚本是专门的“固定下肢参考、混合上身目标”实验，不是通用单 BVH 微调工具。源 checkpoint ID、45 个动作、225 个生成片段、两卡数量和作者绝对路径存在硬编码；直接在新机器运行会失败或使用错误路径。根 README 第 6.3 节给出复制到独立实验目录后适配的做法。

| 文件 | 输入和功能 | 输出或注意事项 |
| --- | --- | --- |
| `stage25/build_data.py` | `--model`、`--source`、`--output`；为恰好 45 个 NPZ 生成 5 种固定膝关节姿态，保留上身动作 | 225 个片段、manifest；根和下肢固定，不能保留原跳跃/起立动作 |
| `stage25/prepare_runtime.py` | 从固定 `source_inputs/k16190jj_checkpoint_10000.pt` 提取配置，并核对源模型和生成数据 | `inputs/finetune.yaml`、评测配置和准备记录；是固定实验脚本，非通用参数工具 |
| `stage25/train_entry.py` | 包装标准训练入口，核验源配置并记录固定下肢和上身模式选择的审计 | 训练 checkpoint 和审计文件；依赖其专用配置与目录 |
| `stage25/run.sh` | `prepare`、`smoke`、`capacity`、`train`、`verify <阶段>`；在 Docker 中安排 CPU 检查和双卡训练 | 实验日志、阶段检查；默认使用历史挂载路径和设备设置 |
| `stage25/pipeline.sh` | 依次运行 prepare、smoke、capacity、train，任一失败则停止 | pipeline 退出记录；不可绕过前置检查直接正式训练 |
| `stage25/test_stage25.py` | 检查姿态数据、下肢选择、reward 符号和单位 | CPU 验证 JSON；依赖 225 个片段及 `/workspace/` 绝对源码路径 |
| `stage25/test_mixed_upper.py` | 检查上身随机/motion 模式按 episode 选择及保持 | CPU 断言结果；验证概率，不要求每步恰好一半 |
| `stage25/verify_checkpoint.py` | 接受阶段标识，核对更新数、源权重及训练审计 | 阶段 verification JSON；依赖固定源 checkpoint 和实验目录 |
| `stage25/finetune.yaml` | 配置文件，不是可执行脚本；历史任务、数据路径和训练参数 | 不能当成适配所有 pretrained base model 的配置 |

需要这组实验时应先适配路径、源模型、动作数和 GPU 参数；当前单动作完整流程不调用它们。
