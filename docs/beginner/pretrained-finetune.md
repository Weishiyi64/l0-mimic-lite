# ACT 0002 基础模型动作微调完整流程

本例使用根目录 `dataset/ACT-0002/L0_hello1.npz`、任务 `tracking-act-0002-l0` 和 `checkpoints/base_o47xcbco/checkpoint_10000.pt`，在 `active_adaption` conda 环境中构建挥手动作的微调流程。已有 NPZ 不必重新转换，已有 PT 可以作为训练初始化来源；其内部算法和接口仍需在准备阶段核对。

**ACT-0002、ACT-0003 已完成训练验证。** 下文保留可重复执行的完整流程；两个自动化脚本及默认参数见文末第 12 节。新实验的配置检查通过不等于训练验证通过。

其他动作见[动作 Task 映射](action-tasks.md)。ACT-0004 的敬礼与起立使用不同任务。每个动作应新建实验目录，并独立从基础模型初始化。

## 1 已有文件与本次构建

下面的 `dataset/`、`checkpoints/` 是本机外部资产，已被 `.gitignore` 和 `.dockerignore` 排除，克隆上游 `devel-sc` 或私人维护仓库的 `delvel-sc` 分支均不会获得这些文件。先拷贝自己的数据与基础模型，或按转换指南生成 NPZ 和 manifest，再执行准备和训练脚本。

```text
l0_mimic-lite/
├── dataset/ACT-0002/
│   ├── L0_hello1.bvh          已有原始动作
│   ├── L0_hello1.npz          已有转换后的动作
│   └── manifest.json         新增训练数据描述，读取当前目录 NPZ
├── checkpoints/base_o47xcbco/
│   ├── checkpoint_10000.pt    已有训练模型
│   ├── checkpoint_10000.onnx  已有推理模型
│   └── checkpoint_10000.yaml  已有导出参数
└── projects/mimic-lite/
    ├── cfg/task/tracking-act-0002-l0.yaml
    ├── scripts/prepare_l0_motion_finetune.py
    └── experiments/<日期>_ACT-0002_finetune/   实际执行后产生
```

Task YAML 定义动作选择和环境语义，不包含基础模型的完整网络结构。准备脚本读取 `.pt` 内的 `cfg`，保留源模型的网络、观测、控制接口和奖励组，合入 ACT-0002 的动作选择。这样可以避免直接用默认 PPO 网络加载现有模型导致维度不匹配。ONNX 和导出 YAML 不能替代这份训练配置。

本次明确改变上肢目标：从基础任务的随机上肢目标改为动作中的手臂和颈部参考。`tracking-base-l0.yaml` 本身不变。任务的下肢、上肢和颈部仍按名称分区，21 维动作顺序、缩放和 50 Hz 接口保持不变。

## 2 激活环境与设置路径

在 Bash 中从仓库根目录运行。每次新开终端都需要重新设置变量。`set -euo pipefail` 会在失败或变量未定义时停止；多行命令的反斜杠后不要加空格。

```bash
source /home/luvbot/miniconda3/etc/profile.d/conda.sh
conda activate active_adaption
cd /home/luvbot/SC/l0_mimic-lite
set -euo pipefail

export ROOT="$PWD"
export ACTION_ID=ACT-0003
export ACTION=L0_hello2
export TASK=tracking-act-0003-l0
export L0_DATASET_ROOT="$ROOT/dataset"
export L0_TRAIN_DATASET="$L0_DATASET_ROOT/$ACTION_ID"
export MOTION_NPZ="$L0_TRAIN_DATASET/$ACTION.npz"
export BVH="$L0_TRAIN_DATASET/$ACTION.bvh"
export BASE_PT="$ROOT/checkpoints/base_o47xcbco/checkpoint_10000.pt"
export EXP="$ROOT/projects/mimic-lite/experiments/$(date +%Y%m%d)_${ACTION_ID}_finetune"
export CFG="$EXP/configs"
export MODEL="$ROOT/projects/mimic-lite/mimic_lite/assets/l0_v2/xmls/l0_v2.xml"
export SIM_MODEL="$ROOT/projects/mimic-lite/mimic_lite/assets/l0_v2/xmls/l0_v2_sim2sim.xml"
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 MIMIC_LITE_LOCAL_ASSETS_ONLY=1
export MUJOCO_GL=egl

# 确认解释器有内容、输出版本，再检查依赖。
test -s "$(readlink -f "$(command -v python)")"
python --version
python - <<'PY'
import sys, torch, mujoco, mjlab, warp, hydra, tensorboard, onnx, onnxruntime
print('Python:', sys.executable)
print('PyTorch:', torch.__version__, 'CUDA:', torch.cuda.is_available())
print('MuJoCo:', mujoco.__version__)
assert torch.cuda.is_available(), 'MJLab GPU 训练需要可用 CUDA'
PY

aa-discover-projects
aa-project enable mimic_lite
```

检查注册输出指向当前仓库，不应指向同级备份。如果解释器为空、依赖 import 失败或项目未发现，先修复环境/安装与注册。仓库依赖基线见根 README 第 2 节；不要混用另一环境的 pip。

```bash
test -s "$BASE_PT"
test -s "$MOTION_NPZ"
test -s "$L0_TRAIN_DATASET/manifest.json"
test -s "$MODEL"
mkdir -p "$EXP/records" "$EXP/videos" "$EXP/onnx"
git rev-parse HEAD > "$EXP/records/source_commit.txt"
git status --short > "$EXP/records/source_status.txt"
python -m pip freeze > "$EXP/records/python_packages.txt"
sha256sum "$BASE_PT" "$MOTION_NPZ" "$L0_TRAIN_DATASET/manifest.json" \
  > "$EXP/records/source_sha256.txt"
```

这只是本地记录，不需要 commit 或 push。准备脚本拒绝覆盖已经生成的配置；重复实验使用新的目录，如 `<日期>_ACT-0002_finetune_v2`。

## 3 数据与任务配置检查

ACT-0002 的 manifest 使用 `motions_subdir: "."`，直接读取已有 NPZ；训练不会读取 BVH。Task 中 `filenames: [L0_hello1.npz]` 保证只采样此动作。无需调用 BVH 转换器，也无需打包和复制数据。以后新增 BVH 时仍使用根 README 第 3 节的标准转换流程，不要覆盖当前已正确转换的文件。

CPU 配置检查只核对 Task 继承、单文件选择、manifest 和关节顺序，不运行仿真：

```bash
python -m unittest discover -s projects/mimic-lite/tests \
  -p test_l0_local_motion_tasks.py
```

可以先查看 ACT-0002 的默认继承结果：

```bash
python projects/mimic-lite/scripts/train.py \
  task="$TASK" backend=mjlab --cfg job --resolve \
  > "$EXP/records/task_preview.yaml"
```

`--cfg job --resolve` 只打印配置，不训练。这份默认合成配置还没有源 checkpoint 的网络结构，不能直接据此启动微调。叶任务已经选择 `l0/single_motion`；不要再传 `task/motion=l0/filtered_v1`，否则会把动作选择换回历史数据。

## 4 准备 ACT 0002 微调配置

```bash
python projects/mimic-lite/scripts/prepare_l0_motion_finetune.py \
  --task "$TASK" --checkpoint "$BASE_PT" \
  --dataset-root "$L0_DATASET_ROOT" --output-dir "$EXP" \
  --num-envs 256 --total-iters 500
```

这一步在 CPU 上读取文件和合成配置，不创建仿真、不训练、不导出。它检查实际 NPZ 的 `qpos[T,28]`、50 fps、有限值、根四元数，以及存在时的 `joint_names`；要求 PT 含 `cfg` 和 `policy`，算法为当前普通 PPO、机器人为 L0 V2、命令为兼容的 L0 command。

若源模型是 PPO-ROA，应先按根 README 第 4.5 节用标准 student 转换入口得到普通 PPO PT，再准备微调。准备脚本不会伪造网络配置或关闭严格权重加载。文件存在、名称匹配和 ONNX 可以推理，都不能证明 `.pt` 内部兼容。

输出如下：

| 文件 | 内容 |
| --- | --- |
| `configs/base_resolved.yaml` | 源 PT 中的实际训练配置 |
| `configs/task_resolved.yaml` | `tracking-act-0002-l0` 的完整继承结果 |
| `configs/finetune.yaml` | 源网络和接口加 ACT-0002 数据/目标语义，用于微调 |
| `configs/evaluation.yaml` | 同一动作从第 0 帧开始，覆盖整段动作的评价配置 |
| `configs/preparation.json` | 动作路径、帧数、时长、哈希和源算法；标记尚未验证环境加载 |

准备脚本保留源观测、网络、PD、action scale、随机化、其余奖励和终止条件。数据换为 ACT-0002，上肢 motion 概率为 1，训练起点随机，关闭失败回绕。它关闭旧 PACE/STAR、旧 motion role 和镜像，冻结 rollout normalization，并保留源 action noise。若源配置含需要接触标签的飞行 reward，会移除这些项及其 schedule；分相位 root-Z 终止会替换为普通 root-Z 误差终止。这些属于无标签数据适配，不代表跳跃专项配方。

学习率、网络结构和其余优化设置沿用源模型。256 环境、500 次更新是起步预算，未证明收敛；先测显存和行为，再决定调整。独立的 Task 只控制动作选择，源模型的实际环境细节以 `finetune.yaml` 为准。

打印实际训练配置供检查：

```bash
python projects/mimic-lite/scripts/train.py \
  --config-path "$CFG" --config-name finetune --cfg job --resolve \
  > "$EXP/records/finetune_resolved.yaml"
```

这时不要再附加 `task=...` 或 `task/motion=...`，因为使用的是已经生成的完整配置。应确认 `checkpoint_load_mode=transfer`、数据仅含 `ACT-0002/L0_hello1.npz`、上身参考概率为 1；观测历史偏移和输入维度必须与源模型一致。

## 5 先做 smoke 与容量检查

每次 GPU 作业前查看 `nvidia-smi`，选择没有活跃计算任务的卡。以下假定 GPU 0 空闲；没有空闲卡就停止 launch。

```bash
nvidia-smi
export CUDA_VISIBLE_DEVICES=0
python projects/mimic-lite/scripts/train.py \
  --config-path "$CFG" --config-name finetune \
  task.num_envs=16 total_iters=2 checkpoint_interval=2 upload_interval=2 \
  wandb.mode=disabled hydra.run.dir="$EXP/smoke" \
  2>&1 | tee "$EXP/records/smoke.log"

export CHECK_PT="$EXP/smoke/checkpoint_latest.pt"
python - <<'PY'
import os, torch
from collections.abc import Mapping
state = torch.load(os.environ['CHECK_PT'], map_location='cpu', weights_only=False)
assert 'policy' in state and 'cfg' in state
count = 0
def check(value):
    global count
    if isinstance(value, torch.Tensor):
        count += 1
        assert torch.isfinite(value).all(), 'checkpoint 出现 NaN/Inf'
    elif isinstance(value, Mapping):
        for v in value.values(): check(v)
    elif isinstance(value, (list, tuple)):
        for v in value: check(v)
check(state['policy'])
assert count > 0
print('FINITE_CHECKPOINT_PASS', count, '个张量')
PY
```

必须完成初始化、rollout、优化和有限 checkpoint 保存，只打印配置不算通过。再检查正式环境数能否运行：

```bash
nvidia-smi
python projects/mimic-lite/scripts/train.py \
  --config-path "$CFG" --config-name finetune \
  task.num_envs=256 total_iters=2 checkpoint_interval=2 upload_interval=2 \
  wandb.mode=disabled hydra.run.dir="$EXP/capacity" \
  2>&1 | tee "$EXP/records/capacity.log"
```

容量检查后同样检查 `capacity/checkpoint_latest.pt` 的有限性。显存不足则减少环境数，另建容量检查目录重试。正式训练仍从基础模型初始化，不加载 smoke/capacity 模型。

## 6 正式微调与过程可视化

```bash
nvidia-smi
python projects/mimic-lite/scripts/train.py \
  --config-path "$CFG" --config-name finetune \
  task.num_envs=4096 total_iters=500 wandb.mode=offline \
  hydra.run.dir="$EXP/train" \
  2>&1 | tee "$EXP/records/train.log"

export TUNED_PT="$EXP/train/checkpoint_latest.pt"
test -s "$TUNED_PT"
readlink -f "$TUNED_PT"
```

训练过程中在另一个终端激活同一环境，设置本次 `EXP` 的绝对路径，再启动 TensorBoard：

```bash
tensorboard --logdir "$EXP/train/tensorboard" --host 127.0.0.1 --port 6006
```

本机浏览器访问 `http://127.0.0.1:6006`；远程训练时在本机执行 `ssh -L 6006:127.0.0.1:6006 用户名@服务器` 后访问同一地址。看曲线不需要另起 GPU play/eval 作业。

关注 tracking、arm/hand/neck/head、episode 长度、termination、policy/critic loss、entropy、KL 和性能。不同源配置的 tag 可能不同，可以搜索关键词。总 return 上涨不能证明挥手更准确；NaN/Inf、提前结束和跌倒先查数据、模型配置和实际视频。

`train/metrics.jsonl` 保存离线数字记录，`tensorboard/` 保存事件，`.hydra/` 和 `cfg.yaml` 保存配置。`checkpoint_latest.pt` 可能是指向本地 W&B run 文件的链接，应保留其实际目标。offline 不上传，不需要 W&B 登录。

如果继续同一任务，用自己的 `TUNED_PT` 和 `checkpoint_load_mode=resume`，另设 run 目录；本次 `total_iters` 是追加执行的更新预算。针对另一个动作独立微调时继续使用原 `BASE_PT`，不要把 resume 与新动作 transfer 混淆。可执行的续训步骤见第 13 节。

## 7 统一评价与结果展示

准备阶段已生成 `evaluation.yaml`：从动作第 0 帧开始，`eval_steps` 和最大 episode 长度覆盖整段动作。基础和微调模型使用同一配置、seed 和参考语义，正式训练退出后依次评价和录像。

```bash
mkdir -p "$EXP/evaluation"
SECONDS_TO_RENDER=$(python - <<'PY'
import os, numpy as np
with np.load(os.environ['MOTION_NPZ'], allow_pickle=False) as z:
    print(len(z['qpos']) / 50.0)
PY
)
for TAG in base tuned; do
  if [ "$TAG" = base ]; then PT="$BASE_PT"; else PT="$TUNED_PT"; fi
  nvidia-smi
  python projects/mimic-lite/scripts/eval.py \
    --config-path "$CFG" --config-name evaluation \
    checkpoint_path="$PT" seed=42 \
    eval_output="$EXP/evaluation/${TAG}_rollout.pt" \
    eval_summary_output="$EXP/evaluation/${TAG}_summary.json" \
    hydra.run.dir="$EXP/evaluation/${TAG}_run" \
    2>&1 | tee "$EXP/records/${TAG}_eval.log"

  nvidia-smi
  python projects/mimic-lite/scripts/play.py \
    --config-path "$CFG" --config-name evaluation \
    checkpoint_path="$PT" task.num_envs=1 seed=42 \
    app.enable_cameras=true task.enable_cameras=true \
    render_seconds="$SECONDS_TO_RENDER" ++render_path="$EXP/videos/${TAG}_play.mp4" \
    hydra.run.dir="$EXP/play_${TAG}" \
    2>&1 | tee "$EXP/records/${TAG}_play.log"
done
```

打开 `base_play.mp4` 和 `tuned_play.mp4`，比较整段挥手、手和头朝向、身体稳定、脚底接触、跌倒及提前重置。有 ffmpeg 时可拼接：

```bash
ffmpeg -i "$EXP/videos/base_play.mp4" -i "$EXP/videos/tuned_play.mp4" \
  -filter_complex '[0:v][1:v]hstack=inputs=2[v]' -map '[v]' \
  -an -shortest "$EXP/videos/base_vs_tuned.mp4"
```

录像结束后的 `Renderer.__del__` / `GLContext.__del__` 中出现 `EGL_NOT_INITIALIZED` 表示图形资源在 EGL display 终止后才被析构。环境成功初始化后必须标记为打开，play 通过 `finally` 显式关闭环境，包括导出提前返回、异常和 `Ctrl+C` 路径，避免依赖进程退出时清理。它与 checkpoint 权重是否有限无关；视频保存成功也不能替代资源释放检查。

JSON 包含 `summary`、`episode_summary` 和 `reward_stats`。`lafan_progress` 使用动作长度与评测 horizon 的较小值作分母，短评测可能产生误导；本例覆盖全动作。当前 `success_rate` 会把 `root_pos_error` 也计入，因此必须结合结束原因和视频，不能直接当严格完成率。汇总只列五类终止，不单列 root-Z；未出现的原因不等于没有发生。

已有误差项即使组 `_enabled_=false` 仍会计算统计；组开关决定是否计入优化奖励，不能为了看指标增加 reward group 导致 critic 维度变化。统计还受 weight 影响；缺失键可能被汇总填 0，不能当作完美跟踪。手端、头部、接触没有对应误差测量时注明缺失，并结合视频与日志。

ACT-0002 单动作结果不证明其他动作保留能力。需要保留基础模型能力时，补充原动作集、不同 seed 和代表性失败视频的评测。

### 7.1 交互查看 PT 模型行为（MJLab / Viser）

要查看实际训练环境中的 PT 策略，使用 `scripts/play.py`，沿用该实验的 `configs/evaluation.yaml`。当前 `backend=mjlab` 的交互视图是 **Viser 浏览器页面**；MuJoCo 原生桌面窗口的 ONNX sim2sim 入口见第 10.1 节。

新开终端时先按第 2 节激活 `active_adaption`、进入仓库并保留三个离线环境变量，然后指定已有实验。下面以续训实验为例；将 `EXP` 换成自己的实际目录：

```bash
export EXP="$PWD/projects/mimic-lite/experiments/20261013_motion_resume_01"
export CFG="$EXP/configs"
export TUNED_PT="$EXP/train/checkpoint_latest.pt"
export CUDA_VISIBLE_DEVICES=0

nvidia-smi
MUJOCO_GL=egl python projects/mimic-lite/scripts/play.py \
  --config-path "$CFG" --config-name evaluation \
  backend=mjlab checkpoint_path="$TUNED_PT" checkpoint_load_mode=eval \
  task.num_envs=1 seed=42 \
  headless=false app.headless=false \
  app.enable_cameras=false task.enable_cameras=false \
  export_policy=false export_only=false render_seconds=0 \
  hydra.run.dir="$EXP/interactive_play/$(date +%Y%m%d_%H%M%S)"
```

打开终端打印的 Viser 地址，通常为 `http://localhost:8080`，可以旋转、平移、缩放视角并切换场景显示选项。远程运行时按实际端口建立 SSH 转发，例如 `ssh -L 8080:127.0.0.1:8080 用户名@服务器`，再访问本机对应地址。

这里必须覆盖 `evaluation.yaml` 中的 `headless=true`；仅设置摄像头开关不会开启交互视图。`render_seconds=0` 表示不录像且持续 play，环境仍会按原有终止和重置逻辑运行。关闭浏览器页面不会停止策略进程，结束时在启动终端按 `Ctrl+C`。要观察基础模型，把 `checkpoint_path` 换成该实验 `configs/finetune.yaml` 中的 `checkpoint_path`；要看某个固定训练快照，则直接指定 `train/checkpoint_*.pt` 的实际路径。

## 8 导出策略与动作参考

```bash
nvidia-smi
python projects/mimic-lite/scripts/play.py \
  --config-path "$CFG" --config-name evaluation \
  checkpoint_path="$TUNED_PT" task.num_envs=1 \
  export_policy=true export_only=true ++export_name_suffix="$ACTION_ID" \
  hydra.run.dir="$EXP/export" \
  2>&1 | tee "$EXP/records/export.log"
```

导出在 `projects/mimic-lite/scripts/exports/<task.name>/`，不在 Hydra run 目录。将下面路径换成终端打印的实际文件，策略同名 YAML 必须一起保留：

```bash
export POLICY_SOURCE=projects/mimic-lite/scripts/exports/L0V2TrackACT0002/policy-j6i2embw-unknown-ACT-0002.onnx
test -s "$POLICY_SOURCE"
test -s "${POLICY_SOURCE%.onnx}.yaml"
```

如果导出输入为 `command_short`，在副本适配为打包器要求的 `command`，并检查数值一致性：

```bash
python - <<'PY'
import os, shutil
from pathlib import Path
import numpy as np, onnx, onnxruntime as ort
src = Path(os.environ['POLICY_SOURCE'])
dst = Path(os.environ['EXP']) / 'onnx/policy.onnx'
model = onnx.load(str(src))
assert {v.name for v in model.graph.input} in (
    {'policy', 'command'}, {'policy', 'command_short'}
), '只接受标准双输入 actor'
for v in list(model.graph.input) + list(model.graph.value_info):
    if v.name == 'command_short': v.name = 'command'
for node in model.graph.node:
    for i, name in enumerate(node.input):
        if name == 'command_short': node.input[i] = 'command'
onnx.checker.check_model(model)
onnx.save(model, str(dst))
shutil.copy2(src.with_suffix('.yaml'), dst.with_suffix('.yaml'))
a = ort.InferenceSession(str(src), providers=['CPUExecutionProvider'])
b = ort.InferenceSession(str(dst), providers=['CPUExecutionProvider'])
shapes = {v.name: v.shape for v in b.get_inputs()}
assert shapes == {'policy': [399], 'command': [240]}, shapes
assert [(v.name, v.shape) for v in b.get_outputs()] == [('action', [21])]
rng = np.random.default_rng(42)
for _ in range(32):
    feed = {v.name: rng.standard_normal(v.shape).astype(np.float32) for v in a.get_inputs()}
    adapted = {('command' if k == 'command_short' else k): v for k, v in feed.items()}
    old, new = a.run(None, feed)[0], b.run(None, adapted)[0]
    assert new.shape == (21,) and np.isfinite(new).all()
    np.testing.assert_array_equal(old, new)
print('POLICY_INPUT_ALIAS_PARITY_PASS')
PY

python projects/mimic-lite/scripts/deploy/export_motion_to_onnx.py \
  --motion-file "$MOTION_NPZ" --model "$MODEL" --target-fps 50 \
  --output-path "$EXP/onnx/reference_motion.onnx"
```

原生导出使用单环境向量 `policy[399] + command[240] -> action[21]`，此处只适配输入名称。第 9 节打包器先增加固定 batch 维度，再构建 `obs[1,560] -> actions[1,21]` 的部署策略。不能在原生检查处要求 `[1,399]` / `[1,240]`，也不能仅修改 ONNX shape 元数据来添加 batch。其他 shape 不符时检查源模型与导出配置，不能填零或裁剪输入绕过。换动作需重新导出参考和重新打包。

## 9 打包并核对控制参数

```bash
export MIMIC_LITE_PYTHON="$(command -v python)"
export BUNDLE="$EXP/bundle"
bash projects/mimic-lite/scripts/deploy/prepare_monolithic_deploy.sh \
  "$EXP/onnx/policy.onnx" "$EXP/onnx/reference_motion.onnx" "$BUNDLE"

python - "$EXP/onnx/policy.yaml" "$BUNDLE/rl_config.yaml" <<'PY'
import re, sys, yaml
import numpy as np
with open(sys.argv[1]) as f: source = yaml.safe_load(f)
with open(sys.argv[2]) as f: deployed = yaml.safe_load(f)['RobotCfg']
names = deployed['joint_order_isaac']
assert names == source['joint_names_simulation']
policy_names = source['policy_joint_names']
np.testing.assert_allclose(deployed['action_scale'],
    [source['action_scale'][policy_names.index(n)] for n in names], atol=1e-6)
for src_key, dst_key in [('joint_kp', 'kps'), ('joint_kd', 'kds')]:
    expected = []
    for name in names:
        matches = [v for pattern, v in source[src_key].items() if re.fullmatch(pattern, name)]
        assert len(matches) == 1, (name, matches)
        expected.append(matches[0])
    np.testing.assert_allclose(deployed[dst_key], expected, atol=1e-6, rtol=1e-6)
print('PD_AND_ACTION_SCALE_PASS')
PY
```

当前打包器使用固定旧 PD，核对失败时先查资产与部署差异，不继续声称接口一致。bundle 含 `policy.onnx`、`motion.onnx`、`rl_config.yaml` 和两个 native 中间文件；本地 sim2sim 不需要 TensorRT engine。

## 10 独立 sim2sim 与参考影子

使用动作真实时长做确定性对照。关闭随机扰动和随机延迟/平滑，保持 TN 电机、0.02 秒控制周期及 0.005 秒物理步长：

```bash
DURATION=$(python - "$BUNDLE/native_motion_deploy.onnx" <<'PY'
import onnx, sys
metadata = {p.key: p.value for p in onnx.load(sys.argv[1]).metadata_props}
print(metadata['duration_s'])
PY
)
nvidia-smi
bash projects/mimic-lite/scripts/deploy/sim2sim.sh deploy \
  --policy "$BUNDLE/policy.onnx" --config "$BUNDLE/rl_config.yaml" \
  --reference-motion "$BUNDLE/native_motion_deploy.onnx" \
  --model "$SIM_MODEL" --duration "$DURATION" \
  --physics-dt 0.005 --action-delay 0 --action-alpha 1 \
  --tn-motor --seed 42 --no-randomization --headless --no-realtime \
  --record --record-path "$EXP/videos/${ACTION_ID}_sim2sim_ghost.mp4" \
  --record-width 1280 --record-height 720 \
  --reference-ghost --reference-ghost-color 0.15 0.75 1.0 0.35 \
  2>&1 | tee "$EXP/records/sim2sim.log"
```

白色为实际机器人，青色为参考。检查挥手轨迹、手端、头部、脚底滑动、倾角和跌倒。`SIM2SIM_PASS` 表示程序完成，不代表跟踪质量达标。当前原始误差存在一个控制周期的参考/实际时间差，比较使用同一口径。

确定性结果通过后，再另做训练延迟、平滑和扰动对照；不要让随机化结果替代确定性结果。

### 10.1 MuJoCo 原生窗口交互式 sim2sim

完成第 8、9 节的导出和打包后，可以在具有桌面显示服务的终端打开 MuJoCo 原生 viewer。入口为 `sim2sim.sh deploy`，使用同一 bundle 的策略、配置和参考动作。`--no-headless` 开窗口，`--realtime` 按真实时间播放；桌面显示使用 `MUJOCO_GL=glfw`，覆盖第 2 节用于离屏录像的 `egl`。

```bash
export BUNDLE="$EXP/bundle"
export SIM_MODEL="$PWD/projects/mimic-lite/mimic_lite/assets/l0_v2/xmls/l0_v2_sim2sim.xml"
export MIMIC_LITE_PYTHON="$(command -v python)"

test -s "$BUNDLE/policy.onnx"
test -s "$BUNDLE/rl_config.yaml"
test -s "$BUNDLE/native_motion_deploy.onnx"
nvidia-smi
MUJOCO_GL=glfw bash projects/mimic-lite/scripts/deploy/sim2sim.sh deploy \
  --policy "$BUNDLE/policy.onnx" --config "$BUNDLE/rl_config.yaml" \
  --reference-motion "$BUNDLE/native_motion_deploy.onnx" \
  --model "$SIM_MODEL" --duration 0 \
  --physics-dt 0.005 --action-delay 0 --action-alpha 1 \
  --tn-motor --seed 42 --no-randomization \
  --no-headless --realtime --no-record
```

在窗口中用鼠标调整视角，关闭窗口即可结束。`--duration 0` 使仿真持续到窗口关闭；动作参考到末帧后保持末帧，**不会自动循环重播**。要从第 0 帧重播，结束后重新执行命令。若只想看一遍完整动作，将 `--duration 0` 换成第 10 节读取的 `--duration "$DURATION"`，时长到达后窗口自动关闭；也可用 `--duration 30` 观察 30 秒，其中动作结束后的部分用于观察末帧保持行为。

需要边看边录像时，把 `--no-record` 替换为以下参数，并为每次录像使用新文件名：

```bash
MUJOCO_GL=glfw bash projects/mimic-lite/scripts/deploy/sim2sim.sh deploy \
  --policy "$BUNDLE/policy.onnx" --config "$BUNDLE/rl_config.yaml" \
  --reference-motion "$BUNDLE/native_motion_deploy.onnx" \
  --model "$SIM_MODEL" --duration 0 \
  --physics-dt 0.005 --action-delay 0 --action-alpha 1 \
  --tn-motor --seed 42 --no-randomization \
  --no-headless --realtime --record --record-path "$EXP/videos/interactive_sim2sim_$(date +%Y%m%d_%H%M%S).mp4" \
  --record-width 1280 --record-height 720 \
  --reference-ghost --reference-ghost-color 0.15 0.75 1.0 0.35
```

上述参数接在同一条 sim2sim 命令后使用。当前 `--reference-ghost` 只叠加到录制视频，原生 viewer 窗口中只显示实际机器人。无桌面的 SSH 会话可以使用第 10 节的 `--headless --no-realtime --record`；原生窗口需要有效的桌面 `DISPLAY` 和 OpenGL 上下文，浏览器远程查看训练环境则使用第 7.1 节。

该 deploy 入口的 ONNX 推理使用 CPUExecutionProvider，仿真使用独立 MuJoCo，PT play 则使用 MJLab/CUDA。两者分别用于检查训练环境行为和导出后的部署行为，观察时继续核对关节顺序、缩放、控制周期及动作跟踪证据。

## 11 产物与完成条件

| 产物 | 用途 |
| --- | --- |
| `configs/*.yaml`、`preparation.json` | 源配置、任务配置、实际微调配置及数据检查记录 |
| `records/` | 输入哈希、版本、执行日志 |
| `smoke/`、`capacity/` | 流程和显存容量验证，不作为最终模型 |
| `train/checkpoint_latest.pt`、`tensorboard/`、`metrics.jsonl` | 微调模型和训练过程 |
| `evaluation/base_*`、`tuned_*` | 同动作前后指标 |
| `videos/` | 基础/微调 play、并排视频和 sim2sim 参考影子 |
| `onnx/`、`bundle/` | 导出的策略、参考与部署配置 |

实际完成条件是 CPU 检查通过，smoke 完成优化并保存有限模型，正式训练无数值异常，前后对照有完整动作质量证据，部署关节/PD/缩放/时序核对通过，独立仿真输出有限且行为合理。未执行的 gate 注明原因，不能以文件可加载或总奖励增加替代行为验收。

七个动作的 CPU 配置检查已通过，ACT-0002、ACT-0003 已完成训练验证；其余动作仍需独立完成相应 gate。全过程保留本地，无需远端提交。

## 12 Bash 脚本执行训练与验证

ACT-0002、ACT-0003 是已经完成训练验证的案例，不是脚本支持范围。训练脚本接受已有的 `tracking-act-*` 单动作 Task，数据目录和 NPZ 文件名由该 Task YAML 决定，不再按 ACT-0002/0003 建立固定映射。新增动作需先建立符合第 3、4 节约定的 Task、manifest 和 NPZ，准备脚本会检查真实数据与基础模型的兼容性。

两个入口分别为：

- `projects/mimic-lite/scripts/train_pretrained_finetune.sh`：依赖检查、输入版本记录、Task 配置预览、CPU 配置与数据准备、smoke、容量检查、正式微调。三个训练阶段独立从基础 PT 初始化，均检查输出 policy 张量有限性。
- `projects/mimic-lite/scripts/validate_pretrained_finetune.sh`：读取实验的 `configs/evaluation.yaml`、`preparation.json` 和 `finetune.yaml`，使用该实验实际 NPZ 与初始化模型进行前后评测、整段录像、导出、ONNX 输入别名一致性检查、PD/动作缩放核对、打包与确定性 sim2sim。有 ffmpeg 时生成并排视频。

### 配置方式与默认参数

可以修改脚本开头标有 `Edit these defaults` 的默认配置，也可以设置环境变量或传入命令行选项。优先级为：**命令行 > 环境变量 > 脚本默认值**。两个脚本支持 `--help` 和 `--print-config`；后者只打印选定设置，不激活环境、不创建实验、不启动 GPU 作业。

不指定训练参数时，沿用第 2 节的实际默认数据：`tracking-act-0003-l0`，读取 `dataset/ACT-0003/L0_hello2.npz`。文档标题中的 ACT-0002 和实际默认变量不同，因此这里明确以实际命令为准。

| 命令行选项 | 环境变量 | 默认值 / 含义 |
| --- | --- | --- |
| `--task` | `TASK` | `tracking-act-0003-l0`，训练时选择已有 `tracking-act-*` Task，不带 `.yaml` |
| `--dataset-root` | `L0_DATASET_ROOT` | 仓库内 `dataset`，Task 从此根目录解析数据 |
| `--base-pt` | `BASE_PT` | 训练默认 `checkpoints/base_o47xcbco/checkpoint_10000.pt`；验证默认从实验 `finetune.yaml` 读取初始化模型 |
| `--exp` | `EXP` | 仓库内 `projects/mimic-lite/experiments/<当天日期>_<任务标签>_finetune`，默认任务标签为 `ACT-0003` |
| `--gpu` | `GPU_ID` | `0`，单张物理 GPU 编号或 UUID |
| `--min-free-gpu-mb` | `MIN_FREE_GPU_MB` | 验证专用，默认 `4096` MiB；每个 GPU 阶段启动前要求的可用显存 |
| `--seed` | `SEED` | `42`，训练和验证运行时使用的随机种子 |
| `--total-iters` | `TOTAL_ITERS` | `500`，训练优化更新次数，不是数据集 epoch 数 |
| `--num-envs` | `TRAIN_NUM_ENVS` | `4096`，正式训练并行环境数 |
| `--prep-num-envs` | `PREP_NUM_ENVS` | `256`，准备配置中的环境数 |
| `--capacity-num-envs` | `CAPACITY_NUM_ENVS` | `256`，容量检查环境数 |
| `--checkpoint-interval` | `CHECKPOINT_INTERVAL` | `100`，正式训练保存/上传周期，单位为更新次数；offline 不联网上传 |
| `--early-stop` | `EARLY_STOP` | `false`；显式传 `true` 才启用整个正式训练任务的早停 |
| `--select-best` | `SELECT_BEST` | `false`；显式传 `true` 才在结束时把 latest 指向验证择优模型 |
| `--control-config` | `CONTROL_CONFIG` | 空；可选的绝对 YAML 路径，覆盖评测频率、门槛和 patience 等参数 |
| `--tuned-pt` | `TUNED_PT` | 验证专用，默认 `$EXP/train/checkpoint_latest.pt`；可指定任意已保存的 `checkpoint_*.pt` 实际路径 |
| `--checkpoint latest\|best\|last` | 无 | 验证专用，显式选择 `$EXP/train/checkpoint_<类型>.pt`；覆盖环境变量 `TUNED_PT`，不能与 `--tuned-pt` 同时传入 |
| `--conda-sh` | `CONDA_SH` | `/home/luvbot/miniconda3/etc/profile.d/conda.sh` |
| `--conda-env` | `CONDA_ENV` | `active_adaption` |

训练轮数、环境数、保存周期选项仅用于训练脚本。`EXP`、数据根目录、基础 PT 路径需为绝对路径。验证选择以准备产物为准，指定已有 `--exp` 即可验证其他动作，不必再提供该动作的 `--task`。验证的 `--task` / `TASK` 只影响未指定 `EXP` 时的默认目录选择；实际任务标签、导出后缀和录像文件名使用 `preparation.json` 中的任务，避免残留环境变量造成 ACT 标签错配。如显式指定验证 `--base-pt`，将使用该 PT 作为对照，需自行确认其与评测配置兼容。

smoke 固定为 16 环境、2 次更新；容量检查固定 2 次更新，两者关闭 W&B，并始终关闭早停和择优。正式训练使用 `wandb.mode=offline`，默认也关闭这两项功能。容量检查默认 256、正式训练默认 4096，沿用原文参数；256 的容量检查不能证明 4096 可运行，可设置 `--capacity-num-envs 4096` 提前检查正式规模。学习率、网络和其余优化设置仍保留基础 PT 的配置。

验证默认 seed 42，play 使用单环境，录像时长为实际 NPZ 帧数 / 50。确定性 sim2sim 使用参考真实时长、0.005 秒物理步长、0.02 秒控制周期、TN 电机、零延迟、alpha=1、无随机化以及 1280×720 参考影子录像。修改 seed 时建议训练、验证显式使用相同值。

`validate_pretrained_finetune.sh` 执行批量评测、录像和无窗口 sim2sim，没有交互窗口选项。需要交互查看时，单独执行第 7.1 节的 PT play 或第 10.1 节的 MuJoCo 原生窗口命令。

### 使用示例

从仓库根目录运行默认数据的流程，显式共用一个实验目录：

```bash
EXP="$PWD/projects/mimic-lite/experiments/$(date +%Y%m%d)_ACT-0003_finetune_v2"
bash projects/mimic-lite/scripts/train_pretrained_finetune.sh --exp "$EXP"
bash projects/mimic-lite/scripts/validate_pretrained_finetune.sh --exp "$EXP"
```

验证训练控制器已经选出的最优模型，可加 `--checkpoint best`；`--checkpoint last` 验证最后训练状态。未传新参数时，原有 `--tuned-pt`、`TUNED_PT` 和默认 latest 的优先级保持不变。`best` 不重新计算评分，也不会在 best 缺失、空文件或链接失效时退回 latest。`--print-config` 仅打印选择，不检查文件存在性：

```bash
bash projects/mimic-lite/scripts/validate_pretrained_finetune.sh \
  --exp "$EXP" --checkpoint best --print-config
bash projects/mimic-lite/scripts/validate_pretrained_finetune.sh \
  --exp "$EXP" --checkpoint best
```

`--exp` 仍须包含准备好的 `configs/`；只有 `train/cfg.yaml` 的 Hydra 直接训练目录不能直接运行完整验证。已有验证产物仍受覆盖保护，重复验证请使用新的验证目录或批量脚本的 `--retry-partial`。批量入口也接受相同的 `--checkpoint` 选项，按每个实验分别选择模型。

选择其他已有动作，配置 800 次更新、1024 环境，并先检查最终参数：

```bash
EXP="$PWD/projects/mimic-lite/experiments/$(date +%Y%m%d)_ACT-0010_finetune"
bash projects/mimic-lite/scripts/train_pretrained_finetune.sh \
  --task tracking-act-0010-l0 --exp "$EXP" \
  --total-iters 800 --num-envs 1024 --capacity-num-envs 1024 \
  --checkpoint-interval 50 --gpu 0 --seed 42 --print-config

# 去掉 --print-config 后执行训练。
bash projects/mimic-lite/scripts/train_pretrained_finetune.sh \
  --task tracking-act-0010-l0 --exp "$EXP" \
  --total-iters 800 --num-envs 1024 --capacity-num-envs 1024 \
  --checkpoint-interval 50 --gpu 0 --seed 42
bash projects/mimic-lite/scripts/validate_pretrained_finetune.sh \
  --exp "$EXP" --gpu 0 --seed 42
```

ACT-0004 两条动作分别选择 `tracking-act-0004-respect-l0`、`tracking-act-0004-standup-l0`，无需额外配置动作编号或文件名。环境变量方式也支持相同设置，例如：

```bash
TASK=tracking-act-0002-l0 TOTAL_ITERS=600 TRAIN_NUM_ENVS=2048 \
EXP="$PWD/projects/mimic-lite/experiments/$(date +%Y%m%d)_ACT-0002_finetune_v2" \
bash projects/mimic-lite/scripts/train_pretrained_finetune.sh
```

仅验证已有训练结果时，不需要再次训练：

```bash
bash projects/mimic-lite/scripts/validate_pretrained_finetune.sh \
  --exp "$PWD/projects/mimic-lite/experiments/<实际训练目录>" --gpu 0
```

### 验证训练过程中指定的 checkpoint（以 checkpoint_1000.pt 为例）

验证中途保存的模型，通过 `--tuned-pt` 指定该 PT，不需要等待训练结束。`--exp` 指定读取 `configs/` 和保存验证产物的目录；未传 `--tuned-pt` 时才默认读取该目录的 `train/checkpoint_latest.pt`。

以 `/home/luvbot/SC/l0_mimic-lite/projects/mimic-lite/experiments/batch_20261013_222313_3534567/tracking-act-0002-l0` 为例，`checkpoint_1000.pt` 实际保存在 `train/wandb/offline-run-20261013_222441-qln8bree/files/` 下。该实验已有 `evaluation/`、`play_base/`、`play_tuned/`、`export/` 和 `bundle/` 等验证产物，直接复用原目录会被脚本拒绝。为本次 PT 创建独立验证目录，并复制原实验的完整 `configs/`：

```bash
cd /home/luvbot/SC/l0_mimic-lite
SOURCE_EXP="$PWD/projects/mimic-lite/experiments/batch_20261013_222313_3534567/tracking-act-0002-l0"
PT_NUM="1000"

mapfile -t PT_MATCHES < <(
  compgen -G "$SOURCE_EXP/train/wandb/offline*/files/checkpoint_${PT_NUM}.pt"
)

if (( ${#PT_MATCHES[@]} == 1 )); then
  TUNED_PT="${PT_MATCHES[0]}"
  printf 'TUNED_PT=%s\n' "$TUNED_PT"
else
  unset TUNED_PT
  printf '错误：checkpoint_%s.pt 匹配到 %s 个文件，需要唯一匹配。\n' \
    "$PT_NUM" "${#PT_MATCHES[@]}" >&2
fi
VALIDATE_EXP="$PWD/projects/mimic-lite/experiments/$(date +%Y%m%d)_ACT-0002_validate_pt1000_$(date +%H%M%S)"

ls -lh "$TUNED_PT"
mkdir "$VALIDATE_EXP" && cp -a "$SOURCE_EXP/configs" "$VALIDATE_EXP/"

# 仅打印所选参数，核对 EXP 与 TUNED_PT；此命令不会启动验证。
bash projects/mimic-lite/scripts/validate_pretrained_finetune.sh \
  --exp "$VALIDATE_EXP" --tuned-pt "$TUNED_PT" \
  --gpu 0 --seed 42 --no-plots --print-config
```

确认 PT 文件存在、配置复制成功后，在同一个 Bash 终端执行完整验证：

```bash
nvidia-smi
bash projects/mimic-lite/scripts/validate_pretrained_finetune.sh \
  --exp "$VALIDATE_EXP" --tuned-pt "$TUNED_PT" \
  --gpu 0 --seed 42 --no-plots
```

本例只复制了配置，新的验证目录没有 `train/tensorboard`，因此使用 `--no-plots` 跳过训练曲线报告；评测、录像、导出、打包和确定性 sim2sim 仍全部执行。`--gpu 0` 可改为所选物理 GPU，脚本在每个 GPU 阶段前检查至少 `4096 MiB` 可用显存，训练仍在运行时也按此门槛检查。

实际任务和动作沿用复制的 `preparation.json`、`evaluation.yaml`，无需另外传 `--task`。默认对照模型来自 `finetune.yaml` 的 `checkpoint_path`；本次 `tuned_*` 结果对应指定的 `checkpoint_1000.pt`。`--print-config` 尚未读取准备配置，显示的 `TASK` 和 `BASE_PT` 可能仍是脚本默认值，此处用于核对 `EXP` 与 `TUNED_PT`。复制配置不会改写其中的绝对路径，迁移实验后需先核对数据和基础 PT 路径。

所有本次验证结果保存在 `$VALIDATE_EXP`：重点查看 `evaluation/base_summary.json`、`evaluation/tuned_summary.json`、`videos/base_vs_tuned.mp4`（有 ffmpeg 时生成）、`videos/tracking-act-0002-l0_sim2sim_ghost.mp4` 和 `records/sim2sim.log`。验证其他迭代的模型时，替换 `TUNED_PT` 为对应文件，并新建验证目录；不要把 `--base-pt` 当作待验证模型参数，它选择的是对照模型。

脚本从自身位置定位仓库，自动激活环境、注册项目，并保持资产离线设置。训练脚本每次 GPU 作业前打印 `nvidia-smi` 并检查所选卡的活跃计算进程；发现计算占用就停止。验证脚本允许共享 GPU，每个评测、录像、导出和 sim2sim 阶段前检查可用显存，默认至少 `4096 MiB`，不足或查询失败就停止。可用 `--min-free-gpu-mb 6144` 或 `MIN_FREE_GPU_MB=6144` 调整门槛；它是启动检查，不会预留显存，也不保证所有配置都能运行，共享作业还会影响运行速度。

训练拒绝覆盖已有 `configs/`、`smoke/`、`capacity/` 或 `train/`；验证拒绝覆盖已有评测、play、export、策略副本或 bundle，但允许复用上次启动检查失败留下的空 `evaluation/`。已有验证产物时，重跑应使用新的实验目录；仅重新验证时可复制原实验的整个 `configs/` 到新 `EXP`，并通过 `--tuned-pt` 指向原训练模型。新目录没有训练日志时需同时传 `--no-plots`，如上面的 checkpoint_1000 示例。脚本失败后立即停止，不自动跳过必需步骤或恢复训练。

产物见第 11 节。验证自动识别本次唯一后缀导出的 ONNX/YAML，实际源路径记录在 `records/policy_source.txt`。TensorBoard 按第 6 节在另一终端启动。脚本结束表示流程与数值/接口检查完成；动作质量仍需结合 `evaluation/*_summary.json`、日志、前后视频及 sim2sim 视频验收，缺失指标不能视为零误差。

## 13 Resume 已有实验继续训练

继续同一动作时使用该实验的训练 PT 和 `checkpoint_load_mode=resume`，不重新运行 `prepare_l0_motion_finetune.py`，也不使用第 12 节训练 Bash 脚本：该脚本面向新动作微调，三个阶段使用的是 `transfer`。把已有训练结果传给它的 `--base-pt` 仍是重新初始化微调，不等于 resume。

普通 PPO 的 resume 会加载权重、归一化状态，以及 checkpoint 中存在的优化器状态、学习率、更新计数和 `last_iter`。`total_iters=300` 表示再执行 300 次更新，不是训练到累计第 300 次；默认关闭早停择优时，新目录内 checkpoint 文件名和部分日志步数按本次运行编号，不能单凭文件名判断累计训练进度。启用早停或择优的运行按实际累计更新数命名快照，另外保存课程及判定状态，见第 14 节。环境会重新 reset，当前入口不恢复原 rollout 或完整随机数状态，因此不保证逐步复现中断前的轨迹。旧 PT 若缺少优化器状态，则不能称为完整优化器续训。

### 13.1 选择实验与实际 checkpoint

以下命令在仓库根目录的同一个 Bash 终端中依次执行。将 `<原实验目录>` 替换为真实目录；默认选择该实验的 `train/checkpoint_latest.pt`，也可以改为某个已保存的 `checkpoint_*.pt`。如果源实验启用了择优，接续最后训练状态应改用 `train/checkpoint_last.pt`；latest 代表推荐验证模型，可能早于最后更新。必须保留符号链接指向的实际文件。

```bash
source /home/luvbot/miniconda3/etc/profile.d/conda.sh
conda activate active_adaption
set -euo pipefail
export ROOT="$PWD"
export SOURCE_EXP="$ROOT/projects/mimic-lite/experiments/<原实验目录>"
export RESUME_PT="$SOURCE_EXP/train/checkpoint_latest.pt"
export EXP="$ROOT/projects/mimic-lite/experiments/$(date +%Y%m%d)_motion_resume_01"
export EXTRA_ITERS=300
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 MIMIC_LITE_LOCAL_ASSETS_ONLY=1
export MUJOCO_GL=egl

test -s "$RESUME_PT"
export RESUME_PT="$(readlink -f "$RESUME_PT")"
# 保留原实验，新实验目录不得已存在。
test ! -e "$EXP"
mkdir -p "$EXP/configs" "$EXP/records"
aa-discover-projects
aa-project enable mimic_lite
```

### 13.2 从选中的 PT 提取实际续训配置

不要用当前默认 Task 网络替代该 checkpoint 的配置。下面在 CPU 上检查 policy 数值及普通 PPO 的续训状态，并将 PT 内的实际 `cfg` 保存为新实验的 `configs/resume.yaml`。任务、动作路径、观测、网络、奖励、随机化、环境数和 seed 均沿用实际 checkpoint；资产或数据搬迁时先修复路径并核对同一份数据，不要无意换动作。

```bash
python - <<'PY'
import json, os, shutil
from collections.abc import Mapping
from pathlib import Path
import torch
from omegaconf import OmegaConf

pt = Path(os.environ['RESUME_PT'])
exp = Path(os.environ['EXP'])
source = Path(os.environ['SOURCE_EXP'])
state = torch.load(pt, map_location='cpu', weights_only=False)
assert 'cfg' in state and 'policy' in state
policy = state['policy']
assert 'optimizer_state' in policy and 'last_iter' in policy, \
    '缺少普通 PPO 完整续训状态，请先核对 checkpoint 来源'
count = 0
def check(value):
    global count
    if isinstance(value, torch.Tensor):
        count += 1
        assert torch.isfinite(value).all(), 'checkpoint 出现 NaN/Inf'
    elif isinstance(value, Mapping):
        for v in value.values(): check(v)
    elif isinstance(value, (list, tuple)):
        for v in value: check(v)
check(policy)
assert count > 0
cfg = OmegaConf.create(state['cfg'])
assert cfg.algo._target_ == 'mimic_lite_learning.ppo.PPOPolicy'
cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
OmegaConf.set_struct(cfg, False)
cfg.pop('defaults', None)
cfg.checkpoint_path = str(pt)
cfg.checkpoint_load_mode = 'resume'
# 通用续训示例默认关闭；避免从源 checkpoint 继承启用开关。
cfg.training_control = OmegaConf.merge(
    cfg.get('training_control', {}), {'early_stop': False, 'select_best': False})
cfg.total_iters = int(os.environ['EXTRA_ITERS'])
assert cfg.total_iters > 0
cfg.backend, cfg.device = 'mjlab', 'cuda'
cfg.wandb.mode, cfg.wandb.id = 'offline', None
# 新日志写入新 run，避免沿用源配置中的显式 TensorBoard 路径。
if cfg.get('tensorboard') is not None:
    cfg.tensorboard.log_dir = None
cfg.hydra = {'job': {'chdir': True}, 'run': {'dir': str(exp / 'train')}}
OmegaConf.save(cfg, exp / 'configs/resume.yaml')
# 保留原实验评价配置和数据来源，供第 12 节验证脚本使用。
for name in ('evaluation.yaml', 'finetune.yaml', 'preparation.json'):
    shutil.copy2(source / 'configs' / name, exp / 'configs' / name)
(exp / 'records/resume_source.json').write_text(json.dumps({
    'source_experiment': str(source), 'checkpoint': str(pt),
    'saved_last_iter': int(policy['last_iter']),
    'additional_iters': int(cfg.total_iters),
}, indent=2) + '\n')
print('RESUME_PREPARATION_PASS', 'last_iter=', policy['last_iter'])
PY

git rev-parse HEAD > "$EXP/records/source_commit.txt"
git status --short > "$EXP/records/source_status.txt"
sha256sum "$RESUME_PT" > "$EXP/records/resume_sha256.txt"
python projects/mimic-lite/scripts/train.py \
  --config-path "$EXP/configs" --config-name resume --cfg job --resolve \
  > "$EXP/records/resume_resolved.yaml"
```

核对 `resume_resolved.yaml` 中 `checkpoint_path`、`checkpoint_load_mode=resume`、动作路径和环境数。这里复制的 `finetune.yaml` 保留原始基础 PT 路径，验证时仍以原基础模型作为对照；`resume.yaml` 单独记录本次续训来源。这个示例适用于按本文流程生成 `configs/` 的实验，缺少评价配置时应先补齐与实际训练接口一致的评价配置。

### 13.3 检查空闲 GPU 并启动续训

以下默认使用物理 GPU 0。发现活跃计算进程时停止，改选空闲卡；不要与原训练或评测重叠运行。

```bash
export CUDA_VISIBLE_DEVICES=0
nvidia-smi
GPU_UUID=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=uuid --format=csv,noheader)
[[ "$GPU_UUID" == GPU-* && "$GPU_UUID" != *$'\n'* ]]
GPU_JOBS=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader)
if [[ "$GPU_JOBS" == *"$GPU_UUID"* ]]; then
  echo "GPU $CUDA_VISIBLE_DEVICES 已有计算任务，停止续训" >&2
  exit 1
fi
python projects/mimic-lite/scripts/train.py \
  --config-path "$EXP/configs" --config-name resume \
  hydra.run.dir="$EXP/train" \
  2>&1 | tee "$EXP/records/resume_train.log"

export TUNED_PT="$EXP/train/checkpoint_latest.pt"
test -s "$TUNED_PT"
readlink -f "$TUNED_PT"
```

日志中应出现 `Checkpoint load mode: resume`，并完成 rollout、优化及 checkpoint 保存。环境数默认沿用实际 PT，如需调整可在训练命令中附加 `task.num_envs=1024`；调整会改变每次更新的采样规模，应记录并先做容量检查。不要附加 `task=...` 或 `task/motion=...`。优化器恢复时也会恢复已保存的学习率，不能假定只覆盖 YAML 学习率就已生效。

如需先验证续训加载，运行相同命令并覆盖 `task.num_envs=16 total_iters=2 checkpoint_interval=2 upload_interval=2 wandb.mode=disabled hydra.run.dir="$EXP/resume_smoke"`，按第 5 节检查有限 checkpoint；随后正式续训仍读取 `RESUME_PT`，不读取 smoke 输出，并再次检查 GPU 占用。

### 13.4 续训后验证

训练结束后执行第 12 节验证入口，自动使用新实验的 `train/checkpoint_latest.pt` 和保留的同动作评价配置：

```bash
bash projects/mimic-lite/scripts/validate_pretrained_finetune.sh \
  --exp "$EXP" --gpu 0
```

TensorBoard 使用 `$EXP/train/tensorboard`。默认验证比较原基础 PT 与续训后 PT；若希望直接比较“续训前 / 续训后”，可向验证命令额外传入 `--base-pt "$RESUME_PT"`，输出中的 `base_*` 此时代表续训前模型。两者使用同一动作、评价配置和 seed。仍需完成数值、跟踪指标、终止原因、视频与确定性 sim2sim 检查，不能以续训保存成功代替动作质量验收。

## 14 可选早停与模型择优

两个功能均默认关闭，原有训练命令和第 12 节 validate 命令可继续使用。关闭时不创建 `checkpoint_best.pt`、`checkpoint_last.pt` 或 `training_control/`，训练循环沿用原来的预算、保存和日志逻辑。配置准备也会清除源 PT 继承的启用开关；通用 Bash 入口的开关只作用于正式训练，内置 smoke 和容量检查继续关闭。下面专用配方另行启用容量检查的择优评测，以验证显存和完整保存流程。

针对 `batch_20261013_222313_3534567/tracking-act-0002-l0` 的后期退化，推荐从 **PT-500 权重重新微调**，使用 `transfer` 建立新优化器和独立择优基线。不要直接 resume PT-1500：resume 会恢复旧优化器状态和学习率，仅覆盖 YAML 不保证采用新学习率。相同 seed、64 环境的完整首 episode 对比中，PT-500 与 PT-1500 的下肢平均关节误差分别为 2.01°、6.95°，总奖励也下降；PT-500 是已评测模型中的回退候选，不代表全部历史模型的最优解。

这次同动作配方采用以下设置，完整的配置准备、GPU 检查、smoke、容量检查与启动指令见[早停文档第 8 节](early-stopping-and-selection.md#8-act-0002-后期退化后的保守微调配方)：

| 项目 | 本次建议 |
| --- | --- |
| Actor 学习率 | 初始及自适应上限均为 `5e-6`，下限 `1e-6`；原运行实际长期为 `3e-5` |
| Critic 学习率 | `1e-4`；原运行为 `3e-4`，降低是保守调节，不代表已证明 critic 发散 |
| 训练预算 | 最多追加 300 次更新，4096 环境、每次 24 步；约 2949 万环境步 |
| 独立评测 | 每 25 次更新，64 环境，种子 `[42, 123, 2026]` |
| 平台期资格 | 本次更新数至少 100；两个无激活足部奖励的调度显式冻结 |
| 平台期 / 达标停止 | 连续 4 次无 ≥0.5% 有效改善；达标且连续 3 次无有效改善可更早停止 |
| 退化停止 | 相对此前 best 的物理评分恶化超过 10%，连续 2 次；不等待第 100 次 |
| 结束模型 | 同时开启早停与择优，latest 指向最佳有效模型，可能仍是初始化 PT-500 的副本 |

**现有 Bash 训练脚本没有 `--policy-lr` / `--critic-lr` 参数，`--control-config` 只覆盖 `training_control`。** 本配方通过准备后的 YAML 修改 `algo`，再直接调用项目 `train.py`。先依次执行上述第 8 节的准备和检查命令，再在同一终端运行：

```bash
check_gpu && python projects/mimic-lite/scripts/train.py \
  --config-path "$EXP/configs" --config-name finetune \
  training_control.early_stop=true training_control.select_best=true \
  wandb.mode=offline hydra.run.dir="$EXP/train" \
  2>&1 | tee "$EXP/records/train.log"

# 仍使用同一个验证入口，不需要传早停或择优参数。
bash projects/mimic-lite/scripts/validate_pretrained_finetune.sh --exp "$EXP"
```

仅自动择优可传 `--early-stop false --select-best true`；仅早停可传 `--early-stop true --select-best false`。需明确恢复旧行为时同时传 `false`，并核对环境中没有遗留 `EARLY_STOP=true` / `SELECT_BEST=true`。

择优评测覆盖**当前 Task 的全部训练动作**，复用训练加载器的路径及 `filenames` / `filenames_path` 选择规则，逐个完整动作、逐个固定种子评测。它不扫描未参与本 Task 的其他 dataset 动作，也不按 ACT 编号写死支持范围。现有 Bash 准备与 validate 流程仍面向单动作 Task；多动作 Task 使用完整 Hydra 配置和 `train.py`，择优模块会自动展开其所有训练片段。

结束后的目录入口保持一致：`train/checkpoint_latest.pt` 仍是 validate、导出和部署读取的标准 PT。启用择优且存在通过安全门槛的模型时，latest 指向验证最佳模型；没有有效候选时回退最后有限状态，并在状态文件中明确记录。`train/checkpoint_last.pt` 保留最后有限训练状态，供接续训练；`train/checkpoint_best.pt` 保存最优有效验证状态。新增评测报告和停止原因位于 `train/training_control/`，实验外层的 `configs/`、`train/`、`videos/`、`onnx/` 等目录不变。

通用默认每 100 次优化更新评测，64 环境，种子 `[42, 123, 2026]`；上面的专用配方覆盖为每 25 次。判定使用首个 episode 的身体、关节、根节点、双手与头部实际物理误差；只把没有其他异常原因的 `motion_timeout` 算作完成。保留原奖励调度时，最后实际变化点 3500 加 200 次稳定期，最早在累计第 3700 次后判断平台期；原有 500/1200 次预算不会因此自动早停。本配方只在已确认 ACT-0002 两个调度奖励全程不激活的基础上冻结它们，不通过延长至 6000 次来等待早停。100% motion 上肢参考无需等待随机上肢 `position_scale=1`；实际启用随机上肢时才等待课程完成与稳定期。安全退化和非有限数值另有停止规则。

阈值是工程起点，尚不能视为所有动作均经过实测的验收标准。专用配方提高择优评分中关节/身体姿态误差的占比，并收紧物理误差目标；这不改变训练奖励权重。当前自动评分中的关节误差是 21 个关节的平均值，没有单独下肢或最差关节硬门槛，仍需在最终验收中查看下肢及逐关节指标。使用通用 Bash 入口时，可以通过 `--control-config /绝对路径/control.yaml` 覆盖阈值，按 `panel.json` 的动作 ID 分别校准；该文件中的启用开关不会自动启用训练。

完整配置、停止原因、续训规则和手动冒烟命令见[早停、择优与冒烟检查](early-stopping-and-selection.md)。批量参数、模型来源记录、绘图、部分失败恢复和审阅检查见[批量训练、绘图与验证](batch-training-validation.md)。

## 15 批量执行与模型来源

### 15.1 输入与入口选择

| 功能 | 入口（均位于 `projects/mimic-lite/scripts/`） | 必需输入 |
| --- | --- | --- |
| 七任务独立微调 | `train_all_pretrained_finetune.sh` | 基础 PT、动作数据目录、现有 Task YAML |
| 已训练实验批量验证 | `validate_all_pretrained_finetune.sh` | 包含完整实验的父目录 |
| 单实验验证、指定历史 PT、仅绘图 | `validate_pretrained_finetune.sh` | 一个实验目录；可显式指定 `--tuned-pt` |
| 七任务共享总时间预算的下肢恢复配方 | `train_batch_lower_recovery.sh` | 基础 PT、动作数据和配方 CSV，见 15.7 |

通用批量训练固定依次运行 `tracking-act-0002-l0`、`tracking-act-0003-l0`、`tracking-act-0004-respect-l0`、`tracking-act-0004-standup-l0`、`tracking-act-0010-l0`、`tracking-act-0015-l0`、`tracking-act-0023-l0`。数据根目录下需有对应 `ACT-xxxx/manifest.json` 和 Task 选择的 NPZ；两个 ACT0004 Task 使用同一数据目录中的不同动作。批量入口没有 `--task` / `--tasks` 参数，只训练一个动作时使用第 12 节的单任务入口。

每个 Task 都从同一个 `--base-pt` **独立 transfer 微调**，不接着前一个 Task 的模型训练。PT 需包含兼容的普通 PPO/L0 `policy` 和 `cfg`；网络、观测、执行器、奖励及优化配置由准备器结合源 PT 和 Task 生成。只有 PT 也可按第 13 节提取配置进行 resume，但这两个批量训练入口不提供 resume 功能。

以下命令在同一终端、仓库根目录运行。训练示例按需求择一执行；比较不同参数时为 `BATCH` 换一个新目录。

```bash
cd /home/luvbot/SC/l0_mimic-lite
export ROOT="$PWD"
source /home/luvbot/miniconda3/etc/profile.d/conda.sh
conda activate active_adaption
export MIMIC_LITE_PYTHON="$(command -v python)"
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 MIMIC_LITE_LOCAL_ASSETS_ONLY=1

BASE_PT="$ROOT/checkpoints/base_o47xcbco/checkpoint_10000.pt"
DATASET_ROOT="$ROOT/dataset"
BATCH="$ROOT/projects/mimic-lite/experiments/batch_$(date +%Y%m%d_%H%M%S)"
```

### 15.2 通用批量训练的参数与默认值

| 参数 | 内置默认值 | 作用 |
| --- | --- | --- |
| `--base-pt PATH` | `<repo>/checkpoints/base_o47xcbco/checkpoint_10000.pt` | 七个任务共同的初始化模型；可用 `BASE_PT` 环境变量 |
| `--dataset-root PATH` | `<repo>/dataset` | 数据根目录；环境变量为 `L0_DATASET_ROOT` |
| `--batch-root PATH` | `<repo>/projects/mimic-lite/experiments/batch_<日期时间>_<pid>` | 每个 Task 写入其同名子目录；可用 `BATCH_ROOT` |
| `--gpu ID` | `0` | 一张物理 GPU 的编号或 UUID；可用 `GPU_ID`，训练始终串行 |
| `--seed N` | `42` | 各任务的训练种子；可用 `SEED` |
| `--num-envs N` | `4096` | 每个任务正式训练的并行环境数 |
| `--total-iters N` | `1500` | **每个任务**的最大优化更新数，不是七个任务合计，也不是小时数 |
| `--early-stop true/false` | `false` | 启用整轮训练的早停；可用 `EARLY_STOP` |
| `--select-best true/false` | `false` | 结束时将最佳有效评测模型发布为 latest；可用 `SELECT_BEST` |
| `--control-config PATH` | 不传 | 覆盖 `training_control` 参数的 YAML；可用 `CONTROL_CONFIG` |
| `--dry-run` | 不启用 | 检查基础输入并打印七条训练命令，不训练、不创建实验产物 |
| `--retry-incomplete` | 不启用 | 归档未完成或来源不匹配的旧任务目录，再从基础 PT 重跑 |
| `--continue-on-error` | 不启用 | 某任务失败后继续后续任务；默认立即停止，存在失败时最终仍返回非零 |

CLI 优先于上述环境变量。**`--num-envs` 和 `--total-iters` 是例外：不传时固定使用 4096/1500，不继承 `TRAIN_NUM_ENVS` / `TOTAL_ITERS`。** 两个控制开关必须带 `true` 或 `false`，不能只写 `--early-stop`。

每个任务内部依次执行准备、16 环境/2 更新 smoke、容量检查、正式训练及有限 checkpoint 检查。子脚本还接受以下环境变量：`CONDA_SH=/home/luvbot/miniconda3/etc/profile.d/conda.sh`、`CONDA_ENV=active_adaption`、`PREP_NUM_ENVS=256`、`CAPACITY_NUM_ENVS=256`、`CHECKPOINT_INTERVAL=100`。容量检查同样只运行 2 次更新；默认 256 环境不能证明正式 4096 环境可运行，可在命令前加 `CAPACITY_NUM_ENVS=4096` 检查正式规模。smoke 和容量检查默认关闭早停择优，启用控制的正式训练还需为独立评测留出显存。

### 15.3 按训练功能使用

先预览输入与命令，不占用 GPU：

```bash
bash projects/mimic-lite/scripts/train_all_pretrained_finetune.sh \
  --batch-root "$BATCH" --base-pt "$BASE_PT" --dataset-root "$DATASET_ROOT" \
  --gpu 0 --early-stop false --select-best false --dry-run
```

**普通批量微调：** 每项 4096 环境、1500 次更新，明确关闭两个控制开关。

```bash
bash projects/mimic-lite/scripts/train_all_pretrained_finetune.sh \
  --batch-root "$BATCH" --base-pt "$BASE_PT" --dataset-root "$DATASET_ROOT" \
  --gpu 0 --seed 42 --num-envs 4096 --total-iters 1500 \
  --early-stop false --select-best false
```

**仅模型择优：** 保留 1500 次更新预算，增加独立评测，正常结束时 latest 选择 best；不因平台期或目标达标提前结束。

```bash
bash projects/mimic-lite/scripts/train_all_pretrained_finetune.sh \
  --batch-root "$BATCH" --base-pt "$BASE_PT" --dataset-root "$DATASET_ROOT" \
  --gpu 0 --num-envs 4096 --total-iters 1500 \
  --early-stop false --select-best true
```

**早停加择优及自定义控制配置：** `--control-config` 只覆盖 `training_control`，不接受学习率、奖励、环境数等训练配置；文件中的启用开关也不会替代 CLI 开关。下面写出一份参数文件，其中数值采用 `cfg/train.yaml` 的通用基准值：

```bash
CONTROL="$ROOT/projects/mimic-lite/experiments/batch_control.yaml"
mkdir -p "$(dirname "$CONTROL")"
cat > "$CONTROL" <<'YAML'
training_control:
  eval_every_iters: 100
  eval_num_envs: 64
  eval_seeds: [42, 123, 2026]
  eval_timeout_s: 1800
  eval_min_free_gpu_mb: 4096
  min_iters: 300
  reward_settle_iters: 200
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
  motion_thresholds: {}
  emergency:
    abnormal_termination_rate: 0.10
    relative_score_regression: 0.25
    consecutive_evals: 2
YAML

CAPACITY_NUM_ENVS=4096 bash projects/mimic-lite/scripts/train_all_pretrained_finetune.sh \
  --batch-root "$BATCH" --base-pt "$BASE_PT" --dataset-root "$DATASET_ROOT" \
  --gpu 0 --num-envs 4096 --total-iters 4500 \
  --early-stop true --select-best true --control-config "$CONTROL"
```

保持原奖励调度时，最后实际变化点为 3500，加 200 次稳定期，平台期/目标达标最早在累计第 **3700** 次后判定；只降低 `min_iters` 不能绕过此条件。因此 1500 次预算即使开启早停，也只能进行择优及相应安全异常停止。上面的 4500 次用于展示原调度下足够的判定窗口，**不是 12.5 小时配方**。若只需要早停、最终保留 last，可改为 `--early-stop true --select-best false`。

未显式覆盖的控制参数可能从源 PT 的 `cfg` 继承，应核对生成配置和正式运行的 `train/cfg.yaml`。共享配置的 `motion_thresholds` 应为空或适用于所有任务；某个 ACT 的专用动作 ID 不能直接用于其他 Task，按动作分别设置阈值时使用单任务入口。阈值含义及完整参数见[早停指南](early-stopping-and-selection.md)。

**失败后重跑：** 以下以普通批量微调示例为例；若原来启用了控制，需保留原命令的开关、配置文件及其他参数。匹配成功记录的任务会跳过，其余旧目录先归档为 `<task>.incomplete_<日期时间>_<pid>` 再重跑。

```bash
bash projects/mimic-lite/scripts/train_all_pretrained_finetune.sh \
  --batch-root "$BATCH" --base-pt "$BASE_PT" --dataset-root "$DATASET_ROOT" \
  --gpu 0 --seed 42 --num-envs 4096 --total-iters 1500 \
  --early-stop false --select-best false --retry-incomplete --continue-on-error
```

`--retry-incomplete` 是重新微调，**不是从失败时的 PT resume**。如需接续某个 Task，按第 13 节指定实际 PT 和 `checkpoint_load_mode=resume`，写入新的实验目录。

### 15.4 批量验证的输入与默认参数

验证器递归查找 `--experiments-dir` 下的 `configs/preparation.json`。每个候选实验都需同时具备：

```text
<实验目录>/
├── configs/preparation.json     # Task、动作数据来源
├── configs/finetune.yaml        # 初始化模型等准备配置
├── configs/evaluation.yaml      # 评测配置
└── train/checkpoint_latest.pt   # 必须指向存在的实际 PT
```

配置引用的基础 PT、动作数据和资产也必须可读取；默认绘图还需要实际训练配置和日志。批量验证从每项实验配置读取 base，使用该实验的 latest 作为 tuned，并清除终端遗留的 `BASE_PT` / `TUNED_PT` / `PLOT_OUTPUT`，避免七个任务错误地使用同一个模型。它没有 `--base-pt` / `--tuned-pt` 参数；验证历史模型使用单次入口，见 15.6。

| 参数 | 内置默认值 | 作用 |
| --- | --- | --- |
| `--experiments-dir DIR` | `<repo>/projects/mimic-lite/experiments` | 扫描范围；可用 `EXPERIMENTS_DIR`，通常显式指定一个 batch |
| `--gpus LIST` / `--gpu ID` | `0` | 物理 GPU 编号或 UUID，多个用逗号分隔；可用 `GPUS` |
| `--jobs 1/N/auto` | `1` | 全局并发验证数；`auto` 按显存估算，最多每卡 2 个、总共 4 个 |
| `--min-free-gpu-mb N` | `4096` | 每个验证阶段要求的空闲显存，单位 MiB；批量入口不允许低于 4096 |
| `--slot-mb N` | `8192` | 每个验证进程的准入显存估计，不是实际预留 |
| `--reserve-mb N` | `4096` | 同卡增加进程前的余量；此值和 slot 均不得低于 min-free |
| `--seed N` | `42` | 验证种子，参与结果复用判断；可用 `SEED` |
| `--plot-window N` | `11` | 因果平滑窗口，单位为更新次数；可用 `PLOT_WINDOW` |
| `--plot-pdf` | 不启用 | 在默认图片之外输出 PDF |
| `--no-plots` | 不启用 | 跳过训练报告绘图，仍进行评测、录像、导出和 sim2sim |
| `--retry-partial` | 不启用 | 为中断、来源不匹配或产物不完整的结果新建恢复目录并完整重验 |
| `--fail-fast` | 不启用 | 首次失败后停止启动新任务，已经运行的任务完成；默认继续处理其余任务 |
| `--dry-run` | 不启用 | 只列出实验分类，不查询 GPU、不创建验证产物 |

### 15.5 按验证功能使用

**预览并串行验证一批实验：** 可将 `BATCH` 设置为已有批量目录，先检查扫描结果，再执行正式验证。

```bash
BATCH="$ROOT/projects/mimic-lite/experiments/20261014_210122_batch_lower_recovery"
bash projects/mimic-lite/scripts/validate_all_pretrained_finetune.sh \
  --experiments-dir "$BATCH" --dry-run

bash projects/mimic-lite/scripts/validate_all_pretrained_finetune.sh \
  --experiments-dir "$BATCH" --gpus 0 --jobs 1 --seed 42
```

只有来源和产物均匹配的完整 manifest 才会复用；完全复用时不查询 GPU。有部分旧结果但未通过匹配检查的任务显示 `PARTIAL`，默认跳过并返回未解决状态，不会覆盖旧产物。

**恢复部分验证、重验旧来源或新增 PDF：**

```bash
bash projects/mimic-lite/scripts/validate_all_pretrained_finetune.sh \
  --experiments-dir "$BATCH" --gpus 0 --jobs 1 --seed 42 \
  --retry-partial --plot-window 11 --plot-pdf
```

没有来源记录的历史结果，或模型、配置、seed、绘图条件变化，均不能直接复用。恢复结果写入 `$BATCH/.validate_all_recovery/<本次编号>/<原相对目录>/`，复制配置并引用原 `train/`，保留旧指标、视频和 bundle。该选项会完整重验，不只补缺失图片；已有恢复结果再次失败时也可使用同一选项重试。

**多 GPU 并发验证：** 仅在机器确有 GPU 0、1 时使用以下示例；本机只有 GPU 0 时使用上面的串行命令。

```bash
bash projects/mimic-lite/scripts/validate_all_pretrained_finetune.sh \
  --experiments-dir "$BATCH" --gpus 0,1 --jobs auto \
  --min-free-gpu-mb 4096 --slot-mb 8192 --reserve-mb 4096 --retry-partial
```

仅指定多张卡不会开启并发，还需显式设置 `--jobs`。显存准入估计不保证实际峰值安全，每个阶段仍会执行空闲显存检查。调度结果和各任务日志写入 `$BATCH/.validate_all_runs/<本次编号>/summary.tsv` 与 `logs/`；汇总包含来源目录、实际输出目录、GPU、退出码和状态。

### 15.6 模型来源、训练记录与仅绘图

通用批量训练的 `<task>/.batch_train_success` 记录请求参数、输入/模型哈希、实际更新数、停止原因、选定迭代和 best/last/latest 关系；`records/training_outcome.json` 保存结果摘要。批量根目录的 `batch_events.tsv` 记录各任务事件，`logs/<task>.log` 和 `logs/<task>.request.json` 保存日志与请求。来源或请求参数变化时不会直接跳过旧实验。

启用训练控制时，`train/training_control/status.json` 区分 `actual_updates`、`actual_iteration`、`best_iteration`、`last_iteration`、`reason` 和 `target_met`。结束时择优开启且存在有效 best，latest 指向 best；否则回退 last。**训练完成、选出 best、验证 manifest 为 complete，均不等于动作质量达标**，还需查看独立误差、终止原因和视频。

单次验证默认固定 `train/checkpoint_latest.pt` 当前指向的实体文件，评测、录像、导出和绘图使用同一个模型。`records/validation_manifest.json` 记录 base/tuned、motion、配置、执行代码、seed 和产物哈希；验证期间输入改变会报错。保留 PT 时应复制链接指向的实际文件，不能只留下断开的 latest/best/last 符号链接。

**只更新一个实验的训练报告，不执行 GPU 验证：**

```bash
EXP="$BATCH/tracking-act-0002-l0"
bash projects/mimic-lite/scripts/validate_pretrained_finetune.sh \
  --exp "$EXP" --plots-only --plot-window 11 --plot-pdf
```

**报告改为标记 last 模型：** 以下需要该运行实际生成过 `checkpoint_last.pt`；普通旧运行可改为一个存在的历史 PT。输出放到独立目录，保留默认 `analysis/` 报告。

```bash
bash projects/mimic-lite/scripts/validate_pretrained_finetune.sh \
  --exp "$EXP" --tuned-pt "$EXP/train/checkpoint_last.pt" \
  --plots-only --plot-output "$EXP/analysis_last" --plot-window 11
```

`--plots-only` 只重绘曲线与模型标记，不重新评测该 PT。若要实际验证历史 `checkpoint_1000.pt` 或 last，使用第 12 节的独立验证目录流程并传 `--tuned-pt`；已有 GPU 验证产物不能原地覆盖。单次入口才支持 `--plots-only` / `--plot-output`，不要把它们传给批量验证脚本。

默认报告包括 `analysis/model_selection.json`；有训练控制历史时另有 `training_control_history.csv`、`selection_motion_metrics.csv` 和 `training_selection.png`，明确区分停止迭代与选定迭代。原地重绘会改变图表哈希，可能使旧 manifest 不再匹配；不需要绘图时，在批量验证命令上使用 `--no-plots`，该选项也参与复用判断。

### 15.7 七任务共享总时间预算的专用配方

通用 `train_all_pretrained_finetune.sh` 没有 `--budget-hours` 或 `--config-csv`。本次约 12–13 小时、重新从原始 PT 微调七个动作的方案使用独立入口：

```bash
bash projects/mimic-lite/scripts/train_batch_lower_recovery.sh \
  --gpu 0 --budget-hours 12.5 \
  --base-pt "$BASE_PT" --dataset-root "$DATASET_ROOT" \
  --config-csv "$ROOT/projects/mimic-lite/cfg/recipes/l0_batch_lower_recovery.csv"
```

其默认输入为原始 `checkpoint_10000.pt`、`<repo>/dataset`、上述 CSV 和 GPU 0；默认输出为 `experiments/<日期时间>_batch_lower_recovery/`。`--budget-hours` 默认读取 CSV 的 12.5 小时，七项共享，包含准备、预检查和训练中评估，最终验证/导出/sim2sim 另计。默认每项最多 4000 次更新，actor 学习率上限 `5e-6`、critic `1e-4`，开启早停择优，并调整下肢奖励与软限位；这些是**专用 CSV 配方**，不是通用批量脚本的默认值。提前停止节省的时间分给后续任务，到时在更新边界保存退出，不保证每项跑满或耗尽全部时间。

只生成配置可附加 `--prepare-only`；只做两轮 smoke/容量及评测检查可附加 `--check-only`，二者互斥。每次必须使用新的 `--batch-root`，预检查目录不能直接用于正式启动，也不支持通用脚本的 `--retry-incomplete`。训练参数通过 CSV 的 `scope,parameter,value_json,reason` 配置；命令行只提供 GPU、路径、时间预算及检查模式等选项。输出包括根目录的 `budget_plan.csv`、`outcomes.json`，以及每项的 `training_config_resolved.csv`、`records/` 和标准 `configs/`、`train/`，训练完成后仍可使用 15.4–15.5 的批量验证入口。

更多来源校验、恢复与调度细节见[批量训练、绘图与验证](batch-training-validation.md)。

## 16 部署文件与rl_config文件生成

当前 `build_monolithic_robot_policy.py` 生成配置的实际来源如下。此节末尾保留了历史本机参考文件的对比，不能把参考文件当成当前打包器的输入规范。

| 配置字段 | 含义 | 当前模型的配置来源 |
|---|---|---|
| policy_type、policy_name、motion_name | 控制器类型及加载文件名 | 部署控制器约定 |
| joint_order_isaac、joint_order_mj | 策略输出与机器人关节顺序 | policy.yaml，并核对 motion 的关节名称 |
| kps、kds | 各关节 PD 增益 | 打包器内固定的旧 PD 数组；验证流程与导出 YAML 逐关节核对，不会自动从 YAML 复制 |
| default_joint_angles | 动作偏移的基准姿态 | 打包器内固定的 21 个零值，必须与实际模型一致 |
| action_scale | 策略输出到关节角偏移的缩放 | policy.yaml 的 action_scale |
| num_single_obs、frame_stack | 输入维度及历史组织方式 | 模型接口和部署适配器 |
| command_config、observation_config | 输入字段、顺序及语义 | 训练观测配置和适配器 |
| policy_frequency、lowlevel_frequency | 策略与底层控制频率 | 打包器写入 50 / 500；500 是控制器配置值，不是 MJLab 的 200 Hz 物理频率 |

参考文件的关节顺序与当前策略一致，但 PD 和 action scale 使用了三位小数近似值，生成时应读取实际导出值。当前默认关节角确实全部为零。

参考文件的核心不匹配在输入部分：

| 项目 | 参考配置 | 当前原生模型 |
|---|---|---|
| 策略输入 | 单帧 114 维 | 双输入：policy[399]、command[240] |
| motion command | 当前关节位置、速度，共 42 维 | 8 个参考时刻的根位置、姿态和关节位置，共 240 维 |
| 历史 | frame_stack: 1 | 状态历史 [0,1,2,3,4,8,16]，另有三步动作历史 |
| 动作输出 | 21 维 | action[21] |

因此，不能直接把参考文件的 num_single_obs 改成某个数字就用于当前模型。历史采样、字段顺序和参考坐标系也必须一致。

此外，实际 reference_motion.onnx 对应 L0_hello1.npz，为 128 帧、50 Hz；参考文件注释中的“躺下动作、340 帧”属于其他模型。

仓库已有完整生成入口，会先适配原生模型，再一起生成配套的部署模型和配置：

### 在仓库根目录、已激活 active_adaption 环境后执行

```bash
export EXP=/home/luvbot/SC/l0_mimic-lite/projects/mimic-lite/experiments/20261013_ACT-0002_finetune
export MIMIC_LITE_PYTHON="$(command -v python)"

bash projects/mimic-lite/scripts/deploy/prepare_monolithic_deploy.sh \
  "$EXP/onnx/policy.onnx" \
  "$EXP/onnx/reference_motion.onnx" \
  "$EXP/bundle_rlconfig"
```

脚本会自动读取旁边的 policy.yaml，输出：

```bash
bundle_rlconfig/
├── policy.onnx                 # obs[1,560] → actions[1,21]
├── motion.onnx                 # 配套的部署 motion 接口
├── rl_config.yaml
├── native_policy_deploy.onnx
└── native_motion_deploy.onnx
```
生成配置的关键结构为：
```bash
num_actions: 21
num_single_obs: 80
frame_stack: [0, -1, -2, -3, -4, -8, -16]
```
其中每帧 80 维，7 个指定历史帧组成 560 维输入；适配器再构造原策略所需的 399/240 维输入。当前适配器会把动作参考嵌入部署策略，更换 motion 后需要重新打包整套文件。

历史本机实验 `projects/mimic-lite/experiments/batch_20261013_222313_3534567/tracking-act-0002-l0/bundle/rl_config.yaml` 已生成，配套 `bundle/policy.onnx` 的实际接口为 `[1,560] → [1,21]`；这些实验产物不随 Git 分发。

实际部署还有一个明确的兼容问题：本机 atom_ros2_deploy_baseline 的配置解析器 (/home/luvbot/SC/atom_ros2_deploy_baseline/legged_deploy/src/base/base_rl_controller.cpp:79)把 frame_stack 读取为整数，而当前打包器输出的是偏移列表。如果实机使用这份控制器，需要增加指定历史帧采样的支持；直接改成 frame_stack: 7，仍不等价于上述非连续历史采样。lowlevel_frequency: 500 也属于控制器配置，不能从 ONNX 推断。

上述外部控制器兼容性属于历史源码审阅结论；外部控制器不在本仓库交付范围，本次文档核验未修改它，也未重新打包或运行 sim2sim。
