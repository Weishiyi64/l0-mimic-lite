# L0 单动作 LoRA 训练与 sim2sim 验证

本阶段的目标是验证“一个共同 Base + 每动作一个小 Adapter”能否保持动作效果。把 Adapter
合并后导出的普通 ONNX 仍与完整策略一样大；合并模型只用于复用现有 exporter 和 sim2sim
做等价性验证，最终节省 42 个动作存储需要第二阶段的多 Adapter 推理模型。

## 当前实现

开启 `algo.lora_enabled=true` 后，训练代码会给 actor 的 7 个线性层加入 LoRA：

- encoder：`639→1024`、`1024→1024`、`1024→1024`；
- actor：`1423→1024`、`1024→1024`、`1024→1024`、`1024→21`。

默认 rank/alpha 为 16/16，Base 的 7 个 weight 全部冻结。LoRA checkpoint 从共同
`checkpoint_10000.pt` 加载，所以初始策略与 Base 完全一致。单动作 bestpoint 只加载为冻结
teacher，损失中的 `actor/lora_distill_loss` 约束 student action mean，并在前 1000 updates
线性衰减；teacher 权重不会写进 Base。bias、LayerNorm 和 actor std 可训练并作为小型动作差值
随 Adapter 保存。

## 已定位的三个 teacher bestpoint

共同 Base：

```text
checkpoints/base_o47xcbco/checkpoint_10000.pt
```

三个 bestpoint：

```text
projects/mimic-lite/experiments/20261016_1920_v5_emotions18_serial_onnx_4096_eval16_lr3e5/fearful/L0_AfraidToLeave/train/checkpoint_best.pt
projects/mimic-lite/experiments/20261016_1920_v5_emotions18_serial_onnx_4096_eval16_lr3e5/fearful/L0_fear_9/train/checkpoint_best.pt
projects/mimic-lite/experiments/20261016_1920_v5_emotions18_serial_onnx_4096_eval16_lr3e5/fearful/L0_fear_10/train/checkpoint_best.pt
```

它们分别解析到 `checkpoint_best_550.pt`、`checkpoint_best_1700.pt` 和
`checkpoint_best_4800.pt`，且 resolved config 都声明从上述 Base 以 `transfer` 模式开始。

## 准备和训练

先检查 GPU，不能与已有计算任务重叠：

```bash
nvidia-smi
```

为一个动作从 teacher checkpoint 中恢复准确的任务、motion 与 ABI 配置，同时把实际训练
checkpoint 改回共同 Base：

```bash
PY=/home/luvbotic/miniconda3/envs/active_adaption/bin/python3.12
BASE=checkpoints/base_o47xcbco/checkpoint_10000.pt
TEACHER=projects/mimic-lite/experiments/20261016_1920_v5_emotions18_serial_onnx_4096_eval16_lr3e5/fearful/L0_AfraidToLeave/train/checkpoint_best.pt
EXP=projects/mimic-lite/experiments/20261023_lora_single_motion_pilot/L0_AfraidToLeave

$PY projects/mimic-lite/scripts/lora_checkpoint.py prepare-run \
  --base "$BASE" --teacher "$TEACHER" --output "$EXP" \
  --name L0_AfraidToLeave_lora_r16
```

当前三个示例的 `configs/finetune.yaml` 已生成。正式训练前始终先跑 16-env、2-update smoke；
首次建立 FK cache 时明确使用 CPU，避免 cache 构建挤占训练显存：

```bash
export PYTHONPATH="$PWD/projects/mimic-lite:$PWD"
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export MIMIC_LITE_LOCAL_ASSETS_ONLY=1 MUJOCO_GL=egl
export ANY4HDMI_CACHE_BUILD_DEVICE=cpu ANY4HDMI_CACHE_BUILD_BATCH_SIZE=1024

$PY projects/mimic-lite/scripts/train.py \
  --config-path "$PWD/$EXP/configs" --config-name finetune \
  task.num_envs=16 total_iters=2 checkpoint_interval=2 upload_interval=2 \
  training_control.early_stop=false training_control.select_best=false \
  wandb.mode=disabled hydra.run.dir="$PWD/$EXP/smoke"
```

Smoke 通过后，删除上述临时 overrides，直接使用冻结的正式配置：

```bash
$PY projects/mimic-lite/scripts/train.py \
  --config-path "$PWD/$EXP/configs" --config-name finetune
```

三个动作先统一使用 rank 16、最多 2000 updates，在 500、1000 和最终 best checkpoint
处与 teacher 做固定种子评测。如果某动作持续改善但仍未达标，再延长到 5000；不要默认选 last。

## Adapter 与合并 checkpoint

从 best LoRA checkpoint 抽取 FP16 Adapter：

```bash
$PY projects/mimic-lite/scripts/lora_checkpoint.py extract \
  --checkpoint "$EXP/train/checkpoint_best.pt" --base "$BASE" \
  --output "$EXP/adapter_fp16.pt"
```

合并成普通 PPO checkpoint。命令会在每层用固定随机输入比较 LoRA 与 merged Linear，并报告
`merge_max_abs_error`：

```bash
$PY projects/mimic-lite/scripts/lora_checkpoint.py merge \
  --checkpoint "$EXP/train/checkpoint_best.pt" \
  --output "$EXP/checkpoint_best_merged.pt"
```

`analyze-svd` 只用于判断 teacher−base 的差异是否天然低秩，不用于初始化训练：

```bash
$PY projects/mimic-lite/scripts/lora_checkpoint.py analyze-svd \
  --base "$BASE" --teacher "$TEACHER" --ranks 8 16 32 \
  --output "$EXP/svd.json"
```

## 合并导出和 sim2sim

合并 checkpoint 必须按普通 actor 导出，因此覆盖三个 LoRA 配置字段：

```bash
$PY projects/mimic-lite/scripts/play.py \
  --config-path "$PWD/$EXP/configs" --config-name finetune \
  checkpoint_path="$PWD/$EXP/checkpoint_best_merged.pt" checkpoint_load_mode=eval \
  task.num_envs=1 algo.lora_enabled=false algo.lora_distill_coef=0 \
  algo.lora_teacher_checkpoint=null export_policy=true +export_only=true \
  +export_dir="$PWD/$EXP/onnx" +export_basename=policy \
  hydra.run.dir="$PWD/$EXP/export"
```

然后用该动作的 NPZ 导出 50 Hz reference motion，走标准打包与确定性 rehearsal：

```bash
$PY projects/mimic-lite/scripts/deploy/export_motion_to_onnx.py \
  --motion-file /absolute/path/to/action.npz \
  --model l0_v5_description/mjcf/l0.xml --target-fps 50 \
  --output-path "$EXP/onnx/reference_motion.onnx"

MIMIC_LITE_PYTHON="$PY" bash projects/mimic-lite/scripts/deploy/prepare_monolithic_deploy.sh \
  "$EXP/onnx/policy.onnx" "$EXP/onnx/reference_motion.onnx" "$EXP/bundle"

MIMIC_LITE_PYTHON="$PY" MUJOCO_GL=egl \
  bash projects/mimic-lite/scripts/deploy/sim2sim.sh deploy \
  --policy "$EXP/bundle/policy.onnx" --config "$EXP/bundle/rl_config.yaml" \
  --reference-motion "$EXP/bundle/native_motion_deploy.onnx" \
  --duration 5 --seed 42 --no-randomization --headless --no-realtime --no-record
```

## 第一阶段验收

对 teacher、未合并 LoRA、合并 PyTorch 和合并 ONNX 使用相同输入与固定种子。三个动作都应满足：

- LoRA 与 merged Linear 数值误差接近浮点误差，ONNX 输出有限且 ABI 为 `399+240→21`；
- 成功率下降不超过 2–5 个百分点；主要 tracking 指标恶化不超过约 5%；
- clip progress 和终止原因分布无明显回退；
- 不新增高频倒地、碰撞或关节抖动，action jerk、峰值力矩和速度无异常；
- 确定性 sim2sim 的动作、接触与视频和 teacher 一致。

只有三动作全部通过，才进入 42-Adapter 统一 ONNX/RKNN。单动作 merged ONNX 约 12–25 MiB
是正常现象；本阶段真正应检查的是约 0.4–0.5 MiB 的 Adapter 和动作保持能力。
