# MimicLite 中文说明

## 环境配置

克隆 `active-adaptation` 仓库和 MimicLite 项目：

```bash
git clone -b dev/hdmi https://github.com/Agent-3154/active-adaptation.git
cd active-adaptation
git clone https://github.com/EGalahad/mimic-lite projects/mimic-lite
```

创建 uv 虚拟环境目录并安装依赖：

```bash
mkdir -p venv/mjlab
cp projects/mimic-lite/pyproject-mjlab.toml venv/mjlab/pyproject.toml

mkdir -p venv/isaaclab
cp projects/mimic-lite/pyproject-isaaclab.toml venv/isaaclab/pyproject.toml
```

此时仓库结构应类似：

```text
active-adaptation/
├── venv/
│   ├── mjlab/
│   │   └── pyproject.toml
│   └── isaaclab/
│       └── pyproject.toml
├── active_adaptation/
├── projects/
│   └── mimic-lite/
└── scripts/
```

刷新项目发现信息：

```bash
uv --project venv/mjlab run aa-discover-projects
```

该命令会生成项目注册表 `.cache/projects.json`。打开该文件，确认两个 MimicLite 条目均已启用。

设置环境变量：

```bash
export WANDB_API_KEY=<your_wandb_api_key>
export HF_TOKEN=<your_huggingface_token>
```

训练 motion 数据集可在 [any4hdmi Hugging Face 合集](https://huggingface.co/collections/elijahgalahad/any4hdmi)中获取。数据集转换和验证工具位于 [`EGalahad/any4hdmi`](https://github.com/EGalahad/any4hdmi)。

如果机器人资产和 motion 已经保存在本地，可设置离线模式，训练和回放不需要连接 Hugging Face：

```bash
export HF_HUB_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
```

## 已发布的 Checkpoint

已发布的 checkpoint 包含三种训练4,000轮的 PPO 策略，训练时间基于 RTX 4090 GPU。

| 策略 | Actor隐藏层 | 并行环境数 | Checkpoint | 训练时间 |
| --- | --- | ---: | --- | ---: |
| MimicLite-Huge | `[1024, 1024, 1024]` | `32 × 8192` | [`xua2csee`](https://wandb.ai/elijahgalahad/mimic_lite/runs/xua2csee) | 3小时30分钟 |
| MimicLite-Base | `[256, 256, 256]` | `8 × 8192` | [`iij0q0b5`](https://wandb.ai/elijahgalahad/mimic_lite/runs/iij0q0b5) | 2小时57分钟 |
| MimicLite-Small | `[128, 128, 128]` | `4 × 8192` | [`zb9e19ih`](https://wandb.ai/elijahgalahad/mimic_lite/runs/zb9e19ih) | 3小时00分钟 |

训练时间来源：Huge [`55ie49o5`](https://wandb.ai/elijahgalahad/mimic_lite/runs/55ie49o5)、Base [`07k900hl`](https://wandb.ai/elijahgalahad/mimic_lite/runs/07k900hl) 和 Small [`akq50h1n`](https://wandb.ai/elijahgalahad/mimic_lite/runs/akq50h1n)。

## 训练

运行单阶段 PPO：

```bash
bash scripts/launch_ddp.sh 0,1,2,3,4,5,6,7 projects/mimic-lite/scripts/train.py venv/mjlab \
  task=tracking-base task/motion=g1/mixture +exp=ppo/train backend=mjlab
```

推荐的 PPO 默认配置使用可部署的 encoder-decoder student、Muon、BF16/DDP、`5 epochs × 8 minibatches`、actor联合梯度裁剪值4，以及从第500轮到第3500轮由 `0.008` 降到 `0.002` 的 entropy。Rollout和训练模块编译默认关闭：RP1析因消融实验发现两个编译分支的 tracking曲线都更差，而关闭编译并使用联合梯度裁剪时可达到 PPO-ROA teacher的效果。

通过 module配置选择 actor观测模式：

- 默认直接 student：`+exp=ppo/train`。Encoder使用 `policy` 和 `command`，不使用特权 actor观测。
- 特权 teacher诊断：增加 `algo/ppo/module=roa_teacher`。Encoder使用 `priv`，actor同时使用 `policy`。
- 原始单 MLP actor：使用普通 module，例如 `algo/ppo/module=large`，它直接使用 `actor_in_keys`。

除非通过新的受控训练消融重新验证，否则保持：

```text
algo.compile=false
algo.compile_rollout=false
algo.compile_train_modules=false
```

BF16和DDP已分别完成验证，建议保持启用。

### L0 Stage II 状态

当前 L0 PACE/STAR Stage II 结果**不可用于部署**。从已验证的纯位置课程
Stage I checkpoint继续训练5,000轮后，即使学习率已降至下限 `1e-7`，KL仍漂移至
`0.08`，body orientation终止率升至 `98.3%`，手端、头部、身体姿态和根部姿态
tracking均明显退化。当前应保留并部署 Stage I checkpoint；在新的受控实验证明
能够学习困难动作且不发生遗忘前，`ppo/pace_star` 仅作为实验配置使用。

每个 `motion_cfgs` 条目都可单独控制数据划分和运行时存储：

- `shard: true`：每个分布式 rank获得互不重叠且按motion对齐的数据子集，默认为 `false`。
- `full_motion: true`：将当前可见数据集完整保存在GPU内存中；为 `false` 时使用持久窗口池和异步预取。

默认 G1 mixture仅对完整 SONIC数据集启用 sharding。

回放 PPO checkpoint：

```bash
uv --project venv/mjlab run projects/mimic-lite/scripts/play.py \
  task=tracking-base task/motion=g1/lafan \
  +exp=ppo/train algo/ppo/module=huge \
  task.num_envs=4 task.termination.root_pos_error.enabled=false \
  checkpoint_path=run:elijahgalahad/mimic_lite/xua2csee
```

## L0 V2 Tracking Base训练

使用本地资产和本地 motion训练 L0 V2：

```bash
HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 \
python projects/mimic-lite/scripts/train.py \
  task=tracking-base-l0 \
  task/motion=l0/filtered_v1 \
  +exp=ppo/train \
  backend=mjlab \
  task.num_envs=8192 \
  total_iters=20000 \
  wandb.mode=disabled
```

运行少量环境和少量迭代的冒烟测试：

```bash
HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 \
python projects/mimic-lite/scripts/train.py \
  task=tracking-base-l0 \
  task/motion=l0/filtered_v1 \
  +exp=ppo/train \
  backend=mjlab \
  task.num_envs=16 \
  total_iters=2 \
  wandb.mode=disabled
```

如果 shell中存在旧 IsaacLab Python alias，应先取消：

```bash
unalias python 2>/dev/null || true
hash -r
```

或者始终显式使用：

```bash
venv/mjlab/.venv/bin/python
```

## L0 V2 ONNX导出与部署工具

本仓库增加了一套不修改现有 ROS2部署 C++代码的 L0 V2部署流程。

### 部署 ABI

原始 MimicLite策略使用两个输入：

```text
policy  [1,399]
command [1,240]
    ↓
action  [1,21]
```

现有机器人部署控制器只绑定一个扁平输入。因此部署版本将 motion lookup、历史选择、`projected_gravity`重建、`command[240]`生成和原始策略合并到一个 ONNX中：

```text
obs [1,560]
    ↓
policy.onnx
    ↓
actions [1,21]
```

控制器使用以下选择性历史帧：

```text
[0, -1, -2, -3, -4, -8, -16]
```

单帧80维观测布局：

```text
motion command/time carrier   8
anchor orientation            6
base angular velocity         3
relative joint position      21
joint velocity               21
previous action              21
总计                         80
```

最终输入大小为：

```text
80 × 7 = 560
```

### 从 NPZ导出 motion ONNX

将 NPZ motion导出为带 joint/body名称、FPS和帧数元数据的 ONNX：

```bash
venv/mjlab/.venv/bin/python \
  projects/mimic-lite/scripts/deploy/export_motion_to_onnx.py \
  --motion-file active_adaptation/assets/motions/l0_v2_train_filtered_v1/cmu_12_03.npz
```

默认输出：

```text
projects/mimic-lite/motion_onnx_cfg/cmu_12_03.onnx
```

接口：

```text
time_step [1,1]
  → joint_pos       [1,21]
  → joint_vel       [1,21]
  → body_pos_w      [1,B,3]
  → body_quat_w     [1,B,4]
  → body_lin_vel_w  [1,B,3]
  → body_ang_vel_w  [1,B,3]
```

### 从 checkpoint导出原始 policy

使用 `play.py` 导出原始 MimicLite policy ONNX及其 YAML：

```bash
HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 \
venv/mjlab/.venv/bin/python projects/mimic-lite/scripts/play.py \
  task=tracking-base-l0 \
  task/motion=l0/filtered_v1 \
  +exp=ppo/train \
  backend=mjlab \
  task.num_envs=1 \
  checkpoint_path=/path/to/checkpoint_20000.pt \
  export_policy=true \
  export_only=true
```

导出目录：

```text
projects/mimic-lite/scripts/exports/L0V2TrackBase/
```

### 一键生成部署 ONNX包

运行：

```bash
projects/mimic-lite/scripts/deploy/prepare_monolithic_deploy.sh \
  projects/mimic-lite/scripts/exports/L0V2TrackBase/policy-4v9tf3q3-20000.onnx \
  projects/mimic-lite/motion_onnx_cfg/cmu_12_03.onnx \
  projects/mimic-lite/scripts/exports/L0V2TrackBase/deploy_bundle
```

输出：

```text
deploy_bundle/
├── policy.onnx
├── motion.onnx
├── rl_config.yaml
├── native_policy_deploy.onnx
└── native_motion_deploy.onnx
```

真正部署需要：

```text
policy.onnx
motion.onnx
rl_config.yaml
```

`native_*` 是用于数值对照和问题排查的中间模型。

一键脚本会自动执行：

- policy固定 batch维度；
- opset转换为18；
- motion部署ABI规范化；
- 将 motion数据嵌入 monolithic policy；
- 生成单输入560维部署图；
- 生成对应 `rl_config.yaml`；
- ONNX checker检查；
- ONNX Runtime加载及ABI检查；
- 保留原始输入模型，不覆盖源文件。

该脚本适用于相同 ABI 的 L0 V2 Tracking Base策略：21个关节、`policy[399]`、`command[240]`以及相同的历史和未来帧offset。如果训练任务的观测结构发生变化，需要同步更新构建脚本。

### Jetson TensorRT转换

TensorRT engine必须在目标 Jetson或完全一致的 JetPack、TensorRT和GPU环境中生成：

```bash
/usr/src/tensorrt/bin/trtexec \
  --onnx=policy.onnx \
  --saveEngine=policy.trt \
  --fp16 \
  --memPoolSize=workspace:2048

/usr/src/tensorrt/bin/trtexec \
  --onnx=motion.onnx \
  --saveEngine=motion.trt \
  --fp16 \
  --memPoolSize=workspace:1024
```

在 Jetson Orin、TensorRT 10.3、CUDA 12.6上的验证结果：

```text
motion_clock：解析、构建、反序列化、推理全部通过
policy_monolithic：解析、构建、反序列化、推理全部通过
policy平均GPU推理时间约0.398 ms
motion平均GPU推理时间约0.034 ms
```

### ROS2部署目录

```text
legged_deploy/policy/l0_v2/<策略名>/
├── policy.onnx
├── policy.trt
├── motion.onnx
├── motion.trt
└── rl_config.yaml
```

`rl_config.yaml`中名称必须对应：

```yaml
policy_name: "policy"
motion_name: "motion"
```

该配置已经通过当前 `rl_controller`的实际配置解析、维度检查、TensorRT加载和 motion预计算验证。部署日志应包含：

```text
RL_imitation: policy '<策略名>' loaded OK
Policy created successfully, entering spinUntilShutdown
```

### Sim2Sim：原始策略

原始双输入 MimicLite策略：

```bash
bash projects/mimic-lite/scripts/deploy/sim2sim.sh native \
  --policy /path/to/native_policy.onnx \
  --motion /path/to/native_motion.onnx \
  --no-headless
```

### Sim2Sim：部署策略可视化

使用和 ROS2部署一致的单输入 monolithic策略：

```bash
bash projects/mimic-lite/scripts/deploy/sim2sim.sh deploy \
  --policy projects/mimic-lite/scripts/exports/L0V2TrackBase/policy.onnx \
  --config projects/mimic-lite/scripts/exports/L0V2TrackBase/rl_config_monolithic.yaml \
  --reference-motion projects/mimic-lite/motion_onnx_cfg/cmu_12_03-deploy.onnx \
  --duration 20 \
  --no-randomization \
  --no-headless \
  --realtime
```

一直运行到手动关闭 MuJoCo窗口：

```bash
bash projects/mimic-lite/scripts/deploy/sim2sim.sh deploy \
  --policy projects/mimic-lite/scripts/exports/L0V2TrackBase/policy.onnx \
  --config projects/mimic-lite/scripts/exports/L0V2TrackBase/rl_config_monolithic.yaml \
  --reference-motion projects/mimic-lite/motion_onnx_cfg/cmu_12_03-deploy.onnx \
  --duration 0 \
  --no-randomization \
  --no-headless \
  --realtime
```

带随机化和速度扰动：

```bash
bash projects/mimic-lite/scripts/deploy/sim2sim.sh deploy \
  --policy projects/mimic-lite/scripts/exports/L0V2TrackBase/policy.onnx \
  --config projects/mimic-lite/scripts/exports/L0V2TrackBase/rl_config_monolithic.yaml \
  --reference-motion projects/mimic-lite/motion_onnx_cfg/cmu_12_03-deploy.onnx \
  --duration 20 \
  --randomization \
  --seed 42 \
  --no-headless \
  --realtime
```

### Sim2Sim视频录制

增加 `--record` 后，视频默认按时间戳保存到：

```text
projects/mimic-lite/sim2sim_save/sim2sim-YYYYMMDD-HHMMSS.mp4
```

同时打开 MuJoCo窗口并录制：

```bash
bash projects/mimic-lite/scripts/deploy/sim2sim.sh deploy \
  --policy projects/mimic-lite/scripts/exports/L0V2TrackBase/policy.onnx \
  --config projects/mimic-lite/scripts/exports/L0V2TrackBase/rl_config_monolithic.yaml \
  --reference-motion projects/mimic-lite/motion_onnx_cfg/cmu_12_03-deploy.onnx \
  --duration 20 \
  --no-randomization \
  --no-headless \
  --realtime \
  --record
```

指定输出文件名和分辨率：

```bash
bash projects/mimic-lite/scripts/deploy/sim2sim.sh deploy \
  --policy projects/mimic-lite/scripts/exports/L0V2TrackBase/policy.onnx \
  --config projects/mimic-lite/scripts/exports/L0V2TrackBase/rl_config_monolithic.yaml \
  --reference-motion projects/mimic-lite/motion_onnx_cfg/cmu_12_03-deploy.onnx \
  --duration 20 \
  --no-randomization \
  --no-headless \
  --realtime \
  --record \
  --record-path projects/mimic-lite/sim2sim_save/cmu_12_03.mp4 \
  --record-width 1920 \
  --record-height 1080
```

录制帧率与策略频率一致，当前配置为50 FPS。使用 `--headless --record` 可以不打开窗口，仅离屏录制。

已完成的验证包括：

```text
原始策略数值等价验证
ONNX Runtime验证
Jetson TensorRT parser及FP16 engine验证
TensorRT实际推理验证
MuJoCo闭环Sim2Sim验证
多随机种子、摩擦变化、初始状态和根速度扰动验证
ROS2 rl_controller配置与模型初始化验证
```

## 故障排查

### IsaacLab Warp缓存

如果 IsaacLab错误地加载 Isaac Sim自带的 Warp，而不是虚拟环境中的 `warp-lang`，请清理 Omni Warp缓存后重试：

```bash
rm -rf venv/isaaclab/.venv/lib/python3.11/site-packages/isaacsim/extscache/omni.warp*
rm -rf venv/isaaclab/.venv/lib/python3.11/site-packages/isaacsim/kit/data/Kit/Isaac-Sim/5.1/exts/3/omni.warp*
```

### MJLab与 MuJoCo兼容问题

如果 MJLab训练在导入 `mujoco_warp` 时出现类似 `mujoco.mjtEnableBit.mjENBL_MULTICCD`不存在的错误，环境可能解析到了 `mujoco>=3.8`。请固定 `mujoco<3.8` 并重新同步环境：

```bash
uv --project venv/mjlab add 'mujoco<3.8'
uv --project venv/mjlab sync
```

## 引用

如果 MimicLite对你的研究有帮助，请引用：

```bibtex
@misc{mimiclite2026,
  author       = {{RoboParty Lab Team}},
  title        = {MimicLite: Efficient and Effective General Humanoid Motion Tracking},
  year         = {2026},
  howpublished = {\url{https://github.com/EGalahad/mimic-lite}},
  note         = {Technical report: \url{https://github.com/Roboparty/MimicLite/blob/main/mimic-lite.pdf}}
}
```
