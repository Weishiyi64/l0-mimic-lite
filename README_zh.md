# AMP_mjlab — Luvbotic L0 AMP 行走训练

[English README](README.md)

在 **mjlab (MuJoCo)** + 本地 **rsl_rl** fork 上做 AMP（对抗式运动先验）人形 **行走** 训练，
机器人为 **Luvbotic L0**（**12 DoF，纯腿**）。

项目起源于 LeggedLab_AMP（Isaac/PhysX）的 AMP 移植。平地仅保留 `l0_flat_amp`，对应 2026-10-27 16:03 的严格对称 C2 实验；粗糙地形入口保留。V2 阶段的历史对照见
[`L0_V2_AMP_COMPARISON.md`](L0_V2_AMP_COMPARISON.md)。

> 部署集成代码：[ccrpRepo/wbc_fsm](https://github.com/ccrpRepo/wbc_fsm)（`MJAmp State`）。

## 这是什么

- **机器人**：Luvbotic L0，12 个主动腿关节（臂/颈在 MJCF 里焊死，保留 body 质量/惯量）。
- **任务**：速度跟踪行走，纯 walk/run（**无摔倒爬起 recovery**）。
- **AMP**：单 actor-critic + AMP 判别器（LSGAN、独立优化器、梯度惩罚）。AMP 观测是
  48 维 joint + 足端 anchor 布局 × 3 帧历史（144 维）。
- **专家数据**：LeggedLab 的 `*.txt` motion（与引擎无关的纯数字），直接读取——**无需 NPZ/CSV 转换**。
- **其它**：可选结构 C2 等变 actor、不变 critic、对称观测归一化、penalty/命令范围 curriculum、domain randomization
  （质量/armature/增益/摩擦/推力/action delay）、ONNX 导出。

## 当前 V5 版本

平地任务固定对应 `2026-10-27_16-03-45_v5_c2_strict_symmetric_condim3_turn`：

- C2 Actor / 不变 Critic，隐藏层 `[784,392,196]`，Actor / Critic 对称归一化，配对动作标准差。
- 对称 `l0_symmetric.xml`，四胶囊脚底全部 condim=3，滑动摩擦 0.2～1.2。
- 左右 PD、T–N 倍率、armature、关节摩擦、参考位置和编码器偏差配对；base 质心 y 偏移为零。
- 镜像不变的 AMP 判别器、对称归一化及配对专家样本。保留该实验的 `amp_training_variant=c2`：post-reset AMP 和 minibatch 归一化，不替换为 AMPFixed。
- 数据固定为 `src/assets/motions/luvbotic_l0/amp_symmetric_turn` 中八段动作：两组 run、一组 walk3、turn_around_001，均有镜像。walk1_subject5 已被转向动作替换。
- 4096 环境、seed 42、24 steps/update、200 万专家预采样；原实验配置上限为 100000 轮，默认从头训练。

模型、运动数据和训练代码在本仓库，不依赖归档工作区。原始历史 ONNX 仍可用于部署回放，但不再提供对应的旧平地训练 task。

## 环境要求

- Linux、NVIDIA GPU + 驱动
- Python 3.11
- conda

## 安装

```bash
# 1. 建环境
conda create -n mjlab python=3.11 -y
conda activate mjlab

# 2. 安装本项目（会拉 mjlab==1.2.0 及依赖）
cd AMP_mjlab
python -m pip install -e .

# 3. 用本地 AMP fork 覆盖 mjlab 自带的 rsl-rl
#    （pip 关于 rsl-rl-lib 的依赖冲突警告是预期的，可忽略）
python -m pip install -e ./rsl_rl

# 4. 补装未自动拉取的运行依赖
python -m pip install scipy

# 5. 打 mjlab observation-manager 补丁（新增 history_ordering="time"）
MJLAB_DIR=$(python -c "import mjlab, os; print(os.path.dirname(mjlab.__file__))")
cp mjlab_patch/mjlab/managers/observation_manager.py "$MJLAB_DIR/managers/observation_manager.py"
```

说明：
- 本次核对的环境使用 `warp-lang==1.12.1`；mjlab 对依赖只设下限，重新安装不一定得到相同版本。
  对于 warp ≥ 1.13，`src/__init__.py` 保留了 `wp.context` 的兼容别名。
- 必须装本地 rsl_rl fork：它带着 LeggedLab 语义的 AMP 栈（`amp_ppo`、`AMPDiscriminator`、
  `amp_on_policy_runner`、`motion_loader`）。

本次实验环境核对值：Python 3.11、mjlab 1.2.0、PyTorch 2.7.0+cu128、MuJoCo 3.9.0、
mujoco-warp 3.8.1、warp-lang 1.12.1、tyro 1.0.13。

## 任务与训练

- `l0_flat_amp`：唯一 L0 平地任务，默认即为上面的 16:03 实验配置。
- `Luvbotic-L0-AMP-Rough`：粗糙地形任务，未修改。

```bash
conda activate mjlab
./train.sh
# 等价入口：
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python scripts/train.py l0_flat_amp
```

不需要额外指定 symmetric、condim、数据目录或 AMP 参数。仅改 task 名不会改变计算。原训练进程和 checkpoint 保留，新的运行写入新的时间戳目录。

复现检查：

```bash
python -m unittest discover -s tests -p 'test_flat_reproduction.py' -v
```

检查完整环境／算法配置、事件顺序、训练模型／数据及数值计算代码指纹。改名整理应保持这些内容一致；这不等于承诺 GPU 仿真整条训练轨迹逐位一致。中断续训也不恢复完整仿真状态和全部随机数状态，不能视作连续运行的逐位复现。

可追加参数，例如 `./train.sh --agent.max-iterations=10000`，但改变环境数、数据、随机种子等参数后不再是本实验的原配置。

## 回放 / 部署

### AMP 专家动作回放

`replay_amp.sh` 可对单个 AMP `.txt` 或目录进行运动学回放；目录会递归发现动作，默认
排除文件名含 `mirrored` 的镜像副本。回放只设置根位姿和 12 个腿部关节，不运行策略或
动力学积分。

```bash
# 回放单条原地旋转启停动作
./replay_amp.sh --motion \
  src/assets/motions/luvbotic_l0/amp_turn_stop_policy6200_v2/turn_stop_yaw_p2.50_turn_3.00s.txt

# 连续回放整个目录；N/P 切换，空格暂停，R 重播，F 切换相机跟随
# Ctrl+C 或点击 MuJoCo 窗口关闭按钮均会退出整个回放进程
./replay_amp.sh --motion src/assets/motions/luvbotic_l0/amp_symmetric_turn --speed 0.5

# 无窗口验证数据、模型和关节映射
./replay_amp.sh --motion src/assets/motions/luvbotic_l0/amp_turn_stop_policy6200_v2 \
  --include-mirrored --validate-only

# 离屏导出 MP4 和中间帧 PNG
./replay_amp.sh --motion src/assets/motions/luvbotic_l0/amp_symmetric_turn \
  --video-dir output/amp_replay --seconds 5
```

Python 接口位于 `scripts.amp_replay`：`load_amp_clip()` 用于校验/读取，`AMPReplay.set_time()`
可将任意插值时刻写入 MuJoCo，`replay_amp()` 可直接打开 viewer。接口兼容 51 列标准动作和
带 3 个遗留尾列的 54 列动作，根四元数使用 SLERP 插值并从 AMP `xyzw` 转为 MuJoCo `wxyz`。

仓库固定保存了下面两次实验实际部署到真机的 ONNX，同事可直接运行 sim2sim，
无需训练日志或重新导出：

| 真机策略 | 对应训练目录（`logs/rsl_rl/l0_flat_amp/` 下） | 网络 |
| --- | --- | --- |
| `l0_v5_amp_10271_mjlab` | `2026-10-27_12-38-45_v5_c2_friction02_12_condim34` | C2 结构等变网络 |
| `l0_v5_amp_10272_mjlab_no_torsional_friction` | `2026-10-27_12-50-43_v5_original_motions_symmetric_condim3_friction02_12` | 原始 MLP |

```bash
conda activate mjlab
# C2，训练时采用混合 condim=3/4
./sim2sim.sh --policy=policies/l0_v5_amp_10271_mjlab.onnx
# 原始 MLP，训练时采用对称 XML、全部 condim=3
./sim2sim.sh --policy=policies/l0_v5_amp_10272_mjlab_no_torsional_friction.onnx
```

两份文件均取自对应的实际部署包，采用单次推理（360 维输入、21 维输出），没有额外镜像平均。
同名 JSON 保存对应训练目录、部署时间及 SHA256，后续训练导出不会覆盖这些文件。
上述命令使用默认 `l0_deploy.xml`；若要使用对称模型，在命令末尾追加
`-- --xml=src/assets/robots/luvbotic_l0/xmls/l0_deploy_symmetric.xml`。

```bash
# 可视化训练好的 checkpoint（默认开 ONNX 导出）
python scripts/play.py l0_flat_amp \
  --checkpoint-file logs/rsl_rl/l0_flat_amp/<run_dir>/model_<iter>.pt

# 在 MuJoCo 里 sim2sim 部署（支持手柄；需先 pip install onnxruntime）。
# sim2sim.sh 会从最新 checkpoint 导出 21-DoF 部署 ONNX 再启动 viewer。策略本体是
# 12-DoF（纯腿），部署 ONNX 把它包成 21-DoF 接口（12 腿动作 + 9 上半身用固定 PD 锁
# 在默认姿），与 LeggedLab 一致；机器人模型用 21-DoF 的 xmls/l0_deploy.xml。
bash sim2sim.sh                                 # 最新 run、最新 checkpoint
bash sim2sim.sh --load_run=<run> --checkpoint=model_<iter>.pt
bash sim2sim.sh --record                        # 录视频
bash sim2sim.sh --roll-window=20 --roll-csv=/tmp/base_roll.csv  # 可选：导出曲线数据
# 或手动两步：
python scripts/export_onnx.py --task=l0_flat_amp     # -> <run>/amp_policy_deploy.onnx
python scripts/sim2sim_l0.py --policy=logs/rsl_rl/l0_flat_amp/<run>/amp_policy_deploy.onnx
```

sim2sim 默认在右下角显示 base 的 roll 实时曲线（角度制，最近 10 秒仿真时间），
右上角显示该窗口内的均值、标准差、RMS 和峰峰值。`--no-roll-plot` 可隐藏实时图。
退出时优先显示整段 roll 曲线，并打印整段统计。`--roll-csv` 可保存时间、roll、
base 局部 X 轴角速度及速度指令；`--record` 也会将这些 roll 数据存入 `data.npz`。
局部 X 轴角速度在有 pitch/yaw 运动时不等于欧拉角 roll 的变化率。

## 目录结构

```
src/assets/robots/luvbotic_l0/   L0 MJCF (12 DoF) + l0_constants.py + EntityCfg
src/assets/motions/luvbotic_l0/amp_txt/   LeggedLab AMP 专家 motion（6 个 .txt）
src/tasks/amp_loco/amp_env_cfg.py   LeggedLab-parity 任务工厂 make_amp_env_cfg()
src/tasks/amp_loco/config/l0/       L0 env_cfgs / rl_cfg + 任务注册
src/tasks/amp_loco/mdp/             observations / rewards / terminations / curriculum / events / l0_symmetry
src/tasks/amp_loco/rl/              AMP runner 包装 + ONNX 导出
rsl_rl/                             本地 AMP 栈 fork（amp_ppo / AMPDiscriminator / runner / motion_loader）
scripts/                           train / play / list_envs / export_onnx / sim2sim_l0
sim2sim.sh                         导出 21-DoF 部署 ONNX 并启动 sim2sim viewer
src/assets/robots/luvbotic_l0/xmls/l0_deploy.xml   21-DoF sim2sim 模型（仅部署用）
mjlab_patch/                       必须的 observation_manager 补丁
```

## 关键不变量

- `执行器数 == policy 输出维 == len(min_normalized_std) == AMP joint 列数 == 12`。
- AMP 观测维度 `== 48（每帧）× 3（历史）== 144`（runner 构造时断言）。
- AMP 的 joint/anchor 列序在 env 观测项与 `AMPLoader` 之间用 `preserve_order=True` 保持一致，
  从而 policy 与 expert 的 AMP 观测逐列对齐。

## 致谢

- [Legged Lab / LeggedLab_AMP] — 本项目移植的 L0 AMP 训练配方来源。
- [unitreerobotics/unitree_rl_mjlab](https://github.com/unitreerobotics/unitree_rl_mjlab) — mjlab 思路启发。
- [Open-X-Humanoid/TienKung-Lab](https://github.com/Open-X-Humanoid/TienKung-Lab) — rsl_rl AMP 实现参考。

## 严格左右对称 C2 实验

```bash
./train.sh
```

采用与 `v5_c2_friction02_12_condim34` 相同的 C2 Actor/Critic 网络；此实验使用对称 XML、所有脚部 `condim=3`、滑动摩擦 `0.2～1.2`，4096 环境、seed 42，从头训练。左右 PD、T–N 倍率、关节 armature/摩擦、关节参考位置和编码器偏差按镜像配对；base 质心 y 偏移为零。指令、扰动、初始状态及观测噪声保持左右镜像不变的分布，不强制左右腿姿势一致。

AMP 判别器及其归一化保证镜像不变，每批专家样本包含精确镜像配对。专用数据目录 `src/assets/motions/luvbotic_l0/amp_symmetric_turn` 用 `turn_around_001` 及镜像替换 `walk1_subject5` 及镜像，脚部参考位姿由对称 V5 模型重算；来源哈希保存在 manifest.json。旧平地任务注册已移除；历史部署策略和粗糙地形所需的数据保留。

检查命令：`python -m unittest discover -s tests -p 'test_strict_symmetry.py'`；实际 GPU 参数/观测检查：`L0_GPU_TESTS=1 python -m unittest discover -s tests -p 'test_strict_symmetry_runtime.py'`。镜像关系允许浮点舍入误差；不承诺单条闭环步态每一步严格镜像。


## L0 旋转、步频与启停专项训练

三项改进直接应用于原有 `l0_flat_amp` 任务，默认从头训练，不加载 checkpoint。
默认训练 100000 次迭代，保留常规环境的初始速度范围及课程扩展。

```bash
./train.sh
# 指定 GPU 或训练迭代数：
./train.sh --gpu-ids=0 --agent.max-iterations=100000
```

- 70% 常规环境保留原有线速度/角速度独立采样。
- 10% 固定为纯原地旋转，线速度始终为零，左右旋转角速度幅值为 0.6–3.14 rad/s。
- 10% 固定为启停环境：每次重置从零速度开始，静止与运动交替，各保持 1.5–3 秒。
  运动命令均匀选择前进 0.6–1.6 m/s 或后退 0.6–1.0 m/s，横向和旋转命令为零。
  采用速度命令阶跃，不注入机器人速度；这组环境关闭外部推力事件。
  4096 个环境时，各专项组约 410 个。
- 10% 固定为原地旋转启停环境，线速度始终为零，旋转与停止交替；旋转速度幅值
  覆盖 0.4–3.14 rad/s 且左右等概率，单阶段保持 0.2–5 秒。这组环境同样关闭外部推力。
- 新增每只脚四个胶囊体的独立地面接触检测。纯旋转时，前一次腾空至少 0.06 秒、
  当前接触前 0.06 秒内，四个胶囊体同时有超过 1 N 的接触力获得奖励；
  接触起始时间差越大奖励越低，部分胶囊体触地给予小幅负分。奖励权重为 0.5。
  此项按每只脚计算，支撑脚持续贴地不会持续获得奖励。
- 单脚超时腾空惩罚阈值由 0.26 秒降至 0.22 秒，权重由 -1 增至 -2。
  这是缩短摆动相的初始调参值，实际步频和稳定性需要训练后评估。
  `--max-foot-air-time=0.24` 可调整阈值。

播放配置关闭专项分组，保留手动命令控制。AMP 参考动作使用 `amp_symmetric_turn`，
并加入 `amp_turn_stop_policy6200_v2` 的 18 条旋转启停动作。后者按 `MotionWeight`
精确占专家采样的 10%，覆盖正负 0.4–2.5 rad/s（已删除停止段两脚 yaw 差变化
超过 20° 的动作）；每条动作均要求机身实际改变朝向，
并且左右脚各自的世界位置位移至少 2 cm。请保留参考动作及对应镜像关系和
录制目录中的 `manifest.json`。


## ONNX 左右转对称性评估

使用当前 sim2sim 部署参数，测量镜像观测的动作误差，以及纯原地旋转的左右稳态转速、漂移和跌倒情况。
每档使用 5 组镜像初态，先站立 2 秒、再转向 15 秒，统计最后 12 秒；输出 JSON、CSV 和原始轨迹 NPZ。

```bash
python scripts/evaluate_turn_symmetry.py \
  --policy logs/rsl_rl/l0_flat_amp/exported/amp_policy.onnx \
  --output logs/evaluations/turn_symmetry \
  --rates 0.5 1.0 1.5 2.0 2.5 3.14 --seeds 5 --workers 1
```

默认使用 `l0_deploy_symmetric.xml`。评估结论针对该部署模型和测试初态；稳态均值对称与瞬时波形逐点重合分别衡量。

当前 AMP 后退参考已恢复为 `amp_symmetric_turn/walk3_subject2_4860_5400.txt` 及其镜像；`backward_001` 两份文件已移出训练目录并保留备份。

## 旋转停止时固定支撑脚的奖励实验

以 `2026-11-04_13-31-52_v5_c2_turnstop10_hip_yaw_zero_fresh` 的奖励配置为基线：

```bash
./train.sh --turn-stop-experiment support-anchor \
  --env.scene.num-envs 4096 \
  --agent.run-name v5_c2_turnstop10_support_anchor_fresh
```

在原地转向命令（平面速度不超过 0.1 m/s、yaw 速度至少 0.3 rad/s）变为零指令时，
按零指令前的 yaw 角速度指令方向选择支撑脚：正值左转选左脚、负值右转选右脚，
指定脚已接触地面时，立即将其世界位置和 yaw 锁存为本次静止阶段的固定目标；
指定脚仍在空中时，进入等待状态，让它先正常落地，再锁存落地时的位置和 yaw。
例如左转停下：左脚在地上、右脚抬起时立即对齐左脚；左脚抬起时先等左脚落地再开启。
右转按右脚作相同处理。载荷大小不参与选脚，接触按垂直接触力超过 1 N 判定。
以后即使载荷换脚或目标脚离地，也不重选目标，
只在运动指令恢复或环境重置时解除。初始站立及直行启停不触发这种锁存。

新增惩罚分别记录在 `Episode_Reward/stop_anchor_*`：支撑脚位置漂移（权重 -2000）、
yaw 漂移（-20）、线角速度（-2）、失去承重接触（-2），机身朝向误差（-10）、另一只脚
朝向误差（-5），相对锁存朝向的双脚前后错位（-10），以及足部世界 z 角速度超过
3 rad/s 的部分（-0.1）。方向误差使用最短角差。等待指定脚落地期间，所有新增惩罚均为零；
开始锁存时，对齐与支撑脚保护同时生效，0.35 秒落地时限也从此时开始计时。
另一只脚尚未接触、踝关节高度距锁存支撑踝高度不超过 4 cm 时，加强三者的角度
超差惩罚（-10），并随下降速度增强。另一只脚首次检测到垂直接触力超过 1 N 时，
额外执行一次三者朝向检查（-20）：每个朝向必须在锁存朝向的 3° 内，否则产生一次
失败惩罚并加上角度超差的连续惩罚；之后补转不能消除这次记录。超过 0.35 秒仍未落地
还有持续增大的超时惩罚（-10），避免通过悬空规避首次落地检查。
若另一只脚在锁存开始时已落地，不追溯惩罚已经发生的接触；持续的朝向对齐项仍生效。
只有另一只脚在锁存开始时尚未落地，或之后被检测到抬起，才检查它后续首次落地的对齐情况。
接触按控制周期采样，可能遗漏短于一个周期的接触。以上是初始调参值，尚无训练后效果验证。

等待和锁存期间，原双脚 yaw 对齐、髋 yaw 归零、机身坐标系双脚前后错位项停用；
锁存开始后由上述固定目标替代，其余静止阶段保留原项。关节/机身静止速度惩罚在等待
阶段也停用，锁存开始后重新计时，延迟 1 秒生效，避免妨碍正常落地及随后对齐。
跑步奖励、AMP、课程和观测接口沿用基线，但共享策略的训练仍可能改变其他指令下的行为。

这是一组软奖励，不是物理焊接约束；无法保证有惯性的支撑脚在零指令到达瞬间速度严格为零。
指定脚先落地再启用的分支，并不要求机身和另一只脚在该指定脚落地前转正。
另一只脚也可能已落地或临近落地，此时不能保证在其本次落地前转正。
要提高这种时序目标的可实现性，应在训练中覆盖足够的有效摆动窗口；
若要严格控制落地次序，需要配合相位安排和带接触约束的轨迹控制，不能仅依靠奖励。
当前固定目标只用于训练奖励，没有额外输入给原 45 维每帧 Actor；若需要精确的持久目标闭环，
应进一步引入目标误差/支撑脚标记观测（并同步扩展 C2 镜像与部署导出），或采用带接触约束的控制器。
验收应测量目标脚最大位移/偏航、机身和另一脚的最终角度误差、收敛时间及足部角速度峰值。

运行相关检查：`python -m pytest -q tests/test_support_anchor.py`。

### 固定支撑脚实验的 pitch / 平滑对齐对照

新增 `support-anchor-pitch-pos10-deadzone10-smooth-no-turn-push`：从
`support-anchor-pitch-pos10-deadzone10` 配置从头训练，保留支撑脚位置权重 -10、
pitch 权重 -10 和相对参考站姿的 10° pitch 死区；叠加 smooth 组的五次朝向参考、
落地时限及腾空时间放宽，并关闭持续原地旋转分组的随机推力。直行启停与旋转启停
分组原本已免推力，普通行走环境仍保留随机推力，其他随机化保持原配置。站立时还叠加
与 `2026-11-05_15-49-14_v5_c2_turnstop10_yaw5_reference-pose_4096_restart_fresh`
一致的完整参考姿态奖励：零指令连续 1 秒后，以权重 -10 跟踪 12 个腿部关节角、完整
重力投影和 0.456224 m 参考机身高度；零指令中断时关闭并清零计时。

`./train.sh --turn-stop-experiment support-anchor-pitch-pos10-deadzone10-smooth-no-turn-push --env.scene.num-envs 4096 --agent.seed 42 --agent.max-iterations 100000 --agent.run-name v5_c2_pos10_deadzone10_smooth_no_turn_push_4096_fresh`

三组均以 `support-anchor` 为基线，支撑脚位置权重保持 -2000，使用相同网络、观测、
AMP、指令分组和 4096 环境，从头训练：

| 选项 `--turn-stop-experiment` | 改动 |
| --- | --- |
| `support-anchor-pitch` | 仅增加 `stop_anchor_pitch=-10`，跟踪参考站姿的重力投影 x 分量 |
| `support-anchor-smooth` | 不加 pitch；机身/另一脚采用五次 yaw 参考轨迹，并同步调整落地、腾空及静止速度惩罚的时限 |
| `support-anchor-both` | 同时应用 pitch 和平滑对齐 |
| `support-anchor-both-reference` | 在 both 上叠加历史参考姿态跟踪（权重 -10，零指令 1 秒后生效），保留 both 的全部奖励 |

pitch 参考来自 `standing_reference.json`，`reference_gravity_x=0.011159576257815966`，
只在指定脚已落地并锁存后生效，惩罚为 `(g_x-reference_gravity_x)^2`。

平滑组在锁存时记录机身和另一脚的初始 yaw，分别沿最短角差到支撑脚的固定 yaw：
`s(u)=10u^3-15u^4+6u^5`，`u=clip(elapsed/T,0,1)`。
共同持续时间 `T=max(0.25,1.875*max(|delta_body|,|delta_other|)/3.0)` 秒，
使参考轨迹的峰值角速度不超过 3 rad/s；不对 T 作会破坏该上界的硬截断。
例如 78° 角差对应约 0.85 秒轨迹，而非固定的 0.35 秒落地期限。

机身/另一脚的朝向及临近落地角度惩罚跟踪当前轨迹参考；支撑脚仍跟踪固定目标，
另一脚的前后位置目标也使用同一五次进度，从锁存瞬间的前后偏移平滑收敛到零，权重为 -20；
首次实际落地仍检查最终朝向的 3° 容差。落地期限改为 `T+0.15` 秒。
本次另一脚的腾空允许时间为 `max(原阈值,锁存时已有腾空时间+T+0.15)`，
只在锁存有效且尚未完成首次落地时使用。指定脚、等待阶段、运动阶段、首次落地完成后的新摆动
均使用原腾空惩罚；1.6 m/s 跑步时原 0.18 秒阈值保持不变。
静止关节/机身速度惩罚的启用时间为 `max(原1秒延迟,T+0.15)`，避免轨迹未完成就要求静止。

这些轨迹是训练奖励中的参考，不新增 Actor 输入，也不是硬角速度限制；实际平滑程度
需要训练后用相同停转相位回放比较。检查：
`python -m pytest -q tests/test_support_anchor_refinements.py tests/test_support_anchor.py`。
