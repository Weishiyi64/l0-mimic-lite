# Project Guide — AMP_mjlab

mjlab + rsl_rl AMP humanoid locomotion 训练仓库。
当前支持机器人：**Luvbotic L0（12 DoF 纯腿）**，单机器人。

> **2026-06 重大变更（LeggedLab parity 移植）**：本仓库已从"G1 + L0 双机器人、21D 锁颈、自建 recovery、body-centric AMP"
> 整体迁移为"**只保留 L0、12 DoF 纯腿、纯 locomotion（无 recovery）、joint+足端 anchor AMP**"，训练规格与
> `LeggedLab_AMP`（Isaac/PhysX）逐项对齐，只有底层物理引擎不同（mjlab=MuJoCo）。G1 已删除。下文凡涉及
> "21D / 锁颈 / recovery / BaseRobot / body-centric AMP / G1" 的旧约束均已失效，以本节与各文件实现为准。
> AMP 专家数据改用 LeggedLab 的 `*.txt`（与引擎无关，数值可复现）；rsl_rl 的 AMP 栈（amp_ppo /
> AMPDiscriminator / amp_on_policy_runner）已换成 LeggedLab 语义（独立判别器优化器、LSGAN、grad penalty、
> symmetry + mirror loss、当前 rollout 而非 replay buffer）。引擎耦合项（接触力终止阈值、restitution、电机 T-N）
> 只能语义对齐；action delay 已用 mjlab `DelayedActuator` 接上。仍有 3 处小的非引擎差异（reset default_ratio、
> obs clip、rough 地形生成器），见 `L0_V2_AMP_COMPARISON.md`。

## Engineering Constraints

这些约束是本仓库后续 coding 的**一级工程约束**，不是风格建议。

### 作用范围
- 本文件是项目级指南：只有当当前会话加载了本仓库的 `CLAUDE.md` 时才生效。
- 不会自动影响其他项目；除非其他项目也有同名/上级目录指南包含这些约束，或你把它们放进全局 agent 配置。
- 如果子目录还有更近的 `CLAUDE.md`，通常以更具体的项目/子目录说明为准。

### 默认取向
- 优先简单直接的数据流与控制流，不为"理论优雅"引入额外抽象层。
- 优先解决真实问题，不为未来场景预埋复杂框架。
- 优先把复杂度消灭在设计里，不包进 manager/factory/coordinator 名字里。

### 必须遵循
- 小而清晰的接口优先。
- 优先组合现有稳定模块，不新增"万能层""统一抽象层""Base\*"或过度泛化封装。
- 优先通过更好的数据结构消灭特殊情况，不继续堆 if/else。
- 命名必须直白，描述真实语义、所有权、生命周期和失败路径。
- 不把坏状态悄悄修平；异常时暴露不变量被破坏的位置。
- 新抽象必须证明降低了整体复杂度；只搬运复杂度则不抽。
- **修改代码前必须恢复计划上下文并校准文档**：本项目中任何会修改代码的任务，都必须先使用 `planning-with-files` 读取当前 active plan 的 `task_plan.md` / `findings.md` / `progress.md`，再使用 `grill-with-docs` 对照代码与现有文档校准术语、决策和边界；若发现实现或决策变化，必须同步更新对应 planning 文档，必要时更新 `L0_V2_AMP_COMPARISON.md` / README / ADR。当前长期计划目录为 `.planning/l0-v2-amp-mjlab-integration/`。

### 明确不鼓励
- 为"模式统一"引入不需要的架构层。
- 过度 OO / 继承 / 配置化 / 泛型化。
- 把复杂交互拆成大量弱关联小文件。
- 用 silent fallback、隐式同步、魔法默认值维持表面整洁。
- 为避免修改旧代码而额外包适配器。

### 项目化映射（在本仓库语境下的具体含义）

- **机器人维度**：L0 = **12 DoF 纯腿**（臂+颈在 mjcf 里焊死、保留 body 质量/惯量）。常量在 `luvbotic_l0/l0_constants.py`，扁平写法，不抽 `BaseRobot*`。PD 增益/默认姿/effort 对齐 LeggedLab `legged_lab/assets/l0`（ζ=2.0，默认 hip_pitch=-0.6/knee=1.0/ankle_pitch=-0.4）。
- **任务注册**：`config/l0/{env_cfgs.py, rl_cfg.py, __init__.py}`，直接覆盖 `make_amp_env_cfg()` 返回值的字段；不要新写"机器人无关的任务装配器"。`make_amp_env_cfg()` 已是 LeggedLab-parity 结构（obs/reward/term/DR/curriculum）。
- **AMP 专家数据**：直接复用 LeggedLab `datasets/mocap_motions/*.txt` → 复制到 `src/assets/motions/luvbotic_l0/amp_txt/`。这些是与引擎无关的纯数字 TXT（root+joint+足端 anchor+vel+gravity），由 `rsl_rl/utils/motion_loader.py` 的移植版 `AMPLoader` 读取，输出 48-d/帧 × 3 帧 = 144 的 AMP obs。**不再用 NPZ/CSV pipeline，不再有 recovery 数据**。
- **AMP 观测表示**：joint+足端 anchor（`[joint_pos(12), anchor(2×7), root_lin_vel, root_ang_vel, joint_vel, gravity, base_z]`），由 `mdp/observations.py` 的 `amp_*` 函数构造，列序经 `preserve_order=True` 与 AMPLoader 对齐。**不再是 body-centric**。
- **维度对齐**：`n_actuators == policy out_dim == len(min_normalized_std) == AMP joint 列数 == 12`；AMP obs == 48×3 == 144。硬不变量，错配时 runner 直接断言报错，不 silent broadcasting。
- **失败暴露**：mjlab `find_body_indices`/`find_joints` 找不到时让它抛；不要 try/except 用空 tuple 兜底——那会让训练静默以错误维度跑下去。
- **命名**：用真名。`base_link` 是 root 就直接叫 `root_body_name = "base_link"`，不要起 `ANCHOR_BODY_ALIAS` 这种间接层。
- **新文件门槛**：只在该文件能被独立理解、独立测试时才拆。每多一个文件，要能在 1 句话内说清它的边界。

### 与 planning-with-files / grill-with-docs 的关系
任务规划（`.planning/<plan-id>/{task_plan,findings,progress}.md`）记录"做什么、做到哪一步"；本节约束记录"怎么做"。两者都生效，规划文件不能覆盖这些约束。

修改代码的标准流程：
1. 先恢复 active plan 上下文：读取 `task_plan.md`、`findings.md`、`progress.md`，确认当前 Phase、已知风险、已做验证。
2. 再用 `grill-with-docs` 的方式对照代码和已有文档校准术语/决策：能从代码确认的不要问用户；若术语或决策与文档冲突，先指出并统一。
3. 实施代码修改时保持小范围、直白命名、失败显式暴露。
4. 修改后更新 planning 文档：`findings.md` 写发现和决策，`progress.md` 写实际操作/测试结果，`task_plan.md` 更新 Phase 状态或新增迭代项。
5. 若影响用户可见行为或长期约束，同步更新 README、`L0_V2_AMP_COMPARISON.md` 或 ADR；是否需要 ADR 以 `grill-with-docs` 标准判断。

## Repo Map

- `src/assets/robots/luvbotic_l0/`：L0 mjcf（12 DoF 焊死臂/颈）+ `l0_constants.py` + EntityCfg
- `src/assets/motions/luvbotic_l0/amp_txt/*.txt`：LeggedLab AMP 专家 motion（6 段，纯数字 TXT）
- `src/tasks/amp_loco/amp_env_cfg.py`：LeggedLab-parity 任务工厂 `make_amp_env_cfg()`
- `src/tasks/amp_loco/config/l0/`：L0 任务配置（env_cfgs/rl_cfg）+ 注册
- `src/tasks/amp_loco/mdp/`：observations / rewards / terminations / curriculum / events / `l0_symmetry.py`
- `rsl_rl/{algorithms/amp_ppo,modules/discriminator,runners/amp_on_policy_runner,utils/motion_loader}.py`：LeggedLab 语义 AMP 栈（本地 fork，`pip install -e ./rsl_rl` 覆盖 mjlab 自带）
- `scripts/{train,play,list_envs,sim2sim_l0}.py`：CLI 入口（训练 / 可视化 / 列任务 / MuJoCo sim2sim 部署）
- `src/__init__.py`：warp 兼容 shim（见关键不变量 6）
- `mjlab_patch/`：本地必须打的 mjlab 补丁（observation_manager.py，支持 `history_ordering="time"`）

环境：conda env `mjlab`（python 3.11），`pip install -e .`（mjlab==1.2.0）+ `pip install -e ./rsl_rl` + 复制 observation_manager 补丁 + `pip install scipy` + `warp-lang==1.14.0`。

## 关键不变量

1. **机器人维度一致性**：`n_actuators == len(min_normalized_std) == policy out_dim == AMP joint 列数 == 12`。
2. **AMP obs 维度**：env 的 `amp` 观测组维度 == AMPLoader `observation_dim(48) × num_amp_history_steps(3) == 144`；runner 构造时断言，错配即抛。
3. **AMP 列序对齐**：`rl_cfg` 的 `amp_joint_names`（12 腿关节，LeggedLab MUJOCO 序）== AMPLoader joint 重排序 == env `amp_joint_pos/joint_vel` 的 `SceneEntityCfg(joint_names=..., preserve_order=True)` 解析序。anchor 同理（`left/right_ankle_roll_link`）。
4. **AMP 专家数据无关引擎**：`amp_txt/*.txt` 是 LeggedLab 原始数字，AMPLoader 直接读取，policy/expert 列布局逐位一致。
5. **观测/事件 body_names 必须实际存在**：所有 `SceneEntityCfg("robot", body_names=(...))` 引用的 body 必须在 L0 mjcf 里（含焊死的臂/颈 body）。
6. **warp 兼容 shim**：`src/__init__.py` 把 `warp.context` 别名到 `warp._src.context`（warp≥1.13 移动了它，mjlab 1.2.0 仍按旧路径访问）。删除会导致 sim 初始化 `AttributeError`。
7. **冒烟自检**：`python -m src.assets.robots.luvbotic_l0.l0_constants` viewer 不报错（Entity nu==12）；`python scripts/train.py l0_flat_amp --env.scene.num-envs=64 --agent.max-iterations=2 --agent.amp-num-preload-transitions=20000` 跑通（AMP loss 有限（C2 不使用 symmetry loss）、`skipped_non_finite_batches=0`）。显存紧张时减小 `amp_num_preload_transitions`。
