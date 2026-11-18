> Historical V2 comparison. The current robot and original motion clips are migrated to V5; other task and algorithm settings remain unchanged. See README_zh.md.

# L0 AMP：AMP_mjlab vs LeggedLab_AMP（LeggedLab-parity 移植后）

> 2026-06 状态：本仓库已把 L0 训练**整体移植**为与 `LeggedLab_AMP`（Isaac/PhysX）逐项对齐，
> 只有底层物理引擎不同（mjlab=MuJoCo）。下表的旧差异**已消除**；保留本文件用于记录"对齐到什么程度"
> 以及哪些项只能语义对齐、不能数值复现。

## 已对齐（训练规格一致）

| 维度 | 现状（两边一致） |
|------|------------------|
| 机器人 | 12 DoF 纯腿；默认姿 hip_pitch=-0.6/knee=1.0/ankle_pitch=-0.4；PD ζ=2.0（含踝 ×2）；action_scale=0.25·effort/stiffness 逐项吻合 |
| Actor obs | `[ang_vel, projected_gravity, command, joint_pos, joint_vel, actions]`，history=5，obs_scales=1，noise: ang_vel0.3/grav0.05/jpos0.03/jvel1.5 |
| empirical 归一化 | **开**（actor+critic obs running mean/std；ONNX 导出含归一化器）。注：LeggedLab 把 `empirical_normalization=True` 加在了 EnvCfg 上而 runner 读 AgentCfg，其那行实际未生效；本仓库按用户意图真正打开 |
| Critic obs | actor + root_lin_vel(3) + feet_contact(2)，history=5（mjlab critic = 250 = 50×5） |
| AMP obs | `[joint_pos(12), anchor_b(2×7), root_lin_vel(3), root_ang_vel(3), joint_vel(12), gravity(3), base_z(1)]` = 48，history=3 → 144；anchor=两足 ankle_roll，quat xyzw |
| AMP 专家数据 | 复用 LeggedLab `*.txt`（6 段：run×2+mirror、walk+mirror），**数值一致** |
| AMP 算法 | LSGAN；判别器独立 Adam(lr1e-4)，weight_decay trunk1e-4/linear1e-2；grad_penalty=10；disc_max_grad_norm=1；disc hidden [1024,512]；只用当前 rollout（无 replay buffer）；expert 由 env 每步采样 |
| PPO 超参 | lr1e-4、entropy0.01、clip0.2、γ0.99 λ0.95、epochs5/mb4、desired_kl0.01 adaptive、num_steps_per_env24、max_grad_norm1 |
| AMP 混合 | amp_reward_coef0.01、amp_task_reward_lerp0.3、preload2e6、min_normalized_std[0.05]×12 **（runner 内按 \|关节范围\| 缩放为实际 std floor，与 LeggedLab 一致）** |
| PPO 其它 | value_loss_coef1.0、use_clipped_value_loss、normalize_advantage_per_mini_batch=False、optimizer=adam、init_std1.0/scalar、ELU（两边一致） |
| control 频率 | dt0.005(200Hz) + decimation4 → 50Hz；每个 `mj_step` 后先 `forward` 再记录 sensor history，reward/termination 使用第 4 个物理步末的完整派生状态 |
| action delay | 2~8 物理步（10~40ms），**per-env 固定 lag**（`sync_actuator_delays` 每 episode 抽一次 + hold_prob=1.0）；reset 行以 reset 后关节位置预填，且部分 reset 不推进其它环境的队列 |
| AMP history 顺序 | policy(env CircularBuffer) 与 expert(AMPLoader) 均 oldest→newest，一致 |
| Symmetry | data augmentation + mirror loss（coeff0.2）；按关节名做 L/R 镜像 + hip_roll/hip_yaw/ankle_roll 取反 |
| Reward 集合 | tracking_lin_vel(std0.5/slow0.4/thr0.6)、tracking_ang_vel(std0.55)、ang_vel_xy(-0.05)、dof_acc(-2.5e-7)、flat_orientation **y-only**(-5)、feet_slide(-0.01)、action_rate default/specific(各-0.01)、torque rs00(-5e-4)/rs05(-1e-3)/4340p(-5e-5)、action_smoothness(-0.01)、ankle_roll_world_roll(-1) |
| Termination | base + 6 hip link 接触力 >1N（无 orientation/height 终止） |
| Domain rand | base_mass add(-1,2)、armature scale(0.8,1.2)、joint friction **add**(0.05,0.3)、joint_default_pos add(±0.05)、pd_gains scale(0.8,1.2) **mode=reset(每 episode)**、foot 摩擦(0.4,1.6)、base_com、push(10,15)s x(-1,0.5)/y(±0.5)/pitch(-0.52,0)、reset root/joint 随机化、**action delay 2~8 物理步（DelayedActuator，per-env 固定 lag）** |
| clip | clip_actions=100；actor/critic obs clip ±100（amp obs 不裁，两边一致） |
| reset 分布 | `reset_robot_mixed`：default_ratio=0.2（20% 直腿+默认 root+零速；80% root 加噪 + joint=default×U(-0.5,0.5) 截断），与 LeggedLab 逐字一致 |
| Curriculum | penalty 权重随 tracking_lin_vel 增长（action_rate/torque/smoothness/orientation）+ 命令范围 curriculum（vx→1.2、wz→±3.14）。penalty 权重更新为**几何逼近**：`w ← w − (w − weight_min)·degree`（每步收敛剩余 gap 的固定比例 degree=2.5e-6），与 LeggedLab 逐位一致 |
| recovery | **已删除**（两边都无） |

## 仅语义对齐（引擎耦合，不能数值复现）

| 项 | 说明 |
|----|------|
| 接触力终止阈值 1N | MuJoCo 接触力量纲/求解器 ≠ PhysX；若 spawn 即终止需调阈值 |
| restitution | MuJoCo restitution 走 solref/solimp，无 PhysX 式 geom restitution；本仓库 **未做 restitution DR**（其余 foot 摩擦已做） |
| 电机 T-N 曲线 | LeggedLab 用 DCMotor T-N 表，mjlab 用 BuiltinPositionActuator + effort_limit，仅 torque 限幅近似 |

## 仍有的非引擎差异（仅 1 处，小）

| 项 | LeggedLab | mjlab 本仓库 | 影响 |
|----|-----------|-------------|------|
| rough 地形 | GRAVEL_TERRAINS | ROUGH_TERRAINS_CFG（flat=plane 一致） | 小：仅 rough 变体的地形分布不同；flat 训练不受影响 |

**结论**：训练 recipe（观测/AMP 表示/算法/超参/reward/DR 含 action delay+joint_default_pos/curriculum/symmetry/
专家数据/clip_actions/clip_obs/reset_robot_mixed）已与 LeggedLab 逐项一致；只剩 rough 地形生成器一处小差异，
以及引擎耦合项（接触力阈值/restitution/电机 T-N）不可数值复现。验证：`scripts/train.py Luvbotic-L0-AMP-Flat`
端到端跑通，AMP 判别器正确分离 policy/expert、mirror loss 非零、`skipped_non_finite_batches=0`、Entity nu=12 含 DelayedActuator。

### 2026-06-02 训练曲线对齐修正（之前实现已偏离 LeggedLab，现已修回）
- **`Episode_Reward/generation` 曲线缺失**：runner 之前只取 `predict_amp_reward(...)[0]`，丢弃了 `mean_rew_generation`，从不写 `Episode_Reward/generation`。现按 LeggedLab 在 `infos["episode"|"log"]` 注入并记录（[amp_on_policy_runner.py](rsl_rl/runners/amp_on_policy_runner.py)）。
- **课程学习速度不一致**：`modify_penalty_weight_through_tracking_reward` 之前是**线性绝对递减** `max(w−degree, weight_min)`，对大 gap penalty（orientation，gap≈45）比 LeggedLab 慢 ~45×、对小 gap（torque/action_rate）快 10×–2000×。现改为 LeggedLab 的**几何逼近** `w − (w−weight_min)·degree`（[curriculum.py](src/tasks/amp_loco/mdp/curriculum.py)）。
- **AMP loss 曲线命名**：`amp_grad_pen/amp_policy_pred/amp_expert_pred` → LeggedLab 的 `grad_pen/policy_pred/expert_pred`，便于与参考仓库曲线 1:1 叠加（[amp_ppo.py](rsl_rl/algorithms/amp_ppo.py)）。已核对：reward 集合/权重、PPO+AMP 超参、`num_steps_per_env=24`、`episode_length_s=20`（仅 play 模式置 1e9）、`normalize_advantage_per_mini_batch=False`、`init_std=1.0` 两边一致。
