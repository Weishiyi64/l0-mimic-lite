# STG1 摔倒爬起 (Fall Recovery) 设计总结

> 本文档总结了 L0_V2 Stage-I 摔倒爬起训练的设计模式，用于指导其他机器人/任务的代码设计。

---

## 1. 总体架构

### 1.1 核心思路：双任务采样 (Dual-Task Sampling)

Stage-I 的核心创新在于将 **动作追踪 (tracking)** 和 **摔倒爬起 (recovery)** 统一到同一个环境中，通过 `MotionStandingCommand` 的 `is_standing_task` 掩码在每个 env 中独立选择任务类型。

```
每个 env 重置时 → 按权重采样 → tracking 或 recovery
                                ↓           ↓
                           正常动作重放   从倒地状态爬起
                                ↓           ↓
                           共享同一个 policy network
```

**关键优势**：
- Policy 同时学习两个技能，共享底层运动控制能力
- 无需两个独立的策略网络
- 可通过课程逐步调整两个任务的采样比例

### 1.2 文件分工

| 文件 | 职责 |
|------|------|
| `tracking_standing_env_cfg.py` | 基础配置模板 + `make_tracking_standing_env_cfg_l0_v2_stage_I()` |
| `config/l0_v2/env_cfgs.py` | 机器人特定配置组装（各 stage 的入口函数） |
| `mdp/commands.py` | `MotionStandingCommand` — 双任务采样、recovery 阶段管理、课程逻辑 |
| `mdp/rewards.py` | 所有 recovery 相关的 reward/penalty 函数 |
| `mdp/terminations.py` | `TolerantTermination` — recovery 下的宽容终止机制 |

---

## 2. 命令系统 (Command System)

### 2.1 类继承关系

```
CommandTerm
  └─ MotionCommand         — 基础动作追踪（纯 tracking）
       └─ MotionStandingCommand — 双任务：tracking + standing/recovery
```

### 2.2 关键数据结构

```python
class MotionStandingCommandCfg(MotionCommandCfg):
    # === 初始姿态文件 ===
    init_pos_file: str                          # 预计算的摔倒姿态文件 (robot_init_states_8192.pth)

    # === 任务采样权重 ===
    tracking_standing_weight: tuple[float, float]  # (tracking, recovery) 最终权重
    tracking_standing_weight_initial: tuple | None  # 初始权重（用于课程）
    tracking_curriculum_body_pos_threshold: float   # 追踪误差 EMA 阈值
    tracking_curriculum_anchor_pos_threshold: float
    tracking_curriculum_weight_step: float          # 每步权重变化量

    # === Recovery 阶段控制 ===
    recovery_front_up_weight: float     # 初始姿态中"面朝上"的比例 (0.5)
    recovery_front_up_threshold: float  # 判断 front_up 的 front_z 阈值 (0.5)
    recovery_roll_success_threshold: float  # 翻转成功的 alignment 阈值 (0.5)
    recovery_roll_body_names: tuple[str, ...]  # 用于计算 roll alignment 的 body

    # === 上半身高度 ===
    upper_body_height_body_names: tuple[str, ...]  # neck_roll, shoulders
```

### 2.3 双任务采样机制

```python
def _resample_command(self, env_ids):
    # 1. 采样 motion 时间步（tracking 目标帧）
    self._uniform_sampling(env_ids)  # 或 adaptive/lke

    # 2. 采样任务类型
    reset_standing_indices = self._sample_recovery_mask(env_ids.numel())
    # ↑ 从 tracking_standing_weight 中 multinomial 采样

    # 3. 根据任务类型选择不同初始姿态
    recovery_local_ids = torch.where(reset_standing_indices)[0]
    tracking_local_ids = torch.where(~reset_standing_indices)[0]

    # Recovery: 从预计算的摔倒姿态中分层采样
    if recovery_local_ids.numel() > 0:
        sampled_init_ids = _sample_stratified_recovery_init_ids(
            front_up_ids, front_down_ids,  # 按 front_z 分为两组
            front_up_weight=0.5,           # 50/50 面朝上/面朝下
        )

    # Tracking: 从 diverse 姿态中随机采样
    if tracking_local_ids.numel() > 0:
        sampled_init_ids = most_diverse_idxs[random_ids]
```

### 2.4 Recovery 两阶段模型

Recovery 任务内部有两个子阶段：

```
[摔倒] → RECOVERY_PHASE_ROLL (翻转) → RECOVERY_PHASE_GETUP (站起来)
```

**阶段判断依据**：`front_z = 2*(x*z - w*y)`（身体局部 X 轴的世界 Z 分量）

```python
# front_z > threshold → 面朝上 → GETUP 阶段
# front_z <= threshold → 面朝下/侧躺 → ROLL 阶段

def _recovery_phase_from_front_z(front_z, threshold):
    return where(front_z > threshold, RECOVERY_PHASE_GETUP, RECOVERY_PHASE_ROLL)
```

**阶段转换**：在 `_update_command()` 中实时检测

```python
roll_success_mask = (
    is_standing_task
    & (recovery_phase == RECOVERY_PHASE_ROLL)
    & (recovery_roll_alignment >= recovery_roll_success_threshold)
)
recovery_phase[roll_success_mask] = RECOVERY_PHASE_GETUP
```

`recovery_roll_alignment` 是多个指定 body（base_link, neck_roll, knees）的 `front_z` 平均值。

### 2.5 追踪课程 (Tracking Curriculum)

从 `(0.5, 0.5)` 逐步过渡到 `(0.2, 0.8)`（tracking 减少，recovery 增加）：

```python
def _update_tracking_curriculum(self, tracking_mask):
    # 1. 计算追踪误差 EMA
    body_pos_error_ema = α * current_error + (1-α) * ema

    # 2. 判断是否 ready（误差低于阈值）
    body_pos_ready = ema <= body_pos_threshold      # 0.25
    anchor_pos_ready = ema <= anchor_pos_threshold   # 0.4

    # 3. 如果 ready，向目标权重移动；否则回退到初始权重
    if ready:
        desired = (0.2, 0.8)
    else:
        desired = (0.5, 0.5)

    # 4. 每步最多变化 weight_step (5e-6)
    current = _advance_curriculum_weight(current, desired, max_step=5e-6)
```

**设计要点**：
- 带 rollback_factor (1.5) 防止误差突增导致权重跳变
- EMA alpha = 0.02 平滑误差信号
- weight_step 极小 (5e-6) 确保平滑过渡

---

## 3. 奖励设计 (Reward Design)

### 3.1 Recovery Mask 机制

所有 recovery 相关的 reward 都通过 mask 函数控制激活范围：

```python
def _recovery_mask(command) -> Tensor:         # 1.0 for recovery, 0.0 for tracking
def _recovery_getup_mask(command) -> Tensor:    # recovery AND GETUP phase
def _recovery_roll_mask(command) -> Tensor:     # recovery AND ROLL phase
```

这确保：
- Tracking env 跑正常的动作追踪 reward
- Recovery env 在 ROLL 阶段只跑翻转相关 reward
- Recovery env 在 GETUP 阶段只跑站起来相关 reward

### 3.2 STG1 Recovery Rewards 完整列表

#### Roll 阶段奖励

| Reward | Weight | 说明 |
|--------|--------|------|
| `reward_recovery_roll_to_front_up` | +1.0 | `front_z` 的线性进度，从当前值向阈值推进 |
| `reward_recovery_roll_front_z_progress` | +1.0 | 逐帧 `front_z` 增量，margin=0.01 |
| `reward_recovery_roll_success` | +20.0 | `alignment >= threshold` 时的一次性大奖励 |
| `penalty_recovery_roll_base_gravity_error` | -2.0 | base_link 的 front_z 偏离 1.0 的惩罚 |
| `penalty_recovery_roll_torso_gravity_error` | -2.0 | neck_roll_link 同上 |
| `penalty_recovery_roll_knee_gravity_error` | -2.0 | 双膝同上 |
| `penalty_recovery_roll_stall` | -1.5 | `front_z < 0` 时的惩罚（防止退化） |

#### Getup 阶段奖励

| Reward | Weight | 说明 |
|--------|--------|------|
| `reward_recovery_upper_body_height` | +4.0 | 上半身高度的高斯奖励，std=0.2 |
| `reward_recovery_upper_body_height_progress` | +8.0 | 逐帧高度增量，margin=0.002 |
| `reward_recovery_standing_success` | +6.0 | `height_ratio >= 0.8` 时的固定奖励 |
| `penalty_recovery_upper_body_height_error` | -1.0 | 上半身高度误差的反向高斯 |
| `penalty_recovery_low_upper_body_height` | -2.0 | `height_ratio < 0.75` 时的线性惩罚 |

#### Recovery 期间调整的通用 Reward

| Reward | 原 Weight | Recovery 调整 | 说明 |
|--------|-----------|---------------|------|
| `action_rate_l2` | -8e-2 | ×0.75 | recovery 时放松动作平滑约束 |
| `electrical_power_cost` | -4.0 | ×0.25 | recovery 时大幅放松能耗约束 |

### 3.3 上半身高度 (Upper Body Height) 设计

```python
# 目标 body: neck_roll_link, left/right_shoulder_roll_link
upper_body_height_body_names = ("neck_roll_link", "left_shoulder_roll_link", "right_shoulder_roll_link")

# 高度比 = 当前平均高度 / 目标平均高度
height_ratio = current_height / target_height

# 多层奖励梯度:
# 1. height_ratio < 0.75 → penalty_recovery_low_upper_body_height (-2.0)
# 2. 0.75 <= ratio < 0.8 → penalty_recovery_upper_body_height_error (-1.0)
# 3. ratio >= 0.8 → reward_recovery_standing_success (+6.0)
# + 持续的 reward_recovery_upper_body_height (+4.0) 高斯奖励
# + reward_recovery_upper_body_height_progress (+8.0) 增量奖励
```

**设计要点**：
- 用 "上半身平均高度" 而非根节点高度，更鲁棒
- 多层梯度确保即使在低高度时也有正向信号
- 进度奖励 (progress) 鼓励持续向上运动

### 3.4 Gravity Alignment 设计

Roll 阶段使用 body local X 轴在世界 Z 方向的投影来衡量朝向：

```python
def _quat_local_x_world_z(quat):
    """从四元数中提取局部 X 轴的世界 Z 分量"""
    w, x, y, z = quat.unbind(dim=-1)
    return 2.0 * (x * z - w * y)

# front_z ≈ 1.0 → 面朝上（理想）
# front_z ≈ -1.0 → 面朝下
# front_z ≈ 0.0 → 侧躺
```

### 3.5 成功课程 (Success Curriculum)

Stage-III 中引入的 `penalty_*_with_success_curriculum` 模式：

```python
# 原理：惩罚强度随 success rate 的 EMA 逐步增加
# start_scale → end_scale 的过渡由 success EMA 驱动
scale = start_scale + (end_scale - start_scale) * ema

# 典型配置:
start_scale = 0.0    # 初始完全不惩罚
end_scale = 1.0      # 最终完全惩罚
success_threshold = 0.8  # height_ratio >= 0.8 视为成功
ema_alpha = 0.02     # EMA 平滑系数
```

**在 STG1 中**：Recovery 相关的 action_rate 和 electrical_power 也使用简化版的 recovery_scale 机制，直接乘以一个固定的 scale (0.75/0.25)。

---

## 4. 终止设计 (Termination Design)

### 4.1 TolerantTermination 机制

```python
class TolerantTermination:
    """Recovery 下的宽容终止：追踪失败持续 N 秒才终止"""

    def __call__(self, env):
        # 1. 计算当前帧是否 bad
        current_combined_bad = any(term(env) for term in self.terms)

        # 2. 根据任务类型决定终止行为
        if command.is_standing_task[env]:
            # Recovery: 宽容模式 — 持续 bad 才终止
            bad_tracking_episode_length += 1
            terminate = (bad_tracking_episode_length >= threshold)
        else:
            # Tracking: 即时终止
            terminate = current_combined_bad
```

### 4.2 STG1 终止条件

| 条件 | Recovery 行为 | Tracking 行为 |
|------|--------------|---------------|
| `anchor_pos_z` 误差 > 0.5m | 持续 4 秒 bad 才终止 | 即时终止 |
| `anchor_ori` 误差 > 0.8 | 持续 4 秒 bad 才终止 | 即时终止 |
| `ee_body_pos_z` 误差 > 0.4m | 持续 4 秒 bad 才终止 | 即时终止 |
| `upper_body_height` 误差 > 0.35m | 仅 recovery 检查，持续 4 秒 bad 才终止 | 不检查 |

**设计要点**：
- Recovery 的 4 秒宽容期允许机器人尝试恢复，不会因初期状态差而立即被终止
- `bad_upper_body_height` 仅对 recovery env 生效（`bad & recovery_mask`）
- Tracking 保持即时终止以严格约束动作追踪质量

---

## 5. 初始化状态设计

### 5.1 预计算摔倒姿态

```
generate_l0_v2_init_states.py → robot_init_states_8192.pth
```

文件内容：
```python
{
    "robot_root_states_xyzw": Tensor[N, 13],  # [pos(3), quat_xyzw(4), lin_vel(3), ang_vel(3)]
    "dof_pos": Tensor[N, num_joints],          # 关节位置
}
```

### 5.2 姿态分类

```python
# 按 front_z 分为两组
front_up_ids:   front_z > threshold   # 面朝上（趴着或仰着）
front_down_ids: front_z < -threshold  # 面朝下/侧躺

# 采样时按 front_up_weight (0.5) 分层
num_front_up = int(num_samples * 0.5 + 0.5)
num_front_down = num_samples - num_front_up
```

### 5.3 多样性选择

```python
# 从所有姿态中选 2048 个最具多样性的四元数
most_diverse_idxs = select_most_diverse_quaternions(quats, min(2048, N))
# 贪心算法：每次选与已选集合最小距离最大的四元数
```

---

## 6. 动作空间设计

### 6.1 关节位置控制

```python
actions = {
    "joint_pos": RateLimitedJointPositionActionCfg(
        scale=0.25,                    # 动作缩放
        use_default_offset=True,       # 相对默认位置
        velocity_limit=STAGE_I_LIMIT,  # 速度限制（2× 正常限制）
    )
}
```

### 6.2 速度限制策略

- **Stage-I**: 使用宽松的速度限制 (`L0_V2_ACTION_VELOCITY_LIMIT × 2.0`)
- **Stage-II**: 恢复正常速度限制
- **Stage-III**: 引入 curriculum-based 速度惩罚

---

## 7. 观测空间设计

### 7.1 Actor 观测

```python
actor_terms = {
    "command": motion_command,           # 追踪目标
    "motion_anchor_pos_b": anchor_pos,   # anchor 位置（可选去除）
    "motion_anchor_ori_b": anchor_ori,   # anchor 朝向
    "base_lin_vel": imu_lin_vel,         # 线速度（可选去除）
    "base_ang_vel": imu_ang_vel,         # 角速度
    "joint_pos": joint_pos_rel,          # 关节位置（带偏差校正）
    "joint_vel": joint_vel_rel,          # 关节速度
    "actions": last_action,              # 上一步动作
}
```

### 7.2 无状态估计模式

当 `has_state_estimation=False` 时，移除 `motion_anchor_pos_b` 和 `base_lin_vel`（因为真实硬件无法直接获得这些信息）。

---

## 8. 环境随机化 (Domain Randomization)

```python
events = {
    "push_robot": interval push (1~3s),         # 随机推力
    "base_com": body COM offset ±2.5/5cm,       # 质心偏移
    "encoder_bias": joint encoder bias ±0.01rad, # 编码器偏差
    "foot_friction": [0.3, 1.2],                 # 脚底摩擦力
}
```

---

## 9. STG1 → STG2 → STG3 渐进式设计

### Stage I（STG1 — 当前分析对象）
- **目标**：学会从任意摔倒状态恢复站立
- **采样**：tracking 50% → 20%，recovery 50% → 80%
- **速度限制**：宽松 (2×)
- **终止**：recovery 宽容 4 秒

### Stage II
- **目标**：在正常速度限制下稳定恢复
- **新增**：速度硬约束、电机超速惩罚、爬起支持奖励
- **终止**：recovery 宽容 4 秒

### Stage III
- **目标**：精细化速度控制、消除尖峰
- **新增**：多层速度课程惩罚、关节分组策略、target rate/jerk 控制
- **去除**：部分 actor 观测（为蒸馏准备）

---

## 10. 设计模式总结（可迁移的模式）

### 模式 1：双任务采样 + 共享 Policy
```
Command 类维护 is_standing_task 掩码
Reward 函数通过 _xxx_mask() 控制激活
Termination 根据任务类型选择不同策略
```

### 模式 2：Recovery 两阶段模型
```
ROLL 阶段：翻转到面朝上（front_z 目标）
GETUP 阶段：从面朝上站起来（height_ratio 目标）
自动转换：alignment >= threshold → 切换阶段
```

### 模式 3：多层奖励梯度
```
progress（增量）→ 鼓励持续运动
shaping（高斯）→ 提供连续梯度
success（阶梯）→ 明确成功信号
penalty（分层）→ 不同阈值的约束
```

### 模式 4：宽容终止 + 即时终止
```
Recovery：持续 bad N 秒才终止（给策略探索空间）
Tracking：即时终止（严格约束质量）
TolerantTermination 类统一封装
```

### 模式 5：课程驱动的权重调整
```
EMA 监控误差 → 达标后逐步移动权重
带 rollback 防止退化
weight_step 极小确保平滑
```

### 模式 6：Success Curriculum
```
监控 height_ratio >= threshold 的比例
EMA 驱动惩罚强度从 0 → 1 过渡
防止过早惩罚导致策略无法学习
```

---

## 11. 关键代码路径

```
配置入口:
  config/l0_v2/env_cfgs.py::l0_v2_flat_tracking_standing_env_cfg_stage_I()
    → tracking_standing_env_cfg.py::make_tracking_standing_env_cfg_l0_v2_stage_I()
      → tracking_standing_env_cfg.py::make_tracking_standing_env_cfg()

命令管理:
  mdp/commands.py::MotionStandingCommand
    ._resample_command()   — 重置时采样任务+姿态
    ._update_command()     — 每步更新 front_z、phase、alignment
    ._update_tracking_curriculum() — 追踪课程
    ._update_sequential_handoff() — 序贯交接（Stage-II+）

奖励计算:
  mdp/rewards.py
    _recovery_mask() / _recovery_getup_mask() / _recovery_roll_mask()
    reward_recovery_roll_*  — Roll 阶段系列
    reward_recovery_upper_body_height*  — Getup 阶段系列
    action_rate_l2_with_recovery_scale — 条件缩放

终止判定:
  mdp/terminations.py::TolerantTermination
    bad_anchor_pos_z_only / bad_anchor_ori / bad_motion_body_pos_z_only / bad_upper_body_height