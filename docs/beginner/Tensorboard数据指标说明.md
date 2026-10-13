# L0 Mimic-Lite：TensorBoard 全指标释义与 ACT-0002 单次训练诊断

> **适用范围**：用户提供的 `tensorboard.zip` 单次 PPO 训练事件文件，以及同轮提供的 `l0_mimic-lite-devel_zsj.zip` 项目代码。以**这次事件文件内嵌配置**为最终配置事实来源；以项目代码说明指标计算。
>
> **版本日期**：2026-10-13。本文将 TensorBoard 中所有 **144 个标签（143 个 Scalar + 1 个 Text）逐一列出**；表格数值为原始 event 记录值（不是 TensorBoard 平滑后的图线）。

## 1. 快速阅读：首先区分主要曲线类别

| 指标命名 | 数据对象 | 统计方式 | 能否直接用于判断动作质量 |
|---|---|---|---|
| `reward.tracking/*` | **跟踪奖励**（已乘该项权重） | 每个仿真步跨环境计算，再用指数滑动均值（EMA）汇总 | 可辅助观察，但注意各项上限不同 |
| `reward.tracking_metrics/*` | **真实误差/课程尺度**（配置成仅监控的诊断组） | 对原始物理误差和尺度做 EMA | 物理误差可直接解释；课程尺度不能当误差 |
| `reward.loco/*` 与 `reward.loco_metrics/*` | 步态正则、惩罚、足部接触统计 | 带权项或诊断项的 EMA | 看是否启用、是否出现有效触发场景 |
| `train/stats/*` | 已结束 episode 的统计 | 窗口内 **先按 episode 累积，再按 episode 平均**；终止/成功为标志平均 | 不能直接与 `reward.*` EMA 相减或比较 |
| `actor/*`、`critic/*`、`opt/*` | PPO 训练状态 | 多数为每次更新内 minibatch 聚合 | 判断优化稳定性，不等于策略实测表现 |
| `actor_std/*` | 每个动作关节采样标准差 | 每轮更新后的参数读取 | 反映随机策略探索，不等于跟踪误差 |
| `performance/*`、`env_frames`、`reward_schedule/*`、`star/*` | 运行吞吐、累计采样量与算法开关 | 每次 PPO 更新写入 | 诊断实验执行情况 |

### 1.1 特别重要的三个统计口径

1. **步进奖励为带权数值**。源码 `Reward.compute()` 先计算原始项，乘 `weight`，再更新 EMA，因此 `reward.tracking/root_pos` 权重为 0.5，其理论上限是 **0.5**；0.43 并不等于“43% 正确率”。有些惩罚项为负值，向 0 靠近通常代表惩罚减轻。
2. **禁用奖励也可能写日志**。`RewardGroup.compute()` 对全部奖励对象运行 `func.compute()`、更新 `stats` 和 EMA，只有 `func.enabled=true` 的项才加入组总奖励。该次 `feet_slip` 和 `feet_air_time` 均为 `enabled=false`，即使日志显示负值也**不在训练的奖励和中**。`tracking_metrics` 和 `loco_metrics` 整组为 `_enabled_=false`，但各诊断项仍计算、记录。
3. **训练时使用的 step 奖励与统计口径不同**。环境 `reward._mult_dt_` 未显式设置，默认 true：先把未乘 `step_dt` 的逐步组奖励加到 `train/stats/{group}/return`，随后传给 PPO 的奖励再乘 `step_dt=0.02s`。因此 `train/stats/.../return`、`reward.*` 和 `critic/*.ret_mean` **不能当同一尺度的量直接比较**。

### 1.2 重要公式

**加权追踪项（绝大部分）**：

\[r_i = w_i\exp\!\left(-\frac{\bar e_i}{\sigma_i}\right)\]

其中 `w` 是配置权重，`σ` 是误差容忍尺度。部分手臂/颈部项使用平方误差形式：

\[r_i = w_i\exp\!\left(-\frac{\overline{e_i^2}}{\sigma_i^2}\right)\]

**EMA（reward.*）**：记当前步加权奖励跨环境求和为 `s_t`，有效元素数为 `n_t`，则

\[S_t=0.99S_{t-1}+s_t,\quad N_t=0.99N_{t-1}+n_t,\quad \mathrm{EMA}_t=S_t/N_t.\]

部分奖励实现返回 `(奖励, 是否激活)`，这时 `n_t` 仅统计激活样本；没有激活样本时，日志 0 不应机械解释为完成效果差。

**PPO 裁剪目标（actor/policy_loss）**：

\[L_{\pi}=-\mathbb{E}\!\left[\min\!\left(\rho_tA_t,\operatorname{clip}(\rho_t,1-\epsilon,1+\epsilon)A_t\right)\right],\qquad \rho_t=\frac{\pi_\theta(a_t\mid s_t)}{\pi_{\theta_\mathrm{old}}(a_t\mid s_t)},\quad \epsilon=0.1.\]

**Critic 解释方差**：`explained_var = 1 − value_loss / Var(returns)`，这里 `value_loss` 为 MSE，分母为同批次回报目标的非无偏方差；接近 1 表示拟合较好，小于 0 表示比直接预测目标均值还差。

## 2. 本次训练事实（来自 config/text_summary）

| 项目 | 记录 |
|---|---|
| 任务/动作 | `tracking-act-0002-l0_finetune` / `ACT-0002/L0_hello1.npz` |
| 动作文件注册 | `task.command.motion_cfgs.act_0002`，单个 NPZ，`full_motion=true` |
| 算法与加载 | `mimic_lite_learning.ppo.PPOPolicy`；`checkpoint_load_mode=transfer` |
| Checkpoint | `/home/luvbot/SC/l0_mimic-lite/checkpoints/base_o47xcbco/checkpoint_10000.pt` |
| 硬件/仿真 | `cuda:0` / `mjlab` / L0 V2；每步 `0.02` s |
| rollout | 4,096 环境 × 24 步 = 98,304 frames/update |
| 训练配置 | `total_iters=500`，`total_frames=150,000,000`（两者同时设置时本次按迭代数运行） |
| PPO | `epochs=2`，`minibatches=4`，`clip_param=0.1`，`gamma=0.99`，`lambda=0.95` |
| 优化 | `opt=muon`，`policy_lr=1e-05`，`critic_lr=0.0003`，`desired_kl=0.01`，`max_grad_norm=1.0` |
| 探索 | `entropy_coef_start=0.005`，`entropy_coef_end=0.005` |
| 课程训练 | `position_scale_start=0.1`，`position_scale_step=0.05`，最大 1.0 |
| PACE / STAR | `pace_enabled=false`，`star_enabled=false`，`star_start_update=500` |
| 日志写入 | 按 PPO 更新逐轮写入 Scalar；`train/stats` 每 42 次迭代写一次（共 12 个样本点） |
| 事件时间 | 2026-10-13 01:49:10—02:03:31 UTC，跨度约 14.4 分钟 |
| 完成规模 | 500 个迭代（step 0–499），累计环境步数 49,152,000；同轮配置中总步数目标 150,000,000 未运行到该值 |

**覆盖性核对**：TensorBoard 中包含 143 个标量系列、1 个 `config/text_summary` 文本标签。标量总记录数为 47,588 条，其中 94 个系列各有 500 点、49 个 `train/stats` 系列各有 12 点。所有标量均为有限数值（无 NaN/Inf）；最后一个 episode 汇总点位于 **step 462**，其余逐轮标量最后点为 **step 499**。

## 3. 优先看哪些指标：本次训练的具体判断

| 关注项 | 日志证据 | 可支持的判断与限制 |
|---|---|---|
| 课程范围 | `0.10000 → 0.84960` | 从初始 0.10 扩展到约 0.85；**尚未达到完整课程尺度 1.0**，此值还是 EMA。 |
| 位置跟踪误差 | root `0.04795 → 0.04538` m；body `0.01397 → 0.008650` m | 躯干局部位置误差下降；root 位置略有改善但变化较小。 |
| 姿态和关节误差 | body_ori `0.10254 → 0.06614` rad；joint_pos `0.06766 → 0.05042` rad | 存在误差改善；与参考 BVH/NPZ 的动作质量仍需视觉回放确认。 |
| 双手/头部奖励 | hand_pos `0.53236 → 0.57128` (上限 1)；hand_ori `0.29526 → 0.35630` (上限 0.5)；head_ori `0.67766 → 0.79487` (上限 1) | 奖励增加，尤其头部和手部朝向，但缺少直接的末端 RMSE/角误差曲线。 |
| Critic 拟合 | loco explained_var `-0.02357 → 0.97953`；tracking `0.54074 → 0.99649` | 最后拟合效果较好，但不代表 Actor 的动作跟踪一定合格。 |
| PPO 稳定性 | KL `0.001033 → 0.002521`；clipfrac `0.04518 → 0.14974`；早停一直为 0 | KL 未达到 `desired_kl=0.01`；裁剪占比逐步升高，建议继续关注但无法仅据此认定异常。 |
| 探索 | entropy `9.6104 → 2.9918`；mean_std `0.38956 → 0.28856` | 策略采样噪声收缩，训练越来越确定；后续应核对是否损害动作覆盖。 |
| episode 完成 | mean_len `13.661 → 65.519` 步；success 最后 `0.99998` | 最后长度约 1.31s，几乎全部按参考片段结束；“success”是时长判据，不应宣传为高精度动作复现率。 |
| 步态触发 | `single_support_com` 和 `swing_foot_contact` 均 500 次记为 0 | 其定时权重变化了，但有效奖励从未变化；可能对应动作无摆腿/单支撑阶段，需检查参考数据与激活掩码。 |
| STAR | `star/active=0` 全程，且 `star_enabled=false` | **本次没有启用 STAR**；名称 `star_after_500` 只是实验标签，不能作为 STAR 功能已执行的证据。 |
| 性能 | `rollout_fps` `24,004.61 → 84,318.62`，`iter_time` `4.6168 → 1.5592` s | 初始化后仿真吞吐提高；与收敛质量是不同维度。 |

### 3.1 训练总奖励为什么明显上升？

- `tracking` 组 episode return `113.30 → 620.96`；与同期 episode 平均长度 `13.661 → 65.519` 一起上升。简单的“**各指标均值之比**” return/episode_len 约 `8.29 → 9.48`；它不是单条 episode 的逐步平均，且两项来自 episode 汇总。
- `loco` 组 episode return `33.572 → 225.26`；与同期 episode 平均长度 `13.661 → 65.519` 一起上升。简单的“**各指标均值之比**” return/episode_len 约 `2.46 → 3.44`；它不是单条 episode 的逐步平均，且两项来自 episode 汇总。

不能将累计奖励 5 倍增长全部归因于策略变好：**episode 变长本身会显著提高累积正奖励**。可同时参考逐步 EMA、物理误差与固定动作片段下的离线评估。

### 3.2 为什么出现一些负惩罚值，却没有拉低总奖励？

最后一个 episode 汇总点（step 462）中：

- `train/stats/loco/feet_air_time=-10.538`，`feet_slip=-2.3663`，但这两项 **enabled=false**；仅在日志中作为诊断数据出现。
- 实际启用的 loco 项求和为 `225.2595`，与 `train/stats/loco/return=225.2595` 一致（浮点舍入误差内）。
- `train/stats/loco/survival=262.08`，约等于 `4 × episode_len=262.076`；该正奖励本身按持续步数累计。

这一核对说明**并非 TensorBoard 所有显示的 reward 项都会影响实际训练损失**。

## 3.3 影响曲线的核心超参数（不能与 TensorBoard 训练指标混淆）

| 运行参数 | 当前值 | 如何影响曲线 |
|---|---:|---|
| `task.num_envs` | `4,096` | 同时进行多少个仿真环境的采样；主要影响总帧数、rollout_fps 和样本多样性。 |
| `algo.train_every` | `24` | 每个环境一次采集多少步；与环境数相乘形成每轮 98,304 frames。 |
| `total_iters` | `500` | 执行的优化更新次数；覆盖了另设的 total_frames=150M 目标。 |
| `algo.ppo_epochs` | `2` | 一批 rollout 样本在 PPO 中重复优化的轮数。 |
| `algo.num_minibatches` | `4` | 每个 epoch 的 minibatch 数；无早停时每轮执行 8 次更新。 |
| `algo.clip_param` | `0.1` | PPO importance ratio 截断区间 [0.9,1.1]；对应 actor/clamp_ratio。 |
| `algo.gamma` | `0.99` | 折扣因子，决定远期奖励权重。 |
| `algo.lmbda` | `0.95` | GAE 优势估计平滑程度。 |
| `algo.desired_kl` | `0.01` | 策略 KL 目标；用于调整 Actor 学习率并配合早停。 |
| `algo.kl_early_stop_multiplier` | `2.0` | 触发早停的 KL 阈值系数，即 0.02。 |
| `algo.adaptive_lr_min / max` | `1e−7 / 3e−5` | Actor 动态学习率上下限。 |
| `algo.critic_lr` | `3e−4` | Critic 优化器学习率，与 Actor 独立。 |
| `algo.max_grad_norm` | `1.0` | 裁剪梯度的范数阈值，不是 grad_norm 曲线必须低于的阈值。 |
| `algo.entropy_coef_start/end` | `0.005 / 0.005` | 本次熵系数固定，不存在退火效果。 |
| `algo.star_enabled / start_update` | `false / 500` | 本次 STAR 没有运行。 |
| `task.command.position_scale_start/step` | `0.10 / 0.05` | 逐级扩大动作目标位置范围，必须结合课程通过判据。 |
| `task.sim.step_dt` | `0.02s` | 将单步 group reward 缩放为 PPO 实际 reward，影响 critic return 的量纲。 |

## 4. 全部 144 个 TensorBoard 标签：逐项释义

**表格规则**：数值列 `首值 → 末值` 取日志原始记录。Scalar 点均有效；各标签记录点数可在附件 `all_scalar_statistics.csv` 查询。对于 `train/stats`，末值是 **step 462**；其它逐轮 Scalar 的末值是 **step 499**。

### 4.1 Actor：PPO 策略优化指标

| TensorBoard 标签 | 指标说明 / 计算要点 | 首值 → 末值 | 判读要点 |
|---|---|---:|---|
| `actor/clamp_ratio` | 参与 PPO 更新的样本中，概率比率满足 abs(π新/π旧−1) > clip_param 的样本比例（裁剪占比）。 | 0.04518 → 0.14974 | 并非成功率；过高提示多数样本受裁剪，过低也并不自动代表更优。 |
| `actor/entropy` | 当前策略动作分布的平均熵；用于衡量采样随机性。 | 9.6104 → 2.9918 | 下降代表探索分布变得集中；需要结合跟踪误差、KL 和标准差判断。 |
| `actor/entropy_coef` | 策略熵奖励系数 β；优化损失中熵项为 −βH。 | 0.005000 → 0.005000 | 超参数；本次 start=end=0.005，保持常数。 |
| `actor/kl` | 旧策略到新策略的平均 KL 散度 KL(π旧∥π新)；按 minibatch 统计。 | 0.001033 → 0.002521 | 接近 0 表示更新小；应结合 desired_kl=0.01 与 clip_ratio。 |
| `actor/kl_early_stop` | 本轮 PPO 训练是否因 KL 超阈值提前退出（0/1）。 | 0 → 0 | 0 = 未触发；1 = 已触发早停。 |
| `actor/lr` | 本轮按 rollout 内最大 minibatch KL 自适应调整后的 Actor 学习率。 | 1.200e-05 → 3.000e-05 | 需要观察是否长期触及最大/最小限幅。 |
| `actor/mean_std` | PPO 训练 minibatch 内动作分布 scale 张量的平均值。 | 0.38956 → 0.28856 | 采样噪声尺度，非物理动作幅度或关节角度误差。 |
| `actor/minibatches_executed` | 本轮实际执行的 PPO minibatch 更新次数。 | 8.0000 → 8.0000 | 正常期望 ppo_epochs × num_minibatches = 8；早停时变少。 |
| `actor/policy_loss` | PPO 裁剪替代目标的负号：−E[min(rA, clip(r)A)]。 | -0.004808 → -0.003117 | 优化目标的一项；数值越负不等价于实际动作越好。 |
| `actor/ppo_epochs_executed` | 本轮实际执行的 PPO 训练遍历轮数。 | 2.0000 → 2.0000 | 正常为 2；KL 早停可减少。 |
| `actor/sym_loss` | 左右对称性损失的原始值（下肢对称策略约束）。 | 0 → 0 | 本次 sym_loss_coef 默认为 0，此项恒 0。 |
| `actor/sym_loss_weighted` | 实际加入总损失的对称项 sym_loss_coef × sym_loss。 | 0 → 0 | 0 表示本次没有此项优化贡献。 |

本节指标数：**12**。

### 4.2 actor_std：21 个动作关节及总均值

这些值是策略动作输出噪声的**标准差参数**；左右、各关节的数值单位是策略动作空间，**不是弧度制关节误差**。具体到关节物理角度，需要检查 action scale 和动作映射。

| TensorBoard 标签 | 指标说明 / 计算要点 | 首值 → 末值 | 判读要点 |
|---|---|---:|---|
| `actor_std/left_ankle_pitch_joint` | 左踝俯仰关节的动作采样分布标准差；不是该关节角度跟踪误差。 | 0.51712 → 0.41210 | 随训练适度下降是常见现象；过早接近 0 会削弱探索。 |
| `actor_std/left_ankle_roll_joint` | 左踝滚转关节的动作采样分布标准差；不是该关节角度跟踪误差。 | 0.46861 → 0.36921 | 随训练适度下降是常见现象；过早接近 0 会削弱探索。 |
| `actor_std/left_elbow_roll_joint` | 左肘滚转关节的动作采样分布标准差；不是该关节角度跟踪误差。 | 0.34275 → 0.24222 | 随训练适度下降是常见现象；过早接近 0 会削弱探索。 |
| `actor_std/left_hip_pitch_joint` | 左髋俯仰关节的动作采样分布标准差；不是该关节角度跟踪误差。 | 0.31564 → 0.21507 | 随训练适度下降是常见现象；过早接近 0 会削弱探索。 |
| `actor_std/left_hip_roll_joint` | 左髋滚转关节的动作采样分布标准差；不是该关节角度跟踪误差。 | 0.40697 → 0.31054 | 随训练适度下降是常见现象；过早接近 0 会削弱探索。 |
| `actor_std/left_hip_yaw_joint` | 左髋偏航关节的动作采样分布标准差；不是该关节角度跟踪误差。 | 0.51046 → 0.40646 | 随训练适度下降是常见现象；过早接近 0 会削弱探索。 |
| `actor_std/left_knee_joint` | 左膝关节的动作采样分布标准差；不是该关节角度跟踪误差。 | 0.37180 → 0.26976 | 随训练适度下降是常见现象；过早接近 0 会削弱探索。 |
| `actor_std/left_shoulder_pitch_joint` | 左肩俯仰关节的动作采样分布标准差；不是该关节角度跟踪误差。 | 0.33305 → 0.23374 | 随训练适度下降是常见现象；过早接近 0 会削弱探索。 |
| `actor_std/left_shoulder_roll_joint` | 左肩滚转关节的动作采样分布标准差；不是该关节角度跟踪误差。 | 0.38352 → 0.28124 | 随训练适度下降是常见现象；过早接近 0 会削弱探索。 |
| `actor_std/mean` | 所有动作关节采样噪声标准差的算术平均值；与 actor/mean_std 的采样时点可能不同。 | 0.38953 → 0.28847 | 不追求单纯降到 0；代表训练策略探索程度。 |
| `actor_std/neck_pitch_joint` | 颈俯仰关节的动作采样分布标准差；不是该关节角度跟踪误差。 | 0.30211 → 0.19869 | 随训练适度下降是常见现象；过早接近 0 会削弱探索。 |
| `actor_std/neck_roll_joint` | 颈滚转关节的动作采样分布标准差；不是该关节角度跟踪误差。 | 0.28775 → 0.18436 | 随训练适度下降是常见现象；过早接近 0 会削弱探索。 |
| `actor_std/neck_yaw_joint` | 颈偏航关节的动作采样分布标准差；不是该关节角度跟踪误差。 | 0.29750 → 0.19737 | 随训练适度下降是常见现象；过早接近 0 会削弱探索。 |
| `actor_std/right_ankle_pitch_joint` | 右踝俯仰关节的动作采样分布标准差；不是该关节角度跟踪误差。 | 0.51106 → 0.40669 | 随训练适度下降是常见现象；过早接近 0 会削弱探索。 |
| `actor_std/right_ankle_roll_joint` | 右踝滚转关节的动作采样分布标准差；不是该关节角度跟踪误差。 | 0.46597 → 0.36672 | 随训练适度下降是常见现象；过早接近 0 会削弱探索。 |
| `actor_std/right_elbow_roll_joint` | 右肘滚转关节的动作采样分布标准差；不是该关节角度跟踪误差。 | 0.34053 → 0.24027 | 随训练适度下降是常见现象；过早接近 0 会削弱探索。 |
| `actor_std/right_hip_pitch_joint` | 右髋俯仰关节的动作采样分布标准差；不是该关节角度跟踪误差。 | 0.31970 → 0.21896 | 随训练适度下降是常见现象；过早接近 0 会削弱探索。 |
| `actor_std/right_hip_roll_joint` | 右髋滚转关节的动作采样分布标准差；不是该关节角度跟踪误差。 | 0.40734 → 0.31003 | 随训练适度下降是常见现象；过早接近 0 会削弱探索。 |
| `actor_std/right_hip_yaw_joint` | 右髋偏航关节的动作采样分布标准差；不是该关节角度跟踪误差。 | 0.51585 → 0.41234 | 随训练适度下降是常见现象；过早接近 0 会削弱探索。 |
| `actor_std/right_knee_joint` | 右膝关节的动作采样分布标准差；不是该关节角度跟踪误差。 | 0.36974 → 0.26784 | 随训练适度下降是常见现象；过早接近 0 会削弱探索。 |
| `actor_std/right_shoulder_pitch_joint` | 右肩俯仰关节的动作采样分布标准差；不是该关节角度跟踪误差。 | 0.33733 → 0.23865 | 随训练适度下降是常见现象；过早接近 0 会削弱探索。 |
| `actor_std/right_shoulder_roll_joint` | 右肩滚转关节的动作采样分布标准差；不是该关节角度跟踪误差。 | 0.37544 → 0.27564 | 随训练适度下降是常见现象；过早接近 0 会削弱探索。 |

本节指标数：**22**。

### 4.3 Critic：双奖励组的价值学习

| TensorBoard 标签 | 指标说明 / 计算要点 | 首值 → 末值 | 判读要点 |
|---|---|---:|---|
| `critic/loco.explained_var` | 奖励组 loco：价值预测解释方差，1 − MSE(V, G)/Var(G)，按本批次回报计算。 | -0.02357 → 0.97953 | 越接近 1 越好；小于 0 表示比预测目标平均值还差。 |
| `critic/loco.neg_rew_ratio` | 奖励组 loco：当前采样步中，该奖励组的逐步总奖励 ≤ 0 的比例。 | 0.04681 → 0.02501 | 统计奖励符号，不是失败率或负优势比例。 |
| `critic/loco.ret_mean` | 奖励组 loco：当前 batch 对应奖励组的 GAE/TD(λ) 回报目标均值。 | 6.6628 → 6.9312 | 受奖励设计、折扣、步长缩放影响，不能直接等同 episode return。 |
| `critic/loco.ret_std` | 奖励组 loco：当前 batch 对应奖励组的 GAE 回报目标标准差。 | 0.20290 → 0.13411 | 反映目标分布的离散程度，不是 Critic 预测误差。 |
| `critic/loco.value_loss` | 奖励组 loco：Critic 预测值和目标回报之间的均方误差 MSE。 | 0.02628 → 0.000341 | 在回报尺度不变的条件下降低通常更好。 |
| `critic/lr` | Critic 优化器学习率。 | 0.000300 → 0.000300 | 本次固定 3e-4；不是 Actor 学习率。 |
| `critic/tracking.explained_var` | 奖励组 tracking：价值预测解释方差，1 − MSE(V, G)/Var(G)，按本批次回报计算。 | 0.54074 → 0.99649 | 越接近 1 越好；小于 0 表示比预测目标平均值还差。 |
| `critic/tracking.neg_rew_ratio` | 奖励组 tracking：当前采样步中，该奖励组的逐步总奖励 ≤ 0 的比例。 | 0 → 0 | 统计奖励符号，不是失败率或负优势比例。 |
| `critic/tracking.ret_mean` | 奖励组 tracking：当前 batch 对应奖励组的 GAE/TD(λ) 回报目标均值。 | 17.215 → 16.348 | 受奖励设计、折扣、步长缩放影响，不能直接等同 episode return。 |
| `critic/tracking.ret_std` | 奖励组 tracking：当前 batch 对应奖励组的 GAE 回报目标标准差。 | 0.38895 → 0.84460 | 反映目标分布的离散程度，不是 Critic 预测误差。 |
| `critic/tracking.value_loss` | 奖励组 tracking：Critic 预测值和目标回报之间的均方误差 MSE。 | 0.02699 → 0.002481 | 在回报尺度不变的条件下降低通常更好。 |

本节指标数：**11**。

### 4.4 opt：梯度统计

| TensorBoard 标签 | 指标说明 / 计算要点 | 首值 → 末值 | 判读要点 |
|---|---|---:|---|
| `opt/grad_norm.actor` | Actor 参数梯度 L2 总范数，调用 clip_grad_norm_ 返回的裁剪前范数。 | 6.4715 → 15.196 | 过大需关注梯度激增/长期严重裁剪；本次 max_grad_norm=1。 |
| `opt/grad_norm.critic` | Critic 参数梯度 L2 总范数，裁剪前。 | 3.3409 → 0.69355 | 可用于识别梯度激增；与 Actor 梯度尺度不必相同。 |
| `opt/grad_norm.encoder_priv` | 独立裁剪 Actor Encoder 时单独记录的梯度范数。 | 0 → 0 | 本次 separate_actor_encoder_grad_clip=false，因此由源码置 0，不能据此推断 Encoder 未训练。 |

本节指标数：**3**。

### 4.5 performance 与 env_frames：训练吞吐

| TensorBoard 标签 | 指标说明 / 计算要点 | 首值 → 末值 | 判读要点 |
|---|---|---:|---|
| `env_frames` | 截至该条记录，累计采集的环境步数（跨并行环境的总步数）。 | 98,304.00 → 49,152,000 | 每迭代增加 4096×24=98,304；横轴则是优化迭代编号。 |
| `performance/iter_time` | 本轮从 rollout 开始到日志记录前的整体经过时间（秒）。 | 4.6168 → 1.5592 | 包括 rollout、训练及相关开销。 |
| `performance/rollout_fps` | 本轮采集环境步数 ÷ rollout_time，再乘分布式 world_size。 | 24,004.61 → 84,318.62 | 越高吞吐越好；计量是环境 frames/s，不是渲染 FPS。 |
| `performance/rollout_time` | 一次 rollout 与相关推断/价值计算的耗时（秒）。 | 4.0952 → 1.1659 | 越低越快；首轮可能受到初始化影响。 |
| `performance/training_time` | PPO train_op 优化器更新耗时（秒）。 | 0.49810 → 0.37738 | 越低越快；不包含采样时间。 |

本节指标数：**5**。

### 4.6 reward.loco：步态正则奖励与惩罚

本节表格中带 **[禁用]** 的项参与统计但不加进实际优化奖励。`swing_foot_contact` 和 `single_support_com` 的权重另受 reward_schedule 改动。

| TensorBoard 标签 | 指标说明 / 计算要点 | 首值 → 末值 | 判读要点 |
|---|---|---:|---|
| `reward.loco/action_rate_l2` | 连续动作差的负平方和：−0.1·Σ(a_t−a_{t−1})²。 | -1.2536 → -0.53113 | 惩罚项；趋近 0 表示动作变化更平滑。 |
| `reward.loco/feet_air_time` | 首次触地时，腾空时长未达到门槛的负惩罚（权重 4）；特定站立样本做屏蔽。 **[禁用]** | -0.53595 → -0.16162 | 本次 enabled=false：有日志但不参与优化。 |
| `reward.loco/feet_slip` | 足部与地面接触时的水平滑动速度惩罚，按接触脚求和（权重 0.5）。 **[禁用]** | -0.09213 → -0.03681 | 本次 enabled=false：有日志但不参与优化。 |
| `reward.loco/joint_pos_limits` | 下肢髋/膝/踝超出软关节位置边界的负超限量（权重 10，soft_factor=0.9）。 | -0.01406 → -0.004539 | 趋近 0 较好，代表更少触及软边界。 |
| `reward.loco/joint_vel_l2` | 所有关节角速度平方和的负惩罚：−0.0001·Σq̇²。 | -0.01046 → -0.003577 | 趋近 0 表示更少高速度运动，但不能以损害动作完成为代价。 |
| `reward.loco/self_collisions` | 自碰撞接触力超过阈值的二值惩罚（权重 −1）。 | 0 → -4.775e-06 | 更接近 0 较好。 |
| `reward.loco/single_support_com` | 参考动作单支撑阶段，质心相对实际支撑足支持多边形的位置奖励。 | 0 → 0 | 本次全程 0；可能未出现符合条件的单支撑样本，不能凭 0 判定效果。 |
| `reward.loco/survival` | 存活常数奖励，权重 4，每个仿真步原始值恒为 4。 | 4.0000 → 4.0000 | 仅提供存在奖励；曲线恒定不意味着学会目标动作。 |
| `reward.loco/swing_foot_contact` | 参考脚应腾空时，实际错误触地的负比例惩罚（有效权重随训练由 3→4）。 | 0 → 0 | 本次全程 0：可能缺少有效摆动阶段或没有错误触地。 |
| `reward.loco/swing_foot_height` | 参考脚应腾空时，实际脚底最低碰撞面高度不足的奖励；用高度误差指数项与线性项塑形。 | 0 → 0 | 本次全程 0：可能无激活的腾空脚样本。 |
| `reward.loco/upper_joint_pos_limits` | 上肢肩/肘/颈软位置边界的超限惩罚（权重 10，soft_factor=0.98）。 | -0.000906 → -2.218e-05 | 趋近 0 较好。 |

本节指标数：**11**。

### 4.7 reward.loco_metrics：足部接触等诊断

| TensorBoard 标签 | 指标说明 / 计算要点 | 首值 → 末值 | 判读要点 |
|---|---|---:|---|
| `reward.loco_metrics/feet_contact_count` | 每个步长中，两脚“本步新发生接触”标志的平均值，不是当前接触脚数。 | 0.08487 → 0.02555 | 接触事件发生率；不能直接解释为步态好坏。 |
| `reward.loco_metrics/feet_contact_duration` | 两脚当前接触状态的平均占比（每脚为 0/1）。 | 0.86209 → 0.96704 | 0–1；接近 1 表示采样时两脚多处于接触。 |
| `reward.loco_metrics/joint_pos_limits` | 所有关节超出软关节限位的未按主 loco 权重缩放的诊断惩罚。 | -0.003082 → -0.000641 | 仅监测，不作为优化组奖励；越接近 0 违规越少。 |

本节指标数：**3**。

### 4.8 reward.tracking：17 个动作跟踪奖励

| TensorBoard 标签 | 指标说明 / 计算要点 | 首值 → 末值 | 判读要点 |
|---|---|---:|---|
| `reward.tracking/arm_joint_pos` | 双臂肩/肘关节位置：exp[−mean((q−q_ref)²)/0.35²]。 | 0.90720 → 0.94654 | 上升较好；上限 1。 |
| `reward.tracking/arm_joint_vel` | 双臂肩/肘关节速度：0.25·exp[−mean((q̇−q̇_ref)²)/5²]。 | 0.17289 → 0.21905 | 上升较好；上限 0.25。 |
| `reward.tracking/body_angvel` | 指定身体部位的角速度跟踪：0.5·exp(−均值/2.5)。 | 0.27592 → 0.37883 | 上升较好；上限 0.5。 |
| `reward.tracking/body_linvel` | 指定身体部位的线速度跟踪：0.5·exp(−均值/1.0)。 | 0.37162 → 0.43643 | 上升较好；上限 0.5。 |
| `reward.tracking/body_ori` | 参与跟踪的身体部位在局部系下的朝向误差：exp(−均值/0.4)。 | 0.77823 → 0.85064 | 上升较好；上限 1。 |
| `reward.tracking/body_pos` | 参与跟踪的身体部位在根节点局部系下的位置误差：exp(−均值/0.3)。 | 0.95473 → 0.97171 | 上升较好；上限 1。 |
| `reward.tracking/hand_endpoint_ori` | 双手末端朝向跟踪；由 FK 目标四元数计算角距：0.5·exp(−两手平均角误差/0.25)。 | 0.29526 → 0.35630 | 上升较好；上限 0.5。 |
| `reward.tracking/hand_endpoint_pos` | 双手末端位置跟踪；由参考根位姿和上肢 FK 构造末端：exp(−两手平均位置误差/0.08)。 | 0.53236 → 0.57128 | 上升较好；上限 1；末端位置精度应单独复验。 |
| `reward.tracking/head_ori` | 颈部 FK 得到的头部目标朝向与机器人实际朝向比较：exp(−角误差/0.15)。 | 0.67766 → 0.79487 | 上升较好；上限 1。 |
| `reward.tracking/joint_pos` | 下肢关节位置跟踪：0.5·exp(−平均绝对误差/0.25)；源码类名虽有 product，实际无逐关节乘积。 | 0.37594 → 0.40292 | 上升较好；上限 0.5。 |
| `reward.tracking/joint_vel` | 下肢关节速度跟踪：0.5·exp(−平均绝对误差/2.5)。 | 0.33863 → 0.40631 | 上升较好；上限 0.5。 |
| `reward.tracking/neck_joint_pos` | 颈部三个关节位置：exp[−mean((q−q_ref)²)/0.15²]。 | 0.94472 → 0.97128 | 上升较好；上限 1。 |
| `reward.tracking/neck_joint_vel` | 颈部三个关节速度：0.5·exp[−mean((q̇−q̇_ref)²)/1.25²]。 | 0.33844 → 0.43883 | 上升较好；上限 0.5。 |
| `reward.tracking/root_angvel` | 根节点角速度跟踪：0.5·exp(−角速度误差/2.5)。 | 0.34682 → 0.40670 | 上升较好；理论上限 0.5。 |
| `reward.tracking/root_linvel` | 根节点线速度跟踪：0.5·exp(−线速度误差/1.0)。 | 0.43253 → 0.46328 | 上升较好；理论上限 0.5。 |
| `reward.tracking/root_ori` | 根节点世界姿态角误差：0.5·exp(−角误差/0.4)。 | 0.42703 → 0.45470 | 上升较好；理论上限 0.5。 |
| `reward.tracking/root_pos` | 根节点 base_link 世界坐标位置跟踪：0.5·exp(−位置距离误差/0.3)。 | 0.42744 → 0.43088 | 上升较好；理论上限 0.5，不能用 1 作满分。 |

本节指标数：**17**。

### 4.9 reward.tracking_metrics：6 个误差/课程指标

| TensorBoard 标签 | 指标说明 / 计算要点 | 首值 → 末值 | 判读要点 |
|---|---|---:|---|
| `reward.tracking_metrics/body_ori` | 跟踪身体部位在局部参考坐标中的平均姿态角误差，单位 rad。 | 0.10254 → 0.06614 | 越低越好。 |
| `reward.tracking_metrics/body_pos` | 跟踪身体部位在局部参考坐标中的平均位置距离误差，单位 m。 | 0.01397 → 0.008650 | 越低越好。 |
| `reward.tracking_metrics/curriculum_position_scale` | ProgressiveL0Tracking 的上肢位置课程训练尺度 position_scale（EMA）。 | 0.10000 → 0.84960 | 越接近 1，启用的目标动作/关节范围越完整；不能直接理解为跟踪精度。 |
| `reward.tracking_metrics/joint_pos` | 被指定的全身关节平均绝对角度误差，单位 rad。 | 0.06766 → 0.05042 | 越低越好。 |
| `reward.tracking_metrics/root_ori` | 根节点与参考姿态的平均旋转角误差，单位 rad。 | 0.06486 → 0.03900 | 越低越好；若需要角度可乘 180/π。 |
| `reward.tracking_metrics/root_pos` | 根节点绝对位置与参考的平均欧氏距离误差，单位 m。 | 0.04795 → 0.04538 | 越低越好；与 reward.tracking/root_pos 的加权指数奖励不同。 |

本节指标数：**6**。

### 4.10 reward_schedule 与 STAR

| TensorBoard 标签 | 指标说明 / 计算要点 | 首值 → 末值 | 判读要点 |
|---|---|---:|---|
| `reward_schedule/loco/single_support_com_weight` | single_support_com 生效权重，按训练迭代分段线性插值。 | 0.50000 → 0.99900 | 本次 0.5→约 0.999，权重变化本身不表示该奖励被激活。 |
| `reward_schedule/loco/swing_foot_contact_weight` | swing_foot_contact 生效权重，按训练迭代分段线性插值。 | 3.0000 → 3.9980 | 本次 3→约 3.998，即使权重提高，该奖励仍记录为 0。 |
| `star/active` | 当前优化轮是否启用 STAR 轨迹片段重采样，0/1。 | 0 → 0 | 本次 star_enabled=false，全程 0。 |
| `star/start_update` | 配置规定 STAR 最早生效的优化轮编号。 | 500.00 → 500.00 | 本次设为 500，但该开关本身为 false。 |

本节指标数：**4**。

### 4.11 train/stats：49 个 episode 汇总指标

下表每一项只在已结束的 episode 上汇总：`return` 和各 reward 项是**单 episode 累计和**，`termination` 和 `success` 是**按 episode 取平均的比例**。本次总共仅 12 个数据点，因此曲线比逐轮曲线稀疏。

| TensorBoard 标签 | 指标说明 / 计算要点 | 首值 → 末值 | 判读要点 |
|---|---|---:|---|
| `train/stats/episode_len` | 在当前汇总窗口内已结束 episode 的平均长度，单位环境步。 | 13.661 → 65.519 | 该值受参考片段长度影响；不可直接当训练目标完成率。 |
| `train/stats/loco/action_rate_l2` | 当前汇总窗口：已结束 episode 内每一步该项的值相加，再按 episode 平均。连续动作差的负平方和：−0.1·Σ(a_t−a_{t−1})²。 | -20.607 → -36.276 | 注意这是累计值；与同名 reward.* EMA 的量纲口径不同。惩罚项；趋近 0 表示动作变化更平滑。 |
| `train/stats/loco/feet_air_time` | 当前汇总窗口：已结束 episode 内每一步该项的值相加，再按 episode 平均。首次触地时，腾空时长未达到门槛的负惩罚（权重 4）；特定站立样本做屏蔽。 **[禁用]** | -10.218 → -10.538 | 注意这是累计值；与同名 reward.* EMA 的量纲口径不同。本次 enabled=false：有日志但不参与优化。 |
| `train/stats/loco/feet_slip` | 当前汇总窗口：已结束 episode 内每一步该项的值相加，再按 episode 平均。足部与地面接触时的水平滑动速度惩罚，按接触脚求和（权重 0.5）。 **[禁用]** | -1.5036 → -2.3663 | 注意这是累计值；与同名 reward.* EMA 的量纲口径不同。本次 enabled=false：有日志但不参与优化。 |
| `train/stats/loco/joint_pos_limits` | 当前汇总窗口：已结束 episode 内每一步该项的值相加，再按 episode 平均。下肢髋/膝/踝超出软关节位置边界的负超限量（权重 10，soft_factor=0.9）。 | -0.29693 → -0.29094 | 注意这是累计值；与同名 reward.* EMA 的量纲口径不同。趋近 0 较好，代表更少触及软边界。 |
| `train/stats/loco/joint_vel_l2` | 当前汇总窗口：已结束 episode 内每一步该项的值相加，再按 episode 平均。所有关节角速度平方和的负惩罚：−0.0001·Σq̇²。 | -0.16777 → -0.24768 | 注意这是累计值；与同名 reward.* EMA 的量纲口径不同。趋近 0 表示更少高速度运动，但不能以损害动作完成为代价。 |
| `train/stats/loco/return` | loco 中实际 enabled 的奖励项在已结束 episode 内逐步求和、再对 episode 取均值。 | 33.572 → 225.26 | 会随 episode 长度显著变化；不是乘 step_dt 后的 RL reward。 |
| `train/stats/loco/self_collisions` | 当前汇总窗口：已结束 episode 内每一步该项的值相加，再按 episode 平均。自碰撞接触力超过阈值的二值惩罚（权重 −1）。 | 0 → -4.761e-05 | 注意这是累计值；与同名 reward.* EMA 的量纲口径不同。更接近 0 较好。 |
| `train/stats/loco/single_support_com` | 当前汇总窗口：已结束 episode 内每一步该项的值相加，再按 episode 平均。参考动作单支撑阶段，质心相对实际支撑足支持多边形的位置奖励。 | 0 → 0 | 注意这是累计值；与同名 reward.* EMA 的量纲口径不同。本次全程 0；可能未出现符合条件的单支撑样本，不能凭 0 判定效果。 |
| `train/stats/loco/survival` | 当前汇总窗口：已结束 episode 内每一步该项的值相加，再按 episode 平均。存活常数奖励，权重 4，每个仿真步原始值恒为 4。 | 54.644 → 262.08 | 注意这是累计值；与同名 reward.* EMA 的量纲口径不同。仅提供存在奖励；曲线恒定不意味着学会目标动作。 |
| `train/stats/loco/swing_foot_contact` | 当前汇总窗口：已结束 episode 内每一步该项的值相加，再按 episode 平均。参考脚应腾空时，实际错误触地的负比例惩罚（有效权重随训练由 3→4）。 | 0 → 0 | 注意这是累计值；与同名 reward.* EMA 的量纲口径不同。本次全程 0：可能缺少有效摆动阶段或没有错误触地。 |
| `train/stats/loco/swing_foot_height` | 当前汇总窗口：已结束 episode 内每一步该项的值相加，再按 episode 平均。参考脚应腾空时，实际脚底最低碰撞面高度不足的奖励；用高度误差指数项与线性项塑形。 | 0 → 0 | 注意这是累计值；与同名 reward.* EMA 的量纲口径不同。本次全程 0：可能无激活的腾空脚样本。 |
| `train/stats/loco/upper_joint_pos_limits` | 当前汇总窗口：已结束 episode 内每一步该项的值相加，再按 episode 平均。上肢肩/肘/颈软位置边界的超限惩罚（权重 10，soft_factor=0.98）。 | -1.321e-05 → -0.001897 | 注意这是累计值；与同名 reward.* EMA 的量纲口径不同。趋近 0 较好。 |
| `train/stats/loco_metrics/feet_contact_count` | 当前汇总窗口：已结束 episode 内每一步该项的值相加，再按 episode 平均。每个步长中，两脚“本步新发生接触”标志的平均值，不是当前接触脚数。 | 1.6163 → 1.6661 | 注意这是累计值；与同名 reward.* EMA 的量纲口径不同。接触事件发生率；不能直接解释为步态好坏。 |
| `train/stats/loco_metrics/feet_contact_duration` | 当前汇总窗口：已结束 episode 内每一步该项的值相加，再按 episode 平均。两脚当前接触状态的平均占比（每脚为 0/1）。 | 11.132 → 63.331 | 注意这是累计值；与同名 reward.* EMA 的量纲口径不同。0–1；接近 1 表示采样时两脚多处于接触。 |
| `train/stats/loco_metrics/joint_pos_limits` | 当前汇总窗口：已结束 episode 内每一步该项的值相加，再按 episode 平均。所有关节超出软关节限位的未按主 loco 权重缩放的诊断惩罚。 | -0.02985 → -0.04318 | 注意这是累计值；与同名 reward.* EMA 的量纲口径不同。仅监测，不作为优化组奖励；越接近 0 违规越少。 |
| `train/stats/loco_metrics/return` | loco_metrics 诊断组的 episode 总奖励；组 _enabled_=false，故始终为 0。 | 0 → 0 | 此项为 0 是设计结果，不是奖励计算出错。 |
| `train/stats/success` | 已结束 episode 中 episode_len ≥ 0.9×success_horizon 的比例。 | 1.0000 → 0.99998 | 属于时长条件成功率，并非逐帧跟踪误差合格率。 |
| `train/stats/termination/body_ori_error` | 当前汇总窗口内已结束 episode 的平均终止标志（比例）：因被跟踪身体部位姿态累计偏差超过配置门槛而终止的标志。 | 0 → 1.587e-05 | 0 较好。 |
| `train/stats/termination/body_pos_error` | 当前汇总窗口内已结束 episode 的平均终止标志（比例）：因被跟踪身体部位位置累计偏差过大而终止的标志。 | 0 → 0 | 0 较好。 |
| `train/stats/termination/motion_timeout` | 当前汇总窗口内已结束 episode 的平均终止标志（比例）：参考片段结束引起的 episode 截断标志；属于正常完成的一种方式。 | 1.0000 → 0.99998 | 接近 1 表示大多数 episode 走到参考片段末尾。 |
| `train/stats/termination/root_ori_error` | 当前汇总窗口内已结束 episode 的平均终止标志（比例）：根节点旋转累计误差触发终止的标志。 | 0 → 0 | 0 较好。 |
| `train/stats/termination/root_pos_error` | 当前汇总窗口内已结束 episode 的平均终止标志（比例）：根节点位置累计误差触发终止的标志；本次配置 enabled=false。 | 0 → 0 | 本次始终 0 不代表该条件下无误差，因检查项已关闭。 |
| `train/stats/termination/root_z_error` | 当前汇总窗口内已结束 episode 的平均终止标志（比例）：根节点垂直位置累计偏差触发终止的标志。 | 0 → 0 | 0 较好。 |
| `train/stats/tracking/arm_joint_pos` | 当前汇总窗口：已结束 episode 内每一步该项的值相加，再按 episode 平均。双臂肩/肘关节位置：exp[−mean((q−q_ref)²)/0.35²]。 | 12.118 → 61.146 | 注意这是累计值；与同名 reward.* EMA 的量纲口径不同。上升较好；上限 1。 |
| `train/stats/tracking/arm_joint_vel` | 当前汇总窗口：已结束 episode 内每一步该项的值相加，再按 episode 平均。双臂肩/肘关节速度：0.25·exp[−mean((q̇−q̇_ref)²)/5²]。 | 2.2305 → 14.197 | 注意这是累计值；与同名 reward.* EMA 的量纲口径不同。上升较好；上限 0.25。 |
| `train/stats/tracking/body_angvel` | 当前汇总窗口：已结束 episode 内每一步该项的值相加，再按 episode 平均。指定身体部位的角速度跟踪：0.5·exp(−均值/2.5)。 | 3.3706 → 24.842 | 注意这是累计值；与同名 reward.* EMA 的量纲口径不同。上升较好；上限 0.5。 |
| `train/stats/tracking/body_linvel` | 当前汇总窗口：已结束 episode 内每一步该项的值相加，再按 episode 平均。指定身体部位的线速度跟踪：0.5·exp(−均值/1.0)。 | 4.7627 → 28.628 | 注意这是累计值；与同名 reward.* EMA 的量纲口径不同。上升较好；上限 0.5。 |
| `train/stats/tracking/body_ori` | 当前汇总窗口：已结束 episode 内每一步该项的值相加，再按 episode 平均。参与跟踪的身体部位在局部系下的朝向误差：exp(−均值/0.4)。 | 10.214 → 55.864 | 注意这是累计值；与同名 reward.* EMA 的量纲口径不同。上升较好；上限 1。 |
| `train/stats/tracking/body_pos` | 当前汇总窗口：已结束 episode 内每一步该项的值相加，再按 episode 平均。参与跟踪的身体部位在根节点局部系下的位置误差：exp(−均值/0.3)。 | 12.973 → 63.629 | 注意这是累计值；与同名 reward.* EMA 的量纲口径不同。上升较好；上限 1。 |
| `train/stats/tracking/hand_endpoint_ori` | 当前汇总窗口：已结束 episode 内每一步该项的值相加，再按 episode 平均。双手末端朝向跟踪；由 FK 目标四元数计算角距：0.5·exp(−两手平均角误差/0.25)。 | 3.7741 → 22.796 | 注意这是累计值；与同名 reward.* EMA 的量纲口径不同。上升较好；上限 0.5。 |
| `train/stats/tracking/hand_endpoint_pos` | 当前汇总窗口：已结束 episode 内每一步该项的值相加，再按 episode 平均。双手末端位置跟踪；由参考根位姿和上肢 FK 构造末端：exp(−两手平均位置误差/0.08)。 | 7.2580 → 37.462 | 注意这是累计值；与同名 reward.* EMA 的量纲口径不同。上升较好；上限 1；末端位置精度应单独复验。 |
| `train/stats/tracking/head_ori` | 当前汇总窗口：已结束 episode 内每一步该项的值相加，再按 episode 平均。颈部 FK 得到的头部目标朝向与机器人实际朝向比较：exp(−角误差/0.15)。 | 8.5557 → 51.925 | 注意这是累计值；与同名 reward.* EMA 的量纲口径不同。上升较好；上限 1。 |
| `train/stats/tracking/joint_pos` | 当前汇总窗口：已结束 episode 内每一步该项的值相加，再按 episode 平均。下肢关节位置跟踪：0.5·exp(−平均绝对误差/0.25)；源码类名虽有 product，实际无逐关节乘积。 | 4.9643 → 26.562 | 注意这是累计值；与同名 reward.* EMA 的量纲口径不同。上升较好；上限 0.5。 |
| `train/stats/tracking/joint_vel` | 当前汇总窗口：已结束 episode 内每一步该项的值相加，再按 episode 平均。下肢关节速度跟踪：0.5·exp(−平均绝对误差/2.5)。 | 4.3378 → 26.680 | 注意这是累计值；与同名 reward.* EMA 的量纲口径不同。上升较好；上限 0.5。 |
| `train/stats/tracking/neck_joint_pos` | 当前汇总窗口：已结束 episode 内每一步该项的值相加，再按 episode 平均。颈部三个关节位置：exp[−mean((q−q_ref)²)/0.15²]。 | 12.624 → 63.724 | 注意这是累计值；与同名 reward.* EMA 的量纲口径不同。上升较好；上限 1。 |
| `train/stats/tracking/neck_joint_vel` | 当前汇总窗口：已结束 episode 内每一步该项的值相加，再按 episode 平均。颈部三个关节速度：0.5·exp[−mean((q̇−q̇_ref)²)/1.25²]。 | 4.2750 → 28.572 | 注意这是累计值；与同名 reward.* EMA 的量纲口径不同。上升较好；上限 0.5。 |
| `train/stats/tracking/return` | tracking 中实际 enabled 的奖励项在已结束 episode 内逐步求和、再对 episode 取均值。 | 113.30 → 620.96 | 会随 episode 长度显著变化；不是乘 step_dt 后的 RL reward。 |
| `train/stats/tracking/root_angvel` | 当前汇总窗口：已结束 episode 内每一步该项的值相加，再按 episode 平均。根节点角速度跟踪：0.5·exp(−角速度误差/2.5)。 | 4.5042 → 26.541 | 注意这是累计值；与同名 reward.* EMA 的量纲口径不同。上升较好；理论上限 0.5。 |
| `train/stats/tracking/root_linvel` | 当前汇总窗口：已结束 episode 内每一步该项的值相加，再按 episode 平均。根节点线速度跟踪：0.5·exp(−线速度误差/1.0)。 | 5.7666 → 30.319 | 注意这是累计值；与同名 reward.* EMA 的量纲口径不同。上升较好；理论上限 0.5。 |
| `train/stats/tracking/root_ori` | 当前汇总窗口：已结束 episode 内每一步该项的值相加，再按 episode 平均。根节点世界姿态角误差：0.5·exp(−角误差/0.4)。 | 5.7094 → 29.837 | 注意这是累计值；与同名 reward.* EMA 的量纲口径不同。上升较好；理论上限 0.5。 |
| `train/stats/tracking/root_pos` | 当前汇总窗口：已结束 episode 内每一步该项的值相加，再按 episode 平均。根节点 base_link 世界坐标位置跟踪：0.5·exp(−位置距离误差/0.3)。 | 5.8606 → 28.238 | 注意这是累计值；与同名 reward.* EMA 的量纲口径不同。上升较好；理论上限 0.5，不能用 1 作满分。 |
| `train/stats/tracking_metrics/body_ori` | 当前汇总窗口：已结束 episode 内每一步该项的值相加，再按 episode 平均。跟踪身体部位在局部参考坐标中的平均姿态角误差，单位 rad。 | 1.6248 → 4.2612 | 注意这是累计值；与同名 reward.* EMA 的量纲口径不同。越低越好。 |
| `train/stats/tracking_metrics/body_pos` | 当前汇总窗口：已结束 episode 内每一步该项的值相加，再按 episode 平均。跟踪身体部位在局部参考坐标中的平均位置距离误差，单位 m。 | 0.21282 → 0.57808 | 注意这是累计值；与同名 reward.* EMA 的量纲口径不同。越低越好。 |
| `train/stats/tracking_metrics/curriculum_position_scale` | 当前汇总窗口：已结束 episode 内每一步该项的值相加，再按 episode 平均。ProgressiveL0Tracking 的上肢位置课程训练尺度 position_scale（EMA）。 | 1.3661 → 50.172 | 注意这是累计值；与同名 reward.* EMA 的量纲口径不同。越接近 1，启用的目标动作/关节范围越完整；不能直接理解为跟踪精度。 |
| `train/stats/tracking_metrics/joint_pos` | 当前汇总窗口：已结束 episode 内每一步该项的值相加，再按 episode 平均。被指定的全身关节平均绝对角度误差，单位 rad。 | 1.0304 → 3.3433 | 注意这是累计值；与同名 reward.* EMA 的量纲口径不同。越低越好。 |
| `train/stats/tracking_metrics/return` | tracking_metrics 诊断组的 episode 总奖励；组 _enabled_=false，故始终为 0。 | 0 → 0 | 此项为 0 是设计结果，不是奖励计算出错。 |
| `train/stats/tracking_metrics/root_ori` | 当前汇总窗口：已结束 episode 内每一步该项的值相加，再按 episode 平均。根节点与参考姿态的平均旋转角误差，单位 rad。 | 1.0084 → 2.5137 | 注意这是累计值；与同名 reward.* EMA 的量纲口径不同。越低越好；若需要角度可乘 180/π。 |
| `train/stats/tracking_metrics/root_pos` | 当前汇总窗口：已结束 episode 内每一步该项的值相加，再按 episode 平均。根节点绝对位置与参考的平均欧氏距离误差，单位 m。 | 0.63823 → 2.9682 | 注意这是累计值；与同名 reward.* EMA 的量纲口径不同。越低越好；与 reward.tracking/root_pos 的加权指数奖励不同。 |

本节指标数：**49**。

### 4.12 唯一非标量标签：配置文本

| 标签 | 作用 | 使用方式 |
|---|---|---|
| `config/text_summary` | 当前运行完整、已解析 Hydra/OmegaConf 配置快照，包含 task、动作路径、PPO、奖励项、课程策略、环境配置。 | TensorBoard **Text** 面板查看；本文同时原样导出 `actual_run_config.yaml`，便于准确复现。 |

## 5. 训练中最容易犯的解释错误

**错误 A：把 `reward.tracking/root_pos=0.43` 读作“位置跟踪准确率 43%”。** 该奖励权重为 0.5，上限为 0.5；相对加权上限约为 86%，但这也不是准确率。要看 `reward.tracking_metrics/root_pos≈0.045m` 才能得到物理距离误差。

**错误 B：把 `train/stats/tracking_metrics/curriculum_position_scale≈50` 当成课程尺度。** 这是 episode 内各步 `position_scale` 的累计和；当前课程尺度应看 `reward.tracking_metrics/curriculum_position_scale≈0.85`（EMA）。

**错误 C：把 `train/stats/success≈1.0` 认定动作质量接近 100%。** 源码定义为 episode 时长达到 `success_horizon` 的 90%，并非逐帧 MAE 或动作完整度。该次几乎全部是 `motion_timeout` 结束，说明参考片段大多走到了终点。

**错误 D：将 disabled 奖励罚分加入总 reward。** 日志中 `feet_air_time`、`feet_slip` 记录负数，但实际 `enabled=false`。它们不能解释本次优化的回报下降。

**错误 E：认为 `opt/grad_norm.actor=15` 表示裁剪后梯度仍为 15。** `clip_grad_norm_` 返回裁剪前范数；本次阈值 `max_grad_norm=1`。此外 `opt/grad_norm.encoder_priv=0` 是未启用分离裁剪的记录分支，不等于 Encoder 冻结。

**错误 F：认为 `critic/tracking.explained_var≈1` 就已经学会目标动作。** 它只表示训练样本中的 return 拟合好，不能替代行为回放、真实姿态误差和独立随机种子评估。

**错误 G：认为 `star/start_update=500` 表明 500 轮后 STAR 自动开启。** 本次 `star_enabled=false`，即使继续迭代也不会自动进入 STAR；必须修改配置。

**错误 H：直接把 episode return 与 critic ret_mean 比。** 前者累计未乘 `step_dt` 的组奖励，后者是 PPO 使用的 bootstrapped 回报目标，含折扣/GAE/步长缩放影响，量纲和统计周期都不同。

## 6. 下一轮应如何对照日志验收训练

1. **动作保真度**：固定相同 `L0_hello1.npz`、固定初始条件，单独统计根位置 RMSE（m）、局部身体位置 RMSE（m）、各关节角度 MAE/RMSE（rad）、双手末端位置 RMSE（m）/朝向误差（rad）和头朝向误差（rad），并与预训练 checkpoint、当前微调 checkpoint 逐帧对比。
2. **课程完整性**：继续检查 `reward.tracking_metrics/curriculum_position_scale` 是否达到 1.0，注意它是 EMA；对所有目标范围做验证，而不只使用当前约 0.85 的缩小位置范围。
3. **优化稳定性**：联合看 `actor/kl`、`actor/clamp_ratio`、`actor/lr`、`actor/entropy`、`actor_std/*`、`opt/grad_norm.actor`；有 KL 变大、裁剪率陡升、价值网络 explained_var 突降时，再针对性调整学习率或采样配置。
4. **奖励激活情况**：检查 `swing_foot_contact`、`swing_foot_height`、`single_support_com` 对当前参考动作是否应当激活。若参考动作没有离地阶段，整段为 0 可以合理；如果有明显摆腿但仍始终为 0，就要诊断 `ref_foot_contact`、参考高度/速度阈值及传感器映射。
5. **实验可复现性**：同一模型使用 2–3 个不同训练种子比较误差与失败率；保存完整 Hydra 配置、NPZ 文件哈希、模型 `.pt`、模拟器/驱动版本；仅靠 TensorBoard 不足以完整复现初始 checkpoint 和数据集。

## 7. 指标定位与源码对应表

| 代码位置（相对仓库根目录） | 负责内容 |
|---|---|
| `projects/mimic-lite/scripts/train.py` | TensorBoard Writer、global_step、episode 统计采样间隔、performance 时间与 env_frames。 |
| `active_adaptation/utils/helpers.py` | `EpisodeStats.add/pop`：已完成 episode 累积与均值。 |
| `active_adaptation/envs/env_base.py` | 奖励组启用/诊断逻辑、`stats_ema`、`reward_schedule`、逐步 reward 乘 `step_dt`、成功与终止标志。 |
| `active_adaptation/envs/mdp/rewards/base.py` | 单奖励项乘权重与 EMA 的精确定义。 |
| `active_adaptation/envs/mdp/rewards/regularization.py` | `survival`、`action_rate_l2` 的精确定义。 |
| `active_adaptation/envs/mdp/rewards/joint.py` | `joint_vel_l2`。 |
| `projects/mimic-lite/mimic_lite_learning/ppo.py` | PPO policy loss、KL、entropy、价值损失/解释方差、学习率自适应、梯度范数、STAR 控制、actor_std。 |
| `projects/mimic-lite/mimic_lite/tasks/rewards/track.py` | 17 个跟踪奖励、六个跟踪误差/课程项、FK 手部与头部的计算。 |
| `projects/mimic-lite/mimic_lite/tasks/rewards/feet.py` | 足部摆动、触地、滑移、单支撑质心、脚接触频率/占空比等。 |
| `projects/mimic-lite/mimic_lite/tasks/rewards/common.py` | 关节软限位与自碰撞惩罚。 |
| `projects/mimic-lite/mimic_lite/tasks/command.py` | position_scale 课程升级判据、参考步长度、目标动作采样。 |
| `projects/mimic-lite/mimic_lite/tasks/progressive_l0.py` | ProgressiveL0Tracking 的扩展与运动片段控制。 |

## 8. 辅助分析文件与可视化

| 文件 | 内容 |
|---|---|
| `actual_run_config.yaml` | 事件文件 Text 中完整配置快照；不能直接当与当前机器路径匹配的运行命令，需修改动作数据路径和 checkpoint 路径。 |
| `all_scalar_statistics.csv` | 143 个 scalar 的标签、中文释义、首末值、最小最大值、前后 10% 中位数和数据点数。 |
| `all_scalar_events.csv` | 47,588 条原始 scalar 值和其原始 step、wall_time，便于 Python/Stata 后续分析。 |
| `figures/*.png` | 八张诊断趋势图，覆盖奖励、物理误差、PPO 裁剪、探索、课程和 Critic。 |

**图表补充说明**：`01_tracking_scores` 将存在不同上限的奖励项按配置权重进行归一化，**只供图内比较趋势**，并未改写原始 TensorBoard 标签数据；`06_curriculum_and_episode` 为便于同图展示，将 episode_len 除以 100；其它图均用原始指标值。

### 8.1 查看原始日志

在有 TensorBoard 的环境中执行：

```bash
unzip -q tensorboard.zip -d ./tb_extracted
tensorboard --logdir ./tb_extracted/tensorboard --bind_all --port 6006
```

然后打开 `http://localhost:6006`。若只想处理导出数据，无需安装 TensorBoard，直接读取附带的 CSV。

## 9. 最后结论（只针对本次日志）

本次 500 轮训练有明确的**收敛迹象**：局部身体、关节与姿态的跟踪误差下降，部分手部和头部跟踪奖励上升，Critic 对回报目标的拟合改善，PPO 未触发 KL 早停。另一方面，课程尺度尚未达到 1.0，训练过程中 STAR 实际关闭、缺少独立评估曲线，也缺少可直接证明手部末端物理精度的指标。因此可认为**当前训练过程的优化与多数跟踪指标表现正常，但不能仅凭这份 TensorBoard 日志认定动作已完成高保真复现或跨初始条件泛化**。

---

*可审计性注记：解析源包含 47,592 条 TF Event 记录，解析错误数 0；共枚举 144 个标签。指标计算释义根据此次上传源码对应，不假设其他分支与未来版本行为相同。*
