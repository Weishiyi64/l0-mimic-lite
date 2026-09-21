# L0 V2 LieDown 114D Mimic Observation

## 目标

使用 `L0_V2_mimic_wo_estimation` 和 114 维 Actor 观测，跟踪从站立到躺下的参考轨迹，并与之前的 120 维 `L0_V2_mimic` 实验对照。

## 可复现信息

- Git branch: `learning/l0-liedown-mimicobs114`
- Git commit at training start: `ca05c1d21dd373b1c5adc10054c624bceb58d687`
- Run directory: `logs/rsl_rl/l0_v2_tracking/2026-09-21_11-55-10_liedown_mimicobs114_10k`
- Motion: `src/assets/motions/l0_v2/l0_LieDown_2_tracking.npz`
- Motion SHA-256: `ad078970e1c652d1f4db5f7a8446f2a84f526d0c0d1d1847333613d27f61fe29`
- Motion frames / FPS / duration: `257 / 50 / 5.14 s`

## Actor观测

| Term | Dimension |
|---|---:|
| `command`（参考关节位置和速度） | 42 |
| `motion_anchor_ori_b` | 6 |
| `base_ang_vel` | 3 |
| `joint_pos` | 21 |
| `joint_vel` | 21 |
| `actions` | 21 |
| Total | 114 |

`motion_anchor_pos_b` 和 `base_lin_vel` 不提供给 Actor；Critic 训练时仍可使用特权仿真观测。

## 训练命令

```bash
python scripts/train.py L0_V2_mimic_wo_estimation \
  --motion-file=src/assets/motions/l0_v2/l0_LieDown_2_tracking.npz \
  --env.scene.num-envs=512 \
  --env.commands.motion.sampling-mode=adaptive \
  --agent.max-iterations=10000 \
  --agent.save-interval=250 \
  --agent.logger=tensorboard \
  --agent.run-name=liedown_mimicobs114_10k
```

## 对比Checkpoint

| Checkpoint | SHA-256 |
|---|---|
| `model_3000.pt` | `b69fee17224edb24df76db9d9f1cc0eb81c927c5813e50e89cf353f6c82d7611` |
| `model_5000.pt` | `849408196b995a19bb894bc6c12b873c2cf054d9d19273774c58a716289ff17f` |
| `model_9999.pt` | `c8b183ab53fee04b8645c4bbed24f9a23c8980976cd30ae089bb7a4e0f561465` |

## TensorBoard对比

下表使用每个checkpoint之前（含当前点）的 100 次迭代算术平均，避免用单个随机迭代点作结论。

| Metric | 3000 | 5000 | 9999 | 趋势 |
|---|---:|---:|---:|---|
| `Train/mean_reward` | 32.934 | 38.057 | 41.233 | 持续提高 |
| `Train/mean_episode_length` | 460.980 | 467.799 | 471.635 | 接近 500 上限 |
| `Policy/mean_std` | 0.405 | 0.366 | 0.353 | 探索逐渐减弱，未降为零 |
| `error_anchor_pos` | 0.233 | 0.194 | 0.197 | 5000 后基本持平 |
| `error_anchor_rot` | 0.302 | 0.244 | 0.241 | 持续改善 |
| `error_body_pos` | 0.057 | 0.049 | 0.044 | 持续改善 |
| `error_body_rot` | 0.520 | 0.398 | 0.312 | 持续改善 |
| `error_joint_pos` | 1.301 | 1.055 | 0.824 | 持续改善 |
| `error_joint_vel` | 10.196 | 8.968 | 7.795 | 持续改善 |
| `error_body_lin_vel` | 0.427 | 0.360 | 0.357 | 5000 后基本持平 |
| `error_body_ang_vel` | 3.319 | 2.768 | 2.448 | 持续改善 |

### 惩罚项

| Metric | 3000 | 5000 | 9999 | 趋势 |
|---|---:|---:|---:|---|
| `action_rate_l2` | -0.716 | -0.628 | -0.619 | 没有继续恶化 |
| `joint_limit` | -0.047 | -0.041 | -0.035 | 改善 |
| `self_collisions` | -0.034 | -0.024 | -0.035 | 小幅波动 |
| `penalty_com_to_foot_center_line_distance` | -0.129 | -0.134 | -0.144 | 随LieDown学习而变差，与动作目标存在冲突嫌疑 |

### Episode结束原因

这些值是日志中的触发计数均值，不是成功率。

| Metric | 3000 | 5000 | 9999 |
|---|---:|---:|---:|
| `time_out` | 1.472 | 1.509 | 1.467 |
| `anchor_pos` | 0.010 | 0.007 | 0.000 |
| `anchor_ori` | 0.153 | 0.111 | 0.108 |
| `ee_body_pos` | 0.115 | 0.076 | 0.063 |

失败termination总体减少，episode长度接近上限；仍需用确定性回放判断实际动作质量。

## 确定性回放观察

回放统一使用 `--no-terminations=True`，目的是完整观察偏差和后续恢复，不将其作为termination成功率测试。

| Checkpoint | 初始站立 | 下蹲节奏 | 倒下/触地 | 最终躺姿 | 抖动/滞后 | 与Ghost总体误差 |
|---|---|---|---|---|---|---|
| `model_3000.pt` | 待观察 | 待观察 | 待观察 | 待观察 | 待观察 | 待观察 |
| `model_5000.pt` | 待观察 | 待观察 | 待观察 | 待观察 | 待观察 | 待观察 |
| `model_9999.pt` | 待观察 | 待观察 | 待观察 | 待观察 | 待观察 | 待观察 |

## 初步数值结论

- 从 3000 到 9999，平均奖励和大多数跟踪误差持续改善。
- 9999 的 `error_anchor_pos` 和 `error_body_lin_vel` 相比 5000 没有明显继续改善，但其他姿态、关节和角速度误差更低。
- Action变化和关节限位惩罚没有恶化，暂时没有仅凭训练曲线调整 `action_rate_l2` 的依据。
- COM到双脚中心线惩罚随LieDown策略进步反而更负，符合该站立平衡约束与主动躺下动作冲突的判断。
- 下一实验优先只关闭COM中心线惩罚；是否使用短时 tolerant termination，应在完成三个checkpoint的视觉回放后决定。

## Model 9999 Sim2Sim（无随机化）

使用 `model_9999.pt` 导出 split ONNX，并在独立的 MuJoCo sim2sim 中完成整段轨迹录制。录制采用 `seed=0`，同时关闭初始化随机化和 sim2real 随机化；保留默认的 TN 电机限制和目标位置变化率限制。

```bash
python scripts/sim2sim_l0_v2.py \
  --policy-path=logs/rsl_rl/l0_v2_tracking/2026-09-21_11-55-10_liedown_mimicobs114_10k/sim2sim_model9999/policy.onnx \
  --motion-path=logs/rsl_rl/l0_v2_tracking/2026-09-21_11-55-10_liedown_mimicobs114_10k/sim2sim_model9999/motion.onnx \
  --video-path=logs/rsl_rl/l0_v2_tracking/2026-09-21_11-55-10_liedown_mimicobs114_10k/sim2sim_model9999/liedown_model9999_no_randomization.mp4 \
  --duration-s=5.14 \
  --record \
  --show-ghost \
  --no-init-randomization \
  --no-sim2real-randomization \
  --seed=0
```

输出文件：

| File | SHA-256 |
|---|---|
| `sim2sim_model9999/policy.onnx` | `6027122a3d465fcf9dd7575c8f68160be6509b14d255c03bcfc6fe83098fbc5e` |
| `sim2sim_model9999/motion.onnx` | `4f6af18b63b1caee93a4973d63bd8cae28db450cfb17292674b0b80676e438de` |
| `sim2sim_model9999/liedown_model9999_no_randomization.mp4` | `0b6d51012ed3df9f94b4f5368a49352fdd7d578e77a9034d7fa1f06572c00b0c` |

视频检查结果：H.264，`1280×720`，`50 FPS`，`257` 帧，时长 `5.14 s`。抽帧确认视频有效，包含实体机器人和参考 ghost，并完整呈现从站立到躺下的过程。实体与 ghost 的具体误差仍需播放视频后人工记录。
