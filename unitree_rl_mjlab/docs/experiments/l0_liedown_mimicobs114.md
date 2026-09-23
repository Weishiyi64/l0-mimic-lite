# L0 V2 LieDown 114D Mimic Observation

## 目标

使用 L0_V2_mimic_wo_estimation 和114维Actor观测跟踪站立到躺下轨迹。

## 参考轨迹

- motion: src/assets/motions/l0_v2/l0_LieDown_2_tracking.npz
- frames: 257
- fps: 50
- duration: 5.14 s

## Actor观测

- command: 42
- motion_anchor_ori_b: 6
- base_ang_vel: 3
- joint_pos: 21
- joint_vel: 21
- last_action: 21
- total: 114

## 训练参数

- task: L0_V2_mimic_wo_estimation
- num_envs: 512
- sampling_mode: adaptive
- max_iterations: 10000
- save_interval: 250
- run_name: liedown_mimicobs114_10k

## 训练观察

| Iteration | Mean reward | Episode length | Action std | 备注 |
|---:|---:|---:|---:|---|
| 1000 | | | | |
| 3000 | | | | |
| 5000 | | | | |
| 7500 | | | | |
| 9999 | | | | |