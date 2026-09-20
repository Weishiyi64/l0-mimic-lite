# 独立 Stage3 重心奖励优化实验

用户授权：从相同修正 Stage2 开始，先优化重心奖励，再根据结果决定是否调整接触时序和高动态采样。本轮不修改脚高、接触或其他 stage 设置。

初始化：k16190jj/checkpoint_10000.pt；SHA256 b85469dba25d4fe66489f4dbda547d284fa18fb2a8ec3a67e3b30ca6423a7dca。

三支新实验，每支500轮、4096环境、seed42，保存250/500：

| 分支 | 权重 | 变化 |
|---|---:|---|
| com05 | 0.5 | 仅降低原重心奖励权重及其调度值 |
| matched | 2.0 | 原奖励只增加实际/参考支撑侧一致的门控 |
| refaware | 2.0 | 与 matched 相同的支撑侧门控；只惩罚超出参考支撑区距离再加1cm容差的额外偏离 |

参考兼容核：exp(-max(d_actual-d_reference-0.01,0)^2/0.08^2)，仅参考单支撑时激活，实际单支撑侧须与参考匹配。实际和参考各自使用参考指定支撑侧的足底多边形；参考CoM通过全21关节FK及每环境采样质量/局部惯性重心计算。该奖励不直接约束偏离方向，仍依赖其他跟踪奖励；相对CoM指标检查其效果。

matched 为必要的机制控制：matched 对比原 com2 隔离支撑侧门控；refaware 对比 matched 隔离参考容许距离。com05 对比原 com2 隔离权重影响。已有 com0 作为取消重心项对照。

脚高双向惩罚权重4，接触权重2保持原样；PACE/STAR关闭，归一化冻结，45个Blender全身动作。优化器及1000轮熵调度保持上一轮设置，仅在500轮停止。

新奖励仅通过本目录 train_entry.py 在 aa.init 后注册，仓库、原配置和源权重均以只读挂载；不修改源仓库 feet.py。GPU6/7需空闲检查。其他GPU已有作业不操作。

测试：135个参考姿态对照MuJoCo FK；奖励参考匹配、超出参考、错误支撑侧、参考在支撑区内等边界；每支16环境2轮短训练，检查有限值、参数更新、初始状态与源一致、归一化冻结。全部通过才生成 allow_training 并启动正式队列。

排队：GPU6 com05→评估250/500→matched→评估250/500；GPU7 refaware→评估250/500。每次启动重新检查GPU空闲。

评估：每个checkpoint对45动作各5次，所有分支使用同一标准评估配置。完成后与历史com2/com0比较，检查参考/配置/采样质量一致性。只输出相对指标和平均；高动态专项为huanhu、huanhu_high、kick_ball，单支撑项仅适用于其中kick_ball，其他项覆盖三动作。排除全局root等绝对位置误差。

运行记录：records/*smoke_verification.json、records/*train_verification.json、records/*_exit.txt、records/orchestrator_exit.txt；结果：comparison_relative.json、grouped_averages.json、average_report.md。源文件隔离复核：records/isolation_final.json。
