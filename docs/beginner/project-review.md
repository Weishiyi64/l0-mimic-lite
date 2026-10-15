# L0 Mimic Lite 项目工作流与文件定位

本项目训练 L0 V2 机器人动作跟踪策略。当前已有本地 BVH/NPZ 和基础 PT，主线是：选择动作 Task，结合基础 checkpoint 准备兼容的微调配置，训练，再比较训练环境和独立 MuJoCo 中的表现。通常无需重新训练 Stage 1，也无需先做 PACE/STAR。

## 阅读入口

本次工作流定位以根目录 [README](../../README.md) 为文档依据，以实际 [scripts](../../projects/mimic-lite/scripts/) 和 [cfg](../../projects/mimic-lite/cfg/) 的接口为准。仓库运行规则见根目录 [AGENTS.md](../../AGENTS.md)。未将旧的专题说明或 `scripts/stage25/README.md` 当作流程依据。

先读[脚本说明](scripts-guide.md)、[完整参数参考](cli-reference.md)和[动作任务映射](action-tasks.md)，再按[ACT-0002 微调流程](pretrained-finetune.md)执行。命令中的路径均从仓库根目录解释；Hydra 启动后可能切换工作目录，因此数据和 checkpoint 使用绝对路径。当前代码、资产依赖与验证边界见[交付核验](delivery-check.md)。

## 当前文件位置

以下是 2026 年 10 月 12 日的本机文件快照，不是干净克隆附带的文件清单；数据可由使用者更新，当前验证范围见文末：

| 项目 | 位置与用途 |
| --- | --- |
| 当前仓库 | `/home/luvbot/SC/l0_mimic-lite` |
| 根目录 scripts | 当前不存在 `scripts/`，不能执行 `python scripts/train.py` |
| 实际入口 | `projects/mimic-lite/scripts/`，含训练、转换、评测和部署入口 |
| 当前仓库数据 | `dataset/ACT-*/` 中有 6 个编号、7 对 BVH/NPZ |
| 训练数据描述 | 每个动作目录补充 `manifest.json`，直接引用目录内已有 NPZ |
| 基础模型推理文件 | `checkpoints/base_o47xcbco/checkpoint_10000.onnx` 及同名 `.yaml` |
| 训练权重 | `checkpoints/base_o47xcbco/checkpoint_10000.pt` 已补充；本次未执行加载，内部配置兼容性由准备阶段核对 |
| conda 环境 | `active_adaption`；本次不运行环境自检，实际执行前按工作流核对 Python 和依赖 |

后续使用当前仓库的 dataset 和 checkpoints，不再依赖同级备份目录。保留已有 BVH/NPZ/PT；配置、日志、模型和视频放到 `projects/mimic-lite/experiments/<日期>_<动作编号>_finetune/`。

已看到的动作包括 `L0_hello1`、`L0_hello2`、`L0_RespectHolle`、`L0_BowHolle`、`L0_standup_fromsquatting`、`L0_jump_holle` 和 `L0_holle_excited`。先选择一个短动作，例如 `L0_hello1`，完成端到端检查，再扩展到其他动作。跳跃应单独验证参考接触和飞行阶段，不能只凭总奖励判断效果。

## 文件与阶段的关系

```mermaid
flowchart TD
    A[机器人骨架 BVH] --> B[convert_l0_bvh_to_npz.py]
    B --> C[单动作 50 fps NPZ]
    C --> E[dataset/ACT 编号目录和 manifest.json]
    T[tracking-act 编号 l0 任务 YAML] --> F
    P[基础模型 PT 含 cfg 和 policy] --> F[prepare_l0_motion_finetune.py 生成兼容 YAML]
    E --> F
    F --> G[train.py]
    G --> H[PT 和训练日志]
    H --> I[TensorBoard]
    H --> J[play.py 视频和 eval.py 指标]
    J --> K[play.py 导出策略 ONNX 和 YAML]
    C --> L[export_motion_to_onnx.py]
    K --> M[prepare_monolithic_deploy.sh]
    L --> M
    M --> N[sim2sim.sh 视频和参考影子]
```

`.bvh` 是动作；`.npz` 是数组形式的参考轨迹；`manifest.json` 描述训练数据集；`.pt` 保存训练模型和配置；策略 `.onnx` 执行推理；motion `.onnx` 提供参考轨迹；同名 `.yaml` 保存导出接口信息。策略和动作都可能叫 ONNX，但作用不同。

| 阶段 | 任务语义 | 当前需求是否需要 |
| --- | --- | --- |
| Stage 1 | `tracking-base-l0`，下肢跟踪动作，上肢和颈部跟踪平滑随机目标 | 没有基础模型时才考虑从头训练 |
| PPO-ROA 内部阶段 | teacher/student 的 train、adapt、finetune | 仅在基础模型是 PPO-ROA 时处理对应结构；它与项目 Stage 1/2/3 不同 |
| Stage 2 | `tracking-pace-star-l0`，依赖动作分层数据的 PACE/STAR | 单动作微调无需先做；换数据后不能沿用旧分层 JSON |
| Stage 2.5 | 下肢参考固定，上肢每次 episode 按概率选 motion 或随机目标 | 不适合要求复现原动作下肢运动的任务 |
| 全身动作微调 | 明确设置 `use_motion_upper_body=true`，上肢也读指定动作 | 本次主要流程；使用独立 YAML，不改变 Stage 1 默认任务 |
| 历史 Stage 3 | 完整配方还要求参考接触标签，包含飞行采样和分相位终止 | 无标签的新 BVH 不能直接套用 |

## 必须核对的接口

标准 PPO actor 使用 `policy[399] + command[240] → action[21]`。21 个关节按名称映射；浮动基座不属于 21 维动作。控制周期 0.02 秒，物理步长 0.005 秒。动作是带缩放的关节位置偏移，不是绝对角度，也不是力矩。

`checkpoint_path` 只选择权重，不会自动切换网络、任务和观测配置。因此微调任务必须从实际 `.pt` 的 `cfg` 起步。导出 YAML 不能完整替代训练配置；ONNX 也不能转换成能继续 PPO 训练的原始 checkpoint。

切换到全身参考是本次微调的明确语义变化：原来的上肢随机目标改为动作记录的目标。观测顺序、关节顺序、PD、action scale、时序和 normalization 不应顺带改变。单动作微调可能损失其他动作能力；若需要保留基础模型的广泛能力，应同时评测原训练动作，并另行设计混合数据训练。

## 当前验证范围

动作 Task 的 Hydra 覆盖已修正，并改用独立的空 motion 配置；环境的通用 `local_dataset.yaml` 保留原样。后续已运行单动作微调、批次训练和多次 GPU smoke，具体实验与结果见[微调记录](pretrained-finetune.md)和[训练控制记录](early-stopping-and-selection.md#11-允许回撤继续训练以明确条件退出)。2026-10-15 的最新早停修改已通过 CPU 回归及 16 环境、2 次更新的 GPU 检查；完整重训和实际运动质量尚不能由短检查证明。已提交的脚本、Task 和配方不包含本机 dataset、checkpoint 或实验录像。

实际执行时先完成 CPU 配置检查和准备，随后完成 16 环境、2 次更新的 smoke，检查有限 checkpoint，再做正式训练、前后评测及独立 sim2sim。代码与文档提交到私人维护仓库；本机数据和实验产物继续单独保留。并行转换 dataset 时，不应同时在训练/评测中读取正在覆盖的同一动作文件；使用独立转换输出目录，完成后再切换输入。
