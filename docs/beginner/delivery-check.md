# 代码与文档交付核验

本页记录 2026-10-15 对私人维护仓库 `NewYeYeah/l0-mimic-lite-maintenance`、`delvel-sc` 分支的核验范围。文档交付要求是：能找到支持的入口、知道参数与默认行为、识别所需外部资产，并区分流程运行成功和动作质量验收。最终代码版本以 `git log -1` 为准。

随后发布到 `luvbotics/l0_mimic-lite` 的 `devel-sc` 分支，包含原有提交历史及新增 BVH 兼容修复：允许 `ROOT base`，兼容明确的左肘拼写别名，保留规范输出顺序并拒绝别名歧义。该新增部分通过 9 项 BVH CPU 回归，帮助输出和说明已同步；没有重跑完整训练或 sim2sim，因为未修改训练环境、策略或部署接口。

## 阅读与运行入口

| 需求 | 文档 |
| --- | --- |
| 安装与整体流程 | [根 README](../../README.md)、[Conda](本地conda环境构建文档.md)、[Docker](docker环境构建文档.md) |
| 找脚本、了解用途与产物 | [脚本指南](scripts-guide.md) |
| 查看完整 CLI 参数及默认值 | [命令行参考](cli-reference.md)，含实际帮助输出和 Hydra 配置查询方法 |
| BVH→NPZ、单动作微调、验证与部署 | [完整微调流程](pretrained-finetune.md)、[动作 Task 映射](action-tasks.md) |
| 早停、择优和 ACT0002 两份配方 | [训练控制指南](early-stopping-and-selection.md) |
| 七任务批量运行、结果复用与失败恢复 | [批量工作流](batch-training-validation.md) |
| Emotion 两批逐动作微调、配置与启动指令 | [Emotion 微调](emotion-batch-finetune.md) |

CLI 参数以各入口的解析器为准；Hydra 配置以 `projects/mimic-lite/cfg/` 为准。新增接口同时维护说明与 `--help`，修改默认值时核对完整参数参考。历史 Stage 2.5 脚本有固定路径与设备，只按其专题说明使用，不作为通用交付入口。

## 随 Git 交付与外部依赖

随 Git 交付源码、机器人模型、Task/算法/训练配方、CSV 配方、CPU 测试和文档。两份 ACT0002 自适应配方继承已提交的 `cfg/recipes/l0_act0002_recovery_source.yaml`；该文件保留历史实际任务与网络配置，只把本机仓库路径改为 `L0_REPO_ROOT`，注释记录原配置 SHA256。无需历史实验的 `cfg.yaml` 即可解析。

以下目录由 `.gitignore` 排除，需要另行提供或在本机生成：

| 内容 | 要求 |
| --- | --- |
| `dataset/` | BVH/NPZ 与 manifest；对应 Task 选择的文件必须存在，50 Hz、规范关节映射与字段必须符合转换/准备检查 |
| `checkpoints/` | 兼容的可信 PT；默认 base 为 `base_o47xcbco/checkpoint_10000.pt`。单动作包装入口可用 `--base-pt` 覆盖，Hydra 配方用 `checkpoint_path=...` |
| `projects/mimic-lite/experiments/` | 日志、控制历史、TensorBoard、录像、评测报告与实际 checkpoint；复现具体历史结论时需要一并提供这些记录 |
| latest 续训的源 PT | 默认引用恢复批次 ACT0002 的 `train/checkpoint_latest.pt`；保留链接及其真实文件，或显式改为已复制的兼容 PT |

仓库不自动下载上述资产。新机器需设置自己的 `L0_REPO_ROOT`、输出路径和 Conda 路径。`dataset/` 可独立维护；转换到新目录后再交给训练，避免训练读取正在覆盖的同一文件。此次核验未修改 dataset，GPU smoke 使用独立输入快照。

## 已核对的行为

- 单次和批量验证支持 `--checkpoint latest|best|last`；不传保持原行为。显式 best/last 缺失时失败，不静默回退；单次 `--checkpoint` 与显式 `--tuned-pt` 互斥。
- 通用训练控制默认关闭；`stop_on_target` 和 `stop_on_score_regression` 默认 true。两份 ACT0002 配方显式关闭这两类停止，保留平台期、异常终止、非有限/错误保护及预算限制。择优与平台期分别判断，但共用一次评测。
- base 配方预算 5000、平台资格从 2000 起；latest 配方预算 3500、资格从 1200 起，均使用 12 次评测 patience。专用历史七任务 CSV 是另一份配方，保留其原始达标/回撤停止设置。
- `early_stop` 的成熟条件、best/last/latest 的用途、resume 与 transfer 的区别、修改配置后重建控制基线的行为已写入训练控制指南。
- 部署打包器的 PD、零默认角和 50/500 Hz 字段来自代码固定值；action scale 来自导出 YAML。文档已修正“PD 自动从 YAML 复制”的错误描述。原生 399+240 与部署 560 维接口分别说明。

## 核验方法与边界

本次运行了 21 个 argparse/Bash 帮助入口和 7 个 Hydra 帮助入口；命令行参考覆盖主线 13 个 argparse 脚本的 108 个显式参数声明。位置参数部署 shell 在 `--help` 调用下打印 usage 并退出 2，这是现有实现，文档已明确。检查了项目脚本的 Python/Bash 语法、文档相对链接和 Git 空白错误。

CPU 回归包括 92 项 unittest 和 17 项批量验证模拟测试，全部通过。覆盖训练控制、PPO 自适应 LR、干净目录中的配方解析、checkpoint 来源与模型选择、GPU 准入、ONNX 配置及 BVH 转换。测试使用临时夹具，不运行用户的 dataset 转换。可复查的命令：

```bash
export PYTHONPATH="$PWD/projects/mimic-lite:$PWD${PYTHONPATH:+:$PYTHONPATH}"
for pattern in test_adaptive_recipes.py test_training_control.py \
  test_pace_star_training.py test_pretrained_workflows.py \
  test_validate_checkpoint_selection.py test_validate_gpu_preflight.py \
  test_validate_native_onnx.py test_l0_bvh_conversion.py test_monolithic_policy_config.py; do
  python -m unittest discover -s projects/mimic-lite/tests -p "$pattern" -v || break
done
python projects/mimic-lite/scripts/test_validate_all.py
git diff --check
```

本机明细保留在 `projects/mimic-lite/experiments/20261015_delivery_check/records/`，包括帮助、CPU、配置等价性和 GPU smoke 记录。可移植配方合成后的训练值与上一版实际配方一致；GPU smoke 使用 16 环境、2 次更新、W&B disabled，并保留独立评测与有限 checkpoint 检查。具体结果见同目录 `verification.json`。

本次交付核验不启动完整 3500/5000 次训练，不重新构建 Docker，也不重跑整套导出、sim2sim 或实机测试；没有修改策略部署接口。短 smoke 与文档一致性不能证明长期收敛或每个动作满足实机质量要求。已有历史运行结果与本次代码核验分开记录。

## Emotion 批次增量核验

新增两批互补分组入口和继承当前从 base 配方的配置；每个动作独立 transfer，5000 次预算，关闭 target/评分回撤停止，保留平台期与异常保护。批量验证接受 `tracking-emotion-*`，原 ACT 行为不变。新增 8 项 CPU 回归、43 项训练控制回归、17 项批量验证模拟通过；40 份已有 NPZ 的配置和单动作评测清单通过检查，两批各一个 16 环境 × 2 次更新 smoke 均保存有限模型，完整动作评测完成率 100%、异常终止率 0。完整参数、代表动作结果与复查命令见 [Emotion 文档](emotion-batch-finetune.md)。

初始输入和记录保存于 `projects/mimic-lite/experiments/20261015_emotions_delivery_check/`。按后续最新要求，今天将 4 个转换失败动作写入两份配方的 `batch.exclude_motions`，其余动作仍严格检查；新批次为 `20261015_emotions_primary_ready`（22 个）和 `20261015_emotions_remaining_ready`（18 个）。旧的不完整检查清单保留、不用于启动；未修改 dataset。未做本轮 4096 环境容量测试、完整预算训练或部署验收。
