# L0 V5 Robot Description

Luvbot L0 V5 人形机器人的模型与电机配置资源，提供 URDF、MuJoCo XML、三维网格及 Python 执行器配置，用于机器人可视化、运动学分析和仿真控制。

机器人包含 21 个旋转关节：头颈 3 个、双臂各 3 个、双腿各 6 个。模型总质量约为 17.033 kg，长度、角度、质量和转矩分别使用 m、rad、kg 和 N·m。URDF/XML 数值保留小数点后最多 8 位，不补尾随零。

## 模型版本

| 版本 | URDF | MuJoCo XML | 躯干碰撞体 |
| --- | --- | --- | --- |
| 基础版 | [l0.urdf](urdf/l0.urdf) | [l0.xml](mjcf/l0.xml) | `base_link.STL` 网格 |
| 自动回充版 | [l0_auto_charge.urdf](urdf/l0_auto_charge.urdf) | [l0_auto_charge.xml](mjcf/l0_auto_charge.xml) | 8 个球体和 12 个盒体 |

两个版本共用网格、关节参数、质量属性及电机配置，区别在于 `base_link` 的碰撞几何。URDF 包含浮动基座连接，MuJoCo 模型的基座初始高度为 0.4575 m。

## 目录

| 路径 | 内容 |
| --- | --- |
| `urdf/` | 两个版本的 URDF 模型 |
| `mjcf/` | 两个版本的 MuJoCo 模型及场景 |
| `meshes/` | 共用的 STL 网格 |
| `TN_curve/` | 电机 T-N 曲线参考图片 |
| `l0_constants.py` | 电机规格、关节映射和 T-N 数据 |
| `l0.py` | 机器人及执行器配置 |
| `motor_tn.py` | T-N 曲线校验与插值 |
| `tn_actuator.py` | 带 T-N 限幅的电机执行器 |
| `urdf_spawn.py` | URDF 加载辅助逻辑 |
| `articulation_graph.py` | 关节系统 CUDA 图辅助逻辑 |
| `tools/` | 参数同步、模型检查和曲线绘图工具 |
| `reports/` | 检查报告及曲线对比图 |

## 雷达坐标系

`lidar_link` 通过固定关节 `lidar_joint` 连接到 `base_link`。相对位姿为：

```xml
<origin xyz="0.06065573 0 -0.00309846"
        rpy="0.00542551 0.00038247 0.00171642" />
```

雷达坐标系的横向位置设为 `y = 0`，保留安装姿态。MuJoCo 使用等价四元数表示旋转。

XML 中提供可视化标记：黄色球表示原点，红、绿、蓝轴分别表示 +X、+Y、+Z。球半径为 8 mm，坐标轴长度为 8 cm，归属 Site group 0。这些标记不增加质量，也不参与碰撞。

## 电机配置

| 电机型号 | 对应关节 | 最大转矩（N·m） | 最大转速（rpm） | 输出轴 armature（kg·m²） |
| --- | --- | ---: | ---: | ---: |
| PA35-10-8 | 肩 pitch、肩 roll、肘 roll | 2.4 | 570 | 0.0005568 |
| RS06 | 髋 pitch、膝 | 36 | 480 | 0.012 |
| 4310-10-40 | 髋 roll、踝 pitch | 24.5 | 82 | 0.02176 |
| 4310-10-20.25 | 髋 yaw | 12.37 | 150 | 0.00345 |
| PJ2S-48XX22A | 颈 yaw/pitch/roll、踝 roll | 22 | 160 | 0.0078 |

左右同名关节使用相同电机。规格和映射定义在 `l0_constants.py` 的 `MOTOR_SPECS` 与 `JOINT_MOTORS` 中。

`armature` 为输出轴等效惯量，不再乘以减速比平方。该参数写入 MuJoCo joint 和 Python actuator；标准 URDF 没有对应字段。MuJoCo 使用完整惯量张量分解得到的主惯量和主轴姿态。

MuJoCo 电机设置转矩限幅，速度上限保存在 `velocity_limit_<joint_name>` 数值元数据中，由控制器读取和执行。最大转矩与最大转速是独立上限，不代表可在同一工作点同时达到。

### T-N 曲线

`motor_tn.py` 对 `TN_curve/` 图片提取的近似数据进行分段线性插值，内部转速单位为 rad/s。低速缺失区间水平延伸至零转速，曲线末端垂直降至零；达到截止转速后，可用转矩为零。实际转矩同时受电机最大转矩限制。

- 4310-10-40：0～55 rpm 保持 24.5 N·m，之后进入下降段。
- RS06：曲线约在 430 rpm 截止，规格转速上限为 480 rpm。
- PJ2S-48XX22A：曲线约在 150 rpm 截止，规格转速上限为 160 rpm。
- PA35-10-8：参考曲线低速段约为 3 N·m，实际转矩上限为 2.4 N·m。

曲线数据来自图片近似读点，采用正负转速、转矩对称的幅值限幅模型，不包含四象限再生制动特性。

## 碰撞配置

手臂使用球形碰撞体，头颈和腿部使用模型中定义的网格碰撞体；左右 `ankle_roll_link` 例外，按 L0 V2 的布局各使用 4 个胶囊碰撞体（半径 0.008 m、圆柱段长度 0.020 m），前掌和后跟各 2 个。`neck_yaw_link` 和左右 `hip_pitch_link` 不设置碰撞体。

MJCF 直接使用胶囊；URDF 使用等尺寸圆柱，并由 `l0.py` 中的 `replace_cylinders_with_capsules=True` 在训练模型导入时转换成胶囊。基础版和自动回充版模型保持相同的脚底碰撞布局。

MuJoCo 开启自碰撞，通过父子过滤和显式排除配置屏蔽相邻连杆碰撞，并额外排除同侧 `knee_link` 与 `ankle_roll_link`。XML 共包含 13 对显式碰撞排除。

URDF 不直接表达按连杆对设置的碰撞排除，其他仿真器需要单独配置。MuJoCo 网格碰撞使用凸几何，凹槽等细节与原始 STL 表面可能不同。

## 使用与检查

MuJoCo 模型可以直接通过 Python 加载：

```python
import mujoco
import mujoco.viewer

model = mujoco.MjModel.from_xml_path("mjcf/l0.xml")
data = mujoco.MjData(model)
mujoco.viewer.launch(model, data)
```

模型转换检查依赖 NumPy、SciPy 和 MuJoCo：

```bash
python tools/check_conversion.py --output reports/conversion_check.json
python tools/check_conversion.py --urdf urdf/l0_auto_charge.urdf --xml mjcf/l0_auto_charge.xml --output reports/auto_charge_conversion_check.json
python tools/check_symmetry.py
```

检查涵盖质量、质心、惯量、关节变换与限位、固定坐标系、几何资源、碰撞过滤、正向运动学及短时仿真。左右质量属性存在微小差异，对称性工具会报告这些差异。

修改电机规格或 URDF 质量属性后，可同步已有 XML 的动力学参数：

```bash
python tools/sync_mjcf_dynamics.py
python tools/sync_mjcf_dynamics.py --urdf urdf/l0_auto_charge.urdf --xml mjcf/l0_auto_charge.xml
```

同步工具更新惯量、电机上限、armature 和速度元数据，不重建几何或关节结构。

电机检查和曲线绘图还需要 PyTorch；绘图需要 Matplotlib 和 Pillow：

```bash
python tools/check_motor_config.py
python tools/plot_tn_comparison.py
```

曲线对比图输出至 `reports/tn_comparison/`。

Python 机器人配置用于配套的 Isaac Lab / Legged Lab 环境。默认 `L0_CFG` 为兼容原 L0 V2 WBC 位置策略，沿用其手臂和颈部 PD 增益，但仍使用 V5 的质量惯量、关节限制、armature、effort/velocity 和 TN 曲线。需要回退到 V5 原始前馈力矩行为时使用 `L0_ZERO_UPPER_PD_CFG`；该回退仅将手臂和颈部 PD 置零，不切回 V2 动力学。`tools/check_actuator_runtime.py` 依赖配套的 `legged_lab/l0_command_delay.py`，用于执行器普通路径与 CUDA 图路径的隔离对照检查。

模型一致性及短时运行检查不等同于控制稳定性、全关节范围碰撞验收或完整 Isaac Lab/PhysX 集成验证。
