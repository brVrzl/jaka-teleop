# DH 遥操作、示范采集与策略执行

面向 JAKA Mini 2 机械臂与 DH PGE-50-26 平行夹爪的控制和机器人学习工程。通过 Quest／XRobo 输入生成机械臂与夹爪目标，同步采集工作台、腕部双 RGB 图像和七维状态／动作，支持数据校验、ACT 训练及模型闭环执行。

## 功能

- **遥操作**：控制器位姿与按键解析、相对 SE(3) 映射、One Euro 滤波、连续 IK 和 Clutch 参考重建。
- **机械臂控制**：消费统一的 `AcceptedArmTarget`，进行关节重采样，经 `edg_servo_j` 下发六轴绝对目标；原生控制、健康监控和 DH 通信分别调度。
- **夹爪控制**：Grip 授权、Trigger 迟滞门控、末端 RS485 寄存器读写，以及查询缓存和成功写入事件记录。
- **示范采集**：相机子进程、稳定图像快照、主机单调时间对齐、成功确认、数据检查和 HDF5 导出。
- **策略训练与执行**：双 RGB＋state7 条件下的 ACT 动作块预测，支持离线评估、绝对时间动作选择、时间融合及连续动作块交接。

## 目录与入口

沿用原工程的输入、控制、配置与测试结构，DH 功能分布如下。

| 路径 | 职责 |
| --- | --- |
| `src/motion_input/` | Quest／XRobo 接收、运动观测与来源时间 |
| `src/quest_jaka_sim/` | 共享会话、参考映射、滤波和连续目标生成 |
| `src/teleoperation/` | 接受目标、输出适配、IPC 与运行生命周期 |
| `native/jaka_servo_worker/` | 原生 EDG 执行、关节重采样、异步健康和 DH 交易 |
| `src/dh_gripper/` | DH 寄存器协议与 TIO 调试接口 |
| `src/episode_dataset/` | 图像发布、采集对齐、七维数据校验与导出 |
| `configs/data_collection/` | 设备、相机及采集运行配置 |
| `scripts/`、`tools/` | 采集、反馈准备、设备检查与数据处理入口 |
| `experiments/act7/` | DH7 ACT 训练、评估与部署实现 |
| `tests/capture_state7_adapter/` | 采集、数据语义及运行边界测试 |

完整调用关系见 [DH 源码导航](DH_SOURCE_MAP.md)。

## 环境与安装

控制与采集运行于 Linux。Python 基础依赖与可选依赖组定义在 [pyproject.toml](../pyproject.toml)；原生程序使用 C++17 和 CMake。设备环境提供 JAKA SDK、XRobo 主机服务及 SDK、RealSense SDK。ACT 训练环境使用配套的 PyTorch／torchvision、CUDA 和 LeRobot `0.6.2`。

以下命令均从仓库根目录执行：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev,realsense,dataset-collection]"
```

设备 SDK、网络、相机角色、原生工作器与训练路径的配置见 [安装与运行](DH_REPRODUCTION.md)。

## 离线验证

```bash
# 检查依赖和主机环境
embodied-lab doctor

# DH 模型的无窗口加载与仿真步进
embodied-lab sim smoke --config configs/sim/quest_xrobo_dh8.yaml

# 检查采集基线源码
python tools/capture_state7_guard.py --offline

# 验证采集、数据标签与因果对齐
python -m pytest -c capture_state7_pytest.ini -q
```

准备好当前架构对应的 JAKA SDK 后，可构建原生工作器：

```bash
bash BUILD_STATE7_NATIVE.sh "$PWD"
```

构建产物与采集启动器通过工作器选择记录关联。更换机器或工程目录后，需要更新对应的工程路径和构建记录。

## 遥操作与采集

运行配置为 [xrobo_dh8_capture_verified.yaml](../configs/data_collection/xrobo_dh8_capture_verified.yaml)。配置设备地址、Quest 输入、双相机和原生工作器后启动：

```bash
PYTHON="$PWD/.venv/bin/python" bash scripts/collect_easy_ready.sh
```

该入口按下列顺序组织一轮采集：

```text
collect_easy_ready.sh
  → collect_easy_ready.py
  → run_capture_easy_ready_once.sh
  → quest_jaka_collect_dh_easy_ready.py
  → quest_jaka_xrobo_arm.py
```

终端操作：回车开始一轮，`r` 开始录制，`s` 确认成功并保存，`f` 标记失败，`q` 退出。保存后先结束设备与相机会话，再执行数据检查和导出。

默认原始数据目录为 `$HOME/data/jaka_dh_episodes`，派生训练数据目录为 `$HOME/data/jaka_dh_derived`。原始数据根目录可通过 `JAKA_DATA_ROOT` 指定；派生目录可使用 `collect_easy_ready.sh --output-root /path/to/derived` 指定。

真机操作前完成设备状态、工作空间和急停检查；具体操作条件见 [真机操作说明](safety/REAL_HARDWARE_SAFETY.md)。

## 状态、动作与时间语义

每个训练样本由当前工作台图像、腕部图像、state7 和 action7 组成，沿 30 Hz 逻辑时间轴构建。

| 字段 | 数据来源 | 表示 |
| --- | --- | --- |
| `state[:6]` | 机械臂实测关节 | rad |
| `state[6]` | 经校验的 DH 控制器缓存位置 | 位置计数／1000 |
| `action[:6]` | 控制链路已接受的六轴目标 | rad |
| `action[6]` | 最近成功下发的 DH 位置目标 | 目标计数／1000 |
| `workspace`、`wrist` | 对应角色的源图像 | RGB |

夹爪归一化值 `0` 为闭合、`1` 为张开。样本选择采样时刻已经可用的记录，并检查来源年龄；DH 反馈时间表示控制器缓存查询完成时刻。实测状态、已接受目标和成功下发事件分别保留来源。

导出的 HDF5 提供 `observations/qpos`、`observations/images/workspace`、`observations/images/wrist` 和 `action`。字段、质检与导出约定见 [DH 数据集说明](DH_DATASET.md)。

## ACT 训练与评估

DH7 训练读取工作台／腕部双 RGB 和七维状态，预测 `60 × 7` 动作块。加载器在单个 episode 内构造动作窗口，尾部附 padding mask；状态与动作归一化统计仅来自训练集。

在已配置 PyTorch、LeRobot `0.6.2` 和 CUDA 的训练环境中：

```bash
JAKA_DATASET_ROOT=/path/to/dh_dataset \
python experiments/act7/train_act7_clean58.py \
  --steps 100000 --batch-size 16 --output outputs/act7/run_001
```

数据目录需提供 `dataset.json`、`splits.json`、`normalization_train_only.json`，清单中的 HDF5 路径应指向目标机器上的训练文件。

| 环节 | 入口 |
| --- | --- |
| DH7 训练 | [train_act7.py](../experiments/act7/train_act7.py)、[train_act7_clean58.py](../experiments/act7/train_act7_clean58.py) |
| 容器启动 | [start_clean58_train.sh](../experiments/act7/start_clean58_train.sh) |
| 离线评估 | [eval_act7.py](../experiments/act7/eval_act7.py)、[run_eval_act7.sh](../experiments/act7/run_eval_act7.sh) |
| 模型执行 | [run_trial.sh](../experiments/act7/dh-act7-temporal-v4-20261204/run_trial.sh) |

容器启动、评估和模型执行脚本集中定义了镜像、数据、检查点与设备工程路径；部署到目标机器时按 [运行配置](DH_REPRODUCTION.md) 设置。

## 模型部署

观测端复制双 RGB 并组装 state7，以来源时间发布最新快照；模型进程完成预处理、ACT 推理和动作反归一化，输出完整动作块。执行器将各预测步映射到绝对动作 tick，再选择当前时刻的候选。

`temporal` 模式融合指向同一时刻的有效预测；`chunk_commit` 连续消费活动计划，再平滑交接到新计划。关节目标由原生 EDG 链路执行，夹爪动作经有效域投影和开合解码进入 DH 通信路径。预测跨度、模型查询、30 Hz 动作消费和 8 ms 配置关节周期分别管理。

准备阶段以实测关节建立保持目标，并确认夹爪张开反馈后进入模型动作消费。执行过程记录预测来源、所用 horizon、观测年龄、实际命令及反馈。

部署参数与实现见 [DH7 ACT 实验说明](../experiments/act7/README.md)。

## 文档

- [安装与运行](DH_REPRODUCTION.md)
- [DH 工程接入](DH_SOURCE_MAP.md)
- [系统架构](../src/teleoperation/)
- [源码调用关系](DH_SOURCE_MAP.md)
- [数据格式与对齐](DH_DATASET.md)
- [遥操作输入与目标生成](../src/teleoperation/)
- [机械臂原生执行](../native/jaka_servo_worker/)
- [夹爪协议与反馈](../src/dh_gripper/)
