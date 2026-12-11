# 源码导航：输入、控制、数据与策略执行

DH 工程以遥操作、设备输出、数据记录和策略执行组织源码。在线控制跨越输入接收、共享控制会话、进程通信和原生工作线程；本页按实际调用关系展开。

## 统一启动链路


启动入口：[采集脚本](../scripts/collect_easy_ready.sh) → [会话循环](../tools/collect_easy_ready.py) → [单次启动器](../scripts/run_capture_easy_ready_once.sh) → [录制协调器](../tools/quest_jaka_collect_dh_easy_ready.py) → [XRobo遥操作入口](../tools/quest_jaka_xrobo_arm.py)。

<a id="dh-gripper"></a>

## DH夹爪：在线门控、总线通信与反馈

在线遥操作由Python侧生成授权夹爪目标，通过Unix数据报交给原生会话所有者，再由异步DH线程完成总线写入和反馈查询。

| 层次 | 源码 | 职责 |
|---|---|---|
| 遥操作接入 | [quest_jaka_xrobo_arm.py](../tools/quest_jaka_xrobo_arm.py) | 在共享机械臂会话中接入DH工作器 |
| 输入门控与IPC | [dh_xrobo_trigger.py](../tools/dh_xrobo_trigger.py) | 检查Grip、Trigger和输入状态，发送带有效期的目标 |
| Trigger状态逻辑 | [quest_gripper.py](../third_party/dh_gripper/quest_gripper.py) | Trigger门控、复位与开合意图 |
| 原生通信所有者 | [main.cpp：DH接口与报文](../native/jaka_servo_worker/main.cpp#L2177) | 查询反馈缓存，准备夹爪并发送Modbus寄存器写入 |
| DH异步线程 | [main.cpp：AsyncDhOutput](../native/jaka_servo_worker/main.cpp#L2487) | 接收IPC目标，在机械臂控制会话内处理DH通信 |
| 采集前反馈准备 | [dh_feedback_refresh.cpp](../tools/dh_feedback_refresh.cpp) | 刷新初始化、夹持状态与位置输入信号 |
| 状态进入数据集 | [dh_state.py](../src/episode_dataset/dh_state.py) | 检查缓存查询状态、位置范围和因果时间关系 |
| 独立调试接口 | [dh_gripper模块](../src/dh_gripper/) | `protocol.py`定义协议；`tio.py`适配SDK；`cli.py`提供独立调试入口 |

接口与时序说明：[DH控制与反馈](../src/dh_gripper/)。

<a id="quest-teleoperation"></a>

## Quest与XRobo：运动输入到关节目标

| 层次 | 源码 | 职责 |
|---|---|---|
| 在线入口 | [quest_jaka_xrobo_arm.py](../tools/quest_jaka_xrobo_arm.py) | 连接XRobo输入、共享控制会话和DH控制 |
| 接收进程隔离 | [xrobo_process.py](../src/motion_input/xrobo_process.py) | SDK接收子进程、有界IPC和回调时间保留 |
| SDK回调接收 | [xrobo_native.py](../src/motion_input/xrobo_native.py) | 注册原生输入回调并记录事件 |
| 输入适配 | [xrobo_input.py](../src/quest_jaka_sim/xrobo_input.py) | 解析头部／控制器位姿、Grip和Trigger |
| 共享控制会话 | [smooth_session.py](../src/quest_jaka_sim/smooth_session.py) | 接管状态、映射、IK与接受目标生成 |
| 位姿映射 | [precision_mapping.py](../src/quest_jaka_sim/precision_mapping.py) | 参考位姿锁存、相对运动及坐标基转换 |
| One Euro滤波 | [se3.py](../src/quest_jaka_sim/se3.py) | 位置／四元数自适应滤波 |
| 连续IK | [palm_target_ik.py](../src/jaka_driver_adapter/palm_target_ik.py) | 关节约束与连续求解 |
| Clutch与参考重建 | [clutch.py](../src/quest_jaka_sim/clutch.py) | 接管、释放与恢复状态 |
| 真机会话包装 | [quest_jaka_hardware.py](../tools/quest_jaka_hardware.py) | 设备运行配置、进程管理、控制与记录组织 |

输入接入说明：[Quest／Unity／XRobo](../src/teleoperation/)。Quest客户端及XRobo主机服务通过外部设备环境接入。

<a id="jaka-control"></a>

## JAKA机械臂：接受目标到原生 EDG 关节伺服

| 层次 | 源码 | 职责 |
|---|---|---|
| 接受目标表示 | [accepted_target.py](../src/teleoperation/accepted_target.py) | 关节目标、源序号、参考代次与时间戳 |
| JAKA输出适配 | [quest_adapter.py](../src/teleoperation/jaka/quest_adapter.py) | 将接受目标交给原生输出链路 |
| 原生进程生命周期 | [arm_only.py](../src/teleoperation/runtime/arm_only.py) | 原生工作器管理、运行状态与停止流程 |
| 进程间目标与状态 | [wire.py](../src/teleoperation/wire.py) | 目标发布和状态报文 |
| 原生控制与监控 | [main.cpp](../native/jaka_servo_worker/main.cpp) | EDG 关节伺服、异步健康监控、DH通信与运行指标 |
| 关节目标重采样 | [joint_servo_resampler.hpp](../native/jaka_servo_worker/joint_servo_resampler.hpp) | 上游目标到原生周期的连续衔接 |
| 构建入口 | [BUILD_STATE7_NATIVE.sh](../BUILD_STATE7_NATIVE.sh) | 构建采集链路使用的原生工作器 |

控制时序说明：[JAKA原生控制](../native/jaka_servo_worker/)。

## 双相机、数据对齐与导出

| 环节 | 源码 |
|---|---|
| 录制协调 | [quest_jaka_collect_dh_easy_ready.py](../tools/quest_jaka_collect_dh_easy_ready.py) |
| 相机子进程与共享内存 | [process_runtime.py](../src/episode_dataset/process_runtime.py) |
| RealSense适配 | [realsense_adapter.py](../src/vision_interface/realsense_adapter.py) |
| 因果样本与DH数据构建 | [dh_collection.py](../src/episode_dataset/dh_collection.py) |
| 样本检查 | [dh_validation.py](../src/episode_dataset/dh_validation.py)与[validation.py](../src/episode_dataset/validation.py) |
| 会话导出 | [prepare_dh_session.py](../tools/prepare_dh_session.py) |

字段定义与保存格式：[双视角数据集](DH_DATASET.md)。

## ACT训练与模型执行

| 环节 | 源码 |
|---|---|
| 两轮训练 | [train_act7.py](../experiments/act7/train_act7.py)与[train_act7_clean58.py](../experiments/act7/train_act7_clean58.py) |
| 离线评估 | [eval_act7.py](../experiments/act7/eval_act7.py) |
| V4运行入口 | [run_trial.sh](../experiments/act7/dh-act7-temporal-v4-20261204/run_trial.sh) |
| 模型观测与推理 | [shadow_tap.py](../experiments/act7/dh-act7-temporal-v4-20261204/shadow_tap.py)与[shadow_model.py](../experiments/act7/dh-act7-temporal-v4-20261204/shadow_model.py) |
| 模型控制执行 | [act_dh_physical_rollout.py](../experiments/act7/dh-act7-temporal-v4-20261204/act_dh_physical_rollout.py) |
| 绝对时间融合 | [temporal_policy.py](../experiments/act7/dh-act7-temporal-v4-20261204/temporal_policy.py)与[act_temporal_executor.py](../experiments/act7/dh-act7-temporal-v4-20261204/act_temporal_executor.py) |
| 连续chunk消费 | [chunk_policy.py](../experiments/act7/dh-act7-temporal-v4-20261204/chunk_policy.py) |
| DH动作与启动边界 | [dh_act_boundary.py](../experiments/act7/dh-act7-temporal-v4-20261204/dh_act_boundary.py) |

[ACT实验索引](../experiments/act7/README.md) · [部署配置](DH_REPRODUCTION.md)。

## 运行环境与路径

运行脚本沿用Thor的工程目录、训练目录与原生工作器选择记录。JAKA SDK、XRobo服务与SDK、RealSense运行库通过目标机器环境提供，安装和路径约定见[安装与运行](DH_REPRODUCTION.md)。
