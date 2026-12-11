# Quest／XRobo 输入与连续遥操作

本模块连接运动输入、共享目标生成层和机器人输出适配器。DH 采集入口从 XRobo 接收 Touch 控制器位姿、Grip 和 Trigger；手臂经过相对位姿映射、滤波、连续 IK 和可行性检查，夹爪由授权与开合门控生成目标。

## 1. 输入观测与控制契约

| 输入或状态 | 会话中的用途 | 实现 |
| --- | --- | --- |
| 控制器 6DoF 位姿 | 相对平移与转动 | [XRobo 输入适配](../quest_jaka_sim/xrobo_input.py) |
| 头部朝向 | 接管时锁存水平参考系 | [位姿映射](../quest_jaka_sim/precision_mapping.py) |
| Grip | 机械臂 Clutch 与夹爪授权 | [离合状态](../quest_jaka_sim/clutch.py) |
| Trigger | 双阈值开合意图 | [DH 输入门控](../../tools/dh_xrobo_trigger.py) |
| 来源序号与接收时间 | 连续性、新鲜度和接管代次检查 | [输入接收模块](../motion_input/)、[共享会话](../quest_jaka_sim/smooth_session.py) |

SDK 回调由独立接收进程接入，转换为共享运动观测。接收时间采用主机单调时钟，来源元数据与目标生成记录一起保留，供采集对齐与运行分析使用。

## 2. 相对运动与参考重建

Clutch 接管时记录输入参考 $T^W_{H_0}$、机器人 TCP 参考 $T^B_{E_0}$ 和头部水平朝向。当前输入形成局部相对运动：

$$
\Delta T=(T^W_{H_0})^{-1}T^W_H
=\begin{bmatrix}\Delta R&\Delta p\\0&1\end{bmatrix}.
$$

平移先进入锁存的水平坐标系，再按配置坐标基和分轴增益转换到机器人基坐标系；工具局部旋转按固定旋转对应关系与 TCP 参考复合。重新接管时重建参考，使操作者重新摆位后从当前机器人状态继续控制。

[坐标映射实现](../quest_jaka_sim/precision_mapping.py) · [precision_mapping.py](../quest_jaka_sim/precision_mapping.py)

## 3. One Euro：运动速度自适应滤波

速度估计先经过低通滤波，再调整信号滤波器的截止频率：

$$
f_c=f_{\min}+\beta\|\widehat{\dot p}_t\|,
\qquad
\alpha_t=\frac{1}{1+(2\pi f_c\Delta t)^{-1}},
\qquad
\hat p_t=(1-\alpha_t)\hat p_{t-1}+\alpha_t p_t.
$$

低速时抑制微小抖动，速度升高时提高响应。项目位置滤波使用速度向量的范数；姿态先统一四元数符号，按相对旋转估计角速度，再用最短路径 SLERP 更新。参考重建时同步重置滤波状态。

源码：[OneEuroVectorFilter 与 OneEuroQuaternionFilter](../quest_jaka_sim/se3.py) · 方法：[Casiez et al., CHI 2012](https://gery.casiez.net/1euro/)

## 4. 连续 IK 与已接受目标

滤波后的末端位姿进入连续 IK。求解沿当前或上一已接受关节解推进，结合关节限位、分支连续性和可行性检查，输出不可变的 `AcceptedArmTarget`。

| 目标字段 | 含义 |
| --- | --- |
| `joint_position_rad` | 已接受的六关节绝对目标 |
| `sequence_number`、输入／来源序号 | 目标与输入的对应关系 |
| `generated_monotonic_ns` | 目标生成的主机单调时间 |
| `reference_generation`、`clutch_generation` | 本次参考与接管代次 |
| `desired_tcp`、`filtered_tcp`、`diagnostics` | 映射目标、滤波目标与接受依据 |

仿真与物理输出适配器消费同一关节目标。原生设备层继续完成目标时效、反馈和发出命令的边界检查。

[目标契约](accepted_target.py) · [连续 IK](../jaka_driver_adapter/palm_target_ik.py) · [共享会话](../quest_jaka_sim/smooth_session.py)

## 5. Clutch、保持与夹爪联动

| 事件 | 状态处理 |
| --- | --- |
| 有效接管边沿 | 记录输入与机器人参考，进入跟随 |
| Grip 释放 | 保持当前控制状态，允许操作者重新摆位 |
| 追踪或输入过期 | 进入 HOLD，按运行时约定检查恢复与停止条件 |
| 恢复后重新接管 | 通过释放—按下建立新参考 |

本模块将控制器观测与接管状态交给 DH 目标生成入口；Trigger 开合门控、目标有效期和通信调度统一在[夹爪控制模块](../dh_gripper/README.md#1-grip授权与trigger迟滞)说明。

[离合状态](../quest_jaka_sim/clutch.py) · [Trigger、通信与反馈详解](../dh_gripper/README.md#控制流程)

## 6. 输出、时间轴与源码导航

目标经 IPC 到达原生工作进程，进入最新目标重采样与 EDG 关节执行。XRobo 输入、目标生成、30 Hz 数据采样和配置为 8 ms 的设备循环各自保留时间，记录来源年龄、实测关节与发出目标。

| 文件或目录 | 职责 |
| --- | --- |
| [input/](input/) | 输入控制契约 |
| [transforms/](transforms/)、[processing/](processing/) | 通用变换与处理接口 |
| [accepted_target.py](accepted_target.py) | 目标与控制状态表示 |
| [jaka/](jaka/) | JAKA 输出适配 |
| [runtime/](runtime/) | 进程通信与运行生命周期 |
| [wire.py](wire.py) | 目标与状态报文 |
| [原生执行模块](../../native/jaka_servo_worker/) | PWL 重采样、EDG、健康监控与 DH 交易 |

[Quest／XRobo 会话入口](../../tools/quest_jaka_xrobo_arm.py) · [完整调用链](../../docs/DH_SOURCE_MAP.md#quest-teleoperation) · [因果数据对齐](../../docs/DH_DATASET.md)
