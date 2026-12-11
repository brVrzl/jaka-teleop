# JAKA–DH：EDG 关节执行与异步反馈

本目录将上游已接受的六关节绝对目标转换为 EDG 周期指令。控制循环负责关节反馈、重采样和 `edg_servo_j` 下发；健康监控与 DH 总线交易在各自线程运行，按来源时间向记录端提供状态。

## 1. 从目标生成到设备执行

| 阶段 | 输入与输出 | 实现 |
| --- | --- | --- |
| 目标生成 | Quest 相对位姿经滤波、连续 IK 与可行性检查，形成 `AcceptedArmTarget` | [共享会话](../../src/quest_jaka_sim/smooth_session.py) |
| 目标传输 | 六关节 rad、序号、接收／处理／发送时刻；控制状态由心跳携带 | [输出适配](../../src/teleoperation/jaka/)、[报文](../../src/teleoperation/wire.py) |
| 周期执行 | 接收最新目标，重采样并发送 EDG 指令 | [main.cpp](main.cpp)、[重采样器](joint_servo_resampler.hpp) |
| 末端执行器 | 带有效期的 DH 目标、下发结果与查询缓存 | `AsyncDhOutput`，见[夹爪控制](../../src/dh_gripper/) |

原生关节执行消费统一的目标契约。人手参考映射和 IK 属于上游目标生成层；ACT 执行器也通过六关节目标接入设备边界。时间字段与序号随目标进入原生端，用于关联预测、实际下发和实测关节。

## 2. EDG 接口与周期

SDK 后端依次完成连接、状态核对、`edg_init`、`servo_move_enable`，再从 `edg_get_stat` 读取关节反馈。`RealBackend::command` 调用：

```cpp
robot_.edg_servo_j(&value, ABS, servo_step_num);
```

目标是六关节绝对位置，单位为 rad。配置周期为：

$$
\Delta t=n\times8\;\mathrm{ms},\qquad f=\frac{1}{\Delta t}.
$$

`servo_step_num=1` 对应 8 ms、125 Hz。模型数据的 30 Hz、模型查询节奏和原生发送周期分别管理；运行表现由实际循环、SDK 耗时和截止期统计描述。

[JAKA 官方 EDG 关节空间伺服接口](https://www.jaka.com/docs/legacy172/guide/1.7.2/SDK/Cpp.html) · [项目运行配置](../../configs/data_collection/xrobo_dh8_capture_verified.yaml)

## 3. 最新目标与分段线性重采样


`JointServoResampler` 使用最新目标构造当前线段。设上一个实际发出位置为 $q_s$，新目标为 $q_d$，相邻已接受目标的来源时间差为 $D$。普通目标更新的线段从上一已提交的伺服时刻 $t_s$ 开始：

$$
\alpha(t)=\min\!\left(1,\max\!\left(0,\frac{t-t_s}{D}\right)\right),
\qquad q_{\mathrm{pwl}}(t)=q_s+\alpha(t)(q_d-q_s).
$$

首个目标和从 HOLD 恢复的目标使用一个原生周期建立线段。运行中被新目标抢占时，起点取已发出位置，随后推进到新目标。`from_sequence`、`to_sequence`、来源时间、插值比例与端点状态随重采样点保留。

循环沿绝对截止期网格推进；恢复迟到时重新安排后续截止期，避免连续补发过期历史点。

源码：[目标接受与替换](joint_servo_resampler.hpp#L164) · [线段求值与提交](joint_servo_resampler.hpp#L225) · [OutputMotionDiagnostics](main.cpp)

## 4. 输出连续性与过渡整形

令相邻命令时刻的实际间隔为 $\Delta t_k=t_k^{\mathrm{cmd}}-t_{k-1}^{\mathrm{cmd}}$。输出边界基于该间隔计算差分速度、加速度与 jerk：

$$
v_k=\frac{q_k-q_{k-1}}{\Delta t_k},\qquad
a_k=\frac{v_k-v_{k-1}}{\Delta t_k},\qquad
j_k=\frac{a_k-a_{k-1}}{\Delta t_k}.
$$

PWL 点可先经过 `TrackingLeadGovernor` 的实测领先量约束，形成候选关节点。启用加速度过渡恢复时，`OutputMotionDiagnostics` 对候选点构造临界阻尼反馈，并在速度、加速度、jerk 与制动余量共同给出的可行区间中选取加速度。对每个关节：

$$
a_k^*=\omega^2(q_{\mathrm{candidate},k}-q_{k-1})-2\omega v_{k-1},
\qquad\omega=\frac{J}{A},\quad d=J\Delta t_k.
$$

$$
b_- =d-\sqrt{d^2+2J\max(0,V+v_{k-1})},
\qquad b_+ =-d+\sqrt{d^2+2J\max(0,V-v_{k-1})},
$$

$$
L=\max\!\left(-A,a_{k-1}-d,\frac{-V-v_{k-1}}{\Delta t_k},b_-\right),
\qquad
U=\min\!\left(A,a_{k-1}+d,\frac{V-v_{k-1}}{\Delta t_k},b_+\right),
$$

$$
a_k=\mathrm{clip}(a_k^*,L,U),\qquad
v_k=v_{k-1}+a_k\Delta t_k,\qquad
q_k=q_{k-1}+v_k\Delta t_k.
$$

$V$、$A$、$J$ 是实现中保留数值余量后的每关节速度、加速度与 jerk 目标。制动项 $b_-$、$b_+$ 在速度接近边界时，为受限 jerk 下的加速度回落留出余量；若 $L>U$，当前步没有可行解并进入异常处理。最终关节位置及运动学边界在 SDK 下发前再次核对，记录保留原始提议点与过渡状态。

源码：[OutputMotionDiagnostics::transition_limited_point、velocity_braking_required 与输出分支](main.cpp)

## 5. 控制、健康监控与 DH 交易

| 执行路径 | 主要工作 | 提供给其他路径的状态 |
| --- | --- | --- |
| 原生控制循环 | 接收目标、读取 EDG 关节、重采样、核对输出、发送命令 | 实测关节、发出点、周期与跟踪统计 |
| `AsyncControllerHealthMonitor` | 按配置查询错误、碰撞、急停及使能状态 | 查询完成时间、健康快照、查询耗时 |
| `AsyncDhOutput` | 消费最新 DH 目标、限频写入、查询末端输入缓存 | 成功下发目标、初始化／位置／夹持状态与时间 |
| 记录与系统观测 | 保存周期记录和系统快照 | 会话指标与来源记录 |

控制循环消费最近的健康快照，并检查其年龄：

$$
\mathrm{age}_{\mathrm{health},k}=t_k-\tau_{\mathrm{query\_complete}},
\qquad\mathrm{age}_{\mathrm{health},k}\le T_{\mathrm{max}}.
$$

查询结果、报警和完成时间一起形成快照；过期、查询失败或控制器故障进入既定停止路径。健康查询耗时表示后台交易耗时，控制循环耗时则来自循环起止记录。

DH 交易快照交给记录端；位置缓存、查询时间与 `state7`／`action7` 的定义集中在[夹爪反馈与数据语义](../../src/dh_gripper/README.md#4-反馈与state7action7)说明。

## 6. HOLD、时效与运行记录

Clutch 释放、输入过期和主动停止分别通过目标状态与时效处理。目标年龄、生产者心跳、实测反馈、控制器健康和运动边界在相应执行层检查；停止后沿清理路径退出 EDG 和 SDK 会话。

| 指标 | 含义 |
| --- | --- |
| `requested_period_ns`、`loop_rate_hz` | 配置周期与实际循环速率 |
| `accepted_target_rate_hz` | 有效 IPC 报文接收频率，含心跳／保持／停止报文 |
| `resampler_preemptions`、`resampler_endpoint_points` | 线段抢占与到达端点次数 |
| `controller_health_*` | 后台查询、快照年龄与报警状态 |
| SDK 调用耗时、`missed_deadlines`、`hard_timing_misses` | 交易与截止期统计 |
| 来源序号、实测关节与发出关节 | 目标消费和设备跟踪对应关系 |

## 7. 源码、构建与运行入口

| 文件 | 职责 |
| --- | --- |
| [main.cpp](main.cpp) | EDG 后端、控制循环、异步健康与 DH 线程、状态机和指标 |
| [joint_servo_resampler.hpp](joint_servo_resampler.hpp) | 最新目标、PWL 重采样与过渡整形 |
| `OutputMotionDiagnostics`（[main.cpp](main.cpp)） | 发出命令的差分运动学统计 |
| [resampler_c_api.cpp](resampler_c_api.cpp)、[resampler_c_api.h](resampler_c_api.h) | 重采样器 C 接口 |
| [CMakeLists.txt](CMakeLists.txt) | Linux 原生构建配置 |

[BUILD_STATE7_NATIVE.sh](../../BUILD_STATE7_NATIVE.sh) 提供源码构建入口。采集启动脚本通过选择标记读取对应 worker 路径、摘要和项目关联，再传给运行时；源码目录与被选中的编译产物由这组元数据关联。

[采集启动入口](../../scripts/run_capture_easy_ready_once.sh) · [共享运行时](../../src/teleoperation/runtime/) · [设备与构建说明](../../docs/DH_REPRODUCTION.md) · [完整调用链](../../docs/DH_SOURCE_MAP.md#jaka-control)
