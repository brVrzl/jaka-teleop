# DH 平行夹爪：开合控制、异步通信与反馈

DH PGE-50-26-O-S-M1 通过 JAKA 末端 RS485 接收位置目标。遥操作将 Grip／Trigger 转换为开合意图，ACT 将动作第 7 维转换为同一目标；原生会话统一完成授权、有效期检查、总线写入和反馈缓存查询。

本目录维护 PGE 寄存器契约与独立 TIO 调试接口。在线采集和模型执行使用 [AsyncDhOutput](../../native/jaka_servo_worker/main.cpp)，与机械臂共用 SDK 会话，DH 交易在独立线程运行。

## 控制流程

| 阶段 | 输入与输出 | 实现 |
| --- | --- | --- |
| 遥操作意图 | XRobo 右控制器 Grip／Trigger → 授权开合目标 | [dh_xrobo_trigger.py](../../tools/dh_xrobo_trigger.py)、[TriggerGate](../../third_party/dh_gripper/quest_gripper.py) |
| 策略动作 | ACT 第 7 维 → 有效域投影 → 开合解码 | [dh_act_boundary.py](../../experiments/act7/dh-act7-temporal-v4-20261204/dh_act_boundary.py) |
| 最新目标传输 | 原始位置目标与截止时间 → Unix 数据报 | 同一原生会话的 DH 目标通道 |
| 异步设备交易 | 授权、时效与限频 → JAKA TIO／RS485 | [AsyncDhOutput 与 RealBackend](../../native/jaka_servo_worker/main.cpp) |
| 记录与训练接口 | 位置缓存、成功下发目标及来源时间 → state7／action7 | [dh_state.py](../episode_dataset/dh_state.py)、[dh_collection.py](../episode_dataset/dh_collection.py) |

### 1. Grip授权与Trigger迟滞

`_DhTriggerWorker` 检查 XRobo 输入新鲜度、控制器会话代次和机械臂 Clutch。输入失效、会话变化、辅助键停止或机械臂未接管时，清除夹爪门控。进入夹爪控制时，需要 Grip 达到接管阈值，并先观察到 Trigger 已释放。

| 条件 | 门控处理 |
| --- | --- |
| 输入有效、机械臂已接管，Grip ≥ 0.8 且 Trigger ≤ 0.2 | 建立本次夹爪控制，初始意图为张开 |
| Grip ≤ 0.2、机械臂退出接管或输入失效 | 清除门控，撤销待执行开合请求 |
| 控制有效且 Trigger ≥ 0.8 | 请求闭合 |
| 控制有效且 Trigger ≤ 0.2 | 请求张开 |
| Trigger 位于中间区间 | 保留上一开合意图 |


令 Trigger 输入为 $r_t$，闭合状态为 $c_t\in\{0,1\}$，原始位置目标为 $g_t$：

$$
c_t=\begin{cases}
1,&r_t\ge0.8\\
0,&r_t\le0.2\\
c_{t-1},&0.2<r_t<0.8
\end{cases},
\qquad g_t=1000(1-c_t).
$$

因此 `g=0` 表示闭合，`g=1000` 表示张开。目标报文采用小端 `uint64 expiry_ns + int64 position`；`position=-1` 是主机通道的撤销标记，不写入设备位置寄存器。撤销授权停止产生新的开合写入，已交给夹爪的设备目标由夹爪继续处理。

遥操作目标的截止时间由输入来源时间生成：

$$
t_{\mathrm{expiry}}=t_{\mathrm{input\ receive}}+T_{\mathrm{stale}}.
$$

来源时间随意图进入原生端，避免在传输后为旧输入重新赋予有效期。

实现：[输入授权与报文](../../tools/dh_xrobo_trigger.py) · [双阈值状态](../../third_party/dh_gripper/quest_gripper.py) · [机械臂接管](../teleoperation/)

### 2. 同会话异步通信

#### 寄存器与数值方向

PGE 控制接口使用单寄存器写功能码 `0x06`。位置命令采用 0～1000 的设备计数；速度与力使用各自的百分比参数范围。

| 寄存器 | 含义 | 本模块接受的数值 |
| --- | --- | --- |
| `0x0100` | 初始化 | 1；独立初始化操作 |
| `0x0101` | 力参数 | 20～100 |
| `0x0103` | 位置目标 | 0～1000，0 闭合、1000 张开 |
| `0x0104` | 速度参数 | 1～100 |
| `0x0200` | 初始化反馈 | 0～2，1 为就绪 |
| `0x0201` | 夹持状态 | 0～3 |
| `0x0202` | 位置反馈 | 0～1000 |

位置计数除以 1000 后进入归一化状态／动作域；毫米开口和牛顿力值不由这组计数直接推算。当前在线启动逻辑核对通道 1、从站 1、115200 波特率和 8N1 配置，检查初始化缓存，再写入力参数 20、速度参数 50。

`write_command` 产生 6 字节二进制负载，JAKA TIO 层追加 CRC。例如，向从站 1 请求张开的位置负载为：

```text
01 06 01 03 03 E8
│  │  └─┬─┘ └─┬─┘
│  │   0x0103   1000
│  单寄存器写
从站地址
```

上面是二进制负载的十六进制表示。编码器以大端排列寄存器地址与寄存器值，发送接口接收实际字节数组。

实现：[寄存器与帧编码](protocol.py) · [TIO 访问](tio.py) · [在线 prepare_dh／write_dh_register](../../native/jaka_servo_worker/main.cpp)

#### 最新请求、时效与总线节拍

`AsyncDhOutput` 每轮最多读取 32 个数据报，保留最新合法请求。发生开合变化时，只有授权有效、目标尚未到期且达到下一写入时刻，才进入总线交易。写入后端在取得 SDK 互斥锁后再次核对授权与时效。

$$
\mathrm{can\_write}=
\mathrm{authorized}\ \land\ g\in\{0,1000\}\ \land\ g\ne g_{\mathrm{last}}
\ \land\ t\ge t_{\mathrm{next\ write}}
\ \land\ 0\le t_{\mathrm{expiry}}-t\le250\;\mathrm{ms}.
$$

| 交易 | 下一次安排时刻 | 记录 |
| --- | --- | --- |
| 变化的位置目标成功写入 | 写入完成 + 300 ms | 目标、SDK 结果、写入起止时间 |
| 已开启的控制器缓存查询 | 查询完成 + 50 ms | 初始化、夹持状态、位置、SDK 结果与查询起止时间 |

上述间隔从交易完成时刻计算，实际间隔还包含 SDK 交易及线程调度耗时。写入失败进入异步错误状态；相同目标不会不断重复写入。版本化原子快照将完整的最近写入与反馈结果交给控制记录端。

EDG 关节执行与 DH 总线交易分别调度，机械臂控制线程消费关节目标，夹爪线程处理设备交易。

实现：[AsyncDhOutput 的请求选择与快照](../../native/jaka_servo_worker/main.cpp) · [EDG 与异步反馈架构](../../native/jaka_servo_worker/)

### 3. ACT输出到夹爪命令

ACT 回归输出的第 7 维与示范动作方向一致，0 表示闭合、1 表示张开。执行边界保存原始值，投影到有效域，再解码为总线目标：

$$
\bar a_6=\min(1,\max(0,\hat a_6)),
\qquad
g=\begin{cases}
1000,&\bar a_6\ge0.5\\
0,&\bar a_6<0.5.
\end{cases}
$$

这里采用从 0 开始的数组下标，第 7 维为 `action[6]`。模型原始回归值、投影值与最终 0／1000 目标分别记录，便于沿预测、解码和下发路径核对。

模型目标的截止时间仍绑定观测来源：

$$
t_{\mathrm{expiry}}=t_{\mathrm{observation}}+250\;\mathrm{ms}.
$$

#### 启动张开确认

启动先用实测关节建立机械臂保持目标，再通过同一 DH 通道请求张开。`OpenStartGate` 从更新的模型观测中累计三次不同且近期的缓存查询结果，满足后进入正常模型动作消费。

| 检查 | 条件 |
| --- | --- |
| 张开位置 | `0.95 ≤ state[6] ≤ 1.0` |
| 时间顺序 | 请求张开 ≤ 查询完成 ≤ 观测来源 ≤ 当前时刻 |
| 观测与查询年龄 | 当前观测年龄 ≤ 250 ms，观测来源与查询完成间隔 ≤ 100 ms |
| 连续确认 | 三次不同的查询完成时间；查询间隔过大或位置回落会重新累计 |
| 完整观测 | state7 有限、来源标记与模型动作边界有效 |

这里累计的是不同主机查询的缓存结果。设备采样时间未由 SDK 提供，查询完成时间与设备采样时间分别表述。

实现：[投影、开合解码与 OpenStartGate](../../experiments/act7/dh-act7-temporal-v4-20261204/dh_act_boundary.py) · [模型执行会话](../../experiments/act7/dh-act7-temporal-v4-20261204/act_dh_physical_rollout.py)

### 4. 反馈与state7/action7

反馈通过 `get_rs485_signal_info` 读取控制器缓存。原生端按通道、类型和寄存器地址匹配初始化、夹持状态与位置；数据层继续核对 SDK 成功、初始化就绪、位置范围、查询先后关系及查询年龄。

对于采样时刻 $t_i$，缓存查询起止时刻为 $\tau_s,\tau_e$，默认时间条件为：

$$
0<\tau_s\le\tau_e\le t_i,
\qquad t_i-\tau_e\le100\;\mathrm{ms}.
$$

六轴实测关节与夹爪位置构成 state7，已接受手臂目标与成功写入的夹爪目标构成 action7：

$$
s_i=\begin{bmatrix}q_i^{\mathrm{measured}}\\p_i^{\mathrm{cache}}/1000\end{bmatrix}
\in\mathbb R^7,
\qquad
a_i=\begin{bmatrix}q_i^{\mathrm{accepted}}\\g_i^{\mathrm{written}}/1000\end{bmatrix}
\in\mathbb R^7.
$$

| 数据 | 来源与时间含义 |
| --- | --- |
| `state[6]` | 通过查询校验的位置缓存／1000，时间为控制器查询完成 |
| `action[6]` | 最近成功下发的设备目标／1000，保留写入完成时间 |
| 模型／遥操作请求 | 进入设备交易前的目标与来源时间，随运行记录保存 |
| 双视角引用 | 工作台／腕部源帧及各自来源时间 |

30 Hz 样本选择当前时刻已经可用的记录，并保留各数据源年龄。state7 使用缓存位置测量，action7 使用成功下发目标；SDK 的成功下发结果与设备完成运动状态沿记录分别核对。

实现：[缓存校验与 measured_state7](../episode_dataset/dh_state.py) · [因果采样与训练导出](../episode_dataset/dh_collection.py) · [双视角数据格式](../../docs/DH_DATASET.md)

## 独立调试接口与源码导航

`JakaTio` 以独立 SDK 连接和进程间总线所有权锁组织调试。CLI 的 `status`、`initialize`、`position`、`speed`、`force` 分别对应缓存查看和有界寄存器操作；其写入间隔为 250 ms，与在线 `AsyncDhOutput` 的 300 ms 写入节拍分别实现。

| 文件或目录 | 职责 |
| --- | --- |
| [protocol.py](protocol.py) | 寄存器数值域、二进制帧与反馈结构 |
| [tio.py](tio.py) | 独立调试连接、配置核对、总线所有权及读写 |
| [cli.py](cli.py) | 离线命令计划、缓存查看及显式设备操作入口 |
| [dh_xrobo_trigger.py](../../tools/dh_xrobo_trigger.py) | 在线输入授权、会话代次、目标有效期 |
| [原生工作进程](../../native/jaka_servo_worker/) | EDG 执行、DH 异步交易和统一记录 |
| [ACT 动作边界](../../experiments/act7/dh-act7-temporal-v4-20261204/dh_act_boundary.py) | 回归投影、离散解码、启动确认与时效 |
| [数据模块](../episode_dataset/) | 缓存语义、state7／action7 与视频对齐 |

[输入、映射与接管](../teleoperation/) · [设备接入说明](../../docs/DH_PROJECT.md#环境与安装) · [完整源码调用链](../../docs/DH_SOURCE_MAP.md#dh-gripper)
