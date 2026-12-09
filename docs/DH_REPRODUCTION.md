# DH 环境、构建与部署

以下命令从仓库根目录执行。控制与采集使用 Linux；JAKA、XRobo 和 RealSense 设备依赖由目标机器提供。

## 1. Python 与设备依赖

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev,realsense,dataset-collection]"
```

- JAKA SDK：安装到 `third_party/jaka_sdk/v2.2.7/linux/`，包含 C++ 头文件及当前架构的 `libjakaAPI.so`。SDK 按设备供应商协议取得。
- XRobo：先启动主机服务，配置 Quest 连接，再准备 `libPXREARobotSDK.so`。采集脚本中的默认 SDK 位置对应 Thor 的解包目录。
- RealSense：配置工作台和腕部两台相机的角色、序列号与采集参数。

目标机器的地址与相机配置位于 `configs/data_collection/xrobo_dh8_capture_verified.yaml`，底层映射配置位于 `configs/sim/quest_xrobo_dh8.yaml`。单次启动脚本中的机器人地址、EDG 回传地址、SDK 路径和库架构应与这两份配置一致。

## 2. 源码验证与原生构建

```bash
python tools/capture_state7_guard.py --offline
bash BUILD_STATE7_NATIVE.sh "$PWD"
cc -shared -fPIC -Wall -Wextra -Werror \
  edg-mode-compat/compat.c -ldl -o edg-mode-compat/compat.so
```

`tools/capture_state7_baseline.json` 固定本提交的源码快照。生成的二进制保存在本机构建目录，工作器的摘要与验证结果通过下述注册流程单独关联。

## 3. 注册当前检出的工作器

使用之后运行采集的同一用户执行：

```bash
python tools/register_dh_capture_worker.py \
  --root "$PWD" \
  --worker build/state7_native_cache/jaka_servo_worker
```

注册器先验证源码和工作器能力，实际运行五项 Linux fake-backend 健康测试，全部通过后才保存选择记录。测试覆盖当前命令追踪、健康查询阻塞隔离、健康快照过期停止、报警停止与 SDK 查询边界。

默认记录位于 `$HOME/.cache/embodied-hand-lab/health-repair-20261127-selected.json`。自定义位置可通过 `JAKA_CAPTURE_WORKER_SELECTION` 或 `--worker-selection` 指定；启动和注册应使用相同位置。

记录绑定工程绝对路径、源码清单摘要和已验证二进制摘要。更换检出目录或重新构建后，重新执行注册。启动端继续核对这组绑定关系。

## 4. 离线检查

```bash
embodied-lab sim smoke --config configs/sim/quest_xrobo_dh8.yaml
python -m pytest -c capture_state7_pytest.ini -q
python -m pytest -q tests/test_dh_gripper_tio.py tests/test_dh_xrobo_trigger.py
```

EDG 兼容层可独立使用 localhost 测试：

```bash
python edg-mode-compat/test_offline.py
```

## 5. 遥操作与采集

设备、SDK、网络、相机及工作器选择记录准备完成后：

```bash
PYTHON="$PWD/.venv/bin/python" bash scripts/collect_easy_ready.sh
```

`JAKA_DATA_ROOT` 设置原始 episode 输出根目录，`--output-root` 设置派生数据输出根目录。录制和结果确认方式见 [DH 项目说明](DH_PROJECT.md#遥操作与采集)。

控制器使用 `edg_servo_j`；状态与动作分别保留实测关节、已接受目标、DH 缓存查询和成功写入事件，字段约定见 [DH 数据契约](DH_DATASET.md)。

## 6. 训练与模型执行

ACT 训练、数据清单、图像预处理和 V4 执行配置见 [DH7 ACT](../experiments/act7/README.md)。训练集、基础网络缓存、策略检查点与容器镜像独立部署。

启动模型前确认检查点、归一化参数、相机顺序和七维状态／动作表示一致。V4 的目标来源时间、观测年龄、动作范围及夹爪启动确认沿设备输出链路继续检查。
