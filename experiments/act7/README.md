# DH7 ACT：训练、评估与部署

本目录使用工作台／腕部双 RGB 和七维状态预测未来 60 步绝对动作。前六维为机械臂关节，单位 rad；第七维为 DH 开合量，0 闭合、1 张开。

## 数据与环境

训练数据目录包含 `dataset.json`、`splits.json`、`normalization_train_only.json`、`summary.json` 及 HDF5 文件。清单内的 `hdf5` 路径必须指向目标机器可访问的文件；训练／验证按 episode 隔离，归一化统计仅来自训练集。

训练环境使用 LeRobot 0.6.2、PyTorch／torchvision、h5py 和 NVIDIA GPU。启动脚本沿用已验证的容器 `jaka-lerobot-dev:snapshot-before-raw-mount`，核对固定镜像摘要和 ResNet18 权重摘要。目标机器应导入该镜像，或提供准备好的同版本环境与显式镜像摘要。

| 环境变量 | 默认值／用途 |
| --- | --- |
| `JAKA_PROJECT_ROOT` | 当前检出根目录 |
| `PYTHON` | 主机解释器，默认 `python3` |
| `ACT7_BASE` | `outputs/act7`，保存训练结果与部署记录 |
| `JAKA_DATASET_ROOT` | clean58 默认 `data/dh7_clean58`；首轮默认 `data/act7_first` |
| `ACT7_DATA_MOUNT_ROOT` | 只读数据挂载根，默认数据集目录；HDF5 链接指向其他目录时配置共同数据根 |
| `ACT7_RUNTIME_DEPS` | 默认 `$ACT7_BASE/runtime_deps`，原训练容器的补充 Python 依赖 |
| `ACT7_TORCH_HOME` | 默认 `$ACT7_BASE/torch_home`，包含 `hub/checkpoints/resnet18-f37072fd.pth` |
| `ACT7_IMAGE` | 上述容器镜像名 |
| `ACT7_IMAGE_SHA256` | 显式替换经过准备的镜像时设置；镜像摘要核对始终执行 |

目录与环境在启动前设置；不会将原始数据、检查点或缓存写入 Git。

## clean58 训练

clean58 包含 58 段、48 条训练／10 条验证轨迹。默认 batch16、100,000 更新步、学习率 `1e-5`，采用 ImageNet ResNet18、CVAE 与 KL 权重 10。

```bash
export JAKA_DATASET_ROOT=/absolute/path/to/dh7_clean58
export ACT7_BASE=/absolute/path/to/act7_runs
export PYTHON=/absolute/path/to/python
bash experiments/act7/start_clean58_train.sh
```

`train_act7_clean58.py` 可在同等依赖的 GPU 环境直接运行：

```bash
JAKA_DATASET_ROOT=/absolute/path/to/dh7_clean58 \
python experiments/act7/train_act7_clean58.py \
  --steps 100000 --batch-size 16 --output /absolute/path/to/new_run
```

首轮训练由 `start_act7_train.sh`／`train_act7.py` 提供，沿用相同七维加载与模型契约，数据目录通过 `JAKA_DATASET_ROOT` 指定。

## 离线评估

`eval_act7.py` 在验证集窗口上计算动作误差，默认评估首轮 `run_20261128_042324_17099` 的 60k／100k。模型目录和步骤可配置：

```bash
export JAKA_DATASET_ROOT=/absolute/path/to/dh7_clean58
export ACT7_EVAL_RUN=clean58_run_20261130_042515_28143
export ACT7_EVAL_STEPS=50000
bash experiments/act7/run_eval_act7.sh
```

`ACT7_EVAL_RUN` 相对 `ACT7_BASE` 定位；输入数据和归一化必须与对应训练记录一致。输出包含各预测跨度的关节／夹爪 MAE 和逐 episode 记录。

## V4 模型部署

`dh-act7-temporal-v4-20261204/` 包含观测复制、独立 GPU 推理、绝对时间动作选择、重叠融合和 DH 解码。`temporal` 对齐同一控制 tick 的候选；`chunk_commit` 连续消费动作块并平滑交接。模型观测年龄、动作范围、启动张开确认及原生时序边界保持在执行链路中。

```bash
# 仅生成本目录采集适配文件，不连接设备
python experiments/act7/dh-act7-temporal-v4-20261204/prepare_deployment.py

# 目标机器已完成设备配置、worker 构建与注册后，由现场操作者运行
bash experiments/act7/dh-act7-temporal-v4-20261204/run_trial.sh second
```

`first` 默认选择首轮 step60000，`second` 默认选择 clean58 step50000。用 `ACT7_TRAIN_RUN`、`ACT7_CHECKPOINT_STEP` 覆盖训练目录及步骤；检查点路径为 `$ACT7_BASE/$ACT7_TRAIN_RUN/step_$ACT7_CHECKPOINT_STEP/policy`，同级保留训练归一化参数。

部署默认 60 秒，需现场确认后启动；准备阶段主动张开空夹爪。`ACT7_TRIAL_DURATION_SEC`、`ACT7_TEMPORAL_PROFILE=standard|short1s`、`ACT7_EXECUTION_MODE=temporal|chunk_commit` 控制已实现的执行选项。原生 worker 与设备接入依赖见[DH 项目说明](../../docs/DH_PROJECT.md)。

## 离线策略检查

```bash
cd experiments/act7/dh-act7-temporal-v4-20261204
python test_temporal_policy.py
python test_profiles.py
python test_chunk_policy.py
python test_dh_act_boundary.py
```

这些测试不连接设备；其中 Unix 数据报测试需 Linux。原生 fake backend 检查还需要目标机器构建的 worker 与注册元数据。
