# DH clean58 π0.5／OpenPI LoRA

本目录维护 DH 七维任务的数据转换、OpenPI 观测／动作适配、归一化、微调和留出轨迹评估入口。上游固定为 `Physical-Intelligence/openpi` 的 `15a9616a00943ada6c20a0f158e3adb39df2ccac`，训练入口调用上游实现。

## 数据与模型接口

任务文本为 `Pick up the potato and place it in the box.`，数据采用 clean58 的 48 条训练／10 条验证轨迹。输入是工作台／腕部 RGB 与 state7；动作是六轴关节绝对目标与 DH 开合量。OpenPI 标准变换将状态／动作补齐到 32 维，输出取回前七维。

| 项目 | 配置 |
| --- | --- |
| 基础模型 | `pi05_base` |
| 视觉槽位 | workspace → `base_0_rgb`，wrist → `left_wrist_0_rgb` |
| 第三视觉槽位 | 零占位，`image_mask=false` |
| 动作窗口 | 16 步绝对 action7 |
| LoRA | `gemma_2b_lora`、`gemma_300m_lora` |
| 训练配置 | batch4、20,000 更新步、峰值学习率 `1e-5` |
| 保存配置 | 每 1,000 步保存，按 10,000 步间隔保留 |

`config.json` 管理上述配置。`source_dataset` 默认解析为仓库 `data/dh7_clean58`；用 `JAKA_DATASET_ROOT` 指定外部数据目录。目录包含 `dataset.json`、`splits.json` 和可读取的 HDF5，清单路径需适配目标机器。原始 HDF5 只读，派生 LeRobot 视图输出到本目录 `lerobot_home/`。

## 文件与环境

| 文件 | 职责 |
| --- | --- |
| `export_clean58.py` | 导出固定划分的 LeRobot v2 数据视图，核对帧数、图像尺寸和视频 |
| `openpi_dh_config.py` | `DhInputs`／`DhOutputs`、模型维度与 LoRA 训练配置 |
| `runner.py` | 训练集归一化、加载器检查、检查点保存恢复、正式训练与离线评估 |
| `thor_compat.py` | 原 Thor 环境的 Flax／Orbax／JAX 兼容适配 |

这些源码来自已使用的 Thor JAX 环境：Python 3.11、JAX 0.10.2、Flax 0.12.2，并依赖固定 OpenPI、LeRobot、h5py、PyArrow、OpenCV 和带 libx264 的 FFmpeg。`thor_compat.py` 保留对应运行时的兼容实现。目标机器应安装匹配的环境，再执行加载和保存恢复检查。

基础参数应放在本目录 `weights/params/`，并准备固定 OpenPI 使用的 tokenizer／资源缓存。数据、基础权重、检查点与运行缓存单独管理，不提交 Git。

## 操作顺序

以下命令在已安装对应 OpenPI 和训练依赖的 Linux GPU 环境执行：

```bash
cd training/pi05_dh
export JAKA_DATASET_ROOT=/absolute/path/to/dh7_clean58

# 生成训练／验证视图与训练集归一化
python export_clean58.py
python runner.py normalization

# 核对加载器及检查点保存／恢复
python runner.py data-smoke
python runner.py checkpoint-smoke

# 正式训练与留出轨迹评估
python runner.py train
python runner.py evaluate
```

`data-smoke` 核对补齐后的 `[batch,32]` 状态、`[batch,16,32]` 动作和视觉 mask。`checkpoint-smoke` 先进行两步训练，再恢复继续到四步。正式训练自动检测已保存步骤并恢复；离线评估对十条留出轨迹各抽取八个观测，记录第一步预测的关节 MAE（rad）和 DH 归一化 MAE。
