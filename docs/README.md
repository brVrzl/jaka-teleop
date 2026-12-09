# Documentation

## DH 项目

[项目说明](DH_PROJECT.md) · [环境与部署](DH_REPRODUCTION.md) · [源码导航](DH_SOURCE_MAP.md) · [数据格式](DH_DATASET.md)

## English

This directory documents current repository functions and operator entrypoints.
Read the safety page before any physical operation. Tests, replay, simulation,
`doctor`, and `--help` do not authorize hardware access.

### Start here

- [Capabilities](CAPABILITIES.md)
- [Installation](setup/INSTALLATION.md)
- [Configuration](configuration/CONFIGURATION.md)
- [Troubleshooting](TROUBLESHOOTING.md)

### Current functions

- [System architecture](architecture/SYSTEM_ARCHITECTURE.md)
- [Quest/CTRL transport](motion_input/QUEST_CONTROLLER_TRANSPORT_HOST.md)
- [UMIP input contract](motion_input/UMIP_PROTOCOL.md)
- [Dataset collection](data/DATA_COLLECTION.md)
- [Dataset and training views](data/DATASET.md)
- [Simulation](simulation/SIMULATION.md)
- [Teleoperation](operation/TELEOPERATION.md)
- [Real-device boundary](operation/REAL_ROBOT.md)
- [Real-hardware safety](safety/REAL_HARDWARE_SAFETY.md)
- [ACT training](training/ACT.md)
- [π0.5/RH56 training](training/PI05.md)
- [Current commands](reference/COMMANDS.md)
- [Runtime log schemas](reference/LOG_SCHEMAS.md)

The English section is authoritative for command spelling. The Chinese section
in each file is the matching technical translation.

## 中文

本目录只记录当前仓库功能和 operator 入口。任何真机操作前必须阅读安全页面。测试、replay、仿真、
`doctor` 和 `--help` 都不会授权访问硬件。

### 从这里开始

- [能力说明](CAPABILITIES.md)
- [安装](setup/INSTALLATION.md)
- [配置](configuration/CONFIGURATION.md)
- [故障排查](TROUBLESHOOTING.md)

### 当前功能

- [系统架构](architecture/SYSTEM_ARCHITECTURE.md)
- [Quest/CTRL 传输](motion_input/QUEST_CONTROLLER_TRANSPORT_HOST.md)
- [UMIP 输入契约](motion_input/UMIP_PROTOCOL.md)
- [数据采集](data/DATA_COLLECTION.md)
- [数据集和训练 view](data/DATASET.md)
- [仿真](simulation/SIMULATION.md)
- [teleoperation](operation/TELEOPERATION.md)
- [真机边界](operation/REAL_ROBOT.md)
- [真机安全](safety/REAL_HARDWARE_SAFETY.md)
- [ACT 训练](training/ACT.md)
- [π0.5/RH56 训练](training/PI05.md)
- [当前命令](reference/COMMANDS.md)
- [运行时日志结构](reference/LOG_SCHEMAS.md)

英文部分是命令拼写的权威来源；每个文件中的中文部分是对应的技术翻译。
