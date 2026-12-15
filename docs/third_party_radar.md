# 第三方与开源参考台账（RM27 Radar Vision）

本文件记录珠海科技学院 **征途 Uprising 战队** RM27 雷达站视觉系统在 `RMUC 2027` 开发过程中对外部开源项目的实际吸收、独立重写范围、许可证约束与回退机制。

---

## 1. 上游来源与固定版本

| 项目 | 作者 / 队伍 | 仓库与固定版本 | 许可证 | 说明 |
| --- | --- | --- | --- | --- |
| 本队基础工程 | 珠海科技学院 征途 Uprising 战队 | 本仓库 `RM27_Radar_Vision`（C++17 + OpenVINO 生产链、Python 标定与评测工具） | 见仓库 [LICENSE](../LICENSE) | 在前期 2025/2026 SHARK 视觉架构启发基础上深度重构为 C++ 异构架构 |
| RM2025 Radar Algorithm | 香港科技大学 ENTERPRIZE 战队 (`hkustenterprize`) | [RM2025-Radar-Algorithm @ `f12fe91eca9d34aff682f659e92410da4a5ef273`](https://github.com/hkustenterprize/RM2025-Radar-Algorithm/tree/f12fe91eca9d34aff682f659e92410da4a5ef273) | MIT License (`Copyright (c) 2025 香港科技大学ENTERPRIZE战队（HKUST ENTERPRIZE Team）`) | 仅以固定提交 `f12fe91` 为只读参考源；不混淆其他分支或“独立版”仓库；不直接复制旧 2025 权重、旧地图、机器序列号或旧 24B 串口包 |

---

## 2. 已采纳 / 计划采纳模块清单

| 模块 / 算法 | 参考原路径（`f12fe91`） | 采纳方式与本队改动 | 本地文件与分支 | 验证方式与回退方法 |
| --- | --- | --- | --- | --- |
| 多消费者最新帧缓存与有界录像队列 | `driver/hik_camera/hik.py` (`RingBuffer`) | 独立 C++17 实现 `LatestFrameHub` 与 `BoundedFrameQueue`：将槽位回绕判断升级为严格单调 `uint64_t seq`，附带 `FrameMetadata` 不可变采集元信息、单帧源保护、断流唤醒与录像满队列丢帧计数；未复制 `MvImport` 私有路径硬编码 | `main`: [cpp/include/radar/frame_buffer.hpp](../cpp/include/radar/frame_buffer.hpp)、[cpp/include/radar/frame_source.hpp](../cpp/include/radar/frame_source.hpp)、[cpp/src/frame_source.cpp](../cpp/src/frame_source.cpp) | CTest `latest_frame_hub_seq_single_frame_disconnect_dup`、`bounded_frame_queue_drops_and_eof`；回退：直接调用 `FrameSource::next_frame` 单帧读取 |
| 四状态就绪与配置严格门禁 | `main.py` / `driver/referee` | 区分 `vision_running` / `bridge_online` / `tx_written` / `referee_confirmed`，C++ `validate_startup_config` 强制区分 `competition` / `demo` / `offline`；保留 Uprising C++ + ROS2 单一发布架构 | `main`: [python/launch_policy.py](../python/launch_policy.py)、[cpp/src/config.cpp](../cpp/src/config.cpp)、[configs/demo.yaml](../configs/demo.yaml)、[configs/competition.yaml](../configs/competition.yaml) | `pytest tests/test_launch_policy.py`、CTest `startup_validation_competition_vs_demo`；回退：`--profile offline` |
| 短轨有限历史身份关联（规划 E1） | `tracker/CascadeMatchTracker/{type,tracker}.py` | （待阶段 E1 独立对照实验）以 `IdentityManager` 为主框架吸收有限历史、显式未分配与不可行掩码，修复原 `np.array` 共享引用与未知票均摊问题 | 规划中：`main` & `sim/gazebo` | 同输入序列离线回归与配对规则进度对照，默认开关保持关闭 |
| 去畸变 + 三维射线求交定位（规划 E2） | `transform/{solvepnp,ray_renderer,solidwork2uwb}.py` | （待阶段 E2 独立对照实验）按 2027 CAD 网格与真实内参重实现，修复原 `solvepnp.py:144` 覆盖问题及 `detector.py:85` 零向量回退问题 | 规划中：`main` & `sim/gazebo` | 同像素网格对照，默认保留 `FieldProjector` 双层 NPY |
| ROI 回填与轻量数字复核（规划 E3） | `model/armor_detector.py`、`model/digit_classifier/*` | （待阶段 E3 条件复核实验）仅对歧义/冲突样本触发，按实际 2027 `{1,3,4,7}` 类名建表，禁止 2025 索引加 5/加 10 | 规划中：`main` | 独立实拍与仿真混淆矩阵对照，未验收前保持关闭 |

---

## 3. 未引入仓库的受限或旧版内容声明

1. 未复制任何第三方模型权重、比赛实拍私有数据集或海康特定硬件序列号默认绑定（仅保留配置文件示例字段并拒绝静默回退至第 0 台相机）。
2. 未直接引入 ENTERPRIZE `driver/referee/serial_protocol.py`（该实现为 2025 单侧 12×uint16 24B 旧包格式），本仓库已独立按 `RMUC 2027` 表 1-36 / 1-22 / 1-24 / 1-34 与表 3-10 重写 [python/RM_serial_py/ser_api.py](../python/RM_serial_py/ser_api.py) 与 C++ [cpp/src/telemetry.cpp](../cpp/src/telemetry.cpp)。
3. 版权说明：如后续片段直接使用 ENTERPRIZE `f12fe91` 源码文本，须保留上方完整 MIT 版权与许可文本；当前 Phase 1 实现均为独立重构设计与 API 对接，不涉及整文件搬运。
