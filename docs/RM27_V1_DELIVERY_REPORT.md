# RMUC 2027 单目雷达站 V1.0 软件基础完整版交付报告

珠海科技学院 征途 Uprising 战队 · 单目工业相机 + Intel NUC（目标 Core Ultra 5 225H）

> 本报告基于开发机（Intel Core i9-14900HX，OpenVINO `2026.4.1-22982-e213a147257-releases/2026/4`，仅枚举 `CPU`）实测数据生成。缺失目标赛场硬件（225H iGPU/NPU、海康工业相机、2027 实场标定与无线电/裁判实链）的项目均明确标记为 **已实现待上机** 或 **未上机**，绝不以开发机数据冒充赛场结果。

> **复核修订**　下文第 3、6 节为原交付快照。原始 H4 和 V1 的 Gazebo 用例改变了车模、网络、输入尺寸、关联规则和投影方案。直接对比不能证明调度或身份开关导致误差变化。后续对照及修复见第 8 节。

## 1. 功能状态总览

| 模块 / 功能 | 状态 | 说明 |
|---|---|---|
| OpenVINO 设备探测、隔离缓存与 `strict_device` | 已实现并验证 | `ov_runtime.{hpp,cpp}`；开发机准确枚举 `CPU`，`GPU`/`NPU` 在严格模式下如实报告 `device_unavailable` |
| ROI 调度器与 `>16` 波次执行 / 截断不误衰减修复 | 已实现并验证 | `roi_scheduler.{hpp,cpp}` + `pipeline.cpp`；修复了原 `queried_track_ids` 在池截断时误衰减的缺陷 |
| 真实跨帧异步双阶段流水线 (`serial` / `pipeline`) | 已实现并验证 | `async_pipeline.{hpp,cpp}` + `openvino_detector.cpp` 2 槽线程安全检测 + `main.cpp` 严格保序输出 |
| 播放控制流 (`pause`/`step`/`seek`/`loop`/`snapshot`/`stop`) | 已实现并验证 | `runtime_control.{hpp,cpp}` + `frame_source.{hpp,cpp}`；暂停期间零重复发布，修复 `--headless` 快照渲染兜底 |
| 异步有界会话录制与无真值安全报告 | 已实现并验证 | `session_writer.{hpp,cpp}` + `python/session_report.py`；无 GT 时输出 `"未提供"` 与 `null`，绝不输出 `0.0 cm` |
| 2027 协议内存回环自测 (`0x0305`/`0x0121`/`0x020C`) | 已实现并验证 | `python/protocol_selftest.py` 7/7 通过，`hardware_touched=False` |
| PyQt5 统一五页签操作台与四态就绪栏 | 已实现并验证 | `python/launcher.py`；默认只读加载 `configs/offline_video_template.yaml`，受控 YAML 零改写，双端冒烟通过 |
| 一键构建、打包与 SHA-256 清单 | 已实现并验证 | `scripts/build_v1.sh`、`scripts/package_v1.sh`；干净 `ROS2=OFF`/`ON` 均可构建，发布包零私有路径泄漏 |
| NUC 225H `iGPU` / `NPU` 异构推理与实机基准 | 已实现待上机 | 软件路径、`--strict-device` 与 `tools/nuc_benchmark.py` 已就绪，待现场 225H 驱动实测 |
| 海康工业相机 MVS SDK 抓帧 | 已实现待上机 | 构建自动检测 `/opt/MVS`；当前开发机未安装 SDK，控制台已显式置灰提示 |
| 2027 真实赛场双层单目标定与留出验证 | 已实现待上机 | `calibration_solver.py` 与 sidecar 校验已就绪，待现场标定 |
| 无线电 ROS 2 桥接与正式裁判链路联调 | 已实现待上机 | 默认 `disabled`；禁止未经授权接入真实裁判 |
| 实拍录像人工独立身份与车心真值标注 | 尚未实现 | Ultra 2025 盲审包标注列严格留空，需人工标注后方可计算实拍准确率 |
| 任意 GPU/NPU 实机失败用例 | 失败（环境受限，非伪装） | 开发机缺少 `GPU`/`NPU` 设备，`strict_device` 实测按预期返回 `device_unavailable` |

## 2. 开发过程捕获并修复的真实缺陷

1. **异步流水线缺少条件变量唤醒（`cpp/include/radar/async_pipeline.hpp`）**：`stateful_loop` 从 `car_done_q_` 取出帧后未调用 `cv_.notify_all()`，导致 `car_loop` 休眠直至前一帧完全结束。由 `test_v1_runtime_and_pipeline_cpp` 实测捕获（修复前 `overlapped_frames=0, inflight_peak=1`），修复后立即恢复真实重叠（`clip1500` 达成 `149/150` 重叠、`inflight_peak=2`）。
2. **`--headless` 快照请求静默丢弃（`cpp/src/main.cpp`）**：无叠加录制且无预览目录时 `need_visuals=false`，导致 `annotated_camera` 为空，控制流 `snapshot` 命令无文件产出。修复为 `render_this = need_visuals || snap_requested.load()` 并在异步在途边界回退 `env.frame.clone()`，复测生成 `snap_f000010_ctltest.jpg`。
3. **ROI 池截断导致未执行轨迹误衰减（`cpp/src/pipeline.cpp`）**：旧实现在 `detect_rois_async` 前即插入 `queried_track_ids`，现改为严格从实际执行返回的 `transforms` 构造 `executed_track_ids`（同时覆盖常规路径与仿真 `use_plate_team` 路径）。
4. **`session_report.py` Python 3.10 f-string 语法错误与 `package_v1.sh` 自检误报**：均已修复并复测通过。

## 3. 并发基准矩阵（`tools/nuc_benchmark.py`，Ultra 2025 `clip1500`，60 帧）

- OpenVINO 版本：`2026.4.1-22982-e213a147257-releases/2026/4`
- 枚举设备：`['CPU']`（`Intel(R) Core(TM) i9-14900HX`）
- `serial` vs `pipeline` 一致性：`True`（`--require-measured` 零差异）
- 同构纯 CPU 推荐默认：`cpu_cpu_serial_p16`（保持受控配置 `schedule_mode: serial`）

| Case | Status | Devices | Schedule | Pool | Rec | Wall FPS | Total avg/P95 ms | Overlap | Inflight peak | Note |
|---|---|---|---|---:|---|---:|---|---:|---:|---|
| `cpu_cpu_serial_p16` | ok | CPU+CPU | serial | 16 | False | 10.07 | 74.057 / 82.601 | 0 | 1 | 推荐（无核间争抢） |
| `cpu_cpu_pipeline_p16` | ok | CPU+CPU | pipeline | 16 | False | 7.47 | 198.664 / 233.371 | 59 | 2 | CPU 争抢导致壁钟略慢 |
| `cpu_cpu_pipeline_p4` | ok | CPU+CPU | pipeline | 4 | False | 6.54 | 200.523 / 231.399 | 59 | 2 | |
| `cpu_cpu_pipeline_p1` | ok | CPU+CPU | pipeline | 1 | False | 4.72 | 231.960 / 301.973 | 59 | 2 | |
| `cpu_cpu_pipeline_p16_rec` | ok | CPU+CPU | pipeline | 16 | True | 7.22 | 190.896 / 227.031 | 59 | 2 | 开启叠加快照录制 |
| `gpu_gpu_strict` | unavailable | GPU+GPU | pipeline | 8 | False | - | - | - | - | `device_unavailable:GPU` |
| `npu_gpu_strict` | unavailable | NPU+GPU | pipeline | 8 | False | - | - | - | - | `device_unavailable:GPU,NPU` |
| `cpu_npu_strict` | unavailable | CPU+NPU | pipeline | 8 | False | - | - | - | - | `device_unavailable:NPU` |

> 结论：同构 CPU 环境下两线程同时运行车辆与装甲检测会产生严重核间竞争，因此 **默认维持 `serial`**；`pipeline` 在确认目标机具备独立 `iGPU`/`NPU` 时通过基准实测后再切换。

## 4. 播放控制流与静态图兜底验证

- **播放控制流（`pipeline --offline-deterministic`，`start_frame=1500`）**：
  - `pause`：`frames.jsonl` 在等待 600 ms 期间行数保持 `[6, 6]`（零重复发布）。
  - `step`：精确前进 1 帧（`frame_idx: 7 -> 8`）且保持暂停状态。
  - `seek 1530`：`stream_generation` 递增至 `3`，`source_frame_idx` 跳至 `1530` 并重置跟踪状态。
  - `snapshot`：成功落盘 `events/snap_f000010_ctltest.jpg`。
  - `stop`：退出码 `0`，零残留进程。
- **静态图兜底（`assets/test_images/test_image.jpg`，10 帧）**：`frames_processed=10`，`measured_slots=24`，`has_ground_truth=false`，`mean_error_cm=null`，报告明确输出“未提供（无真值，不输出定位误差）”。
- **150 帧视频完整会话（`clip1500`，`pipeline` + `--record-overlay`）**：`overlapped_frames=149/150`，`inflight_peak=2`，`drops=0`，`out_of_roster_armors=8`，`measured_slots=481`，`occlusion_hold_slots=88`。截图见 [v1_video_session_view.jpg](images/v1_video_session_view.jpg) 与 [v1_console_view.png](images/v1_console_view.png)。

## 5. 双分支 Ultra 2025 同片回归（`ROS2=OFF` 干净构建，18/18 零差异）

使用 `tools/compare_replay_outputs.py`（`clip1500`/`clip3000` 强制 `--require-measured`）：
- `clip0`（空场）× `delay {0, 25}ms` × `{serial, pipeline}`：**6/6 PASS**（`0/0` 阳性、`0/0` 实测、`diffs=0`）。
- `clip1500` × `delay {0, 25}ms` × `{serial, pipeline}`：**6/6 PASS**（`569/569` 阳性、**`481/481`** 实测、`diffs=0`）。
- `clip3000` × `delay {0, 25}ms` × `{serial, pipeline}`：**6/6 PASS**（`350/350` 阳性、**`312/312`** 实测、`diffs=0`）。

## 6. Gazebo `pipeline` 模式验证（原交付的基础车模，未配对串行基准）

环境：`RM27_HEADLESS_NATIVE_GL=1 RM27_GZ_CLOCK_RATE=100.0 --no-gazebo-gui --headless --schedule pipeline`（`match_2027`、`rm27_s98_hd`、默认 `off` 身份开关）。

| 场景 | 帧数 | N / G / M / P / K(<80) | ≥160 | Mean / P95 (cm) | `img->avail_sim` avg/P95 (ms) | Stale(>500ms) | Overlap / Peak | `gt_poll` | 4.8Hz 回放 (sent/sched/drop/unlock) |
|---|---:|---|---:|---|---|---:|---|---|---|
| `frz_B` | 60 | 480 / 365 / 172 / 121 / 121 | 0 | 31.86 / 58.31 | 127.67 / 165.0 | 0 | 0 / 1 | ok | - |
| `frz_R` | 60 | 480 / 480 / 116 / 116 / 116 | 0 | 37.95 / 45.54 | 139.58 / 165.0 | 0 | 0 / 1 | ok | - |
| `pat_B` | 650 | 5200 / 4222 / 1636 / 1350 / 460 | 795 | 293.53 / 581.88 | 130.93 / 155.0 | 2 | 1 / 2 | ok | 652 / 783 / 0 / **1** |
| `pat_R` | 650 | 5200 / 4219 / 1360 / 1095 / 456 | 612 | 283.88 / 789.64 | 133.43 / 165.0 | 0 | 0 / 1 | ok | 699 / 860 / 0 / **0** |

此表按全场八个槽位汇总。原始日志确认车模为 `basic`，使用通用权重、640×640 车检、320×320 装甲与 `car_bottom`。仅计敌方时，蓝方 P=811、均值 167.62 cm，红方 P=186、均值 58.60 cm。红方在 2,179 个有效真值槽位中只有 186 个实测配对。两组曝光和识别条件均不同于 H4，未做单变量归因。

## 7. 回退方法与后续上机项

- 切换回串行默认：`--schedule serial --car-device CPU --armor-device CPU`（受控配置默认已保持此组合）。
- 现场上机验收顺序与门限见 [NUC_225H_OPERATOR_CARD.md](NUC_225H_OPERATOR_CARD.md)。
- 日常启动、自检、回放与故障排错见 [V1_OPERATOR_MANUAL.md](V1_OPERATOR_MANUAL.md)。

## 8. 双分支独立复核

### 同配置巡逻和同轨迹回放

在 `sim/gazebo@c289bf0` 的原可执行程序上按蓝串行、蓝流水、红流水、红串行各跑 650 帧。每次独立启动，使用 `--shared-neural --camera-profile rm27_s98_hd --scene match_2027`，固定 `shared_2026`、480×768 车检、160×160 装甲、阵营辅助关联和 `shared_fused`，身份增强关闭。以下统计只取敌方四个槽位。G 为有合法真值的槽位，P 为其中实测配对，K 为误差小于 80 cm 的配对。均值由逐帧 `vis_xy` 与 `gt_xy` 的欧氏距离计算。

| 阵营和调度 | G / 2600 | P | K | ≥160 cm | 均值 cm | 规则回放尝试 / 调度 |
|---|---:|---:|---:|---:|---:|---:|
| 蓝 serial | 2095 | 1894 | 1844 | 6 | 8.49 | 312 / 313 |
| 蓝 pipeline | 2023 | 1909 | 1611 | 251 | 43.32 | 313 / 315 |
| 红 serial | 1981 | 1892 | 1883 | 9 | 6.84 | 312 / 315 |
| 红 pipeline | 2099 | 2009 | 2009 | 0 | 5.69 | 311 / 314 |

每组按 `measured_sim_clock`、4.8 Hz、0.5 s 帧龄上限、无额外延迟和丢包、seed 42 离线解锁一次。仿真每格仅运行一次，部分时段并行编译，实际采样帧不同，不能据此推断调度对精度或吞吐的因果影响。

蓝方流水线的 251 次大错都在第 336–650 帧的 R1。轨迹 3 的最后身份依据停留在第 300 帧，后续在约 (752, 740) cm 持续报 R1。使用已有 `tools/replay_identity_ablation.cpp` 的 `identity_only` 模式对同一份诊断轨迹回放，按原始 `track_xy` 对齐独立真值。关闭增强时 P/K/大错为 1909/1611/251，均值 43.27 cm。启用 `cA_H1` 后为 1842/1794/1，均值 8.03 cm。其余三份轨迹的 P/K/大错未变。额外设置 1.5 s 旧标签超时会让蓝流水 K 降至 1669。保留默认关闭，提供可重复的仿真实验配置。离线回放无法模拟新策略对未来检测请求的反馈。

### 交付后修复及验证边界

- 统一两端的单调时钟。原流水线将绝对接收时刻与相对进程起点混用，且帧龄漏算排队。新时间线从接收或读帧完成计至发布回调入口。仿真保留每帧 ROS 接收序号、解码耗时、仿真时间和时钟计数，避免将处理序号当作接收序号。修复在途上限、跳转清队列计数、旧代次发布、控制文件半行丢失和会话双写。
- 修复后用实验开关分别跑蓝流水、红串行各 60 帧，逐帧比对时钟顺序及接收元数据，两个对照图均已生成。这两组仅验证接线与计时，未宣称重现长程精度。
- 旧版默认基准误把 Ultra 2025 录像套入 2027 地图。在开发机上从 1500 开始的 16 帧出现零实测，比较器拒绝推荐。新增录像指纹和蓝方配套标定检查，12 个布局与负载组合包含 GPU/NPU 和 GPU/CPU 的两种调度。缺设备、漏帧、实测为空、身份或坐标不一致的组合不能获推荐。仅在开发机验证控制逻辑，未测目标 NUC。
- 仍需另行验证真实赛场、设备掉线恢复、跨设备数值一致性和长期热稳态。控制台回放页目前支持会话报告及差异比较，完整交互式历史会话回放仍待补齐。离线身份评估和比赛发布保持分离。
