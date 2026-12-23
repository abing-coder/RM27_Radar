# RMUC 2027 单目雷达站 V1.0 软件基础完整版交付报告

珠海科技学院 征途 Uprising 战队 · 单目工业相机 + Intel NUC（目标 Core Ultra 5 225H）

> 本报告基于开发机（Intel Core i9-14900HX，OpenVINO `2026.4.1-22982-e213a147257-releases/2026/4`，仅枚举 `CPU`）实测数据生成。缺失目标赛场硬件（225H iGPU/NPU、海康工业相机、2027 实场标定与无线电/裁判实链）的项目均明确标记为 **已实现待上机** 或 **未上机**，绝不以开发机数据冒充赛场结果。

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

## 6. Gazebo `pipeline` 模式验证（仅 `sim/gazebo`；`serial` 基线沿用 H4 36 组）

环境：`RM27_HEADLESS_NATIVE_GL=1 RM27_GZ_CLOCK_RATE=100.0 --no-gazebo-gui --headless --schedule pipeline`（`match_2027`、`rm27_s98_hd`、默认 `off` 身份开关）。

| 场景 | 帧数 | N / G / M / P / K(<80) | ≥160 | Mean / P95 (cm) | `img->avail_sim` avg/P95 (ms) | Stale(>500ms) | Overlap / Peak | `gt_poll` | 4.8Hz 回放 (sent/sched/drop/unlock) |
|---|---:|---|---:|---|---|---:|---|---|---|
| `frz_B` | 60 | 480 / 365 / 172 / 121 / 121 | 0 | 31.86 / 58.31 | 127.67 / 165.0 | 0 | 0 / 1 | ok | - |
| `frz_R` | 60 | 480 / 480 / 116 / 116 / 116 | 0 | 37.95 / 45.54 | 139.58 / 165.0 | 0 | 0 / 1 | ok | - |
| `pat_B` | 650 | 5200 / 4222 / 1636 / 1350 / 460 | 795 | 293.53 / 581.88 | 130.93 / 155.0 | 2 | 1 / 2 | ok | 652 / 783 / 0 / **1** |
| `pat_R` | 650 | 5200 / 4219 / 1360 / 1095 / 456 | 612 | 283.88 / 789.64 | 133.43 / 165.0 | 0 | 0 / 1 | ok | 699 / 860 / 0 / **0** |

说明：
1. Gazebo 仿真相机输出周期（约 100–250 ms 墙钟）慢于单帧推理耗时（78.7–88.7 ms），因此实时队列几乎无积压（`overlap=0–1/650`）；同时 `pipeline` 与 `gzserver` 争抢 CPU 使 `img->avail_sim` 由 H4 `serial` 的 `55–65 ms` 上升至 `128–140 ms`，再次印证同构 CPU 默认保持 `serial`。
2. 动态巡逻误差（`284–294 cm`）来自受控默认 `sim.yaml` 关闭全部身份恢复开关（与 H4 `off` 基线一致），未放宽真值也未修改模型阈值。

## 7. 回退方法与后续上机项

- 切换回串行默认：`--schedule serial --car-device CPU --armor-device CPU`（受控配置默认已保持此组合）。
- 现场上机验收顺序与门限见 [NUC_225H_OPERATOR_CARD.md](NUC_225H_OPERATOR_CARD.md)。
- 日常启动、自检、回放与故障排错见 [V1_OPERATOR_MANUAL.md](V1_OPERATOR_MANUAL.md)。
