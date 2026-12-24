# OpenVINO 推理调度与设备选型报告

本报告记录按 [GEMINI_OPENVINO_PLAN.md](GEMINI_OPENVINO_PLAN.md) 在开发机上完成的先验失败测试、成对 AB/BA 基准、请求池单因素实验、录制开销、双分支一致性与隔离 Gazebo 巡逻结果。

> **硬件说明**：当前开发机仅枚举到 `CPU`（`Intel(R) Core(TM) i9-14900HX`，OpenVINO `2026.4.1-22982-e213a147257-releases/2026/4`）。目标比赛主机 **Intel Core Ultra 5 225H** 的 `iGPU`/`NPU` 尚未上机验证；严禁用本机 CPU 结果代替 225H 结论。所有严格模式下的 `GPU+CPU`/`GPU+NPU` 均真实返回 `unavailable`，未做任何 CPU 冒充。

---

## 1. 基线与代码变更摘要

- 起始提交：`main@c4563dd`、`sim/gazebo@b98b882`（单一工作树，未创建额外工作树，未推送，未连接真实裁判或串口）。
- 保留原 `serial` 逐帧调度与帧内异步装甲板请求池，未更换检测模型、未调整阈值或标定、未改变仿真难度。
- 成对提交：
  - 先验失败测试、C++ 溯源字段与配对基准工具：`sim/gazebo@4965be8`、`main@4064cef`。
  - 运行期故障快速失败（退出码 `2`、清空队列、安全排空）、重启身份回归测试、控制台单轮初筛文案与回退文档：`sim/gazebo@c1283be`、`main@46bb29f`。
  - 构建/探针复核修正（重启测试指针解引用与 `RADAR_HAS_ROS2` 宏对齐）：`sim/gazebo@ead0785`、`sim/gazebo@1e7fbb2`、`main@88b2ead`。

---

## 2. 先验失败基线与修复后结果

在修改 `tools/nuc_benchmark.py` 之前，运行：

```bash
env PYTHONPATH="python:sim/scripts:." PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  python3 -m pytest tests/test_openvino_scheduling_selection.py \
  -k "not test_cpp_strict_unavailable" -v
```

- **修改前**：**14 项失败，4 项原有守卫通过**（1 项 live C++ 用例暂跳过）。
  - **已通过的原有守卫**（如实保留）：`_verified_device` 拒绝 GPU 回退到 CPU 与混合执行设备；`_compare` 拒绝 `NO_MEASURED_SAMPLES` 与 `PARITY_FAIL`；`choose_best` 排除 `record_overlay=True`；`run_benchmark` 出错前删除残留 `recommended_overlay.yaml`。
  - **暴露的缺陷**：`pipeline` 帧龄仅快 1% 但稳态吞吐减半仍被选中；缺同设备 `serial` 对照的 `pipeline` 仍被选中；未拦截请求池夹小、设备回退标志、`record_raw=True`；未拦截 `NaN`/`inf`/非正值指标；平局或低于门槛的 `pipeline` 无法保持 `serial`；`CASES` 缺少多组 `pipeline` 对应的 `serial` 对照；`_summarize_frames` 未拦截乱序/重复/缺失事件及混入 `sim_ros_clock`；缺少成对 AB/BA 评估、单轮退化否决、两阶段决策及 `screen_only` 推荐文件加载守卫。
- **修改后（含实机 C++ 严格设备拒收与停止重启回归）**：
  - `sim/gazebo`：`ROS2=OFF` CTest **59/59**、`ROS2=ON` CTest **59/59**、`pytest tests` **358 passed, 5 skipped**。
  - `main`：`ROS2=OFF` CTest **39/39**、`ROS2=ON` CTest **39/39**、`pytest tests` **176 passed**。
  - 两端 `launcher.py --smoke-test`、`git diff --check` 均通过；`--probe-devices` 分别正确返回 `ros2_enabled=false`（`ROS2=OFF`）与 `ros2_enabled=true`（`ROS2=ON`）。

---

## 3. 成对基准配置与溯源

- **可配置工程门槛**（写入工具默认值，**非比赛规则**）：
  - 同一输入下 `compare_replay_outputs.py --require-measured` 零差异（保持原有容差 `0.01 cm` / `0.01 px` / `0 ns`）。
  - 至少 `3` 对 AB/BA 交替重复，每轮预热 `20` 帧后统计相同的 `150` 帧；全部重复须设备/请求池/帧序/时间戳有效、零丢帧、零运行错误且有实测目标。
  - 帧龄定义为同一单调时钟下 `publish_mono_ms - capture_mono_ms`（仅量到软件发布打点，**不等同于裁判接收延迟**）。
  - `pipeline` 或异构布局需同时满足：帧龄 P95 改善中位数 >= `10.0%`、稳态 FPS 降幅中位数 <= `5.0%`、任一轮 P95 与 P99 退化均 <= `10.0%`。无显著收益或平局一律保留 `serial`。
- **溯源哈希（开发机实测）**：
  - 视频：`raw/ultra2025_radar_data/ultra2025_match.mp4`（5557 帧，`sha256` 前缀 `ada5a15e31df2676`），区间 `start_frame=1500, warmup=20, measure=150`。
  - 车体 IR：`xml=a588bbffcc99c920`、`bin=91c4a365391c9298`。
  - 装甲 IR：`xml=45f70d6393c0ecfc`、`bin=721516c4924876b8`。
  - 二进制：`sim/gazebo@1e7fbb2` `ROS2=OFF`（`sha256=c08a360385e72ca4`）、`main@88b2ead` `ROS2=OFF`（`sha256=d373ef12a17a4356`）。
  - 隔离缓存：每组基准使用独立临时目录 `ov_cache`。

---

## 4. 开发机实测结果（i9-14900HX 纯 CPU）

复核时从两个分支的 12 份原始日志重新计算稳态吞吐、帧龄 P95 和 P99，逐帧与同一 CPU 基准比对。每轮 170 帧，共 521 个有效实测槽位，剔除 20 帧预热后为 464 个。更严格的轮次、有效池、时钟和源帧检查未改变本次 CPU 选型。异构设备仍待上机。原表的编译和计时数据保持不变。

### 4.1 三轮 AB/BA 成对对照（`pool=16`，无录像，每轮 521 个实测槽位）

**`sim/gazebo@1e7fbb2`（`ROS2=OFF`）**

| 重复 | 顺序 | 调度 | 实际设备 | 编译 ms (车/装) | 预热 ms (车/装) | 首帧 ms | 进程 FPS | 稳态 FPS | 帧龄 P50 / P95 / P99 (ms) | 重叠帧 | 峰值在途 |
|---:|---|---|---|---:|---:|---:|---:|---:|---|---:|---:|
| 0 | AB | serial | CPU+CPU | 140.1 / 126.3 | 30.9 / 18.5 | 72.16 | 11.07 | 11.495 | 74.049 / 82.401 / 86.966 | 0 | 1 |
| 0 | AB | pipeline | CPU+CPU | 67.9 / 71.5 | 35.6 / 19.2 | 102.61 | 10.18 | 10.316 | 252.301 / 392.660 / 401.460 | 169 | 2 |
| 1 | BA | pipeline | CPU+CPU | 83.0 / 101.2 | 42.0 / 30.2 | 146.33 | 8.34 | 8.674 | 342.930 / 379.825 / 415.277 | 169 | 2 |
| 1 | BA | serial | CPU+CPU | 92.1 / 89.6 | 41.1 / 27.1 | 111.32 | 7.78 | 8.056 | 103.534 / 117.950 / 125.122 | 0 | 1 |
| 2 | AB | serial | CPU+CPU | 79.6 / 90.6 | 39.2 / 27.0 | 113.67 | 7.90 | 8.188 | 101.866 / 115.337 / 121.265 | 0 | 1 |
| 2 | AB | pipeline | CPU+CPU | 79.4 / 93.7 | 40.5 / 26.6 | 136.41 | 8.75 | 9.125 | 327.399 / 365.468 / 381.172 | 169 | 2 |

- 汇总：`pipeline` 相对 `serial` 稳态 FPS 降幅中位数 `-7.671%`（小幅上升），但帧龄 P95 改善中位数 **`-222.022%`**，单轮最大 P95 退化 **`+376.523%`**、最大 P99 退化 **`+361.629%`** → **否决 `pipeline`，保留 `serial`**。
- `GPU+CPU`（`serial`/`pipeline`）：3 轮均 `unavailable`（`device_unavailable:GPU`）。
- `GPU+NPU`（`serial`/`pipeline`）：3 轮均 `unavailable`（`device_unavailable:GPU,NPU`）。
- 单轮初筛模式（`--mode screen --frames 40`）：`status=screen_ok`, `recommendation_kind=screen_only`, `recommended=None`；不生成 `recommended_overlay.yaml`，仅生成标记 `screen_only` 的 `screen_candidate.yaml`。

**`main@88b2ead`（`ROS2=OFF`，带只读 `--deploy-config configs/competition.yaml`）**

| 重复 | 顺序 | 调度 | 实际设备 | 编译 ms (车/装) | 预热 ms (车/装) | 首帧 ms | 进程 FPS | 稳态 FPS | 帧龄 P50 / P95 / P99 (ms) | 重叠帧 | 峰值在途 |
|---:|---|---|---|---:|---:|---:|---:|---:|---|---:|---:|
| 0 | AB | serial | CPU+CPU | 132.6 / 149.7 | 34.4 / 23.3 | 120.84 | 7.80 | 8.148 | 102.093 / 113.371 / 117.660 | 0 | 1 |
| 0 | AB | pipeline | CPU+CPU | 81.6 / 94.2 | 41.8 / 26.9 | 141.87 | 8.81 | 9.193 | 323.516 / 361.437 / 373.438 | 169 | 2 |
| 1 | BA | pipeline | CPU+CPU | 85.7 / 86.8 | 37.4 / 27.0 | 141.08 | 8.91 | 9.332 | 320.626 / 348.996 / 368.213 | 169 | 2 |
| 1 | BA | serial | CPU+CPU | 81.4 / 92.1 | 37.1 / 26.1 | 111.17 | 7.87 | 8.117 | 100.711 / 117.506 / 123.118 | 0 | 1 |
| 2 | AB | serial | CPU+CPU | 75.1 / 88.7 | 34.4 / 26.0 | 107.84 | 7.95 | 8.226 | 101.927 / 113.397 / 115.295 | 0 | 1 |
| 2 | AB | pipeline | CPU+CPU | 81.0 / 94.0 | 37.1 / 27.5 | 129.27 | 8.76 | 9.107 | 325.262 / 364.925 / 376.561 | 169 | 2 |

- 汇总：`pipeline` 稳态 FPS 降幅中位数 `-12.825%`，但帧龄 P95 改善中位数 **`-218.809%`**，单轮最大 P95 退化 **`+221.812%`**、最大 P99 退化 **`+226.607%`** → **否决 `pipeline`，保留 `serial`**。
- 部署基线检查：`deploy_layout=GPU+NPU` 无法在本机验证（`deploy_baseline_verified=false`），工具仅报告结果，不建议自动覆盖部署配置（`recommend_overwrite_deploy=false`、`auto_apply=false`）。

> 注：`sim/gazebo` 第 0 轮 `serial` 处于CPU 较高睿频窗口（11.495 FPS），随后进入稳态热窗口（8.06–8.23 FPS）。交替 AB/BA 有效暴露了这一波动。

### 4.2 装甲请求池单因素实验与录制开销（`sim/gazebo@1e7fbb2`，`CPU+CPU`，170 帧）

| 用例 | 调度 | 请求池 (req/eff) | 录制叠加 | 进程 FPS | 稳态 FPS | 帧龄 P50 / P95 / P99 (ms) | 重叠帧 | 峰值在途 |
|---|---|---:|---|---:|---:|---|---:|---:|
| `pool_16_serial` | serial | 16 / 16 | 否 | 7.89 | 8.129 | 102.644 / 115.135 / 122.581 | 0 | 1 |
| `pool_16_pipeline` | pipeline | 16 / 16 | 否 | 8.78 | 9.172 | 323.606 / 360.332 / 372.704 | 169 | 2 |
| `pool_8_serial` | serial | 8 / 8 | 否 | 7.96 | 8.238 | 101.417 / 112.470 / 118.404 | 0 | 1 |
| `pool_8_pipeline` | pipeline | 8 / 8 | 否 | 8.85 | 9.201 | 323.360 / 360.056 / 389.024 | 169 | 2 |
| `pool_4_serial` | serial | 4 / 4 | 否 | 7.15 | 7.379 | 117.432 / 132.105 / 137.542 | 0 | 1 |
| `pool_4_pipeline` | pipeline | 4 / 4 | 否 | 7.97 | 8.279 | 363.145 / 401.877 / 414.325 | 169 | 2 |
| `pool_1_serial` | serial | 1 / 1 | 否 | 5.08 | 5.223 | 175.744 / 217.797 / 226.150 | 0 | 1 |
| `pool_1_pipeline` | pipeline | 1 / 1 | 否 | 5.51 | 5.662 | 527.445 / 633.722 / 651.908 | 169 | 2 |
| `record_overhead_check_serial` | serial | 16 / 16 | 是 | 7.64 | 7.902 | 103.146 / 114.697 / 119.396 | 0 | 1 |

- **帧内异步装甲请求池收益明确**：`serial` 从 `pool=1` 升至 `pool=8/16`，稳态 FPS 由 `5.223` 提升至 `8.129–8.238`（约 `+56%`–`+58%`），帧龄 P95 由 `217.797 ms` 降至 `112.470–115.135 ms`（约 `-47%`–`-48%`）。该片段同时活跃车数小于 8，故 `pool=8` 与 `pool=16` 接近；现场车多时保留 `16` 可避免排队分波。
- 异步写盘叠加录制仅带来约 `2.8%` 稳态 FPS 开销，且已严格排除出选型排序。

### 4.3 双分支同输入回放一致性（`main@88b2ead` vs `sim/gazebo@1e7fbb2`）

| 调度 | 帧数 | 阳性槽位 (A / B) | 实测槽位 (A / B) | 差异数 | 结果 |
|---|---:|---:|---:|---:|---|
| `serial` | 170 | 620 / 620 | 521 / 521 | 0 | `OK` |
| `pipeline` | 170 | 620 / 620 | 521 / 521 | 0 | `OK` |

---

## 5. 隔离 Gazebo 红蓝巡逻与停止验证（仅仿真端）

统一条件：`sim/gazebo@1e7fbb2`（`ROS2=ON`），`--shared-neural --scene match_2027 --camera-profile rm27_s98_hd --headless --frames 100`，`RM27_HEADLESS_NATIVE_GL=1 RM27_GZ_CLOCK_RATE=100.0`，隔离域 `71–74` 与端口 `11571–11574`。四组均正常退出，**残留进程均为 0**，日志丢帧与 `gt_non_ok` 均为 0。

| 用例 | 阵营 | 调度 | N / G / M / P | 敌方 P / G (覆盖) | `>=160 cm` | 全部均值 / P95 (cm) | 敌方均值 (cm) | 帧龄 P50 / P95 / P99 (ms) | 重叠 / 峰值 |
|---|---|---|---|---:|---:|---|---:|---|---|
| `pat_B_serial` | B | serial | 800 / 707 / 725 / 651 | 261 / 308 (84.74%) | 0 | 4.68 / 19.77 | 9.44 | 17.118 / 22.345 / 27.624 | 0 / 1 |
| `pat_B_pipeline` | B | pipeline | 800 / 696 / 719 / 636 | 261 / 312 (83.65%) | 0 | 4.46 / 14.55 | 8.80 | 29.967 / 36.350 / 39.973 | 1 / 2 |
| `pat_R_serial` | R | serial | 800 / 706 / 709 / 618 | 289 / 369 (78.32%) | 14 | 9.26 / 18.10 | 16.38 | 19.371 / 25.257 / 28.686 | 0 / 1 |
| `pat_R_pipeline` | R | pipeline | 800 / 721 / 700 / 637 | 290 / 365 (79.45%) | 19 | 10.55 / 20.09 | 20.44 | 29.202 / 36.933 / 44.661 | 0 / 1 |

> 说明：在线 Gazebo 仿真各轮采样时刻不同，**不能作为逐帧等价性证据**，也不得将计时差异解释为识别精度提升。即使在仿真出帧间隔大于推理耗时的条件下，`pipeline` 仍带来 `+12–14 ms` 线程交接与队列等待开销。

---

## 6. 选型结论、回退与 225H 复测命令

- **两阶段决策**：
  1. 是否更换设备布局：本机仅 `CPU` 可用，`GPU+CPU` 与 `GPU+NPU` 严格返回 `unavailable`，维持 `CPU+CPU`；`configs/competition.yaml` 中的 `GPU+NPU` 在本机未验证，不自动覆盖。
  2. 是否开启跨帧 `pipeline`：`CPU+CPU` 下跨帧重叠与排队使帧龄 P95 暴涨 `+197%`–`+377%`，否决 `pipeline`，**保留默认 `serial` + 帧内异步装甲板请求池（本实验指定 16，运行时默认按设备建议值在 1 到 16 之间选择）**。
- **保留原方案回退命令**（停止异常进程后执行）：

```bash
./cpp/build/radar_vision_cpp --config configs/offline_video_template.yaml \
  --schedule serial --car-device CPU --armor-device CPU
```

- **Intel Core Ultra 5 225H 直接复测命令**：

```bash
python3 tools/nuc_benchmark.py --mode paired \
  --video raw/ultra2025_radar_data/ultra2025_match.mp4 \
  --start-frame 1500 --warmup-frames 20 --frames 150 --repeats 3 --pool-size 16 \
  --layouts CPU+CPU,GPU+CPU,GPU+NPU --deploy-config configs/competition.yaml \
  --cpp-bin ./cpp/build/radar_vision_cpp --out-dir .runtime/nuc_bench_225h
```

## 7. 待上机验证项

- Intel Core Ultra 5 225H 核显（Arc）与 NPU 的驱动枚举、插件版本与异构 `pipeline` 配对复测。
- 海康工业相机 MVS SDK（`/opt/MVS`）实流采集稳定性与端到端延迟。
- 2027 真实赛场多点标定与留出点误差验证。
- 真实裁判系统串口/无线电链路联调与 420 s 连续运行温控检查。

## 8. 后续排查优先级

本轮未更改跟踪、分类或投影。若后续 225H 上 `pipeline` 帧龄仍退化，先拆解输入队列等待、线程交接与核争用；若调度一致而敌方误差仍大（如红方 `ge160=14–19`），单独排查漏检、身份错配和投影，不与调度改动混在同一实验中。
