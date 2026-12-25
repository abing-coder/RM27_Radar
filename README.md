# 征途 Uprising · RoboMaster 单目雷达站视觉系统

珠海科技学院征途 Uprising 战队开发的 RoboMaster 2027 赛季单目雷达站视觉系统。系统仅依赖**一台固定单目工业相机**和 **Intel x86 主机（目标平台 Intel Core Ultra 5 225H NUC）**，无需双目、深度相机或激光雷达，即可实时完成双方机器人检测、跨帧跟踪、车号识别与全局身份分配、单目双层场地投影、轨迹滤波与四态位置输出。

[核心特性](#核心特性) · [系统架构](#系统架构) · [快速开始](#快速开始) · [配置与参数](#配置与参数) · [场地标定](#场地标定) · [部署与测试](#部署与测试) · [开源致谢](#开源致谢)

<img src="docs/images/ultra2025_operator_view.jpg" alt="2025 赛季公开赛场蓝方录像回放中的机器人检测框、车号与二维地图定位结果" width="880">

> 本仓库采用单目录双分支维护：请勿整分支互合；切换分支后须重新执行 CMake 配置与编译。

| 分支 | 定位 | 关键差异 |
| --- | --- | --- |
| **`main`（当前分支）** | 赛场部署、离线图片与录像回放 | 支持海康 MVS 工业相机、正式比赛配置 `configs/competition.yaml` 与 ROS 2 遥测解耦发布，默认使用纯 C++ 双窗口可视化 |
| **`sim/gazebo`** | Gazebo 虚拟赛场与闭环对照评估 | 包含 ROS 2 + Gazebo Classic 11 场景、虚拟高清相机、旁路真值读回、对照地图与 2027 规则回放工具 |

---

## 核心特性

- **纯单目低硬件依赖**：默认基于地面 / 高台双层单应性矩阵和高度掩码完成二维场地定位，不强制要求相机内参、激光雷达或深度传感器。
- **C++17 + OpenVINO 高效推理**：采用“整车检测 → ROI 裁剪 → 异步批量装甲板检测”两级流水线，支持 `CPU`、`GPU`、`NPU` 设备指派与自动降级，提供 `serial`（默认）与 `pipeline`（跨帧重叠）两种调度模式。
- **轨迹与车号解耦管理**：将物理轨迹维护（`BoxKalman` + 高低置信度级联匈牙利匹配）与机器人角色分配（颜色记忆 + 指数衰减证据累积 + 全局唯一槽位匹配）分离，避免单帧误检直接覆盖已确认车号。
- **四态输出与严格越界拒收**：明确区分实测（`measured`）、遮挡保持（`occlusion_hold`）、盲区预测（`blind_prediction`）与缺失（`missing`）；投影越界直接拒收（`out_of_bounds`），不再将无效点裁剪到边界冒充实测。
- **标定完整性与零外发安全门禁**：支持同代标定三件套（`.npy`、`_points.npz`、`.meta.json`）SHA-256 哈希与掩码一致性校验；省略 `--config` 裸跑时默认强制零外发，防止测试误发数据到裁判链路。
- **离线确定性回放**：视频回放采用媒体时间戳（`VideoMediaClock`）与流代次（`stream_generation`），确保滤波与状态推进不随 CPU 推理快慢漂移。

---

## 系统架构

### 总体数据流

```mermaid
flowchart TD
    subgraph S1["1. 多源采集与时钟层"]
        A1["海康 MVS / USB / 测试视频 / 静态图"] --> A2["FrameSource & LatestFrameHub"]
        A2 --> A3["VideoMediaClock & stream_generation"]
    end

    subgraph S2["2. 两级 OpenVINO 推理与调度"]
        B1["整车检测器<br/>640×640 · OpenVINO"]
        B2["RoiScheduler<br/>ROI 裁剪 · reshape 为 320×320"]
        B3["装甲板异步请求池<br/>自动 1–16 槽并发"]
        B4["调度策略<br/>serial 默认 / pipeline 跨帧重叠"]
        B1 --> B2 --> B3
        B4 -.-> B1
        B4 -.-> B3
    end

    subgraph S3["3. 跟踪、颜色与全局身份"]
        C1["VehicleTracker<br/>BoxKalman + 级联匈牙利匹配"]
        C2["VehicleColorMemory<br/>红蓝灯条颜色投票"]
        C3["IdentityManager<br/>指数衰减 + 2027 角色全局唯一分配"]
        C1 --> C2 --> C3
    end

    subgraph S4["4. 单目投影与轨迹滤波"]
        D1["锚点选取<br/>默认车框 0.5×w, 0.92×h"]
        D2["FieldProjector<br/>双层单应性 + 掩码选层 + 越界拒收"]
        D3["坐标转换<br/>竖向地图 → 2800×1500 cm 裁判坐标"]
        D4["世界滤波与盲区预测<br/>换绑自动重置滤波器"]
        D1 --> D2 --> D3 --> D4
    end

    subgraph S5["5. 可视化、记录与解耦通信"]
        E1["OpenCV 双窗口<br/>img 识别画面 / map_main 战术地图"]
        E2["SessionWriter & 诊断 JSONL"]
        E3["TelemetryPublisher<br/>/rm_radar_algorithm/telemetry"]
        E4["独立无线电通信端<br/>0x0305 · 4.8 Hz 限频"]
        E3 --> E4
    end

    A3 --> B1
    B1 --> C1
    B3 --> C2
    C3 --> D1
    D4 --> E1
    D4 --> E2
    D4 --> E3
```

### 六段式逐帧处理链路

1. **多源采集与时钟管理**
   - `FrameSource` 统一封装海康 MVS 工业相机（可选编译）、USB 相机、本地视频与静态图片；`LatestFrameHub` 使用严格单调帧序号避免旧帧阻塞，`BoundedFrameQueue` 维护录像/回放队列与丢帧统计。
   - 离线视频通过 `VideoMediaClock` 提取单调媒体时间戳（PTS 不可用时锁定回退至 `source_frame_idx / effective_fps`）；发生跳转、循环或断流重连时递增 `stream_generation`，自动清空轨迹与滤波历史，杜绝跨段状态污染。
2. **两级 OpenVINO 检测与推理调度**
   - 第一级整车检测器输入 `640×640`，支持低阈值保留用于二阶段关联。
   - 第二级 `RoiScheduler` 按确认轨迹与置信度裁剪车框 ROI，每个 ROI 独立静态 reshape 为 `1×3×320×320`（`algorithm.armor_roi.size: 320`；`inference.armor_img_size: [1280, 1280]` 仅保留给传统 Python 拼图路径），提交至 `OpenVinoArmorAsyncDetector` 异步请求池（自动模式按设备建议值钳制 `1–16`）。
   - 调度支持默认 **`serial`**（逐帧顺序执行，帧内多装甲异步并发，延迟可预测）和可选 **`pipeline`**（`AsyncPipelineRunner` 将下一帧无状态整车检测与当前帧有状态跟踪写回重叠，并严格按帧序提交状态）。
3. **轨迹维护与全局身份分配**
   - `VehicleTracker` 采用 `BoxKalman` 维护图像平面运动状态，通过高置信度（默认 `0.30`）与低置信度（默认 `0.10`）两级匈牙利算法（`hungarian.hpp`）进行跨帧匹配。
   - `VehicleColorMemory` 对每条轨迹持续确认红/蓝阵营颜色；`IdentityManager` 在 2027 有效角色集合（`[1, 3, 4, 7]`）内执行证据指数衰减（`decay: 0.85`）、多帧确认与全局唯一槽位分配。
   - 支持可选的有限历史平滑、竞争换绑保护及超期未核验撤销机制（默认关闭以保持基线一致）；一旦发生身份切换，可同步重置世界坐标滤波器防止历史位置拖拽。
4. **单目双层单应性与坐标转换**
   - 默认锚点取车框水平中心、高度 92% 处（`car_x_ratio: 0.5, car_y_ratio: 0.92`），同时保留可选的装甲板外推与遮挡关联接口（`projection_anchor.cpp`、`plate_association.cpp`）。
   - `FieldProjector` 使用同代标定矩阵（`M_ground_`、`M_height_r_`）与竖向场地掩码（基准尺寸 `1500×2800`）选择地面或高台层，执行红/蓝阵营至 `2800×1500 cm` 裁判坐标系的线性映射与速度矢量转换。
   - 图像像素越界返回 `image_out_of_bounds`，单应性分母退化返回 `degenerate_homography_w`，投影越界返回 `out_of_bounds`（均不裁剪伪造实测）。
5. **四态输出与发布策略**
   - 每帧为每个目标输出独立状态：`measured`（当前帧有效实测）、`occlusion_hold`（短时遮挡保持）、`blind_prediction`（盲区航迹推演，默认关闭）、`missing`（不可用）。
   - 比赛模式默认 `publish_policy: 'fresh_measured_only'`，仅将新鲜有效的 `measured` 目标标记为可上报坐标，避免保持/预测值误导战术决策。
6. **显示、会话记录与通信解耦**
   - `radar_vision_cpp` 原生渲染 OpenCV 双窗口（`img` 检测画面、`map_main` 二维战术地图），支持回放控制快捷键与无界面 `--headless` 模式。
   - 启用 ROS 2 构建时，`TelemetryPublisher` 按 20 Hz 上限发布 `/rm_radar_algorithm/telemetry` JSON 载荷，与独立无线电通信端解耦；后者独立按 2027 协议 `0x0305` 与 4.8 Hz 限频发送，并支持 `0.5 s` 帧龄丢弃保护。离线与裸跑模式默认彻底禁用外部发布。

### 核心模块一览

| 模块文件 | 职责 |
| --- | --- |
| [cpp/src/main.cpp](cpp/src/main.cpp) | CLI 严格解析、裸跑零外发硬拦截、主循环、`[Startup]` 摘要打印与窗口交互 |
| [cpp/src/config.cpp](cpp/src/config.cpp) | YAML 解析、赛季地图预设与可选 `calib_red`/`calib_blue` 自动绑定、运行模式门禁 |
| [cpp/src/frame_source.cpp](cpp/src/frame_source.cpp) · [media_clock.cpp](cpp/src/media_clock.cpp) | 多源视频/图片/相机采集、媒体时间戳与流代次管理 |
| [cpp/src/openvino_detector.cpp](cpp/src/openvino_detector.cpp) · [ov_runtime.cpp](cpp/src/ov_runtime.cpp) | OpenVINO 运行时枚举、设备回退、模型编译缓存、整车检测与装甲异步请求池 |
| [cpp/src/roi_scheduler.cpp](cpp/src/roi_scheduler.cpp) · [async_pipeline.cpp](cpp/src/async_pipeline.cpp) | ROI 优先级裁剪调度与双线程有界保序跨帧流水线 |
| [cpp/src/tracker.cpp](cpp/src/tracker.cpp) · [kalman.cpp](cpp/src/kalman.cpp) · [vehicle_color.cpp](cpp/src/vehicle_color.cpp) | 车体级联追踪、卡尔曼滤波、阵营颜色记忆与全局身份管理 |
| [cpp/src/projector.cpp](cpp/src/projector.cpp) · [npy_loader.cpp](cpp/src/npy_loader.cpp) | 双层单应性投影、标定 sidecar 哈希校验、红蓝坐标转换与越界拒收 |
| [cpp/src/projection_anchor.cpp](cpp/src/projection_anchor.cpp) · [plate_association.cpp](cpp/src/plate_association.cpp) | 定位锚点计算与车体-装甲板空间关联判定 |
| [cpp/src/blind_zone.cpp](cpp/src/blind_zone.cpp) · [pipeline.cpp](cpp/src/pipeline.cpp) | 盲区推演、单帧主控管线、四态整合与双窗口可视化叠加 |
| [cpp/src/telemetry.cpp](cpp/src/telemetry.cpp) · [session_writer.cpp](cpp/src/session_writer.cpp) | ROS 2 遥测序列化发布与逐帧诊断/会话落盘 |
| [python/calibration.py](python/calibration.py) · [calibration_solver.py](python/calibration_solver.py) | 交互式双层标定 GUI、稳健单应性求解、独立留出评估与原子三件套写入 |
| [python/preflight_check.py](python/preflight_check.py) | 只读配置、输入媒体、标定元数据与模型完整性预检 |
| [python/protocol_selftest.py](python/protocol_selftest.py) · [session_report.py](python/session_report.py) | 2027 通信协议纯内存回环自检与会话日志报告/比对 |
| [tools/nuc_benchmark.py](tools/nuc_benchmark.py) · [offline_acceptance.py](tools/offline_acceptance.py) | 异构设备配对基准评估与一键离线回归验收 |

### OpenVINO 异构推理与调度策略

两个检测模型共享同一个 `ov::Core`，但各自独立编译、独立指派执行设备并分别配置性能模式，从而在 Core Ultra 等异构主机上同时跑满 `GPU` 与 `NPU`：

```mermaid
flowchart LR
    CORE["共享 ov::Core"]
    CORE --> CAR["整车检测 · OpenVinoCarDetector<br/>640×640 · 比赛请求 GPU<br/>PerformanceMode::LATENCY · 2 槽"]
    CORE --> ARM["装甲异步池 · OpenVinoArmorAsyncDetector<br/>每 ROI 320×320 · 比赛请求 NPU<br/>PerformanceMode::THROUGHPUT · 自动 1–16 槽"]
    CAR --> PRE1["图内 PrePostProcessor<br/>BGR u8 NHWC → RGB f32 NCHW / 255"]
    ARM --> PRE2["图内 PrePostProcessor<br/>BGR u8 NHWC → RGB f32 NCHW / 255"]
    PRE1 --> SCH["调度模式"]
    PRE2 --> SCH
    SCH --> S["serial（默认）<br/>逐帧顺序 + 帧内多装甲异步并发"]
    SCH --> P["pipeline（可选）<br/>第 n+1 帧检车与第 n 帧有状态处理重叠<br/>按采集顺序与 stream_generation 写回"]
```

- **模型级异构分工**（见 [cpp/src/openvino_detector.cpp](cpp/src/openvino_detector.cpp) 与 [cpp/src/ov_runtime.cpp](cpp/src/ov_runtime.cpp)）：
  - **整车检测器**（`car_openvino_device` / `--car-device`，比赛模板请求 `GPU`）：单帧全图推理，使用 `PerformanceMode::LATENCY` 压低单帧延迟（回退至 `CPU` 时优先尝试 `SchedulingCoreType::PCORE_ONLY` 绑定性能核），固定分配 **2 个推理槽位**（`kCarSlots = 2`），支撑跨帧流水预取。
  - **装甲板异步检测器**（`armor_openvino_device` / `--armor-device`，比赛模板请求 `NPU`）：按轨迹逐 ROI 静态 reshape 为 `1×3×320×320`，使用 `PerformanceMode::THROUGHPUT` 优先吞吐；`armor_pool_size` 设为 `0` 时读取设备 `optimal_number_of_infer_requests` 并钳制到 `1–16`（显式指定时钳制到 `1–32`），帧内按波次调用 `start_async()` / `wait()` 并发处理所有待查轨迹。
  - **图内预处理融合**：两个模型均通过 OpenVINO `PrePostProcessor` 将 `BGR u8 NHWC → RGB f32 NCHW / 255.0` 融合进编译图，CPU 侧仅做一次 letterbox 填充，降低内存拷贝与前处理开销。
- **调度策略（`serial` vs `pipeline`）**：
  - 默认 **`serial`**：每帧依次完成整车检测、跟踪、帧内多装甲异步推理与投影。当两个模型回退到同一设备（日志标记 `same_device_contention=true`，如开发机 `CPU+CPU`）或相机出帧间隔大于推理耗时时，`serial` 可避免线程争用并保持延迟更稳定。
  - 可选 **`pipeline`**（`--schedule pipeline`，见 [cpp/src/async_pipeline.cpp](cpp/src/async_pipeline.cpp)）：通过双线程有界队列（默认 `max_inflight_frames=2`、`prefetch_car_frames=1`）让第 `n+1` 帧无状态整车检测与第 `n` 帧有状态跟踪/装甲异步推理/投影并行执行，并严格按采集顺序与当前 `stream_generation` 写回状态，回调函数不直接修改共享跟踪状态。
- **设备回退链、严格模式与隔离编译缓存**：
  - 默认自动回退链：`NPU → GPU → CPU`、`GPU → CPU`、`AUTO`/`HETERO → CPU`；追加 `--strict-device` 后禁止回退，设备不可用时直接报 `device_unavailable`。
  - 编译缓存默认位于 `inference.openvino_cache_dir`（`.runtime/ov_cache`），按 `model_tag + shape + precision + device + openvino_version` 分目录隔离保存，缩短 `GPU`/`NPU` 二次启动耗时并防止跨设备、跨版本缓存污染。
- **异构选型与一键回退**：在目标主机上先用 `--probe-devices` 确认可用设备，再用 `tools/nuc_benchmark.py --mode paired` 交替对比 `CPU+CPU`、`GPU+CPU`、`GPU+NPU` 与 `serial`/`pipeline`；若目标设备故障或收益不稳定，可直接回退：
  ```bash
  ./cpp/build/radar_vision_cpp --config configs/offline_video_template.yaml \
    --schedule serial --car-device CPU --armor-device CPU
  ```

### 仓库目录结构

```text
RM27_Radar_Vision/
├── assets/                 # 2026/2027 赛季地图与掩码、示例标定与测试图像
├── config.yaml             # 裸启动默认配置（默认零外发，可直接编辑）
├── configs/                # 离线模板、演示配置、正式比赛配置与双分支同步清单
├── cpp/
│   ├── include/radar/      # C++17 核心头文件
│   ├── src/                # 采集、推理、跟踪、投影、可视化与遥测实现
│   └── tests/              # CTest 算法与契约单元测试
├── docs/                   # 安装说明、标定教程与第三方致谢（及示例图）
├── models/                 # 整车与装甲板 OpenVINO IR 模型与 PyTorch 导出基础
├── python/                 # 标定工具、只读预检、协议自检、串口与会话分析工具
├── scripts/                # 构建、打包、设备规则与桌面入口脚本
├── tests/                  # Python 契约、标定、 CLI 与回放一致性回归测试
├── third_party/            # 工业相机厂商 Python 绑定
├── tools/                  # 基准测试、离线验收、模型转换与双分支核对工具
└── utils/                  # YOLOv5 基础检测工具模块
```

---

## 快速开始

### 1. 环境准备与编译

推荐 **Ubuntu 22.04 + CMake + OpenCV + Eigen3 + yaml-cpp + nlohmann-json + Intel OpenVINO Runtime**（详细安装步骤见 [docs/SETUP.md](docs/SETUP.md)）。

```bash
# 安装基础依赖
sudo apt install build-essential cmake libopencv-dev libeigen3-dev libyaml-cpp-dev nlohmann-json3-dev

# 离线版（仅需 CPU 与系统库，无需 ROS 2）
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release -DRADAR_ENABLE_ROS2=OFF
cmake --build cpp/build --target radar_vision_cpp -j4

# 比赛 / 遥测版（需先 source /opt/ros/humble/setup.bash）
# cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release -DRADAR_ENABLE_ROS2=ON
# cmake --build cpp/build --target radar_vision_cpp -j4
```

### 2. 使用离线模板验机

以下命令仅依赖仓库内置测试图、地图与模型，关闭全部外部通信：

```bash
# 打开双窗口（img 识别画面 + map_main 地图），按 q 或 Esc 退出
./cpp/build/radar_vision_cpp --config configs/offline_video_template.yaml

# 无图形界面冒烟检查（处理 5 帧并打印设备与耗时）
./cpp/build/radar_vision_cpp --config configs/offline_video_template.yaml --headless --frames 5

# 枚举本机可用的 OpenVINO 设备
./cpp/build/radar_vision_cpp --config configs/offline_video_template.yaml --probe-devices
```

### 3. 直接运行根目录配置或回放自有媒体

省略 `--config` 时，程序默认读取根目录 [config.yaml](config.yaml)。**裸启动强制零外发**：若 `config.yaml` 中将 `runtime.profile` 设为 `'competition'` 或 `referee.transport` 不为 `'disabled'`，程序将打印 `[StartupCheck] FAILED` 并以退出码 `2` 拒绝启动。

```bash
# 按根目录 config.yaml 直接启动
./cpp/build/radar_vision_cpp --start-frame 0

# 临时指定视频或静态图片（二者互斥，仅限关闭外发的离线测试）
./cpp/build/radar_vision_cpp --video /path/to/match.mp4 --start-frame 0
./cpp/build/radar_vision_cpp --image /path/to/frame.png
```

> **提示**：命令行切换 `--video` / `--image` **不会**自动替换地图和标定矩阵。核对定位精度前，请确认 `[Startup]` 日志打印的 `side`、`map_season`、`map` 与 `calib` 路径均与当前机位匹配；可在 `config.yaml` 的 `paths.map_presets.<season>` 中配置可选 `calib_red` / `calib_blue` 随 `global.map_season` 自动联动。

### 窗口交互快捷键

| 操作 | 按键 |
| --- | --- |
| 暂停或继续、单步前进 | 空格、`n` |
| 后退 / 前进 30 帧、回到起始帧 | `[`、`]`、`r` |
| 调整回放倍速、切换循环播放 | `+` / `-`、`l` |
| 保存当前快照、退出程序 | `s`、`q` / `Esc` |

---

## 配置与参数

### 配置文件职责

| 文件 | 用途 |
| --- | --- |
| [config.yaml](config.yaml) | 本地日常运行默认配置，支持编辑 `global.map_season`（`'2027'` / `'2026'` / `'ultra2025'` / `'custom'`）与 `paths.map_presets` 联动标定；默认 `referee.transport: 'disabled'`，推理设备默认优先 `GPU`+`NPU`（`openvino_device: 'CPU'` 兜底，不可用自动回退 CPU） |
| [configs/offline_video_template.yaml](configs/offline_video_template.yaml) | 固定离线演示与打包模板（`profile: 'demo'`、`map_season: '2027'`、`GPU`+`NPU` 自动回退 `CPU`、`disabled`） |
| [configs/demo.yaml](configs/demo.yaml) | 本地演示与调试配置（仅 `main`；`GPU`+`NPU` 自动回退 `CPU`） |
| [configs/competition.yaml](configs/competition.yaml) | 正式赛场配置（`profile: 'competition'`、`camera_mode: 'hik'`、`car: GPU`、`armor: NPU`、`referee.transport: 'radio_ros'`，必须显式通过 `--config` 启动） |

### 核心默认参数（以 `configs/competition.yaml` / `offline_video_template.yaml` 为准）

| 类别 | 参数键 | 默认值 | 说明 |
| --- | --- | --- | --- |
| 推理输入 | `car_img_size` / `algorithm.armor_roi.size` | `[640, 640]` / `320` | C++ 整车与单 ROI 静态 reshape 尺寸（`armor_img_size: [1280, 1280]` 仅保留给传统 Python 拼图路径） |
| 推理设备 | `car_openvino_device` / `armor_openvino_device` | 整车 `GPU` / 装甲 `NPU`（`openvino_device: 'CPU'` 兜底） | 整车 `LATENCY`（2 槽）/ 装甲 `THROUGHPUT`（自动 `1–16` 槽）；电脑识别不到设备或驱动时自动按 `GPU → CPU`、`NPU → GPU → CPU` 回退 CPU |
| 检测与跟踪 | `high_confidence` / `low_confidence` | `0.30` / `0.10` | 两级匈牙利关联置信度阈值 |
| 装甲确认 | `armor_conf_threshold` / `allowed_numbers` | `0.32` / `[1, 3, 4, 7]` | 2027 有效标记角色集合（其余类别不进入正式输出） |
| 身份平滑 | `identity.decay` / `min_confidence` | `0.85` / `0.60` | 指数衰减与确认置信度门槛 |
| 定位锚点 | `projection.point_source` / `(car_x_ratio, car_y_ratio)` | `car_bottom` / `(0.5, 0.92)` | 默认车框底部中心偏上取点 |
| 通信策略 | `referee.publish_policy` / `telemetry_rate_hz` | `fresh_measured_only` / `20.0` | 仅新鲜实测标为有效；无线电侧独立限频 4.8 Hz |
| 盲区预测 | `blind_zone.enabled` / `roles` | `false` / `[1, 7]` | 需配合场地盲区配置显式开启 |

### 常用命令行参数

```text
--config PATH          配置文件路径（默认 config.yaml）
--video PATH           临时覆盖测试视频（与 --image 互斥，强制零外发）
--image PATH           临时覆盖测试图片（与 --video 互斥，强制零外发）
--start-frame N        视频起始帧号（越界或损坏直接报错退出）
--frames N             最大处理帧数（0 为不限）
--headless             无界面模式运行
--schedule MODE        推理调度：serial（默认）| pipeline
--car-device DEV       覆盖整车推理设备：CPU | GPU | NPU | AUTO
--armor-device DEV     覆盖装甲异步池设备：CPU | GPU | NPU | AUTO
--armor-pool-size N    装甲板异步请求池大小（0 自动钳制 1–16，显式钳制 1–32）
--strict-device        禁用自动设备回退，不可用时报错 device_unavailable
--probe-devices        枚举可用 OpenVINO 设备后退出
--diag-jsonl PATH      导出逐帧结构化诊断日志（默认关闭）
```

---

## 场地标定

首次标定请先固定相机支架、焦距、分辨率与裁剪方式，并使用同一份配置完成标定、预检和运行。

[![双层标定实拍示例，白色 0–5 为地面层，绿色 0–5 为高台层，左右同色同号配对](docs/images/ultra2025_calibration.png)](docs/images/ultra2025_calibration.png)

*上图为 2025 赛季公开赛场蓝方录像第 100 帧与配套竖向地图。白色 0–5 为地面层，绿色 0–5 为高台层，左右按同色同号一一配对（完整 12 对坐标与验收步骤见 [docs/CALIBRATION.md](docs/CALIBRATION.md)）。2027 场地须重新采集，不得复用示例坐标。*

| 操作步骤 | 相机画面 | 地图窗口 |
| --- | --- | --- |
| 开始标定 | 冻结清晰帧，核对「对方」阵营选项 | 确认赛季、朝向与己方颜色（`R`/`B`） |
| 地面层（高度 0，白色） | 选取分散的地面标线折角，避开坡面与车体 | 按相同编号依次点击对应地图拐角（默认至少 4 对，推荐 6 对） |
| 高台层（高度 1，绿色） | 选取中央高台水平面上分散的标线折角 | 切换高度后从 0 重新配对，避开护栏顶与前哨站顶部 |
| 保存与验收 | 可拖动修正错点或点击「撤回」 | 保存生成同代 `.npy`、`_points.npz`、`.meta.json`，再用独立留出地标核验 |

标定工具默认拒绝覆盖仓库示例资产与受控 YAML，请将输出写入可写目录（如 `.runtime/calibration/`）：

```bash
# 仅检查标定输入是否有效（不弹窗）
python3 -B python/calibration.py --config .runtime/field.yaml --check-input-only

# 打开交互标定窗口并写入独立输出路径
python3 -B python/calibration.py --config .runtime/field.yaml --output .runtime/calibration/calib_blue.npy --no-update-config

# 运行只读预检确认标定元数据、掩码哈希与模型一致
python3 -B python/preflight_check.py --config .runtime/field.yaml --json
```

---

## 部署与测试

### 自动化测试与离线验收

```bash
# 1. C++ 核心单元与契约测试
ctest --test-dir cpp/build --output-on-failure

# 2. Python 契约、标定、CLI 与回放一致性测试
PYTHONPATH=python:. python3 -m pytest -q \
  tests/test_m0_replay_and_sync.py \
  tests/test_p0_cli_and_input_validation.py \
  tests/test_p1_calibration_and_matching.py \
  tests/test_p2_runtime_controls_and_alignment.py \
  tests/test_v1_system_contracts.py \
  tests/test_monocular_occlusion.py

# 3. 一键离线验收（含预检、坏输入拒收、协议内存回环、回放与双窗口检测）
python3 -B tools/offline_acceptance.py --check-windows

# 4. 2027 通信协议纯内存回环自检（零硬件触碰）
python3 -B python/protocol_selftest.py --json

# 5. 生成离线部署包与 SHA-256 清单
bash scripts/package_v1.sh --out-dir .runtime/dist
```

### 验证范围与待实机验收项

| 项目 | 当前状态 | 说明 |
| --- | --- | --- |
| 离线 C++17 核心构建、CTest、Python 契约测试 | 已验证（开发机 CPU） | `RADAR_ENABLE_ROS2=OFF` 与 `ON` 双模式编译、离线回放与打包通过 |
| 2027 协议格式与 4.8 Hz 限频逻辑 | 已内存回环验证 | 仅覆盖纯内存自检，未连接真实无线电与裁判系统 |
| Intel Core Ultra 5 225H GPU/NPU 实测吞吐 | **待上机验证** | 请按 [docs/SETUP.md](docs/SETUP.md#现场部署与上机检查) 运行配对基准确定最优设备布局 |
| 海康工业相机 MVS SDK 实机取流 | **待上机验证** | 需安装 `/opt/MVS`、填写唯一 `device_serial` 并完成长时间烤机 |
| 2027 真实赛场机位标定与独立留出误差 | **待上机验证** | 赛前须实地采集三件套标定并核验厘米误差 |
| 正式比赛裁判链路联调 | **待上机验证** | 须在授权调试窗口单独验收 |

---

## 开源致谢

本项目为珠海科技学院征途 Uprising 战队在开源社区基础上的工程重构与功能扩展，衷心感谢以下项目与团队：

- 感谢[江南大学 SHARK](https://github.com/JNU-SHARK/shark-radar-vision) 开放视觉工程与基础检测权重，本项目沿用了其两级检测、灯条校验与双层单应性投影思路。
- 感谢[香港科技大学 ENTERPRIZE](https://github.com/hkustenterprize/RM2025-Radar-Algorithm) 的级联跟踪、轨迹与编号解耦及身份分配设计参考。
- 感谢[香港科技大学（广州）PnX](https://github.com/PnX-HKUSTGZ/RoboMaster-2026-Radar-Recognition) 的定位取点、历史投票平滑与盲区预测思路。
- 感谢[成都大学 Ultra 公开数据集](https://github.com/NGC2237plus/Ultra-Radar-Dataset-2025) 提供的公开比赛录像与配套地图，用于本文标定示例与离线回放测试。
- 感谢 [Ultralytics YOLOv5](https://github.com/ultralytics/yolov5)、[Intel OpenVINO](https://github.com/openvinotoolkit/openvino)、[OpenCV](https://opencv.org/)、[Eigen](https://eigen.tuxfamily.org/)、[yaml-cpp](https://github.com/jbeder/yaml-cpp)、[nlohmann/json](https://github.com/nlohmann/json) 等开源项目。

完整第三方来源、依赖清单与许可证说明见 [docs/ACKNOWLEDGMENTS.md](docs/ACKNOWLEDGMENTS.md)，本项目许可协议见 [LICENSE](LICENSE)。
