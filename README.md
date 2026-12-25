# 征途 Uprising · RoboMaster 单目雷达站 Gazebo 仿真平台

珠海科技学院征途 Uprising 战队开发的 RoboMaster 2027 赛季单目雷达站闭环仿真与评估平台。系统基于 **Gazebo Classic 11 + ROS 2 Humble + C++17 + OpenVINO**，以虚拟单目高清相机观察红蓝双方各四辆机器人（1、3、4、7 号），在与视觉感知严格隔离的旁路中读回真实位姿并按图像时间戳配对，用于在离线赛场环境下定位漏检、车号混淆、遮挡偏移与延迟问题。

[系统架构](#系统架构) · [快速运行](#快速运行) · [对照地图与指标](#对照地图与指标) · [场地标定与回放](#场地标定与回放) · [无界面评估与测试](#无界面评估与测试) · [开源致谢](#开源致谢)

> 本仓库采用单目录双分支维护：请勿整分支互合；切换分支后须重新执行 CMake 配置与编译。

| 分支 | 定位 | 关键差异 |
| --- | --- | --- |
| **`sim/gazebo`（当前分支）** | Gazebo 虚拟赛场与闭环对照评估 | 含隔离世界生成、6-DOF 巡逻、虚拟高清相机、旁路真值读回、对照地图与 2027 规则回放 |
| **`main`** | 赛场部署、离线图片与录像回放 | 支持海康 MVS 工业相机、正式比赛配置与 ROS 2 遥测解耦发布 |

---

## 系统架构

系统严格划分为 **Gazebo 场景层**、**共享 C++17 视觉感知核心（零真值泄漏）** 与 **旁路真值读回和评估层** 三个解耦子系统：

```mermaid
flowchart TD
    subgraph GZ["1. Gazebo Classic 11 虚拟赛场层"]
        G1["rmuc2027_official 官方 3D 场地"]
        G2["shared_2026 八车共享车模<br/>match_2027 6-DOF 巡逻"]
        G3["虚拟高清侧移相机<br/>rm27_s98_hd_offset · 3200×2000"]
        G1 --> G3
        G2 --> G3
    end

    subgraph CV["2. 共享 C++17 + OpenVINO 视觉核心（零真值泄漏）"]
        V1["FrameSource (ROS 2 图像订阅)"]
        V2["整车检测与装甲异步池<br/>serial 默认 / pipeline 重叠"]
        V3["VehicleTracker + 颜色记忆 + IdentityManager"]
        V4["shared_fused 融合投影<br/>遮挡感知双层选层 + 世界滤波"]
        V5["OpenCV 识别窗 img + 遥测/评估帧发布"]
        V1 --> V2 --> V3 --> V4 --> V5
    end

    subgraph EV["3. 旁路真值读回与时间对齐评估层"]
        E1["sim_patrol_and_eval.py<br/>GetEntityState 真值缓存"]
        E2["按图像时间戳配对<br/>分离四态与敌我口径"]
        E3["sim_compare_map.py<br/>对照地图"]
        E4["eval.jsonl 与 rule_replay_2027.py<br/>链路延迟/丢包回放"]
        E1 --> E2
        E2 --> E3
        E2 --> E4
    end

    G3 -- "/radar/camera/image_raw" --> V1
    G2 -- "/clock" --> V1
    G2 -- "GetEntityState (仅评估端)" --> E1
    V5 -- "/rm_radar_sim/eval_frame & /rm_radar_algorithm/telemetry" --> E2
```

### 真值隔离与处理链路

1. **隔离场景生成与资产校验**：启动脚本 [scripts/sim_radar.sh](scripts/sim_radar.sh) 先通过 `sim/scripts/sim_assets.py` 核对外部缓存（默认 `~/.cache/rm27-radar-assets`）中的共享 CAD 网格和仿真专用检测模型 SHA-256，随后在隔离运行目录生成世界、模型、红蓝双层标定矩阵 `arrays_sim_{blue,red}.npy` 与 `camera_profile.json` 哈希清单。缺件或校验失败时在启动 Gazebo 前直接中止，不会静默回退旧车模或比赛权重。
2. **图像流与共享感知核心**：视觉核心通过 `/radar/camera/image_raw` 接收相机帧，按帧顺序执行（`serial` 默认）或跨帧重叠执行（`pipeline`）两级 OpenVINO 推理。轨迹管理（`BoxKalman` + 高低阈值级联匹配）与角色身份（2027 角色 `[1, 3, 4, 7]` 全局唯一槽位分配）分离管理，默认采用 `shared_fused` 遮挡感知双层选层策略（可经 `--no-occlusion-aware` 切换回退）。
3. **旁路真值读回与严格时间配对**：[sim/scripts/sim_patrol_and_eval.py](sim/scripts/sim_patrol_and_eval.py) 独立驱动 6-DOF 闭环巡逻并通过 Gazebo `GetEntityState` 缓存各车真实位姿，**真实位姿绝不进入视觉检测、跟踪、身份分配或定位算法**。评估端仅按视觉帧携带的图像采集时间戳与真值缓存配对，无可靠时间配对时误差显式留空。
4. **规则回放与诊断输出**：支持逐帧写入 `eval.jsonl` 并由 `sim/scripts/rule_replay_2027.py` 在指定链路延迟与丢包率下模拟 2027 赛场标记进度结算，区分视觉定位误差与通信链路影响。

### 核心模块一览

| 模块路径 | 职责 |
| --- | --- |
| [cpp/src/](cpp/src) | 与 `main` 共享的 C++17 核心（推理、调度、跟踪、颜色、身份、投影、滤波、遥测） |
| [scripts/sim_radar.sh](scripts/sim_radar.sh) | 仿真一键启动入口、隔离运行目录准备、进程生命周期与退出清理 |
| [sim/scripts/sim_assets.py](sim/scripts/sim_assets.py) | 共享 CAD 网格与仿真权重完整性/SHA-256 校验 |
| [sim/scripts/generate_sim_assets.py](sim/scripts/generate_sim_assets.py) | 隔离世界、车模、高清相机与解析双层标定生成 |
| [sim/scripts/sim_scenes.py](sim/scripts/sim_scenes.py) · [robot_profiles.py](sim/scripts/robot_profiles.py) | `match_2027` 比赛巡逻 6-DOF 路线与 `shared_2026` 包络/装甲锚点定义 |
| [sim/scripts/sim_camera_profiles.py](sim/scripts/sim_camera_profiles.py) · [sim_armor_module.py](sim/scripts/sim_armor_module.py) | 高清机位/护栏配置与 15° 近似点阵装甲模块 |
| [sim/scripts/convert_shared_robot.py](sim/scripts/convert_shared_robot.py) | 本地 CAD STEP → 分级材质 STL 网格转换工具 |
| [sim/scripts/sim_patrol_and_eval.py](sim/scripts/sim_patrol_and_eval.py) · [sim_eval.py](sim/scripts/sim_eval.py) | 巡逻控制、真值读回、时间配对与统一口径评估 |
| [sim/scripts/sim_compare_map.py](sim/scripts/sim_compare_map.py) · [rule_replay_2027.py](sim/scripts/rule_replay_2027.py) | 实时真值对照地图渲染与 2027 通信链路规则回放 |
| [sim/scripts/audit_field_terrain.py](sim/scripts/audit_field_terrain.py) · [audit_map_projectors.py](sim/scripts/audit_map_projectors.py) | 官方场地碰撞网格扫掠审计与双层投影选层审计 |

### OpenVINO 异构推理与调度策略

两个检测模型共享同一个 `ov::Core`，但各自独立编译、独立指派执行设备并分别配置性能模式，从而在 Core Ultra 等异构主机上同时跑满 `GPU` 与 `NPU`：

```mermaid
flowchart LR
    CORE["共享 ov::Core"]
    CORE --> CAR["整车检测 · OpenVinoCarDetector<br/>仿真 480×768 / 实车 640×640<br/>LATENCY · 2 槽"]
    CORE --> ARM["装甲异步池 · OpenVinoArmorAsyncDetector<br/>仿真 ROI 160×160 / 实车 320×320<br/>THROUGHPUT · 自动 1–16 槽"]
    CAR --> PRE1["图内 PrePostProcessor<br/>BGR u8 NHWC → RGB f32 NCHW / 255"]
    ARM --> PRE2["图内 PrePostProcessor<br/>BGR u8 NHWC → RGB f32 NCHW / 255"]
    PRE1 --> SCH["调度模式"]
    PRE2 --> SCH
    SCH --> S["serial（默认）<br/>逐帧顺序 + 帧内多装甲异步并发"]
    SCH --> P["pipeline（可选）<br/>第 n+1 帧检车与第 n 帧有状态处理重叠<br/>按采集顺序与 stream_generation 写回"]
```

- **模型级异构分工**（见 [cpp/src/openvino_detector.cpp](cpp/src/openvino_detector.cpp) 与 [cpp/src/ov_runtime.cpp](cpp/src/ov_runtime.cpp)）：
  - **整车检测器**（`car_openvino_device` / `--car-device`，比赛端请求 `GPU`）：单帧全图推理，仿真专用权重输入为 `480×768`（通用实车权重为 `640×640`），使用 `PerformanceMode::LATENCY` 压低单帧延迟（回退至 `CPU` 时优先尝试 `SchedulingCoreType::PCORE_ONLY` 绑定性能核），固定分配 **2 个推理槽位**（`kCarSlots = 2`），支撑跨帧流水预取。
  - **装甲板异步检测器**（`armor_openvino_device` / `--armor-device`，比赛端请求 `NPU`）：按轨迹逐 ROI 静态 reshape（仿真专用权重为 `1×3×160×160`，实车默认为 `1×3×320×320`），使用 `PerformanceMode::THROUGHPUT` 优先吞吐；`armor_pool_size` 设为 `0` 时读取设备 `optimal_number_of_infer_requests` 并钳制到 `1–16`（显式指定时钳制到 `1–32`），帧内按波次调用 `start_async()` / `wait()` 并发处理所有待查轨迹。
  - **图内预处理融合**：两个模型均通过 OpenVINO `PrePostProcessor` 将 `BGR u8 NHWC → RGB f32 NCHW / 255.0` 融合进编译图，CPU 侧仅做一次 letterbox 填充，降低内存拷贝与前处理开销。
- **调度策略（`serial` vs `pipeline`）**：
  - 默认 **`serial`**：每帧依次完成整车检测、跟踪、帧内多装甲异步推理与投影。当两个模型解析到同一设备（日志标记 `same_device_contention=true`，如开发机 `CPU+CPU`）或仿真相机出帧间隔大于推理耗时时，`serial` 可避免线程争用并保持延迟更稳定。
  - 可选 **`pipeline`**（`--schedule pipeline`，见 [cpp/src/async_pipeline.cpp](cpp/src/async_pipeline.cpp)）：通过双线程有界队列（默认 `max_inflight_frames=2`、`prefetch_car_frames=1`）让第 `n+1` 帧无状态整车检测与第 `n` 帧有状态跟踪/装甲异步推理/投影并行执行，并严格按采集顺序与当前 `stream_generation` 写回状态，回调函数不直接修改共享跟踪状态。
- **设备回退链、严格模式与隔离编译缓存**：
  - 默认自动回退链：`NPU → GPU → CPU`、`GPU → CPU`、`AUTO`/`HETERO → CPU`；追加 `--strict-device` 后禁止回退，设备不可用时直接报 `device_unavailable`。
  - 编译缓存默认位于 `inference.openvino_cache_dir`（`.runtime/ov_cache`），按 `model_tag + shape + precision + device + openvino_version` 分目录隔离保存，缩短 `GPU`/`NPU` 二次启动耗时并防止跨设备、跨版本缓存污染。
- **异构选型与一键回退**：在目标主机上先用 `--probe-devices` 确认可用设备，再用 `tools/nuc_benchmark.py --mode paired` 交替对比 `CPU+CPU`、`GPU+CPU`、`GPU+NPU` 与 `serial`/`pipeline`；若目标设备故障或收益不稳定，可直接回退至 `--schedule serial --car-device CPU --armor-device CPU`。

### 仓库目录结构

```text
RM27_Radar_Vision/
├── assets/                 # 2026/2027 赛季地图与掩码、测试图像
├── config.yaml             # 离线裸跑默认配置（默认零外发，可直接编辑）
├── configs/                # 仿真配置、身份对照覆盖配置、离线模板与双分支清单
├── cpp/
│   ├── include/radar/      # C++17 核心头文件
│   ├── src/                # 采集、推理、跟踪、投影、可视化与遥测实现
│   └── tests/              # CTest 单元测试与回归夹具（含 fixtures/）
├── docs/                   # 安装说明、标定教程与第三方致谢（及示例图）
├── models/                 # 基础检测模型与转换基础代码
├── python/                 # 标定工具、只读预检、协议自检与会话分析工具
├── scripts/                # 构建、打包与仿真一键启动脚本
├── sim/
│   ├── README.md           # 仿真资产准备、参数与评估口径详述
│   ├── gazebo/             # 官方 3D 场地模型与静态材质
│   └── scripts/            # 场景生成、车模转换、巡逻评估与规则回放脚本
├── tests/                  # 共享算法与仿真契约 pytest 回归测试
└── tools/                  # 基准测试、离线验收、模型转换与双分支核对工具
```

---

## 快速运行

推荐环境：**Ubuntu 22.04 + ROS 2 Humble + Gazebo Classic 11 + CMake + OpenCV + Eigen3 + yaml-cpp + nlohmann-json + Intel OpenVINO Runtime**（依赖安装见 [docs/SETUP.md](docs/SETUP.md)）。

### 1. 准备并校验外部资产

共享 CAD 网格和仿真专用检测权重未随 Git 分发，默认存放在 `~/.cache/rm27-radar-assets`（可通过环境变量 `RM27_ASSET_CACHE_DIR` 指定）。完整本地转换与采集步骤见 [sim/README.md](sim/README.md#外部资产准备与缺件排查)。

```bash
source /opt/ros/humble/setup.bash
python3 -B sim/scripts/sim_assets.py --json
```

确认输出 `"ok": true` 后继续。

### 2. 编译（启用 ROS 2）并启动仿真

```bash
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release -DRADAR_ENABLE_ROS2=ON
cmake --build cpp/build --target radar_vision_cpp -j4
bash scripts/sim_radar.sh
```

默认以蓝方高清侧移机位（`rm27_s98_hd_offset`，3200×2000）观察双方各四辆车（1、3、4、7 号）巡逻。终端按 `Ctrl+C` 结束整套仿真。

| 常见需求 | 在 `bash scripts/sim_radar.sh` 后追加 |
| --- | --- |
| 冻结八车，核对初始落点与识别 | `--freeze` |
| 切换红方雷达机位 | `--side R` |
| 仅保留相机与地图窗口，关闭 Gazebo 三维窗口 | `--no-gazebo-gui` |
| 切换标准中心高清机位做对照 | `--camera-profile rm27_s98_hd` |
| 关闭遮挡感知，回退旧选层方式 | `--no-occlusion-aware` |
| 切换调度方式或记录时间线 | `--schedule serial\|pipeline --timeline-jsonl PATH` |

---

## 对照地图与指标

- **青色空心圈**：与视觉帧图像时间戳对齐的 Gazebo 真实位置。
- **橙色实心点**：视觉当前帧有效实测位置（`measured`），白线连接同一车号的实测与真实位置。白线较长时请先核对 `img` 中的识别编号，排除车号错绑后再分析投影误差。
- **紫色叉号**：遮挡保持（`occlusion_hold`）或盲区预测（`blind_prediction`），与当前帧实测分开统计。
- **指标口径**：同时关注真值可用率 `gt_rate = G/N`、配对覆盖率 `cov = P/G`、实测配对率 `pair_rate = P/M` 以及配对样本的 `mean_cm`、`med_cm`、`p95_cm`。无有效配对时误差为空，不代表零误差。详细字段表见 [sim/README.md](sim/README.md#保存一次无界面测试)。

---

## 场地标定与回放

正常启动仿真时，脚本会自动生成并校验当前机位的红蓝双层标定，**无需手动选点**。如需练习交互式双层标定（或标定实拍录像），参考下方示例：

[![双层标定实拍示例，白色 0–5 为地面层，绿色 0–5 为高台层，左右同色同号配对](docs/images/ultra2025_calibration.png)](docs/images/ultra2025_calibration.png)

*上图为 2025 赛季公开赛场蓝方录像第 100 帧与配套竖向地图，白色 0–5 为地面层，绿色 0–5 为高台层，左右同色同号一一配对（完整步骤见 [docs/CALIBRATION.md](docs/CALIBRATION.md)）。虚拟机位手动标定说明与已知退出注意事项见 [sim/README.md](sim/README.md#虚拟机位标定)。*

### 无需 Gazebo 直接回放录像或图片

完成 C++ 构建后，省略 `--config` 默认读取根目录 [config.yaml](config.yaml)（裸跑强制零外发，切换 `global.map_season` 可通过 `paths.map_presets` 自动绑定 `calib_red`/`calib_blue`）：

```bash
./cpp/build/radar_vision_cpp --config configs/offline_video_template.yaml
./cpp/build/radar_vision_cpp --video /path/to/match.mp4 --start-frame 0
./cpp/build/radar_vision_cpp --image /path/to/frame.png
```

---

## 无界面评估与测试

```bash
# 保存 60 帧无界面对照图、逐帧 JSONL 与运行配置
out=$(mktemp -d)
bash scripts/sim_radar.sh --side B --headless --frames 60 --compare-map \
  --run-dir "$out/run" --eval-jsonl "$out/eval.jsonl" --save-dir "$out"

# C++ 单元测试（含共享算法与遮挡投影回归）
cmake -S cpp -B /tmp/rm27_build_sim_off -DCMAKE_BUILD_TYPE=Release -DRADAR_ENABLE_ROS2=OFF
cmake --build /tmp/rm27_build_sim_off -j"$(nproc)"
ctest --test-dir /tmp/rm27_build_sim_off --output-on-failure

# Python 契约与仿真门禁测试
PYTHONPATH=python:sim/scripts:. python3 -m pytest -q \
  tests/test_m0_replay_and_sync.py \
  tests/test_high_fidelity_sim_only.py \
  tests/test_monocular_occlusion.py \
  tests/test_p0_cli_and_input_validation.py \
  tests/test_v1_system_contracts.py
```

**验证范围与限制**：仿真使用简化组合 CAD 车模、近似点阵字模与仿真专用检测权重，**所有仿真精度和帧率结果仅用于离线回归与算法对照，不能代替实车相机、真实赛场标定、目标主机 GPU/NPU 以及正式裁判链路的现场验收**。

---

## 开源致谢

本项目为珠海科技学院征途 Uprising 战队在开源社区基础上的工程重构与仿真平台构建，衷心感谢以下项目与团队：

- 感谢[江南大学 SHARK](https://github.com/JNU-SHARK/shark-radar-vision) 开放视觉工程与基础检测权重，本项目沿用了其两级检测、灯条校验与双层单应性投影思路。
- 感谢[香港科技大学 ENTERPRIZE](https://github.com/hkustenterprize/RM2025-Radar-Algorithm) 的级联跟踪、轨迹与编号解耦及身份分配设计参考。
- 感谢[香港科技大学（广州）PnX](https://github.com/PnX-HKUSTGZ/RoboMaster-2026-Radar-Recognition) 的定位取点、历史投票平滑与盲区预测思路。
- 感谢[成都大学 Ultra 公开数据集](https://github.com/NGC2237plus/Ultra-Radar-Dataset-2025) 提供的公开比赛录像与配套地图，用于本文标定示例与离线回放测试。
- 场地模型沿用 [RM27_DRONE](https://github.com/abing-coder/RM27_DRONE) 的转换成果；仿真共享车模组合使用了安徽信息工程学院 [Artisans](https://bbs.robomaster.com/article/1685269?source=8) 的底盘与浙江大学 [Hello World](https://bbs.robomaster.com/article/1937989?source=11) 的云台（仓库仅含转换脚本，不分发原始 STEP 或网格）。
- 感谢 [ROS 2](https://github.com/ros2/ros2)、[Gazebo Classic](https://github.com/gazebosim/gazebo-classic)、[Ultralytics YOLOv5](https://github.com/ultralytics/yolov5)、[Intel OpenVINO](https://github.com/openvinotoolkit/openvino) 与 [OpenCV](https://opencv.org/) 等开源项目。

完整第三方来源、依赖清单与许可证说明见 [docs/ACKNOWLEDGMENTS.md](docs/ACKNOWLEDGMENTS.md)，本项目许可协议见 [LICENSE](LICENSE)。
