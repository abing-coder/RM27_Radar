# 安装、回放与设备检查

以下命令以 Ubuntu 22.04、Python 3.10 和源码仓库根目录为例。只跑 C++ 测试图可以跳过控制台和仿真依赖。使用离线包时直接运行包内的可执行文件，包内不含源码、Gazebo 场景或原始比赛视频。

## C++ 视觉核心

```bash
sudo apt install build-essential cmake libopencv-dev libeigen3-dev libyaml-cpp-dev nlohmann-json3-dev
```

另需安装带 C++ 开发文件的 Intel OpenVINO Runtime。CMake 会搜索 `/opt/intel/openvino*/runtime/cmake`。自定义位置可在配置命令后加 `-DOpenVINO_DIR=/实际路径/runtime/cmake`，目录内应有 `OpenVINOConfig.cmake`。Python 包与 CMake 找到的运行时可能不同，请用实际二进制检查设备。

按[项目首页](../README.md)编译或解压离线包后，可以先跑仓库自带的测试图。两条命令都使用离线配置。

```bash
./cpp/build/radar_vision_cpp --config configs/offline_video_template.yaml --probe-devices
./cpp/build/radar_vision_cpp --config configs/offline_video_template.yaml --headless --frames 5
```

已提供车体和装甲 OpenVINO IR。需要重新转换自有模型时，在源码目录运行 `python tools/onnx2openvino.py --help`，保留原权重和类别顺序供对照。

## 控制台和录像

```bash
sudo apt install python3-venv
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-nuc.txt 'setuptools<81'
bash scripts/start_launcher.sh
```

启动脚本优先使用仓库的 `.venv`，否则使用当前环境的 `python3`。离线模板为蓝方、测试图、CPU 推理。选择录像后可暂停、逐帧和跳转。自备视频要匹配相机分辨率、阵营、地图和标定。

- [Ultra 录像来源](ACKNOWLEDGMENTS.md)中的指定录像使用文件名 `ultra2025_match.mp4`。控制台与基准工具核对文件哈希后，只在蓝方离线模式下读取录像旁 `calibration/` 内的 `blue.npy`、`map.jpg`、`map_blue.jpg` 和 `map_mask.ultra2025.png`。
- 实车使用 `main`。在「一键自检与设备诊断」检查设备，在「单目标定」重新采点并核对地图落点。接入工业相机需要对应厂商 SDK。比赛配置请求 GPU 检车、NPU 检装甲，实际设备以编译报告为准。离线构建不包含 ROS 裁判通信。详见[单目标定流程](MONOCULAR_OPERATOR_SOP.md)和[操作手册](V1_OPERATOR_MANUAL.md)。

## 比较 OpenVINO 调度

准备一段有可识别机器人的录像，将下方路径换成本地文件，并使用未使用过的输出目录。

- **单轮初筛**（控制台「一键自检与设备诊断」默认使用此模式，不会生成正式 `recommended_overlay.yaml`）：

```bash
out=$(mktemp -d)
.venv/bin/python tools/nuc_benchmark.py --mode screen --video /path/to/match.mp4 \
  --start-frame 1500 --frames 40 --cpp-bin ./cpp/build/radar_vision_cpp --out-dir "$out"
```

- **配对复测**（AB/BA 交替 3 轮，每轮预热 20 帧后测量 150 帧，分别评估设备布局与跨帧 `pipeline`）：

```bash
out=$(mktemp -d)
.venv/bin/python tools/nuc_benchmark.py --mode paired --video /path/to/match.mp4 \
  --start-frame 1500 --warmup-frames 20 --frames 150 --repeats 3 --pool-size 16 \
  --layouts CPU+CPU,GPU+CPU,GPU+NPU \
  --cpp-bin ./cpp/build/radar_vision_cpp --out-dir "$out"
```

在 `main` 上对照比赛设备布局时，追加 `--deploy-config configs/competition.yaml`。仿真分支没有此文件。指定不存在的配置会报错。部署对照只验证设备、调度和有效请求池，无法替代工业相机采集和正式比赛环境的验证。

`--pool-size 16` 固定本次实验的请求池。运行时未指定池大小或设为 0 时按设备建议值选择，范围为 1 到 16。比较同设备的两种调度时，工具检查实际池大小和严格设备模式是否一致。

查看输出目录中的 `benchmark.json` 和 `benchmark_summary.md`。

- 帧龄定义为同一单调时钟下 `publish_mono_ms - capture_mono_ms`（仅量到软件发布打点，不等同于裁判接收延迟）。
- 每轮逐帧核对处理序号、视频源帧和时间线。预热后必须还有有效实测（`steady_measured_slots`）。缺失或重复的轮次不能拼成有效对照。
- 稳态 FPS（`steady_fps`）基于预热后的帧跨度计算；进程 FPS（`wall_fps`）包含进程启动耗时。
- 默认可配置工程门槛（非比赛规则）：同输入 `compare_replay_outputs.py --require-measured` 零差异、至少 3 对且每对合格、P95 改善中位数 >= 10%、稳态 FPS 降幅中位数 <= 5%、任一轮 P95 或 P99 退化 <= 10%。推荐文件标记 `auto_apply: false`，不会自动改写正式配置。
- 严格模式 `--strict-device` 在缺少 GPU/NPU 时记为 `unavailable`，不会回退到 CPU 冒充异构成绩。

默认 `serial` 依次处理每帧，帧内多个装甲区域仍异步推理。`pipeline` 让下一帧车体检测与当前帧有状态处理重叠。若帧龄变大、结果不一致、设备故障或收益不稳定，保留或立即回退原方案：

```bash
./cpp/build/radar_vision_cpp --config configs/offline_video_template.yaml \
  --schedule serial --car-device CPU --armor-device CPU
```

开发机 CPU 实测与选型依据见[OpenVINO 调度报告](OPENVINO_SCHEDULING_REPORT.md)，现场检查清单见 [NUC 操作卡](NUC_225H_OPERATOR_CARD.md)。

## Gazebo 依赖

仅 `sim/gazebo` 需要。安装 ROS 2 Humble 后，在使用系统 Python 的终端准备仿真依赖，按仿真分支首页启用 ROS 构建。

```bash
sudo apt install gazebo ros-humble-gazebo-ros-pkgs ros-humble-sensor-msgs xvfb \
  python3-opencv python3-numpy python3-pil python3-yaml python3-scipy
source /opt/ros/humble/setup.bash
```
