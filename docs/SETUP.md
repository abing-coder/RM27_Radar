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

准备一段有可识别机器人的录像，将下方路径换成本地文件。选择未使用过的输出目录。

```bash
out=$(mktemp -d)
echo "$out"
.venv/bin/python tools/nuc_benchmark.py --video /path/to/match.mp4 \
  --start-frame 0 --frames 60 --out-dir "$out"
```

查看输出目录中的 `benchmark.json`，先检查实际设备、输出一致性和丢帧，再对照相同设备与请求池的 `e2e_wall_ms_p95` 和 `wall_fps`。前者衡量采集到发布打点的帧龄，后者包含进程启动耗时。短片只适合初筛。推荐文件不会自动应用。

默认 `serial` 依次处理每帧，装甲请求仍可并发。用 `--schedule pipeline` 试验跨帧重叠。帧龄变大、结果不一致或收益不稳定时，移除试验覆盖并显式传 `--schedule serial`。设备不可用时，离线测试可另加 `--car-device CPU --armor-device CPU`。现场选型请在目标机复测，参见 [NUC 操作卡](NUC_225H_OPERATOR_CARD.md)。

## Gazebo 依赖

仅 `sim/gazebo` 需要。安装 ROS 2 Humble 后，在使用系统 Python 的终端准备仿真依赖，按仿真分支首页启用 ROS 构建。

```bash
sudo apt install gazebo ros-humble-gazebo-ros-pkgs ros-humble-sensor-msgs xvfb \
  python3-opencv python3-numpy python3-pil python3-yaml python3-scipy
source /opt/ros/humble/setup.bash
```
