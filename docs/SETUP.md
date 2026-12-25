# 安装、回放与设备检查

以下命令以 Ubuntu 22.04、Python 3.10 和源码仓库根目录为例。只跑 C++ 测试图可以跳过 Python 和仿真依赖。使用离线包时直接运行包内的可执行文件，包内不含源码、Gazebo 场景或原始比赛视频。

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

## 直接回放录像

在仓库根目录运行 C++ 程序即可打开识别画面 `img` 和地图 `map_main`。省略 `--config` 时默认读取根目录 `config.yaml`（强制零外发：若 `runtime.profile: 'competition'` 或 `referee.transport != 'disabled'` 则拒绝裸跑；在 `paths.map_presets` 下可为赛季配置可选 `calib_red`/`calib_blue`，切换 `global.map_season` 时自动同步地图与标定）。`configs/offline_video_template.yaml` 保留为固定离线模板。测试图可一直显示，录像播到结尾退出。点选任一窗口后按空格暂停或继续，按 `n` 单步，按 `[` 或 `]` 跳转 30 帧，按 `r` 回到起始帧，按 `q` 或 `Esc` 退出。无显示器时追加 `--headless --frames 150`。

### 自己的录像

先复制离线模板，保留仓库内的原文件。下列命令使用同一个终端。

```bash
out=$(mktemp -d)
cp configs/offline_video_template.yaml "$out/video.yaml"
echo "$out/video.yaml"
```

用编辑器打开打印出的文件，修改已有字段。切换输入时先核对以下设置。

| 字段 | 设置 |
| --- | --- |
| `global.camera_mode` | 保持 `test`。C++ 的 `video` 对应 USB 采集设备 |
| `global.test.video_path` | 填录像的绝对路径。留空会读取 `paths.test_img` 的静态图 |
| `global.state` | 己方阵营 `B` 或 `R` |
| `global.map_season`、`paths.map_presets` | 对应赛季的底图与掩码 |
| `paths.calibration` | 与机位、分辨率、阵营及地图匹配的标定文件 |
| `referee.transport` | 离线回放保持 `disabled` |

```bash
./cpp/build/radar_vision_cpp --config "$out/video.yaml" --start-frame 0
```

也可在零外发离线模板上直接通过 `--video PATH` 或 `--image PATH`（两者互斥，`--image` 自动清除遗留 `video_path`）临时切换输入，无需改写源文件：

```bash
./cpp/build/radar_vision_cpp --config configs/offline_video_template.yaml --video /path/to/match.mp4 --start-frame 0
./cpp/build/radar_vision_cpp --config configs/offline_video_template.yaml --image /path/to/frame.png
```

启动日志中的 `[Startup]` 单行会打印最终输入、首帧、阵营、赛季、地图、标定、实际 OpenVINO 设备、调度模式及通信状态。坏路径、空文件、目录、零帧或越界首帧会直接报错退出，不会回退测试图。

- 现场或离线标定请通过可写 `--output` 保存，工具拒绝覆盖仓库示例、Ultra 资产与受控 YAML：

```bash
python3 -B python/calibration.py --config configs/offline_video_template.yaml --output .runtime/calibration/calib_blue.npy
python3 -B python/calibration.py --config configs/offline_video_template.yaml --check-input-only
```

- 离线复核脚本（复用预检、坏输入拒收、协议自检、合成媒体校验、静态图确定性对照与会话报告）：

```bash
python3 -B tools/offline_acceptance.py --check-windows
```

- **旧控制台已知限制**：既有 `python/launcher.py` 图形控制台保留作历史入口，不再作为运行前提；其中“自定义图片回退默认测试图”与“Ultra 启动/标定指向不同赛季”两项仅存于旧控制台路径，直接命令行入口（`radar_vision_cpp`、`python/calibration.py`、`python/preflight_check.py`）已通过校验与隔离测试，不受影响。

查看启动日志中的 `FrameSource ready: test_video` 和地图赛季。循环播放可追加 `--loop 1`。换机位后需要重新采集地面与高台标定点。未匹配标定时，地图上的位置不能用来评估实车定位精度。

### Ultra 示例录像

[成都大学 Ultra 公开录像](ACKNOWLEDGMENTS.md)需自行准备。示例使用 `raw/ultra2025_radar_data/ultra2025_match.mp4` 及同目录下 `calibration/` 内的 `blue.npy`、`map.jpg`、`map_blue.jpg`、`map_mask.ultra2025.png`。以下命令依赖 Python 3 与 PyYAML，先核对录像指纹及配套文件，再生成临时蓝方配置。C++ 直接读取该配置。

```bash
out=$(mktemp -d)
PYTHONPATH=python python3 -B - "$out/ultra.yaml" <<'PY'
from pathlib import Path
import sys, yaml
from launch_policy import video_profile, write_effective_config
root = Path.cwd()
cfg = yaml.safe_load(Path("configs/offline_video_template.yaml").read_text())
cfg["global"]["test"]["video_path"] = "raw/ultra2025_radar_data/ultra2025_match.mp4"
cfg = video_profile(cfg, root)
if cfg["global"]["map_season"] != "ultra2025":
    raise SystemExit("未匹配到配套的 Ultra 录像，请核对文件及路径")
write_effective_config(cfg, Path(sys.argv[1]), project_root=root)
PY
./cpp/build/radar_vision_cpp --config "$out/ultra.yaml" --start-frame 1500
```

### 设备与工具

`main` 的离线构建可在普通开发机回放录像。部署海康工业相机前安装 MVS SDK 并重新配置与编译。比赛模式还需要 ROS 2、对应设备序列号和现场标定。详见下方[现场部署与上机检查](#现场部署与上机检查)。

需要使用 Python 标定、只读自检或基准工具时，可单独安装依赖。

```bash
sudo apt install python3-venv
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-nuc.txt 'setuptools<81'
```

## 比较 OpenVINO 调度

准备一段有可识别机器人的录像，将下方路径换成本地文件，并使用未使用过的输出目录。

- **单轮初筛**（不会生成正式 `recommended_overlay.yaml`）：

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

## 现场部署与上机检查

部署到目标赛场主机（如 Intel Core Ultra 5 225H NUC + 单目海康工业相机）前，按以下清单逐项核验。缺乏硬件时以下各项均为待上机验证项，不能用开发机 CPU 数据替代实机结论。

| 检查项 | 执行命令 / 配置要点 | 说明 |
| --- | --- | --- |
| OpenVINO 设备枚举 | `./cpp/build/radar_vision_cpp --probe-devices --config configs/offline_video_template.yaml` | 确认目标机 GPU/NPU 插件可见且 `.runtime/ov_cache` 可写；不可用时记录实况，不冒充异构性能 |
| 异构设备配对基准 | `.venv/bin/python tools/nuc_benchmark.py --mode paired --video /path/to/match.mp4 --start-frame 1500 --warmup-frames 20 --frames 150 --repeats 3 --pool-size 16 --layouts CPU+CPU,GPU+CPU,GPU+NPU --deploy-config configs/competition.yaml --cpp-bin ./cpp/build/radar_vision_cpp --out-dir .runtime/nuc_bench` | 先在各设备布局下对比 `serial`，再对照胜出布局的 `pipeline`；推荐文件 `auto_apply: false`，不会自动改写正式配置 |
| 海康工业相机 MVS SDK | `ls /opt/MVS/lib/64/libMvCameraControl.so` 后以 `-DRADAR_ENABLE_ROS2=ON` 重新编译 | 在正式配置填写唯一 `camera_params.device_serial`，保持 `runtime.allow_serial_fallback: false`（禁止静默打开首台相机替代） |
| 2027 现场标定三件套 | `python3 -B python/calibration.py --config <本地副本.yaml> --output .runtime/calibration/calib_blue.npy` | 比赛模式拒收缺失 sidecar 的旧 `.npy`，须成组保留同代 `.npy`、`_points.npz`、`.meta.json` 并通过 `preflight_check.py` |
| 2027 协议内存回环自检 | `python3 -B python/protocol_selftest.py --json` | 纯内存校验 `0x0305` 字节序、CRC、4.8 Hz 限频、0.5 s 帧龄丢弃与禁用零外发，不触碰串口或裁判链路 |
| 异常即时回退 | `./cpp/build/radar_vision_cpp --config <配置> --schedule serial --car-device CPU --armor-device CPU` | 若异构设备、流水调度或新标定异常，切回串行 CPU 或恢复上一代校验通过的标定三件套；排查期保持 `referee.transport: disabled` |

## Gazebo 依赖

仅 `sim/gazebo` 需要。安装 ROS 2 Humble 后，在使用系统 Python 的终端准备仿真依赖，按仿真分支首页启用 ROS 构建。

```bash
sudo apt install gazebo ros-humble-gazebo-ros-pkgs ros-humble-sensor-msgs xvfb \
  python3-opencv python3-numpy python3-pil python3-yaml python3-scipy
source /opt/ros/humble/setup.bash
```
