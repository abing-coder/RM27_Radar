# 征途 Uprising · RoboMaster 单目雷达站

珠海科技学院征途 Uprising 战队开发的单目雷达站。系统用一台固定相机识别双方机器人，持续跟踪车号，把机器人位置投影到赛场地图，并区分实测、遮挡保持和盲区预测。

[快速运行](#快速运行) · [自己的录像](#自己的录像) · [系统架构](#系统架构) · [场地标定](#场地标定) · [现场部署](#现场部署) · [项目内容](#项目内容)

<img src="docs/images/ultra2025_operator_view.jpg" alt="Ultra 2025 录像回放中的机器人检测框、车号和地图定位结果" width="850">

`main` 用于图片测试、录像回放和实车部署。要在虚拟赛场对照机器人实际位置，请切换到 `sim/gazebo` 分支。切换分支后重新配置和编译，避免误用上次构建的程序。

## 快速运行

**第一次运行只需要 CPU 和仓库内的测试图、模型、地图。** 在 Ubuntu 22.04 上按[安装说明](docs/SETUP.md#c-视觉核心)准备 CMake、OpenCV 和带 C++ 开发文件的 OpenVINO Runtime。以下命令均在仓库根目录运行，离线示例关闭裁判通信，无需相机或 ROS 2。

```bash
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release -DRADAR_ENABLE_ROS2=OFF
cmake --build cpp/build --target radar_vision_cpp -j4
./cpp/build/radar_vision_cpp --config configs/offline_video_template.yaml
```

程序直接打开 `img` 识别画面和 `map_main` 赛场地图。点选窗口后按 `q` 或 `Esc` 退出。无桌面环境可运行下面的命令处理 5 帧，检查输入、模型加载与推理是否正常。

```bash
./cpp/build/radar_vision_cpp --config configs/offline_video_template.yaml --headless --frames 5
```

## 自己的录像

将路径换成本地文件。以下两条命令任选一条，分别测试视频和静态图片。省略 `--config` 时默认读取根目录 `config.yaml`（裸跑强制零外发，切换 `global.map_season` 可通过 `paths.map_presets` 自动绑定 `calib_red`/`calib_blue`）；`configs/offline_video_template.yaml` 保留为固定离线演示与打包模板。

```bash
./cpp/build/radar_vision_cpp --video /path/to/match.mp4 --start-frame 0
./cpp/build/radar_vision_cpp --image /path/to/frame.png
```

`--video` 和 `--image` 互斥，仅用于关闭外发的离线测试。**切换输入不会自动匹配地图和标定。** 可以先看检测框与车号，要判断定位效果，请按[录像配置说明](docs/SETUP.md#直接回放录像)配好同一机位、赛季和阵营的地图与矩阵。终端的 `[Startup]` 会打印实际输入、起始帧、阵营、地图、标定路径、设备及通信状态。

| 回放操作 | 按键 |
| --- | --- |
| 暂停或继续、单步 | 空格、`n` |
| 后退或前进 30 帧、回到起始帧 | `[`、`]`、`r` |
| 调速、切换循环 | `+` / `-`、`l` |

## 系统架构

```mermaid
flowchart LR
    A[相机或录像] --> B[车体检测与跟踪]
    B --> C[装甲识别与身份分配]
    C --> D[双层投影与位置滤波]
    D --> E[识别画面与地图]
    D --> F[本地记录]
    D --> G[比赛模式下的 ROS 2 遥测]
```

- **检测与跟踪**　C++17 和 OpenVINO 先检测车体，再并发处理车框内的装甲区域。默认按帧顺序处理（`serial`）。轨迹与车号分开管理，结合颜色和历史证据分配身份。
- **单目定位**　默认取车框水平中心、高度 92% 处的点，利用地图掩码选择地面或高台的单应性矩阵，再对位置进行滤波。该流程不强制提供镜头内参，但需要匹配机位的场地标定。
- **输出**　地图可显示实测和预测状态。比赛模式通过 `/rm_radar_algorithm/telemetry` 向独立通信端提供数据，默认只将新鲜实测标为有效。裁判接收情况需要单独确认。

## 场地标定

先固定支架、镜头、分辨率和裁剪范围。用同一份配置完成标定、预检和运行。首次练习可直接看[Ultra 录像标定教程](docs/CALIBRATION.md#复现录像示例)，其中包含准备配套地图和生成六点配置的命令。

### 标定点示例

下图来自[成都大学 Ultra 2025 蓝方录像](https://github.com/NGC2237plus/Ultra-Radar-Dataset-2025)第 100 帧。左侧是相机画面，右侧是同赛季蓝方地图。**找同一个物理拐角，再对齐颜色和编号。** 例如，画面右下方的红线转角（白色 5）对应地图左上区域的白色 5。点击图片可查看原图。

[![双层标定实拍示例，白色 0–5 为地面，绿色 0–5 为高台，左右同色同号配对](docs/images/ultra2025_calibration.png)](docs/images/ultra2025_calibration.png)

| 操作 | 在相机画面中选什么 | 在地图上做什么 |
| --- | --- | --- |
| 开始标定 | 确认阵营后冻结清晰画面 | 核对赛季、朝向和己方颜色。窗口单选框写的是「对方」 |
| 高度 0，白色 | 远处基地白线、近处红线和地面区域的折角 | 每点一个图像点，紧接着点右图对应处，两边从 0 同步编号 |
| 切换高度，绿色 | 中央高台水平面上分散的白线折角 | 从 0 重新配对，避开坡面、护栏顶和前哨站顶部 |
| 保存计算 | 拖动修正错点或用「撤回」重选 | 查看两层拟合结果，再用未参与标定的地标验证 |

图中每层 **6 对**，共 12 对、24 次点选。离线模板未指定点数时默认为每层 **4 对**。复现截图需在配置副本顶层设置 `calibration.points_per_layer` 为 `6`。2027 场地应重新选点，不能照抄图中的像素坐标。

[查看 12 对坐标、复现命令和验收步骤](docs/CALIBRATION.md)

### 标定自己的录像

安装 [Python 标定依赖](docs/SETUP.md#设备与工具)，从离线模板创建一份本地配置。若副本已存在，先核对其中的设置。

```bash
mkdir -p .runtime
cp -n configs/offline_video_template.yaml .runtime/field.yaml
```

1. 打开 `.runtime/field.yaml`，保留 `global.camera_mode` 为 `test`，填写 `global.test.video_path` 和己方 `global.state`。
2. 核对 `global.map_season`、配套底图和掩码。以蓝方为例，将副本内的 `paths.calibration.blue` 设为新的可写路径 `.runtime/field_blue.npy`。红方改用 `red` 和独立文件名。
3. 依次执行下列命令。在弹出的标定窗口完成选点并保存，预检通过后再回放。若手动指定了 `--output`，还要确保配置引用同一输出路径。

```bash
python3 -B python/calibration.py --config .runtime/field.yaml --check-input-only
python3 -B python/calibration.py --config .runtime/field.yaml --no-update-config
python3 -B python/preflight_check.py --config .runtime/field.yaml --json
./cpp/build/radar_vision_cpp --config .runtime/field.yaml
```

保存后整组保留 `.npy`、`_points.npz`、`.meta.json`。拟合残差以地图像素计，现场定位误差需要另选已知位置测量。更换机位、焦距或裁剪方式后重新标定。

## 现场部署

| 检查项 | 操作 |
| --- | --- |
| 海康相机 | 安装 MVS SDK 后重新编译。设置 `global.camera_mode` 为 `hik`，核实序列号、曝光、增益和首帧尺寸 |
| 地图与阵营 | 参考 `configs/competition.yaml` 准备本地副本，确认对应阵营的现场标定与掩码，按[操作规程](docs/MONOCULAR_OPERATOR_SOP.md)预检 |
| 设备与通信 | 比赛模式需要启用 ROS 2 的构建。比赛模板请求 GPU 检车、NPU 检装甲，实际吞吐和帧龄要在目标设备上测量 |

只做离线复核时，可在有图形桌面的环境运行 `python3 -B tools/offline_acceptance.py --check-windows`。该检查覆盖预检、协议自检、回放与原生窗口。工业相机、实地精度与裁判接收需分别验证。

## 项目内容

| 目录 | 用途 |
| --- | --- |
| [cpp/src](cpp/src) | 采集、推理、目标跟踪、投影、OpenCV 显示和遥测 |
| [python](python) | 场地标定、设备预检、协议自检和会话分析 |
| [configs](configs) | 离线模板、相机调试和比赛配置 |
| [models](models) · [assets](assets) | 检测模型、地图、标定文件和测试图 |
| [tools](tools) · [tests](tests) · [cpp/tests](cpp/tests) | 回放比对、性能测试和算法回归 |

[推理调度与回退](docs/SETUP.md#比较-openvino-调度) · [遮挡定位实验](docs/MONOCULAR_OCCLUSION_REPORT.md) · [身份恢复实验](docs/MONOCULAR_REACQUISITION_REPORT.md)

## 致谢

感谢[江南大学 SHARK](https://github.com/JNU-SHARK/shark-radar-vision) 开放视觉工程和检测权重。系统沿用了其中的两级检测和双层投影方法，借鉴了[香港科技大学 ENTERPRIZE](https://github.com/hkustenterprize/RM2025-Radar-Algorithm) 的跟踪与身份分配思路，以及[香港科技大学（广州）PnX](https://github.com/PnX-HKUSTGZ/RoboMaster-2026-Radar-Recognition) 的定位取点、身份平滑和盲区预测方法。

感谢 [YOLOv5](https://github.com/ultralytics/yolov5)、[OpenVINO](https://github.com/openvinotoolkit/openvino)、[OpenCV](https://opencv.org/) 和[成都大学 Ultra 公开数据集](https://github.com/NGC2237plus/Ultra-Radar-Dataset-2025)。

[完整致谢与第三方声明](docs/ACKNOWLEDGMENTS.md) · [项目许可](LICENSE)
