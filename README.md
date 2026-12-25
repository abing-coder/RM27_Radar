# 征途 Uprising · RoboMaster 单目雷达站 Gazebo 仿真

珠海科技学院征途 Uprising 战队的单目雷达站仿真环境。用一台虚拟相机观察双方各四辆机器人，在同一张地图上对照视觉输出与 Gazebo 实际位置，检查漏检、车号混淆、遮挡和定位偏差。实车部署请使用 `main` 分支。

[快速运行](#快速运行) · [怎么看对照图](#怎么看对照图) · [系统架构](#系统架构) · [场地标定](#场地标定) · [保存与复核](#保存与复核) · [项目内容](#项目内容)

<img src="docs/images/match_2027_compare.png" alt="比赛路线巡逻示例，青色圈为实际位置，橙色点为视觉实测位置" width="850">

## 快速运行

**首次运行先准备场景资产。** 推荐 Ubuntu 22.04、ROS 2 Humble、Gazebo Classic 11 和 [C++ 与 OpenVINO 开发依赖](docs/SETUP.md#c-视觉核心)。系统 Python 需能导入 ROS 2、OpenCV、NumPy、Pillow 和 PyYAML。以下命令均从仓库根目录执行。

1. 按[资产准备说明](sim/README.md#外部资产准备与缺件排查)准备共享 CAD 网格和仿真专用检测模型。它们单独存放在 `~/.cache/rm27-radar-assets`，未随 Git 分发。自定义位置可设置 `RM27_ASSET_CACHE_DIR`。
2. 加载 ROS 2，检查资源清单与哈希。输出 `"ok": true` 后再运行仿真。遇到缺件按 `missing` 和 `errors` 提示处理。

```bash
source /opt/ros/humble/setup.bash
python3 -B sim/scripts/sim_assets.py --json
```

3. 编译并启动。切换分支后请重新配置与编译，确保当前二进制支持 ROS 2。

```bash
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release -DRADAR_ENABLE_ROS2=ON
cmake --build cpp/build --target radar_vision_cpp -j4
bash scripts/sim_radar.sh
```

默认从蓝方高清机位观察红蓝双方的 1、3、4、7 号车巡逻。终端按 `Ctrl+C` 结束整套仿真。建议第一次先冻结观察，再看巡逻中的遮挡和身份变化。

| 想做什么 | 在 `bash scripts/sim_radar.sh` 后追加 |
| --- | --- |
| 固定八车，核对初始落点 | `--freeze` |
| 换红方雷达机位 | `--side R` |
| 保留相机和地图，关闭 Gazebo 三维窗口 | `--no-gazebo-gui` |
| 换中心机位做对照 | `--camera-profile rm27_s98_hd` |
| 对比关闭遮挡处理后的结果 | `--no-occlusion-aware` |

## 怎么看对照图

- **青色空心圈**表示与图像时间配对的实际位置，**橙色点**表示视觉实测位置。白线连接同一车号的两个位置。白线很长时，先对照 `img` 中的编号，检查是否把位置分给了另一辆车。
- **紫色叉号**表示遮挡保持或盲区预测。它们与当前帧实测分开统计。青圈附近没有橙点时，检查相机里目标是否可见、车框是否存在、装甲编号是否可信。
- **没有有效配对**时，误差显示为空。此时先检查真值和时间配对，再判断定位精度。

## 系统架构

```mermaid
flowchart LR
    A[Gazebo 八车场景] --> B[ROS 2 相机图像]
    B --> C[车体与装甲检测]
    C --> D[跟踪、身份分配与融合投影]
    D --> E[按图像时间配对]
    A --> F[仿真时钟与实际位姿]
    F --> E
    E --> G[对照地图与逐帧记录]
```

**场景**使用 `match_2027` 巡逻路线、`shared_2026` 共享车模、`realistic` 光照和 `rm27_s98_hd_offset` 侧移机位（3200 × 2000）。

**视觉**通过 `/radar/camera/image_raw` 接收图像。C++ 与 OpenVINO 按帧顺序处理（`serial`），帧内并发识别装甲。仿真专用 `shared_fused` 结合车体与装甲位置选层，默认启用遮挡处理。

**评估**单独读取机器人位姿，用图像时间戳配对。实际位姿只参与评估，不参与车号分配或视觉定位。仿真使用专用权重与简化车模，结果不能代替实车验收。

## 场地标定

**直接运行仿真无需手动点选。** 启动脚本根据机位准备红蓝两套标定，并在启动前检查机位名称和文件哈希。初次练习推荐使用下方的[录像标定示例](#标定点示例)，无需运行 Gazebo。

<details>
<summary>可选练习 · 在 Gazebo 中手动选点（退出时有已知问题）</summary>

需要图形桌面和能同时导入 PyQt5 与 ROS 2 的 Python 环境。在已加载 ROS 2 的终端中运行下列命令。

```bash
out=$(mktemp -d)
bash scripts/sim_radar.sh --side B --calibrate --no-gazebo-gui --run-dir "$out"
```

程序会冻结八车，打开标定窗口。仿真配置每层 6 对点。请在 **2027 仿真画面**和右侧配套地图上选点。在虚拟显示环境中，用 `Esc` 取消曾触发退出码 134。保存路径和注意事项见[虚拟机位标定](sim/README.md#虚拟机位标定)。

</details>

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

## 保存与复核

以下命令从蓝方机位无界面处理 60 帧，适合检查一次运行是否产生有效配对。

```bash
out=$(mktemp -d)
bash scripts/sim_radar.sh --side B --headless --frames 60 --compare-map \
  --run-dir "$out/run" --eval-jsonl "$out/eval.jsonl" --save-dir "$out"
echo "$out"
```

| 文件 | 用途 |
| --- | --- |
| `sim_compare.png` | 最后一帧的实际位置和识别位置对照 |
| `eval.jsonl` | 逐帧查看车号、位置状态、配对及误差 |
| `run/sim.yaml`、`run/worlds/camera_profile.json` | 核对实际配置、机位和标定文件 |
| `run/gzserver.log` | 排查世界加载、插件或相机启动问题 |

阅读日志时同时关注覆盖率 `cov`、配对率 `pair_rate`、平均误差 `mean_cm` 和第 95 百分位误差 `p95_cm`。误差只统计配对成功的实测位置，漏检会改变进入统计的样本。详见[评估口径与运行参数](sim/README.md)。

### 只回放比赛录像

无需启动 Gazebo 或准备仿真车模。完成 C++ 编译后，省略 `--config` 默认读取根目录 `config.yaml`（裸跑强制零外发，切换 `global.map_season` 可从 `paths.map_presets` 自动绑定 `calib_red`/`calib_blue`）；也可使用 `./cpp/build/radar_vision_cpp --config configs/offline_video_template.yaml` 直接查看测试图，并追加 `--video /path/to/match.mp4` 或 `--image /path/to/frame.png`（互斥且仅限关闭外发的离线模式）。换录像后请[匹配地图与标定](docs/SETUP.md#直接回放录像)。图形环境可运行 `python3 -B tools/offline_acceptance.py --check-windows` 复核双窗口和回放。

## 项目内容

| 目录 | 用途 |
| --- | --- |
| [scripts](scripts) · [configs](configs) | 运行入口、隔离配置和参数 |
| [sim/gazebo](sim/gazebo) · [sim/scripts](sim/scripts) | 场地、车模转换、相机、巡逻、真值与评估 |
| [cpp/src](cpp/src) | 推理、跟踪、单目投影、地图显示和遥测 |
| [python](python) · [tools](tools) | 标定、回放、设备预检和性能分析 |
| [tests](tests) · [cpp/tests](cpp/tests) | 共享算法及仿真回归测试 |

[推理调度](docs/SETUP.md#比较-openvino-调度) · [遮挡定位实验](docs/MONOCULAR_OCCLUSION_REPORT.md) · [身份恢复实验](docs/MONOCULAR_REACQUISITION_REPORT.md)

## 致谢

感谢[江南大学 SHARK](https://github.com/JNU-SHARK/shark-radar-vision) 开放视觉工程和检测权重。系统沿用了其中的两级检测和双层投影方法，借鉴了[香港科技大学 ENTERPRIZE](https://github.com/hkustenterprize/RM2025-Radar-Algorithm) 的跟踪与身份分配思路，以及[香港科技大学（广州）PnX](https://github.com/PnX-HKUSTGZ/RoboMaster-2026-Radar-Recognition) 的定位取点、身份平滑和盲区预测方法。

感谢 [YOLOv5](https://github.com/ultralytics/yolov5)、[OpenVINO](https://github.com/openvinotoolkit/openvino)、[OpenCV](https://opencv.org/) 和[成都大学 Ultra 公开数据集](https://github.com/NGC2237plus/Ultra-Radar-Dataset-2025)。

场地沿用 [RM27_DRONE](https://github.com/abing-coder/RM27_DRONE) 的转换成果。共享车模组合了安徽信息工程学院 Artisans 的底盘和浙江大学 Hello World 的云台。

[完整致谢与第三方声明](docs/ACKNOWLEDGMENTS.md) · [项目许可](LICENSE)
