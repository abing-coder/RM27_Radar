# 征途 Uprising · RoboMaster 单目雷达站

珠海科技学院征途 Uprising 战队开发的单目雷达站。用一台固定相机识别双方机器人，跟踪编号，并在赛场地图上显示位置。`main` 用于录像回放和实车部署，`sim/gazebo` 用于仿真评估。

<img src="docs/images/ultra2025_operator_view.jpg" alt="Ultra 比赛录像中的车体识别画面和地图定位结果" width="800">

## 快速运行

在 Ubuntu 22.04 上安装 [C++ 与 OpenVINO 依赖](docs/SETUP.md#c-视觉核心)，从仓库根目录运行。自带测试图使用 CPU，关闭裁判通信，无需相机、ROS 2 或 Python 控制台。

```bash
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release -DRADAR_ENABLE_ROS2=OFF
cmake --build cpp/build --target radar_vision_cpp -j4
./cpp/build/radar_vision_cpp --config configs/offline_video_template.yaml
```

省略 `--config` 时默认读取零外发的 `configs/offline_video_template.yaml`。回放指定视频或图片时可追加 `--video PATH` 或 `--image PATH`（两者互斥，仅限零外发离线模式），启动日志中的 `[Startup]` 行会列出最终输入、首帧、阵营、地图、标定、实际推理设备和通信状态。

程序直接打开 `img` 识别画面和 `map_main` 赛场地图。点选窗口后按 `q`、`Esc` 或关闭窗口退出。回放录像时，空格暂停或继续，`n` 单步，`[` 和 `]` 前后跳转 30 帧，`+`/`-` 调速，`l` 切换循环。

离线复核：`python3 -B tools/offline_acceptance.py --check-windows`（自动复用预检、协议自检、回放比较与会话报告）。

[回放自己的视频或 Ultra 示例](docs/SETUP.md#直接回放录像) · [现场标定与设备检查](docs/MONOCULAR_OPERATOR_SOP.md)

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

- **识别与跟踪**　C++17 和 OpenVINO 先检测车体，再并发处理车框内的装甲区域。轨迹与车号分开管理，结合颜色和历史证据分配身份。默认按帧顺序处理（`serial`）。
- **单目定位**　分别标定地面和高台，用地图掩码选择投影层。默认取车框水平中心、高度 92% 处的点。场地标定无需单独提供镜头内参，机位变化后要重新标定。
- **状态与输出**　区分实测、遮挡保持、预测和缺失。比赛模式通过 `/rm_radar_algorithm/telemetry` 向独立通信端提供数据，默认只把新鲜实测标为有效。完成本地显示不代表裁判系统已确认接收。

## 项目内容

| 目录 | 用途 |
| --- | --- |
| [cpp/src](cpp/src) | 采集、推理、目标跟踪、投影、OpenCV 显示和遥测 |
| [python](python) | 场地标定、设备预检、协议自检和会话分析 |
| [configs](configs) | 离线模板、相机调试和比赛配置 |
| [models](models) · [assets](assets) | 检测模型、地图、标定文件和测试图 |
| [tools](tools) · [tests](tests) · [cpp/tests](cpp/tests) | 回放比对、性能测试和算法回归 |

离线回放已可使用。正式部署还需海康 MVS、启用 ROS 2 的构建、实际设备序列号及对应场地标定。比赛配置请求 GPU 检车、NPU 检装甲，目标机性能与现场定位精度待实测。

[推理调度与回退](docs/SETUP.md#比较-openvino-调度) · [遮挡定位实验](docs/MONOCULAR_OCCLUSION_REPORT.md) · [身份恢复实验](docs/MONOCULAR_REACQUISITION_REPORT.md)

## 致谢

感谢[江南大学 SHARK](https://github.com/JNU-SHARK/shark-radar-vision) 开放视觉工程和检测权重。系统沿用了其中的两级检测和双层投影方法，借鉴了[香港科技大学 ENTERPRIZE](https://github.com/hkustenterprize/RM2025-Radar-Algorithm) 的跟踪与身份分配思路，以及[香港科技大学（广州）PnX](https://github.com/PnX-HKUSTGZ/RoboMaster-2026-Radar-Recognition) 的定位取点、身份平滑和盲区预测方法。

感谢 [YOLOv5](https://github.com/ultralytics/yolov5)、[OpenVINO](https://github.com/openvinotoolkit/openvino)、[OpenCV](https://opencv.org/) 和[成都大学 Ultra 公开数据集](https://github.com/NGC2237plus/Ultra-Radar-Dataset-2025)。

[完整致谢与第三方声明](docs/ACKNOWLEDGMENTS.md) · [项目许可](LICENSE)
