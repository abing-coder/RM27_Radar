# 征途 Uprising · RoboMaster 单目雷达站 Gazebo 仿真

珠海科技学院征途 Uprising 战队的单目雷达站仿真环境。用虚拟相机观察红蓝双方各四辆车，对照 Gazebo 实际位置检查漏检、错号和定位偏差。实车部署请使用 `main`。

## 快速运行

在 Ubuntu 22.04 上安装 [C++ 与 OpenVINO 依赖](docs/SETUP.md#c-视觉核心)、ROS 2 Humble 和 Gazebo Classic 11，准备[共享车模和仿真权重](sim/README.md#外部资产准备与缺件排查)。从仓库根目录运行。

```bash
source /opt/ros/humble/setup.bash
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release -DRADAR_ENABLE_ROS2=ON
cmake --build cpp/build --target radar_vision_cpp -j4
bash scripts/sim_radar.sh
```

默认从蓝方高清机位观察八车巡逻。青色圈表示真值，橙色点表示视觉实测。用 `--side R` 切换红方，`--freeze` 固定车辆，`--no-gazebo-gui` 只看相机和地图。按 Ctrl+C 退出。离线回放直接运行 `./cpp/build/radar_vision_cpp --config configs/offline_video_template.yaml`（可加 `--video PATH` 或 `--image PATH` 切换输入，仅限零外发离线模式），复核运行 `python3 -B tools/offline_acceptance.py --check-windows`。

[对照图示例](docs/images/match_2027_compare.png) · [仿真使用说明](sim/README.md) · [直接回放录像](docs/SETUP.md#直接回放录像)

## 系统架构

```mermaid
flowchart LR
    A[Gazebo 八车场景] --> B[相机图像]
    B --> C[车体和装甲检测]
    C --> D[跟踪、身份分配与融合投影]
    D --> E[按图像时间配对]
    A --> F[仿真时钟与实际位姿]
    F --> E
    E --> G[对照地图与评估记录]
```

场景使用 `match_2027` 巡逻路线、`shared_2026` 共享车模、真实光照预设和 `rm27_s98_hd_offset` 机位。C++ 视觉核心用 OpenVINO 识别图像，默认按帧处理，帧内装甲推理并发。仿真专用 `shared_fused` 结合车体与装甲位置选层，默认开启遮挡处理，可用 `--no-occlusion-aware` 对照。

实际位姿只进入评估。误差只统计取得同帧真值的实测位置，需同时查看覆盖率和错号。仿真结果不能代替实车验收。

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
