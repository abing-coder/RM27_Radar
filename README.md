# 征途 Uprising · RoboMaster 单目雷达站

这套单目雷达站由珠海科技学院征途 Uprising 战队开发。系统通过一台固定相机识别双方机器人，在赛场地图上实时显示位置。视觉核心采用 C++ 和 OpenVINO，控制台支持视频回放、设备检查和场地标定。

<img src="docs/images/ultra2025_operator_view.jpg" alt="成都大学 Ultra 公开录像的识别画面和地图定位示例" width="720">

## 先用视频试跑

在 Ubuntu 22.04 上装好 [编译和控制台依赖](docs/SETUP.md)，从仓库根目录运行。离线测试无需工业相机或 ROS。

```bash
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release -DRADAR_ENABLE_ROS2=OFF
cmake --build cpp/build --target radar_vision_cpp -j4
bash scripts/start_launcher.sh
```

在「运行总控与主视图」选择「离线视频文件」，打开录像，选择己方阵营后点击「启动」。离线模板默认使用 CPU，关闭裁判通信。当前双层场地标定不强制提供相机内参。更换机位后需重新标定，标定和运行时应使用相同的图像尺寸与畸变处理方式。

接入相机前请先做[设备检查与标定](docs/SETUP.md)。需要虚拟场地和真值对照时，切换到 `sim/gazebo` 分支后直接运行 `bash scripts/sim_radar.sh` 或在控制台仿真页启动高真实度仿真。

## 推理选择

默认按帧处理（`serial`），帧内装甲推理仍可并发。试用跨帧调度（`pipeline`）时，请在目标设备上用相同录像和请求池配对测试。帧龄变大或结果不一致时保留原方案。[测试与回退方法](docs/SETUP.md) · [调度实测报告](docs/OPENVINO_SCHEDULING_REPORT.md)

## 遮挡定位开关

实车默认关闭可选的车板关联策略（`projection.occlusion_aware: false`），可通过 `--occlusion-aware` 试用并用 `--no-occlusion-aware` 回退。[单目遮挡实验报告](docs/MONOCULAR_OCCLUSION_REPORT.md)

车辆重新出现后，车框可能先恢复，编号仍沿用旧值。排查位置突跳时，请同时核对车号、装甲识别结果和实测状态。默认关闭可选的身份冲突门控（`algorithm.identity.reacq_conflict_guard: false`），若同时改动其他身份保护项，回退时请恢复整份原配置。[身份恢复与对照报告](docs/MONOCULAR_REACQUISITION_REPORT.md)

## 致谢

感谢[江南大学 SHARK](https://github.com/JNU-SHARK/shark-radar-vision) 开放视觉工程和检测权重。系统沿用了其中的两级检测和双层投影方法，借鉴了[香港科技大学 ENTERPRIZE](https://github.com/hkustenterprize/RM2025-Radar-Algorithm) 的跟踪与身份分配思路，以及[香港科技大学（广州）PnX](https://github.com/PnX-HKUSTGZ/RoboMaster-2026-Radar-Recognition) 的定位取点、身份平滑和盲区预测方法。

感谢 [YOLOv5](https://github.com/ultralytics/yolov5)、[OpenVINO](https://github.com/openvinotoolkit/openvino)、[OpenCV](https://opencv.org/) 和[成都大学 Ultra 公开数据集](https://github.com/NGC2237plus/Ultra-Radar-Dataset-2025)。

[完整致谢与第三方声明](docs/ACKNOWLEDGMENTS.md) · [项目许可](LICENSE)
