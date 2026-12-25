# 征途 Uprising · RoboMaster 单目雷达站 Gazebo 仿真

在 Gazebo 里用一台虚拟相机识别机器人，对照实际位置检查漏检、错号和定位误差。实车部署请使用 `main` 分支。

## 运行八车仿真

在 Ubuntu 22.04 上准备好 [C++ 依赖](docs/SETUP.md)、ROS 2 Humble 和 Gazebo Classic 11，在仓库根目录运行

```bash
source /opt/ros/humble/setup.bash
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release -DRADAR_ENABLE_ROS2=ON
cmake --build cpp/build --target radar_vision_cpp -j4
bash scripts/sim_radar.sh
```

默认运行高真实度蓝方八车巡逻（`match_2027` 比赛路线、`shared_2026` 共享 CAD、`realistic` 光照、`rm27_s98_hd_offset` 机位、仿真 OpenVINO 双检测器、`shared_fused` 遮挡定位与对照地图）。控制台仿真页（`bash scripts/start_launcher.sh`）直接调用同一脚本并使用相同默认配置。青色圈是实际位置，橙色点是视觉实测。改用 `--side R` 看红方视角，加 `--freeze` 固定车辆，加 `--no-gazebo-gui` 仅显示相机与地图。按 Ctrl+C 退出。

[查看对照图示例](docs/images/match_2027_compare.png) · [资产准备、参数与排查说明](sim/README.md)

## 测试自己的视频

安装 [Python 依赖](docs/SETUP.md) 后运行 `bash scripts/start_launcher.sh`。
在「运行总控与主视图」选择「离线视频文件」，打开录像，选择己方阵营后点击「启动」。离线模板默认使用 CPU，关闭裁判通信。当前双层场地标定不强制提供相机内参。更换机位后需重新标定，标定和运行时应使用相同的图像尺寸与畸变处理方式。

仿真专用的车模、权重和真值不参与实车部署。

## 推理选择

默认按帧处理（`serial`），帧内装甲推理仍可并发。试用跨帧调度（`pipeline`）时，请在目标设备上用相同录像和请求池配对测试。帧龄变大或结果不一致时保留原方案。[测试与回退方法](docs/SETUP.md) · [调度实测报告](docs/OPENVINO_SCHEDULING_REPORT.md)

## 遮挡定位开关

仿真 `shared_fused` 模式默认启用车板关联与地形门控选层（可加 `--no-occlusion-aware` 回退），实车 `main` 分支保持默认关闭。[单目遮挡实验报告](docs/MONOCULAR_OCCLUSION_REPORT.md)

车辆重新出现后，车框可能先恢复，编号仍沿用旧值。排查位置突跳时，请同时核对车号、装甲识别结果和实测状态。默认关闭可选的身份冲突门控（`algorithm.identity.reacq_conflict_guard: false`），仿真可通过 `--identity-overlay-yaml configs/sim_identity_reacq_guard.yaml` 试用，去掉该参数即可回退。[身份恢复与对照报告](docs/MONOCULAR_REACQUISITION_REPORT.md)

## 致谢

本项目由珠海科技学院征途 Uprising 战队维护，基于[江南大学 SHARK](https://github.com/JNU-SHARK/shark-radar-vision) 的视觉工程开发。跟踪与身份分配参考了[香港科技大学 ENTERPRIZE](https://github.com/hkustenterprize/RM2025-Radar-Algorithm)，单目定位、身份平滑与盲区预测参考了[香港科技大学（广州）PnX](https://github.com/PnX-HKUSTGZ/RoboMaster-2026-Radar-Recognition)。

感谢 [YOLOv5](https://github.com/ultralytics/yolov5)、[OpenVINO](https://github.com/openvinotoolkit/openvino)、[OpenCV](https://opencv.org/) 和[成都大学 Ultra 公开数据集](https://github.com/NGC2237plus/Ultra-Radar-Dataset-2025)。

场地由 [RM27_DRONE](https://github.com/abing-coder/RM27_DRONE) 的转换工作支持，机械模型来自 Artisans、浙江大学 Hello World、DynamicX 和 SaltWave。

[完整致谢与第三方声明](docs/ACKNOWLEDGMENTS.md) · [项目许可](LICENSE)
