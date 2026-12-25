# 致谢与第三方来源

感谢以下队伍、作者及社区公开工程、算法、机械设计和数据。表中按实际用途区分来源，参考过某项方法不表示移植了对方的整套系统。

## 单目雷达

| 来源 | 在本项目中的用途 |
| --- | --- |
| 江南大学霞客湾校区 [SHARK](https://github.com/JNU-SHARK/shark-radar-vision) | 本仓库的直接上游。继承了车体与装甲两级检测、灯条及颜色校验、双层单应性投影、跟踪、标定与启动台。仓库的 `models/car.pt` 和 `models/armor.pt` 与上游对应文件一致。 |
| 香港科技大学 [ENTERPRIZE](https://github.com/hkustenterprize/RM2025-Radar-Algorithm/tree/f12fe91eca9d34aff682f659e92410da4a5ef273) | 级联跟踪、轨迹与机器人编号分离、按编号分配身份的设计参考。 |
| 香港科技大学（广州）[PnX](https://github.com/PnX-HKUSTGZ/RoboMaster-2026-Radar-Recognition/tree/dd394aac09c36aead4c74de6426f5865786b43cd) | 参考装甲定位取点、坐标尺度、有限历史投票和盲区预测。部分策略作为可选对照，沿用本项目的跟踪与全局身份分配接口。 |
| 厦门理工学院 [PFA](https://bbs.robomaster.com/article/1884254) | SHARK 上游文档列出的单目检测与投影参考资料。 |
| 成都大学 [Ultra](https://github.com/NGC2237plus/Ultra-Radar-Dataset-2025) | 公开比赛录像和配套地图用于标定点截图、离线回放和跨分支对照。选段为 2025 年 5 月 22 日第三场第二局。录像需另行准备。 |
| [RoboMaster 组委会](https://www.robomaster.com/) | 赛场规则、机器人制作规范、标识与裁判系统通信协议的依据。 |

## 代码与运行依赖

- [Ultralytics YOLOv5](https://github.com/ultralytics/yolov5) 提供检测网络、工具和导出基础。`models/`、`utils/` 和 `tools/export.py` 中相关文件保留上游 GPL-3.0 声明。
- YOLOv5 相关文件还注明了 [CSPNet](https://github.com/WongKinYiu/CrossStagePartialNetworks)、[GhostNet](https://github.com/huawei-noah/ghostnet)、[Mish](https://github.com/digantamisra98/Mish)、[DIoU](https://github.com/Zzh-tju/DIoU-SSD-pytorch)、[目标检测指标](https://github.com/rafaelpadilla/Object-Detection-Metrics)、[混淆矩阵](https://github.com/kaanakan/object_detection_confusion_matrix) 和 [timm](https://github.com/rwightman/pytorch-image-models) 等参考来源。
- [Intel OpenVINO](https://github.com/openvinotoolkit/openvino) 提供推理运行时和异步请求接口。[PyTorch](https://pytorch.org/)、[torchvision](https://github.com/pytorch/vision) 和 [ONNX](https://onnx.ai/) 用于模型工具链。
- [OpenCV](https://opencv.org/)、[Eigen](https://eigen.tuxfamily.org/)、[yaml-cpp](https://github.com/jbeder/yaml-cpp) 和 [nlohmann/json](https://github.com/nlohmann/json) 用于视觉、矩阵运算、配置与遥测。
- [PyQt5](https://www.riverbankcomputing.com/software/pyqt/)、[NumPy](https://numpy.org/)、[SciPy](https://scipy.org/)、[PyYAML](https://pyyaml.org/)、[Pillow](https://python-pillow.org/)、[PyAV](https://pyav.org/) 和 [pySerial](https://github.com/pyserial/pyserial) 支持控制台、标定、视频与设备工具。完整安装依赖见源码中的 `requirements-nuc.txt` 和 `requirements.txt`。
- [海康机器人](https://www.hikrobotics.com/) MVS SDK 与 `third_party/MvImport*` 中的厂商绑定用于工业相机接入，按厂商条款使用。

## 仿真与机械设计

以下内容仅对应 `sim/gazebo` 分支。当前高真实度场景需要本地准备共享 CAD 车模和仿真权重。所有八辆车共用同一套机械外形。原始 STEP 和简化网格缓存不随仓库分发。

| 来源 | 用途 |
| --- | --- |
| [ROS 2](https://github.com/ros2/ros2)、[Gazebo Classic](https://github.com/gazebosim/gazebo-classic) 和 [gazebo_ros_pkgs](https://github.com/ros-simulation/gazebo_ros_pkgs) | 图像、仿真时钟、实体状态和场景渲染 |
| [RM27_DRONE](https://github.com/abing-coder/RM27_DRONE) | 复用 RMUC 2027 场地 STEP 转换工作及静态装甲材质。原始 STEP 由项目成员提供，文件哈希和转换说明见仿真源码 `sim/gazebo/models/rmuc2027_official/SOURCE.md` |
| 安徽信息工程学院 [Artisans](https://bbs.robomaster.com/article/1685269?source=8) | 共享车模使用隧道英雄底盘 |
| 浙江大学 [Hello World](https://bbs.robomaster.com/article/1937989?source=11) | 全向步兵云台，用于共享车模 |
| 上海交通大学 DynamicX 与 [rm-controls / rm_description](https://github.com/rm-controls/rm_description/tree/a4b31828bf964e491d3ba5a731d12c1213562feb) | 历史对照实验使用的 3、4 号步兵 URDF 与网格。BSD-3-Clause 声明见仿真源码 `docs/review/DynamicX-LICENSE.txt` |
| 盐城工学院 [SaltWave](https://bbs.robomaster.com/article/1883272?source=4) | 历史对照实验使用的 7 号哨兵机械模型 |
| [Open CASCADE](https://dev.opencascade.org/)、[OCP](https://github.com/CadQuery/OCP) 与 [VTK](https://vtk.org/) | CAD 读取、三角化与网格处理 |

## 使用与再分发

本仓库的 [MIT 许可](../LICENSE) 保留征途 Uprising 与 SHARK 的版权声明。第三方代码、SDK、权重、录像、地图、标识和机械资产各有来源。使用或分发前请核查相应文件头、原作者条款和资产清单。仿真转换脚本记录了来源及哈希，点阵字模为近似绘制，车模也经过简化。
