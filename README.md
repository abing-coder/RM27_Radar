# RM27_Radar — 珠海科技学院 征途 Uprising 战队 2027 赛季雷达站视觉方案

本仓库为 **珠海科技学院 征途 Uprising 战队** 面向 **RoboMaster 2027 超级对抗赛** 的雷达站视觉系统方案，针对赛场 **Intel NUC（无独立显卡，纯 CPU / 核显 + OpenVINO）** 平台进行了深度适配与工程化重构。

系统采用 **C++17 实时视觉核心 + Python 标定与工具链** 的混合架构：通过架设单目工业相机俯视赛场，完成车辆检测、装甲板 ROI 异步识别、灯条颜色校验、双层仿射投影坐标解算以及卡尔曼滤波与盲区预测，最终将全场机器人坐标映射至 `2800 × 1500`（单位：cm）赛场地图并输出至裁判通信链路。

---

## 运行效果展示

以下为本机在 **纯 OpenVINO CPU** 模式下跑出的实际运行效果图：

### 1. 两级车辆检测 + 装甲板识别 + 灯条颜色校验

> 先用车辆模型框出全场机器人（蓝框），再把每台车裁出来送入装甲板模型认出编号（紫框），同时提取两侧灯条颜色做交叉验证，避免暗灯或数字反光导致误判阵营。

![车辆与装甲板识别效果](docs/images/vision_detection.jpg)

### 2. 多目标轨迹追踪模式（`tracker` + 动态 Batch）

> 开启 `tracker` 后，每帧先用卡尔曼滤波跟踪车框，再将所有车的 ROI 统一缩放到 `320×320` 拼成一个动态 batch（C++ 端为异步多流并行池）一次推理，相比 `1280×1280` 静态拼图大幅降低了 CPU 耗时。

![多目标追踪与动态 Batch 识别效果](docs/images/tracker_pipeline.jpg)

### 3. RMUC 2027 赛场双层仿射投影小地图

> 将识别到的机器人底部落点按地面层 / 高地层两套透视矩阵投影到赛场地图（空心圆代表己方，实心圆代表敌方）。仓库已内置 **RMUC 2027** 与 **RMUC 2026** 两套官方俯视地图与高度掩码，可在 `config.yaml` 中直接切换。

![RMUC 2027 赛场地图投影效果](docs/images/map_projection.jpg)

---

## 系统视觉链路

```mermaid
flowchart LR
  CAM["取图<br/>海康 MVS / USB / 测试视频"] --> CAR["车辆检测<br/>OpenVINO 640x640"]
  CAR --> ROI["裁剪每辆车 ROI"]
  ROI --> ARM["装甲板识别<br/>320x320 异步多流 / 动态 Batch"]
  ARM --> CLR["灯条颜色校验 + 连续帧确认"]
  CLR --> PRJ["双层仿射投影<br/>地面层 / 高地层掩码"]
  PRJ --> FLT["滑窗 / 门控卡尔曼滤波 + 盲区预测"]
  FLT --> TX["坐标输出<br/>ROS 2 / 串口"]
```

### 运行方案对比

| 运行方式 | 装甲板推理方式 | 适用场景 |
| --- | --- | --- |
| **C++17 核心 `radar_vision_cpp`（主力推荐）** | `320×320` OpenVINO 异步多流并行（`THROUGHPUT`） | 赛场主力运行：零 PyTorch 运行时开销，内置自适应半透明 HUD（仅 `img` + `map_main` 双窗口），支持海康 MVS C++ SDK 与 ROS 2 遥测 |
| Python `python/main.py`（`tracker`） | `320×320` 动态 batch 一次推理 | 调试对照、离线录像与比赛启动台联动 |
| Python `python/main.py`（`legacy`） | `1280×1280` 静态拼图推理 | 逐帧确认对照基线 |

---

## 快速上手

### 1. 编译与运行 C++17 核心（推荐）

依赖：OpenVINO Runtime（推荐 2026）、OpenCV、Eigen3、yaml-cpp、nlohmann-json；可选海康 `/opt/MVS` SDK 与 ROS 2 Humble。

```bash
# 1. 编译（如需开启 ROS 2 遥测发布，追加 -DRADAR_ENABLE_ROS2=ON）
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build cpp/build -j

# 2. 运行（自动读取 config.yaml，显示 img 与 map_main 双窗口，img 左上角内置 HUD，按 q 或 Esc 退出）
./cpp/build/radar_vision_cpp --config config.yaml

# 3. 无界面测试模式（运行 10 帧并打印各阶段耗时）
./cpp/build/radar_vision_cpp --config config.yaml --headless --frames 10
```

### 2. Python 环境安装（用于标定工具、模型转换、启动台与单元测试）

```bash
git clone https://github.com/abing-coder/RM27_Radar.git
cd RM27_Radar

conda create -n radar python=3.10 -y
conda activate radar
pip install -r requirements-nuc.txt
```

### 3. 模型转换（仓库已内置 OpenVINO FP16 IR 模型）

```bash
python tools/onnx2openvino.py
```

会在 `models/` 下生成：
- `models/car_openvino_model/`（车辆检测）
- `models/armor_openvino_model/`（静态装甲板模型）
- `models/armor_batch_openvino_model/`（动态 batch 装甲板模型）

### 4. 切换 2027 / 2026 赛季地图

在 [config.yaml](config.yaml) 中修改 `global.map_season` 即可在 **C++ 主程序**、**Python 主程序** 和 **标定工具** 中同步切换：

```yaml
global:
  state: 'B'          # 己方阵营 'R' / 'B'
  map_season: '2027'  # 可选 '2027'（2027 新赛季）、'2026'（2026 赛季）、'ultra2025' 或留空使用 map_images
```

### 5. 赛前现场标定与 Python 调试入口

```bash
# 打开 PyQt5 双层仿射现场标定界面（支持“地图预制”快速复标）
python python/calibration.py

# 启动 Python 比赛主程序或图形化启动台
python python/main.py
python python/launcher.py

# 运行全套单元测试
python -m pytest tests -v
```

---

## RMUC 2027 赛季适配清单

- [x] **Intel NUC 纯 OpenVINO 推理与 C++17 核心重构**：完成全流程 OpenVINO 适配及 C++17 异步多流实时视觉核心。
- [x] **2027 新赛季地图与高度掩码**：基于 RMUC 2027 官方场地尺寸与渲染图构建 `assets/maps/2027/`（支持与 `2026` 地图一键切换）。
- [ ] **2027 新兵种与装甲板数据集适配**：针对 2027 赛季取消 2 号工程机器人、1 号重装机器人换装小装甲板，重训并更新 `configs/armor.yaml` 与检测模型；同步升级中央 200 mm 梯形高地三层投影或 3D PnP 射线定位。
- [ ] **2027 裁判系统协议升级**：配合无线电通信端升级 `0x0121`（13 字节，支持自适应装甲加固指令）与 `0x020E`（8 字节），并补全 C++ 端异步录像与串口通信。

---

## 目录结构

```text
RM27_Radar/
├── cpp/                          # C++17 原生 OpenVINO 实时视觉核心（CMake 工程）
│   ├── CMakeLists.txt
│   ├── include/radar/            # 检测、追踪、投影、滤波、取图、遥测头文件
│   └── src/                      # 核心实现与 radar_vision_cpp 入口
├── python/                       # Python 运行时、标定、启动台与算法工具模块
│   ├── main.py                   # Python 视觉主程序
│   ├── calibration.py            # PyQt5 双层仿射现场标定界面
│   ├── launcher.py               # PyQt5 比赛启动台
│   ├── tracking/                 # Python 版轨迹追踪与流水线
│   └── ...                       # 颜色校验、串口、录像、存储与状态管理模块
├── tools/                        # 离线工具脚本（模型转换与掩码绘制）
│   ├── onnx2openvino.py          # 一键转 OpenVINO IR 模型（含动态 batch）
│   ├── onnx2engine.py            # TensorRT 转换脚本（保留兼容）
│   ├── export.py                 # YOLOv5 模型导出脚本
│   └── make_mask.py              # 交互式高度掩码绘制工具
├── assets/                       # 静态视觉资产
│   ├── maps/2027/                # RMUC 2027 俯视图、红蓝标定底图与无损高度掩码
│   ├── maps/2026/                # RMUC 2026 赛季地图资产（保留兼容）
│   ├── calibration/              # 默认仿射标定矩阵 (.npy/.npz) 与预制点位 JSON
│   └── test_images/              # 离线测试图像
├── configs/                      # 模型类别配置文件（car.yaml / armor.yaml）
├── models/                       # 检测权重与 OpenVINO IR 模型目录
├── utils/                        # YOLOv5 基础工具库
├── third_party/                  # 第三方 SDK 绑定（海康 MvImport / MvImport_Linux）
├── scripts/                      # udev 规则与开机自启脚本
├── docs/images/                  # 文档运行效果图
├── tests/                        # 单元测试集（python -m pytest tests -v）
├── raw/                          # 本地大型数据集、测试视频与官方 STEP CAD 模型（已 gitignore）
├── config.yaml                   # 全局运行配置文件
├── pyproject.toml                # pytest 配置（pythonpath = ["python", "."]）
├── requirements-nuc.txt          # Intel NUC 纯 CPU/OpenVINO 依赖清单
├── LICENSE                       # MIT 开源许可声明
└── README.md
```

---

## 开源引用与致谢

本项目由 **珠海科技学院 征途 Uprising 战队** 维护开发，遵循 **MIT License** 开源（其中 `models/`、`utils/`、`tools/export.py` 等 YOLOv5 基础组件保留原 GPL-3.0 协议声明；海康 SDK 绑定保留厂商原有版权条款）。

本项目参考、引用或集成了以下优秀开源项目，特此致谢：

1. **[JNU-SHARK/shark-radar-vision](https://github.com/JNU-SHARK/shark-radar-vision)**（MIT License）  
   本项目的上游基础工程，提供了双级 YOLO 识别、灯条几何与像素颜色防抖校验、双层仿射投影、轨迹追踪流水线、PyQt5 标定工具与比赛启动台等核心设计。
2. **HKUST ENTERPRIZE**（MIT License）  
   级联轨迹追踪与基于槽位的机器人身份分配算法参考来源。
3. **[ultralytics/yolov5](https://github.com/ultralytics/yolov5)**（GPL-3.0 License）  
   提供目标检测网络结构、预处理/后处理工具与 ONNX/OpenVINO 导出框架。
4. **[openvinotoolkit/openvino](https://github.com/openvinotoolkit/openvino)**（Apache-2.0 License）  
   提供 Intel NUC 平台高性能 CPU/iGPU 同步与异步多流深度学习推理引擎。
5. **[OpenCV](https://opencv.org/)**、**[Eigen](https://eigen.tuxfamily.org/)**、**[yaml-cpp](https://github.com/jbeder/yaml-cpp)**、**[nlohmann/json](https://github.com/nlohmann/json)**  
   为 C++17 实时视觉核心提供图像处理、矩阵滤波、配置解析与遥测序列化支持。
