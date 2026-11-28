# RM27_Radar

面向 **RoboMaster 2027 赛季**、针对 **Intel NUC（CPU / 核显）+ OpenVINO** 深度适配的视觉雷达站项目。

只需在赛场架设一台工业相机俯视全场，程序就会自动找出场上所有机器人，认出它们的红蓝阵营和编号，把坐标换算到 `2800 × 1500`（单位：cm）的赛场平面地图上，并按裁判系统协议持续输出位置信息。

本项目基于开源视觉雷达项目 [shark-radar-vision](https://github.com/JNU-SHARK/shark-radar-vision) 进行二次开发，重点解决了无 NVIDIA 独立显卡的 Intel NUC 平台无法使用 TensorRT 的问题，使其在纯 CPU 环境下也能稳定跑通两级视觉识别与多目标追踪。

---

## 运行效果展示

以下为本机在 **纯 OpenVINO CPU** 模式下，基于赛场实拍测试图 `images/test_image.jpg` 跑出的实际效果图：

### 1. 两级车辆检测 + 装甲板识别 + 灯条颜色校验

> 先用车辆模型框出全场机器人（蓝框），再把每台车裁出来送入装甲板模型认出编号（紫框），同时提取两侧灯条颜色做交叉验证，避免暗灯或数字反光导致误判阵营。

![车辆与装甲板识别效果](docs/images/vision_detection.jpg)

### 2. 多目标轨迹追踪模式（`hkust_tracker` + 动态 Batch）

> 开启 `hkust_tracker` 后，每帧先用卡尔曼滤波跟踪车框，再将所有车的 ROI 统一缩放到 `320×320` 拼成一个动态 batch 一次推理，相比 `1280×1280` 静态拼图大幅降低了 CPU 耗时。

![多目标追踪与动态 Batch 识别效果](docs/images/tracker_pipeline.jpg)

### 3. 赛场双层仿射投影小地图

> 将识别到的机器人底部落点按地面层 / 高地层两套透视矩阵投影到赛场地图（空心圆代表己方，实心圆代表敌方）。
> *注：下图使用仓库默认标定矩阵演示投影效果，实际架设相机后请先运行标定工具重新点选标定点。*

![赛场地图投影效果](docs/images/map_projection.jpg)

---

## 这套雷达是怎么工作的？

用大白话来说，整个视觉链路每帧只做 6 件事：

1. **取图**：支持海康工业相机（USB3 / 网口）、普通 USB 相机，以及本地视频 / 图片测试模式。
2. **找车**：用 640×640 的车辆检测模型，把画面里所有机器人的大框先找出来。
3. **认号**：把每辆车的区域裁剪出来，交给装甲板模型识别具体编号和颜色。
4. **防抖确认**：结合模型输出和灯条实际颜色，连续多帧一致才算“确认身份”，防止单帧闪断或误认。
5. **坐标投影**：根据掩码区分地面与高地，把车框底部中心换算成 `2800 × 1500` 赛场坐标。
6. **滤波与保持**：经过滑窗或门控卡尔曼滤波平滑坐标，短时遮挡时保持最后位置，进入盲区后按预设关键点继续预报，再通过 ROS 2 或串口发给裁判系统侧。

```mermaid
flowchart LR
  CAM["取图<br/>海康 / USB / 测试图"] --> CAR["车辆检测<br/>OpenVINO 640x640"]
  CAR --> ROI["裁剪每辆车 ROI"]
  ROI --> ARM["装甲板识别<br/>320x320 动态 Batch / 1280x1280 拼图"]
  ARM --> CLR["灯条颜色校验 + 连续帧确认"]
  CLR --> PRJ["双层仿射投影<br/>地面层 / 高地层"]
  PRJ --> FLT["滤波 + 遮挡保持 + 盲区预测"]
  FLT --> TX["坐标输出<br/>ROS 2 / 串口"]
```

### 两条推理链路怎么选？

在 `config.yaml` 里通过 `algorithm.mode` 切换（本仓库默认已设为推荐的 `hkust_tracker`）：

| 运行方式 | 装甲板推理方式 | 实测耗时（纯 CPU） | 适用场景 |
| --- | --- | --- | --- |
| **C++ 核心 `radar_vision_cpp`（推荐）** | `320×320` 异步多流并行（`THROUGHPUT`） | **~132–177 ms（~5.7–7.6 FPS）** | 赛场主力运行：零 PyTorch 依赖，支持海康 MVS C++ SDK 与 ROS 2 |
| Python **`hkust_tracker`** | `320×320` 动态 batch 一次推理 | ~200 ms（~5.0 FPS） | 调试、离线录像与快速验证算法 |
| Python `legacy` | `1280×1280` 静态拼图推理 | ~551 ms（~1.8 FPS） | 成熟稳健的逐帧确认链路，适合有独显场景 |

---

## C++17 原生实时视觉核心（推荐混合架构）

为了在 **Intel NUC** 上彻底摆脱 PyTorch 依赖并榨干 CPU 多核性能，仓库新增了 `cpp/` 目录下的 **C++17 实时视觉核心**，与原有 Python 离线工具构成“**C++ 跑比赛 + Python 做标定/转模型**”的混合架构：

- **纯 C++ 实时主链路**：OpenVINO 2026 C++ Runtime（车辆 `LATENCY` + 装甲板 `THROUGHPUT` 异步多流池）+ ByteTrack 轨迹追踪 + 匈牙利全局身份匹配 + 灯条颜色校验 + 双层仿射投影 + 卡尔曼滤波 + 盲区预测。
- **零 PyTorch 运行时开销**：编译后只需 OpenVINO Runtime、OpenCV、Eigen3、yaml-cpp 与 nlohmann-json 即可运行。
- **可选硬件与通信接入**：检测到 `/opt/MVS` 时自动启用海康 MVS C++ SDK；CMake 开启 `-DRADAR_ENABLE_ROS2=ON` 时自动向 `/rm_radar_algorithm/telemetry` 发布 JSON 遥测。

### 编译与运行 C++ 版本

```bash
# 1. 编译（如开启 ROS 2 遥测发布，追加 -DRADAR_ENABLE_ROS2=ON）
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build cpp/build -j

# 2. 运行（自动读取 config.yaml，带可视化三窗口，按 q 或 Esc 退出）
./cpp/build/radar_vision_cpp --config config.yaml

# 3. 无界面压测模式（跑 10 帧测试图/视频并打印各阶段耗时）
./cpp/build/radar_vision_cpp --config config.yaml --headless --frames 10
```

---

## 针对 Intel NUC 的二次开发改动

相比原版强依赖 NVIDIA CUDA + TensorRT（`.engine`）和硬件编码（`h264_nvenc`）的方案，本仓库做了以下轻量化改造：

- **OpenVINO 原生推理适配**：升级 `models/common.py` 与 `detect_function.py`，支持现代 OpenVINO Python API，自动识别 `*_openvino_model` 目录与 `.xml` 模型，并原生支持动态 batch。
- **推理设备可配与自动回退**：在 `config.yaml` 新增 `inference.openvino_device`（支持 `CPU` / `AUTO` / `GPU`），配置 Intel 核显但缺少驱动时自动安全回退到 `CPU`。
- **一键纯 CPU 模型转换脚本**：新增 `onnx2openvino.py`，不需要装 NVIDIA 显卡驱动或 TensorRT，直接把 `.onnx` / `.pt` 转成 FP16 OpenVINO IR 模型（含 `320×320` 动态 batch 版）。
- **无 NVENC 录像兼容**：将 `recording.codec` 默认改为 `libx264`（并保留 `mp4v` / `MJPG` 自动回退）。
- **NUC 精简依赖清单**：新增 `requirements-nuc.txt`，安装纯 CPU 版 PyTorch 与 OpenVINO，免去数 GB 的 CUDA 安装包。

---

## 快速上手

### 1. 安装环境（以 Conda 为例）

```bash
git clone https://github.com/abing-coder/RM27_Radar.git
cd RM27_Radar

conda create -n radar python=3.10 -y
conda activate radar
pip install -r requirements-nuc.txt
```

### 2. 转换 OpenVINO 模型（仓库已内置转好的模型，如需重新导出可执行）

```bash
python onnx2openvino.py
```

会在 `models/` 下生成：
- `models/car_openvino_model/`（车辆检测）
- `models/armor_openvino_model/`（静态装甲板拼图）
- `models/armor_batch_openvino_model/`（动态 batch 装甲板识别）

### 3. 无相机快速体验（测试图片 / 测试视频）

当前 `config.yaml` 默认已开启离线测试模式（`global.camera_mode: 'test'`、`global.save_img: false`），如果没有指定测试视频会自动读取 `images/test_image.jpg`：

```bash
python main.py       # 直接打开 相机画面 / 赛场地图 / 信息面板 三个窗口（按 q 或 Esc 退出）
# 或者启动图形化比赛控制台：
python launcher.py
```

如果想用自己的录像视频测试，把视频放到项目内并在 `config.yaml` 中修改：
```yaml
global:
  camera_mode: 'test'
  test:
    video_path: 'raw/你的测试视频.mp4'
```

### 4. 实机部署到赛场 NUC

1. **连接相机**：
   - 使用海康工业相机：安装 Linux 版海康 MVS SDK，配置 `scripts/99-hikrobot-usb.rules`，并将 `config.yaml` 的 `global.camera_mode` 改为 `'hik'`。
   - 使用普通 USB 相机：改为 `'video'`。
2. **手动标定场地**：
   ```bash
   python calibration.py
   ```
   左边点相机画面、右边点赛场地图，分别标定地面层和高地层对应点，保存后会生成红/蓝方仿射矩阵文件。
3. **核显提速（可选）**：若 NUC 安装了 Intel GPU OpenCL / Level-Zero 运行时驱动，可将 `config.yaml` 中的 `inference.openvino_device` 设为 `'AUTO'` 或 `'GPU'`。

---

## RMUC 2027 赛季适配计划（持续更新中）

当前版本已完成“视觉链路在 Intel NUC + OpenVINO 上跑通”，后续将按 2027 赛季新规则逐步完成以下改造：

- [ ] **新赛季兵种与装甲板模型更新**：适配 2027 赛季取消 2 号工程机器人、1 号重装机器人换用小装甲的规则，重采数据集并更新 `yaml/armor.yaml` 与检测模型。
- [ ] **2027 新赛场地图与高度层标定**：替换 2027 官方场地底图与高度掩码，适配 200 mm 梯形高地、中央高地装配区与三条隧道的视觉遮挡/盲区预测点位。
- [ ] **2027 裁判系统协议升级**：升级 `0x0121`（扩展至 13 字节，支持自适应装甲加固指令）与 `0x020E`（扩展至 8 字节），清理 `0x0305` / `0x020C` 中已取消的 2 号槽位。
- [ ] **无线电侧联动**：配合 ROS 2 Humble 无线电接收端完成信息波/干扰波解析与坐标融合。

---

## 项目目录速览

```text
RM27_Radar/
├── cpp/                    # C++17 原生 OpenVINO 实时视觉核心（CMake 工程）
│   ├── CMakeLists.txt
│   ├── include/radar/      # 推理、追踪、投影、滤波、取图、遥测头文件
│   └── src/                # 核心实现与 radar_vision_cpp 入口
├── main.py                 # Python 视觉主程序（识别、追踪、投影、滤波、发送）
├── launcher.py             # PyQt5 图形化比赛启动台
├── calibration.py          # 双层仿射手动标定工具（Python）
├── detect_function.py      # YOLOv5 多后端推理封装（OpenVINO / ONNX / PyTorch / TRT）
├── onnx2openvino.py        # 一键转 OpenVINO IR 模型（含动态 batch）
├── vehicle_color.py        # 灯条几何颜色提取与阵营防抖记忆
├── tracking/               # Python 版轨迹追踪与动态 batch 流水线
├── models/                 # 检测模型（pt / onnx / openvino_model）
├── docs/images/            # README 运行效果图
├── config.yaml             # 全局参数配置文件
├── requirements-nuc.txt    # Intel NUC 专用 Python 依赖清单
└── tests/                  # 单元测试集（python -m pytest tests -v）
```

---

## 开源声明与致谢

- **开源协议**：本项目基于 **MIT License** 开源（仓库中 `utils/`、`models/`、`export.py` 等上游 YOLOv5 基础组件保留原 GPL-3.0 协议声明）。你可以自由学习、修改、二次开发和用于参赛，但请保留原作者的版权与许可声明。
- **特别致谢**：
  - 本项目基于开源仓库 **[shark-radar-vision](https://github.com/JNU-SHARK/shark-radar-vision)** 进行二次开发，感谢原作者团队在两级检测、灯条颜色校验、双层仿射投影、轨迹追踪以及工程化启动台方面的扎实工作与无私开源！
  - 感谢 **[Ultralytics YOLOv5](https://github.com/ultralytics/yolov5)** 提供目标检测基础框架。
  - 感谢 **[OpenVINO](https://github.com/openvinotoolkit/openvino)** 开源工具套件提供高效的 Intel 平台推理支持。
