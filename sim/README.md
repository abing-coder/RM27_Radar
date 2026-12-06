# RMUC 2027 雷达站 Gazebo 仿真平台（珠海科技学院 征途 Uprising 战队）

本目录为 **珠海科技学院 征途 Uprising 战队** RM27 雷达视觉系统的 **Gazebo 11 + ROS 2 Humble** 仿真环境（开发于独立仿真分支），用于在不依赖实车与赛场硬件的情况下验证目标检测、装甲板识别、双层单应性投影与状态跟踪精度。

---

## 1. 目录结构

```text
sim/
├── calibration/                  # 仿真相机精确解析双层单应性矩阵 (Layer 0 地面 / Layer 1 高地)
│   ├── arrays_sim_blue.npy
│   └── arrays_sim_red.npy
├── gazebo/
│   ├── models/
│   │   ├── rmuc2027_official/    # 复用 RM27_DRONE 的 RMUC 2027 官方 STEP 导出 3D 场地
│   │   ├── rm_field/             # 赛场材质、红蓝灯条与装甲板数字贴图
│   │   ├── radar_camera/         # 雷达站针孔相机传感器 (1600x1000 @ 20Hz, HFOV=1.24 rad)
│   │   └── rm_robot_{r,b}{1,3,4}/# 6 台带号数贴图与倾斜发光灯条的巡逻地面机器人
│   └── worlds/
│       ├── rmuc2027_radar_blue.world
│       └── rmuc2027_radar_red.world
├── scripts/
│   ├── generate_sim_assets.py    # 一键生成机器人模型、数字贴图、World 与解析标定矩阵
│   └── sim_patrol_and_eval.py    # 控制机器人巡逻，并将视觉遥测结果与仿真真值做厘米级误差对比
└── README.md
```

配套根仓库脚本与配置：
- 仿真运行配置：[configs/sim.yaml](../configs/sim.yaml)
- 一键启动脚本：[scripts/sim_radar.sh](../scripts/sim_radar.sh)

---

## 2. 坐标系与话题接口

- **Gazebo 场地坐标系**：场地中心为 `(0, 0, 0)`，`X ∈ [-14.0, +14.0] m`（`+X` 指向蓝方），`Y ∈ [-7.5, +7.5] m`，`Z` 轴向上（地面 `Z = 0.0 m`，中央高地 `Z = 0.30 m`）。
- **裁判系统 2800 × 1500 cm 映射**：
  ```text
  x_ref_cm = (x_world + 14.0) * 100.0
  y_ref_cm = (y_world + 7.5) * 100.0
  ```
- **ROS 2 通信接口**：
  - `/radar/camera/image_raw`（`sensor_msgs/Image`，`rgb8`）：Gazebo 雷达站相机图像输入
  - `/radar/camera/camera_info`（`sensor_msgs/CameraInfo`）：相机内参
  - `/gazebo/set_entity_state`（`gazebo_msgs/SetEntityState`）：巡逻节点驱动机器人在场地与高地移动
  - `/rm_radar_algorithm/telemetry`（`std_msgs/String`）：`radar_vision_cpp` 发布的实时识别与定位遥测，`sim_patrol_and_eval.py` 订阅该话题并打印 `[SimEval]` 真值对比误差

---

## 3. 环境依赖与编译

需要 **Ubuntu 22.04 + ROS 2 Humble + Gazebo 11**：

```bash
sudo apt install gazebo ros-humble-gazebo-ros-pkgs ros-humble-sensor-msgs xvfb
```

编译开启 ROS 2 图像订阅与遥测发布的 `radar_vision_cpp`：

```bash
source /opt/ros/humble/setup.bash
source /opt/intel/openvino_2026/setupvars.sh   # 按本机 OpenVINO 安装路径调整
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release -DRADAR_ENABLE_ROS2=ON
cmake --build cpp/build -j
```

---

## 4. 快速启动

```bash
# 1. 启动蓝方雷达视角（带 Gazebo GUI + 6 台巡逻车 + C++ 实时视觉与真值误差评估）
./scripts/sim_radar.sh --side B

# 2. 启动红方雷达视角
./scripts/sim_radar.sh --side R

# 3. 无界面模式（自动使用 xvfb-run 与软件渲染，适合 SSH/无显示器验证）
./scripts/sim_radar.sh --side B --headless

# 4. 仅启动仿真（不启动视觉程序）
./scripts/sim_radar.sh --side B --no-vision

# 5. 冻结车辆用于演练手动现场标定流程
./scripts/sim_radar.sh --side B --calibrate

# 6. 仅看第一视角雷达相机 + 2D 战术地图（类似视频测试模式，不开 Gazebo 3D 大窗口）
./scripts/sim_radar.sh --side B --no-gazebo-gui

# 7. 不跑视觉识别时，仍单独弹出第一视角相机画面
./scripts/sim_radar.sh --side B --no-vision --show-camera

# 8. 如 WSLg 下 Gazebo GUI 视图黑屏或闪烁，可单独为 gzclient 开启软件渲染
./scripts/sim_radar.sh --side B --software-gui
```

> **提示**：在完整 Gazebo GUI 中如果想在 Gazebo 内部再看一眼相机原始画面，可在顶部菜单打开 `Window -> Topic Visualization`（快捷键 `Ctrl+T`），展开 `Image` 选择 `/radar/camera/image_raw`。而 C++ 识别叠加框第一视角窗口为 `img`，2D 战术地图窗口为 `map_main`。

如需重新生成仿真机器人、World 文件与解析标定矩阵：

```bash
python3 sim/scripts/generate_sim_assets.py
```

---

## 5. WSL2 / WSLg 说明

- 一键脚本已默认设置 `GDK_BACKEND=x11`、`QT_QPA_PLATFORM=xcb`、`QT_X11_NO_MITSHM=1` 与 `GAZEBO_MODEL_DATABASE_URI=""`（禁止联网拉取外部 Gazebo 模型库，避免启动卡顿并兼容 WSLg X11 Qt 渲染）。
- 启动顺序会先等待 `gzserver` 就绪并发布 `/radar/camera/image_raw` 后再拉起 `gzclient` GUI，避免并发连接 `:0` / `11345` 导致窗口闪退。
- `--headless` 模式下脚本会自动启用 `xvfb-run` 与 `LIBGL_ALWAYS_SOFTWARE=1`，确保无独立显示器环境下相机传感器也能稳定渲染图像。
- 若本机桌面渲染异常（如视口黑屏），可追加 `--software-gui` 仅让 `gzclient` 使用软件 OpenGL。
