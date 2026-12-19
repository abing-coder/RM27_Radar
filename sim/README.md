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
│   ├── generate_sim_assets.py    # 一键生成机器人模型、数字贴图、World 与解析标定矩阵（支持 --scene/--robot-profile/--camera-profile/--lighting-profile）
│   ├── sim_scenes.py             # 共享 6-DOF 仿真场景定义（rules_2027_8car 默认、candidate_c2、legacy 历史回归）
│   ├── sim_camera_profiles.py    # 雷达相机与基座护栏配置（legacy_4p3m / rm27_s98）及隔离标定写入
│   ├── sim_armor_module.py       # RMUC 2027 S120-S130 15° 小装甲点阵模块（sim_approx_dotmatrix_v1，is_official_glyph=False）
│   ├── robot_profiles.py         # 分车型 6-DOF 包络、轮底接触点、扫掠半径与装甲锚点配置
│   ├── sim_realism_materials.py  # 中性灰与差异化 OGRE 机械材质生成
│   ├── convert_cad_robots.py     # 离线 STEP(OCP)/URDF 转换与递进网格简化工具（输出至 ~/.cache/rm27-radar-assets/converted/）
│   ├── audit_map_projectors.py   # 42,000 点官方场地 G0/G1/G2 投影与护栏遮挡审计
│   ├── audit_field_terrain.py    # 81 块官方 CAD 碰撞网格三维审计（支持 --robot-profile 分车型包络与扫掠净空）
│   ├── label_patrol_tracks_independent.py # 6-DOF 分车型独立 GT 框与装甲像素宽度标注
│   ├── run_stage4_ablation.py    # 阶段四 V0-V6 单因素真实度消融、截图与 G0/G1/G2 同像素对照脚本
│   ├── sim_eval.py               # 纯 Python 评分核心（无 ROS 依赖）：真值存储、遥测校验、去重、统计
│   └── sim_patrol_and_eval.py    # ROS 节点：巡逻写入 + GetEntityState 真值读回 + 遥测订阅与 [SimEval] 报告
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
  - `/gazebo/set_entity_state`（`gazebo_msgs/SetEntityState`）：巡逻节点驱动机器人在场地与高地移动（**仅巡逻模式写入，`--freeze` 完全不写**）
  - `/gazebo/get_entity_state`（`gazebo_msgs/GetEntityState`）：评估节点以 `world` 参考系逐车读回**实际位姿**，这是评分唯一的真值来源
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

# 9. 使用 Stage C2 三维地形合法场景（隔离输出生成，不覆盖默认 checked-in world）
python3 sim/scripts/generate_sim_assets.py --scene candidate_c2 --worlds-only --output-dir /tmp/cand_c2_worlds
python3 sim/scripts/audit_field_terrain.py --scene candidate_c2 --world /tmp/cand_c2_worlds/rmuc2027_radar_blue.world --step 0.05
./scripts/sim_radar.sh --side B --scene candidate_c2 --scene-file /tmp/cand_c2_worlds/scene.json --world-file /tmp/cand_c2_worlds/rmuc2027_radar_blue.world

# 10. 阶段四高真实性仿真（默认场景已切换为 rules_2027_8car；保留 --scene legacy 历史回归）
# 离线转换外部缓存 STEP/URDF（第三方模型与 STL 始终保留在 ~/.cache/rm27-radar-assets/，不入 Git）
~/miniconda3/envs/radar/bin/python sim/scripts/convert_cad_robots.py --reuse-work
# 启动完整高真实性仿真（CAD/URDF + S120 15° 点阵装甲 + rm27_s98 相机护栏 + 真实补光）
./scripts/sim_radar.sh --side B --headless --scene rules_2027_8car \
  --robot-profile cad_mat --camera-profile rm27_s98 --lighting-profile realistic
# 分车型 0.02m 步长地形审计
~/miniconda3/envs/radar/bin/python sim/scripts/audit_field_terrain.py \
  --scene rules_2027_8car --robot-profile cad --step 0.02
# 运行 V0-V6 单因素真实度消融对照
~/miniconda3/envs/radar/bin/python sim/scripts/run_stage4_ablation.py
# 如需保存 C++ 首帧/逐帧识别调试图：可追加 --sim-diag-dir /tmp/sim_diag
```

> **提示**：在完整 Gazebo GUI 中如果想在 Gazebo 内部再看一眼相机原始画面，可在顶部菜单打开 `Window -> Topic Visualization`（快捷键 `Ctrl+T`），展开 `Image` 选择 `/radar/camera/image_raw`。而 C++ 识别叠加框第一视角窗口为 `img`，2D 战术地图窗口为 `map_main`。

如需重新生成仿真机器人、World 文件与解析标定矩阵（`sim_radar.sh` 默认 `--scene rules_2027_8car`；`generate_sim_assets.py` 支持 `--robot-profile basic|angle15|dotmatrix|cad|cad_mat`、`--camera-profile legacy_4p3m|rm27_s98`、`--lighting-profile legacy|realistic` 以及隔离 `--output-dir` / `--models-out-dir`）：

```bash
python3 sim/scripts/generate_sim_assets.py
```

---

## 5. `[SimEval]` 评估器说明（阶段 A）

评分规则全部在 [sim/scripts/sim_eval.py](scripts/sim_eval.py)，可在没有 ROS / Gazebo 的环境下用 `pytest tests/test_sim_eval.py` 直接验证。

**真值来源**：只使用 `/gazebo/get_entity_state` 的读回（world 参考系，响应成功、模型名匹配、坐标有限）。巡逻路线只是控制指令，**绝不**作为真值；写入成功也不等于位置测量。

**换算**：`x_cm=(x_world+14)×100`，`y_cm=(y_world+7.5)×100`，红蓝相机共用同一裁判坐标系，不做 Y 翻转。主误差为 XY 欧氏距离，Z 仅保留作诊断。

**两种模式**

| 模式 | 写入 | 真值有效条件 | 主误差 `mean_cm` |
| --- | --- | --- | --- |
| `freeze`（`--freeze`） | **0 次写入**，仍每 `gt-rate` 读回六车 | 读回新鲜（≤ `gt-ttl`）且连续 `freeze-stable-reads` 次变化 ≤ `freeze-stable-tol-cm`；手动挪车后旧真值失效，重新稳定后恢复 | 仅统计同名 `measured` 且有有效真值的车 |
| `patrol`（默认） | 每车至多一条在途 `SetEntityState`，检查返回值/异常/超时 | 读回新鲜即可 | **恒为 `null`**，状态 `unaligned`：图像采集时刻与真值尚未对齐（阶段 B 解决） |

**`status` 取值**：`ok`、`no_measured`（有真值但无实测）、`all_missing`（遥测六车全缺失）、`no_gt`（无有效真值）、`unaligned`（动态模式）、`no_telemetry`（从未收到合法遥测）、`stale_telemetry`（遥测超时）。

**计数字段**：`expected`（场景车辆数 6）、`gt`（有效真值数）、`measured`（有真值且同名 `measured`）、`hold`、`blind`、`missing`、`no_gt`、`invalid`（非法条目）；`coverage = measured / gt`，无真值时为 `null`。它只是**输出覆盖率**，未建立可见性标注前不是检测召回率。`hold`（遮挡保持）与 `blind`（盲区预测）不计入主误差。

**遥测校验**：非 JSON、schema 不符、阵营不符、`source_time` 非法、坐标非有限/越界、`(0,0)` 但 `valid=true`、字段类型错误均被拒绝或标为 `invalid`，不会崩溃、不污染统计、不刷新存活时间。每条合格遥测只结算一次；以 `(run_id, 来源, 阵营, source_time)` 去重（缓存有界），乱序消息拒收。v1 没有图像序号，因此只能识别重复遥测；静止车辆的新帧会被正常计数。

**可调参数**（`python3 sim/scripts/sim_patrol_and_eval.py --help`）

| 参数 | 默认值 | 单位 | 说明 |
| --- | --- | --- | --- |
| `--freeze` | 关 | — | 冻结模式，完全不写位置 |
| `--rate` | 20 | Hz | 巡逻写入频率 |
| `--side` | 无 | — | 预期遥测阵营 `B/R`，不符则拒收（`sim_radar.sh` 已自动传入） |
| `--gt-rate` | 5 (脚本自动 40/10) | Hz | 真值读回频率（`sim_radar.sh` 动态默认 40 Hz，冻结默认 10 Hz） |
| `--report-interval` | 2.0 | s | `[SimEval]` / `[StageB]` 输出间隔 |
| `--telemetry-timeout` | 3.0 | s | 超过则 `stale_telemetry` / `stale_eval` |
| `--gt-ttl` | 2.0 | s | 读回超过则该车 `no_gt` |
| `--service-timeout` | 1.0 | s | 服务请求超时，超时移除 pending 请求并忽略迟到响应 |
| `--freeze-stable-tol-cm` | 1.0 | cm | 冻结稳定判定 / discrete 括号静止容差 |
| `--freeze-stable-reads` | 2 | 次 | 冻结需连续稳定读回次数 |
| `--window-size` | 100 | 遥测帧 | 滚动统计窗口，按有效样本加权 |
| `--eval-topic` | 空（默认关闭） | — | 阶段 B `uprising.radar.sim_eval.v1` 话题名 |
| `--eval-jsonl` | 空（默认关闭） | — | 阶段 B 逐帧配对 JSONL 保存路径 |
| `--motion-mode` | `discrete` | — | 阶段 B 真值配对方式：`discrete` 或 `continuous` |
| `--max-align-dt-ms` | 80.0 | ms | 阶段 B 括号最近邻与半跨度上限 |
| `--pending-wait-s` | 0.6 | s | 图像先于真值到达时等待括号闭环上限 |

---

## 5.5 阶段 B：图像采集时间戳对齐与动态评估

1. **三类时钟完全隔离**：
   - 仿真推进、暂停与回退判定统一基于 ROS `/clock`；回退超过 500 ms 时递增 `sim_epoch` 并清空旧真值历史、未结算队列与跟踪器状态。
   - 视觉跟踪器与阶段 B 精度配对仅使用每帧 `Image.header.stamp`（精确整数纳秒 `image_stamp_ns`），与 pixel/`rx_seq`/`proc_seq` 从同一帧消息原子提取；C++ 端保留 `KeepLast(1) + best_effort`，重复或乱序时间戳直接跳过。
   - 帧率统计、推理耗时与服务超时继续使用系统单调时钟；比赛遥测 `uprising.radar.telemetry.v1`（`/rm_radar_algorithm/telemetry`）协议与 `source_time` 语义保持 100% 不变。
2. **评测旁路协议默认关闭**：
   - C++ 与 `configs/sim.yaml` 默认不启用 `--sim-eval-topic`；`sim_radar.sh` 运行仿真评估时显式传入 `--sim-eval-topic /rm_radar_sim/eval_frame` 与共享 `--sim-run-id`。
3. **动态括号配对原则（绝不用将来唯一真值反推或外推）**：
   - 若图像到达早于最新 GT，`StageBEvaluator` 先入 `pending_frames` 队列等待 `GetEntityState` 括号闭环，超时记为 `pending_expired`。
   - `discrete` 模式要求括号两端均满足 `--max-align-dt-ms`（默认 `80 ms`）且前后位移 ≤ `freeze_stable_tol_cm`，使用离散前序端点 `gt_prev` 并标记 `assumed_stationary_bracket`，跳变区间拒绝为 `discrete_jump_unproved`；`continuous` 模式仅在严格括号内做线性插值诊断。
4. **阶段 C 离线可核验口径与地形审计**：
   - 显式区分 `N`（总车位槽=6×帧数）、`G`（有效真值槽）、`M`（视觉 `measured` 槽）与 `P`（有效同名配对槽），同时输出 `G/N`（`gt_rate`）、`P/M`（`pair_rate`）与 `P/G`（`coverage`）；滚动窗口（`win_frames`）、当前 epoch（`ep_frames`）与全程累计独立统计。
   - 逐帧 JSONL 采用 `uprising.radar.sim_eval_record.v2`（记录前后 GT 括号时间戳与坐标、实际选值、`dt_prev_ms`/`dt_next_ms` 与分车拒绝原因，并区分精确匹配 `exact_samples` 与静止括号保持 `paired_assumed_stationary_samples`），丢弃事件写入同目录 `.drops.jsonl` 并禁止不同运行/阵营混写；可用 `sim_eval.recompute_jsonl_summary()` 或 [docs/review/stage_b_audit.py](../docs/review/stage_b_audit.py) 离线复算对齐。
   - C++ 与 Python 在仿真评测模式下同时订阅 `/clock` 统一检测回退并同步 `sim_epoch`（`FrameClockTracker` 对超前量超过 500 ms 的滞后旧帧一律判定 `OUT_OF_ORDER`）；`sim/scripts/sim_scenes.py` 共享 6-DOF 场景位姿与斜坡贴合 RPY，`sim/scripts/audit_field_terrain.py` 用于对官方 81 个 STL 碰撞网格及 6 车闭合巡逻路线进行实体水密区间、四轮支承、边角扫掠与六车安全间距三维审计。
5. **C++ 与 Python 测试**：
   - C++ CTest（ROS 2 开启与关闭双构建均执行，含 14 项测试）：`ctest --test-dir cpp/build --output-on-failure`
   - Python 单元测试：`PYTHONPATH=python:sim/scripts:. python3 -m pytest tests docs/review/stage_b_probes.py -v`

---

## 6. WSL2 / WSLg 说明

- 一键脚本已默认设置 `GDK_BACKEND=x11`、`QT_QPA_PLATFORM=xcb`、`QT_X11_NO_MITSHM=1` 与 `GAZEBO_MODEL_DATABASE_URI=""`（禁止联网拉取外部 Gazebo 模型库，避免启动卡顿并兼容 WSLg X11 Qt 渲染）。
- 启动顺序会先等待 `gzserver` 就绪并发布 `/radar/camera/image_raw` 后再拉起 `gzclient` GUI，避免并发连接 `:0` / `11345` 导致窗口闪退。
- `--headless` 模式下脚本会自动启用 `xvfb-run` 与 `LIBGL_ALWAYS_SOFTWARE=1`，确保无独立显示器环境下相机传感器也能稳定渲染图像。
- 若本机桌面渲染异常（如视口黑屏），可追加 `--software-gui` 仅让 `gzclient` 使用软件 OpenGL。
