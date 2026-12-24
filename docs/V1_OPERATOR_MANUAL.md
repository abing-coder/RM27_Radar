# RMUC 2027 单目雷达站 V1.0 操作手册

珠海科技学院 征途 Uprising 战队 · 单目工业相机 + Intel NUC（目标 Core Ultra 5 225H）

## 1. 环境与构建

### 1.1 快速构建
```bash
# 赛场 / 离线（不依赖 ROS 2）
bash scripts/build_v1.sh --ros2 off --test

# 仿真 / ROS 2 桥接模式
bash scripts/build_v1.sh --ros2 on --test
```

说明：
- 自动检测 OpenVINO Runtime、OpenCV、Eigen3、yaml-cpp 与 nlohmann_json。
- 若存在 `/opt/MVS/lib/64/libMvCameraControl.so` 自动启用海康工业相机输入；否则仅禁用 `hik` 输入，不影响离线视频与静态图。
- 所有受控配置（`config.yaml`、`configs/competition.yaml`、`configs/sim.yaml`、`configs/offline_video_template.yaml`）默认为只读；运行时修改仅写入会话目录下的 `effective_config.yaml` 或 `.runtime/user_presets/`。

## 2. 统一五页签操作台

```bash
bash scripts/start_launcher.sh
```

顶部始终显示 **四态独立就绪灯**：
1. **进程运行** (`vision_running`)：C++ 主进程存活。
2. **遥测就绪** (`telemetry_ready`)：已成功产出有效帧。
3. **外部桥接** (`bridge_online`)：ROS 2 / 无线电桥接在线（离线模式显示“未连接（离线）”）。
4. **裁判确认** (`referee_confirmed`)：收到裁判下行数据确认（离线模式默认禁外发，显示“未确认（禁外发）”）。

五页签功能：
- **1. 运行总控与主视图**：默认加载共享模板 `configs/offline_video_template.yaml`；支持选择阵营、输入源（离线视频 / 静态图 / 海康 / Gazebo）、调度模式（`serial` 默认基线 / `pipeline` 跨帧并发）、Car/Armor OpenVINO 设备、`strict_device`、装甲池大小、会话录制、播放控制（暂停/单步/跳转/倍速/循环/快照）、实时预览与 8 车状态表（无真值时误差列固定显示“未提供（无真值）”）。
- **2. 一键自检与设备诊断**：调用 `python/preflight_check.py` 与 `radar_vision_cpp --probe-devices`，列出检查结果及可复制修复命令，并支持一键运行 `tools/nuc_benchmark.py`。
- **3. 单目标定**：查看当前标定文件及 sidecar 元数据一致性，调用 `python/calibration.py --config <会话副本>`，绝不覆盖受控 YAML；缺少元数据时可显式切换至离线演示模式。
- **4. 仿真控制台**：仅在 `sim/gazebo` 分支启用（`main` 分支置灰并提示手动 `git switch sim/gazebo`，不会自动切分支）。
- **5. 会话回放与协议自测**：浏览 `.runtime/sessions/`、生成/查看 `session_report.md`、对比两份会话、一键运行 2027 协议内存回环自测（`hardware_touched=false`）。

## 3. 命令行运行与回放控制

### 3.1 探测 OpenVINO 设备
```bash
./cpp/build/radar_vision_cpp --probe-devices --config configs/offline_video_template.yaml
```

### 3.2 离线视频会话录制

控制台选择蓝方和本地 `ultra2025_match.mp4`，起始帧设为 1500。只有匹配已知 SHA-256 的示例录像会加载同级 calibration 目录中的蓝方标定与地图。其他录像需配套标定。控制台支持倍速、暂停、单步和跳转。无控制文件的无界面批处理或显式 `--offline-deterministic` 不限速。停止后重新启动保留旧会话。

命令行可先运行下方的基准命令生成 `.runtime/nuc_benchmark/effective_bench.yaml`。也可以直接使用指定了 `global.test.video_path` 的离线配置。空路径模板只运行静态图。
```bash
./cpp/build/radar_vision_cpp \
  --config .runtime/nuc_benchmark/effective_bench.yaml \
  --headless \
  --frames 150 \
  --start-frame 1500 \
  --schedule pipeline \
  --offline-deterministic \
  --record-overlay \
  --session-dir .runtime/sessions/demo_1500 \
  --timeline-jsonl .runtime/sessions/demo_1500/timeline.jsonl
```

### 3.3 生成会话报告与对比
```bash
python3 python/session_report.py .runtime/sessions/demo_1500
python3 python/session_report.py --compare .runtime/sessions/run_a .runtime/sessions/run_b --require-measured
```

### 3.4 窗口交互快捷键
- `Space`：暂停 / 继续（暂停期间零重复发布、零重复落盘）
- `n` / `.`：单步前进 1 帧
- `[` / `]`：后退 / 前进 30 帧
- `r`：重置流至起始帧并清空跟踪状态
- `+` / `-`：加速 / 减速
- `l`：切换循环播放
- `s`：保存当前帧叠加快照到会话 `events/`
- `q` / `Esc`：退出

## 4. 协议回环自测、基准测试与打包

```bash
# 2027 协议内存回环自测（不打开串口，不触碰硬件）
python3 python/protocol_selftest.py --json

# OpenVINO / NUC 225H 基准矩阵
python3 tools/nuc_benchmark.py --out-dir .runtime/nuc_benchmark --frames 60

# 构建发布包与 SHA-256 清单
bash scripts/package_v1.sh --out-dir .runtime/dist
```

## 5. 常见故障排错
- **提示 `device_unavailable`**：说明启用了 `--strict-device` 且该设备驱动/插件未就绪。取消勾选或先运行 `--probe-devices` 确认实际枚举设备。
- **提示 `missing calibration sidecar`**：比赛配置要求具备完整元数据 sidecar；请先完成单目标定或切换到离线演示模板。
- **提示 `unknown projection.point_source`**：切换 Git 分支后请重新运行 `bash scripts/build_v1.sh`。
- **Gazebo 无画面或残留进程**：仅在 `sim/gazebo` 分支使用 `scripts/sim_radar.sh`，必要时添加 `--no-gazebo-gui` 并检查是否有旧 `gzserver` 进程占用端口 11345。
