# RMUC 2027 单目雷达站整机操作规程（SOP）

本规程适用于 **单目工业相机 + Intel NUC（无独显/无深度/无激光雷达）** 平台下的离线调试、现场标定、配套录像验证、实时地图监控、诊断导出、异常恢复与回退。**所有示例均保持离线或模拟通信（零真实裁判链路外发）**；接入正式赛场裁判链路须另行获得授权并通过现场验收。

---

## 0. 目录与分支前提

- 仅使用单个仓库目录（如 `RM27_Radar_Vision`），严禁新建重复 worktree 或克隆目录。
- 赛场运行与实机调试在 `main` 分支；仿真验证与候选算法对照在 `sim/gazebo` 分支。
- `main` 比赛配置 `configs/competition.yaml` 默认值保持：
  - `projection.point_source: 'car_bottom'`（`car_x_ratio: 0.5`, `car_y_ratio: 0.92`）
  - 双层单应性 `G0` + `position_filter.type: 'kalman'` + `blind_zone.mode: 'legacy'`
  - `projection.allow_out_of_roster_armor_geometry: false`
- 任何仿真专用权重（如 `neural_v1`）、CAD 尺寸（`shared_2026`）及 Gazebo 真值不得放入 `main` 或实机配置。

---

## 1. 环境与设备只读预检

预检过程**不会**打开工业相机、串口、ROS 2 发布器或 Gazebo：

```bash
# main（离线演示 / 模板配置）
python3 python/preflight_check.py --config configs/demo.yaml --json
python3 python/preflight_check.py --config configs/offline_video_template.yaml --json

# sim/gazebo（仿真配置）
python3 python/preflight_check.py --config configs/sim.yaml --allow-sim-modes --json
```

预检校验项：
- 配置文件字段与 `runtime.profile`（`competition` / `demo` / `offline`）一致性；
- 标定 `.npy` 与 `<stem>.meta.json` sidecar（`generation_id`、`npy_sha256`、`npz_sha256`、`map_mask_sha256`、`side`、`map_season`、`image_width/height`、`crop/scale`、`undistorted`）；`competition` 模式拒收缺失 sidecar 的旧 `.npy`；
- 车辆/装甲板 OpenVINO 模型文件存在性；
- 零外发策略（`referee.transport: disabled`、`global.use_serial: false`）。

> 预检返回非零退出码时禁止启动运行，先按 JSON 中的 `errors` 逐项修复。

---

## 2. 单目相机标定与原子落盘

参见[标定点示例与完整操作流程](CALIBRATION.md)。以下命令默认使用模板测试图。现场标定须换用已经配置实际相机、阵营、地图及输出路径的本地配置副本。

使用 `python/calibration.py` 采集标定点，底层调用 `python/calibration_solver.py` 完成稳健求解与原子保存（默认拒绝覆盖仓库示例、Ultra 资产与受控 YAML，请显式指定可写 `--output`）：

```bash
python3 -B python/calibration.py --config configs/offline_video_template.yaml --output .runtime/calibration/calib_blue.npy
python3 -B python/calibration.py --config configs/offline_video_template.yaml --check-input-only
```

现场采集要求（覆盖 `G0` 双层单应性风险区）：
1. 地面层与高地层分别采集独立点，覆盖近距、远距（`>=15 m`）、坡面边缘和视野四角。
2. 保留**独立留出点**（不参与求解），分开记录像素重投影残差（px）与场地平面误差（cm）。
3. 核对输出目录生成完整一代文件（同一 `generation_id`）：
   - `<stem>.npy`
   - `<stem>_points.npz`（该次标定的图像点、地图点和矩阵）
   - `<stem>.meta.json`（先写载荷 `.npy`/`.npz`，最后提交 `.meta.json`；任一步失败自动回滚保留上一代）。
4. 禁止手工混配不同代次的 `.npy` 与 `.meta.json`，否则 C++ `FieldProjector` 与 `preflight_check.py` 会直接拒收。
5. 标定完成后立刻复跑 `python3 python/preflight_check.py --config <your_config.yaml> --json` 校验通过。

> **尚未验证提醒**：2027 正式赛场机位的独立留出点 cm 误差目前仍为未验证，赛前必须完成现场采集并留档。

---

## 3. 配套赛季离线录像验证（零外发）

验证必须使用与录像**同一机位、同一赛季、同一阵营**的底图、掩码和标定矩阵（例如 Ultra 2025 录像配套 `raw/ultra2025_radar_data/calibration/`），禁止用 2027 地图评估旧录像，也禁止在缺乏同步独立车心真值时报告真实厘米误差。

```bash
# 1. 多片段回归与 SHA-256 溯源（示例：0-149, 1500-1649, 3000-3149）
OUT=$(mktemp -d)
python3 tools/eval_m5_real_video.py \
  --ultra2025 \
  --clips 0:150,1500:150,3000:150 \
  --cpp-bin cpp/build/radar_vision_cpp \
  --out "$OUT/ultra_3clips.json"

# 2. 双端（或不同延迟/诊断开关）回放一致性校验（必须含阳性样本）
python3 docs/review/monocular_video_audit.py --prepare "$OUT/audit"
cpp/build/radar_vision_cpp --headless --config "$OUT/audit/ultra1500.yaml" \
  --frames 150 --diag-jsonl "$OUT/audit/run_a.jsonl"
cpp/build/radar_vision_cpp --headless --config "$OUT/audit/ultra1500.yaml" \
  --frames 150 --debug-delay-ms 25 --diag-jsonl "$OUT/audit/run_b.jsonl"
python3 tools/compare_replay_outputs.py --require-positive \
  "$OUT/audit/run_a.jsonl" "$OUT/audit/run_b.jsonl"
```

判据：
- 离线 `test_video` 采用 `VideoMediaClock`（优先单调 PTS，失败则本代锁定回退 `source_frame_idx / effective_fps`），`run_a` 与 `run_b` 必须满足 `span_s=14.900`、离散状态/身份一致、原始/滤波/预测坐标差均 `<= 0.01 cm`、协议整厘米完全一致。
- 视频缺失、损坏、跳转失败或提前 EOF 时程序必须返回非零（提前 EOF/空日志为退出码 `3`），严禁回退至静态图。

---

## 4. 直接查看识别画面与地图

启动 C++ 视觉核心查看 `img` 和 `map_main`。默认离线模板显示测试图，按 `q` 或 `Esc` 退出。[录像配置与快捷键](SETUP.md#直接回放录像)

```bash
./cpp/build/radar_vision_cpp --config configs/offline_video_template.yaml
```

检查要点：
- 画面叠加地图必须与当前 `global.map_season` 和标定阵营一致；
- OpenVINO 设备按 `NPU → GPU → CPU` 自动回退，启动日志会打印实际使用的推理设备；
- 图像越界像素返回 `image_out_of_bounds`，投影越界直接拒收 `out_of_bounds`（不再裁剪至地图边界冒充实测）。

---

## 5. 诊断日志导出

运行 C++ 核心时可按需开启逐帧 JSONL 导出（默认关闭，不影响正常推理路径）：

```bash
./cpp/build/radar_vision_cpp \
  --config configs/offline_video_template.yaml \
  --frames 150 \
  --headless \
  --diag-jsonl "$OUT/diag.jsonl"
```

关键字段说明：
- 帧级：`source_frame_idx`、`stream_generation`、`media_time_source`、`frame_sha256`、`cars`、装甲漏斗（`armors_raw`/`armors_post_topk`/`armors_in_roster`/`armors_color_committed`/`armors_identity_voted`/`out_of_roster_armors`/`out_of_roster_labels`、`armors == armors_in_roster`）。
- 目标级：`state`（`measured`/`occlusion_hold`/`blind_prediction`/`missing`）、`anchor_px`、`source_used`、`layer`、`raw_position_cm`、`filtered_position_cm`、`predicted_position_cm`、`reject_reason`、`fallback_reason`、`observed_at`、`captured_at`、`data_age_s`、`blind_stop_reason`。无同步车心真值时 `gt_error_cm` 固定为 `null`。

---

## 6. 常见故障与恢复

| 现象 | 常见原因 | 恢复步骤 |
|---|---|---|
| 启动即退出，报 `calibration_scale_mismatch` 或哈希/赛季不一致 | `.npy` 与 `.meta.json` 混代、缺失 sidecar（`competition` 模式）或底图掩码不匹配 | 核对 `preflight_check.py --json` 输出；恢复上一代完整三件套或按第 2 节重新标定 |
| 报 `double_undistortion` | 已去畸变图像又开启 `projection.runtime_undistort: true` | 在配置中将 `runtime_undistort` 设为 `false`，或重采未去畸变标定 |
| 视频测试返回退出码 `3` 或报跳转/解码失败 | `video_path` 不存在、`start_frame` 越界或帧数不足 `--frames N` | 修正路径与起始帧/帧数；禁止改用静态图掩盖错误 |
| 实时工业相机断流后目标冻结 | 相机掉线或 USB3 带宽抖动 | 确认供电与线缆；`LatestFrameHub` 与 `stream_generation` 会在重连/回退后重置追踪与滤波状态，重启前先排查 `dmesg` |
| 时钟回退或跳帧导致滤波发散 | 回放循环、手动跳转或外部时钟重置 | `VideoMediaClock` 会递增 `stream_generation` 并自动清空历史票据与滤波器；离线复核须检查 `stream_generation` 是否连续 |
| `0–149` 类片段有车框无装甲板输出 | 低置信度车框过多（`<0.30`）、进入 ROI 请求稀少且无 `>=0.32` 原始装甲框 | 先查 `diag.jsonl` 漏斗字段区分“车置信度不足/未确认/装甲漏检”，切勿仅凭灰度均值下结论 |

---

## 7. 回退步骤

### 7.1 按配置项即时回退（无需改代码）

- 定位取点与几何：保持 `projection.point_source: 'car_bottom'`、`car_x_ratio: 0.5`、`car_y_ratio: 0.92`、`allow_out_of_roster_armor_geometry: false`。
- 滤波器与盲区：`position_filter.type: 'kalman'`、`blind_zone.mode: 'legacy'`、`blind_zone.enabled: false`（离线未配盲区地图时）。
- 身份平滑：将 `algorithm.identity.{history_window_frames, switch_margin, stale_label_timeout_s}` 全设为 `0`。
- 关闭诊断写盘：移除 `--diag-jsonl` 与 `--debug-delay-ms`。

### 7.2 按 Git 提交安全回退（单仓库目录内操作）

| 阶段 | `main` 提交 | `sim/gazebo` 提交 | 说明 |
|---|---|---|---|
| R0 | `b6b3bd0` | `aeafc80` | 严格视频读取、比较器加固、离线模板与 Ultra 截图 |
| R1 | `b1721bb` | `732b85e` | `VideoMediaClock`、装甲漏斗统一与扩展诊断字段 |
| R2 | `fff27a7` | `e5398d7` | 标定原子代次哈希、C++/预检一致校验与严格越界拒绝 |
| R3 | `81cbe5b` | `2f709c5` | 敏感性测试、编译态 C++ 跟踪消融与真实检测几何基准 |
| R4 | 仅仿真端 | `5c83867` | 同权重 Gazebo 长程矩阵、留出组与全状态阳性不变性 |

回退某一阶段时使用 `git revert <commit>`（保留历史，禁用 `git reset --hard` 与 `git clean -fd`），回退后复跑对应构建、CTest 与 `python3 tools/dual_branch_sync_check.py`。

---

## 8. 海康相机与实机到货必填参数表

实机到位后按以下清单逐项核对（正式裁判链路接入前须单独授权并完成现场验收）：

| 参数 / 依赖 | 配置键或路径 | 要求与说明 |
| --- | --- | --- |
| 海康 MVS SDK | `/opt/MVS` | 安装后在 `main` 上重新以 `-DRADAR_ENABLE_ROS2=ON` 编译；未安装时 `camera_mode='hik'` 会明确报错 |
| 相机序列号 | `camera_params.device_serial` | 填写实机唯一序列号；`runtime.allow_serial_fallback` 必须保持 `false`（严禁默认打开首台替代） |
| 曝光与增益 | `camera_params.exposure_time` / `gain` | 按赛场光照整定，初始化时校验 SDK 返回值 |
| 己方阵营与赛季 | `global.state` / `global.map_season` | `R` 或 `B`；正式比赛必须为 `2027` |
| 场地标定三件套 | `paths.calibration.{red,blue}` | 须含同代 `.npy`、`_points.npz`、`.meta.json`；`competition` 模式拒收缺失 sidecar 的旧 `.npy` |
| 目标机推理设备 | `inference.{car,armor}_openvino_device` | 目标机 Ultra 5 225H 实测吞吐与延迟后确认是否启用 GPU/NPU，否则回退 `CPU` |
| 通信与协议 | `referee.transport` / `publish_policy` | 正式环境为 `radio_ros` + `fresh_measured_only`；先用 `python3 -B python/protocol_selftest.py --json` 做纯内存自检 |

## 9. 离线交付核查清单

```bash
python3 -B tools/dual_branch_sync_check.py
python3 -B tools/offline_acceptance.py --check-windows
python3 -B python/preflight_check.py --config configs/offline_video_template.yaml --json
python3 -B python/protocol_selftest.py --json
git diff --check && git diff --cached --check
```
