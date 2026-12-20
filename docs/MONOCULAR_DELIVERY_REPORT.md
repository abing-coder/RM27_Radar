# RMUC 2027 单目雷达站双分支交付报告（M0–M6）

> **后续复核**　本文保留 M6 当时的结果。14 帧单目标回放和 12 帧全缺失对照未覆盖真实多车回放。配套地图复测、计数差异与时间依赖见[独立复核](GEMINI_MONOCULAR_RECHECK.md)。

本报告依据 [docs/GEMINI_MONOCULAR_PLAN.md](GEMINI_MONOCULAR_PLAN.md) 与双分支维护约定（`main` 赛场端 / `sim/gazebo` 仿真端，单仓库目录、配对本地提交、不整分支互合、不推送）整理。所有数据均来自本机实测输出，缺少真实 2027 赛场数据、独立车心真值或目标 Intel NUC 硬件的项目均显式标记为“未验证”。

---

## 1. M0–M6 双分支配对提交总表

| 任务 | `main` 提交 | `sim/gazebo` 提交 | 共用测试及差异 | 两端默认值 | README 与回退 | 未验证项 |
| --- | --- | --- | --- | --- | --- | --- |
| **M0** 基线与离线回放 | `f05b0be`、`e598943` | `0dddf7b` | `monocular_replay_cpp` + `dual_branch_sync_check.py`；M0 失败基线确认旧链路忽略 `car_x_ratio=0.25` 与 `armor_bottom` | 保持基线 | 两端根 README、`sim/README.md` 已同步；回退 `git revert` | 仅校验回放链路与尺度 |
| **M1** 标定元数据与尺度校验 | `9167c0b` | `93a8686` | `monocular_probe.py` 6/6 OK；`test_m1_calibration_projector_cpp` + `test_m1_calibration_solver.py`；无 sidecar 非标准掩码拒收 `calibration_scale_mismatch` | 兼容旧 `1500x2800` `.npy`（标 `metadata_known=false`） | 已更新；仿真端保留 `shared_crown`/`shared_fused` | 2027 实场标定与留出真值 |
| **M2** 定位取点统一与几何对照 | `7d43f7e` | `7c465fb`、`6b08196` | `projection_anchor.{hpp,cpp}`、`python/projection_anchor.py`、同帧装甲板先于投影、`test_m2_anchor_selection_cpp` + `test_m2_projection_consistency.py` | `car_bottom (0.5, 0.92)` + `G0`；`python/main.py` 缺省 `car_y_ratio` `0.95→0.92` | 已更新；支持配置切回或回退提交 | 实场非合成控制点 |
| **M3** 身份平滑、滤波与盲区恢复 | `de2dc17` | `b879518` | `blind_zone.{hpp,cpp}`、`kalman.{hpp,cpp}`、`tracker.{hpp,cpp}`、`test_m3_filter_and_blindzone_cpp`、`test_e1b_identity_cpp`、`test_stage5_identity_competition_cpp` | `position_filter=kalman`、`blind_zone.mode=legacy`、PnX 历史平滑参数全 `0` | 已更新；可独立按配置关闭新分支 | 实赛交叉与遮挡分布 |
| **M4** 只读预检、诊断日志与截图 | `affe3dd`、`81b8db3` | `6d3185a` | `preflight_check.py`、`launch_policy.py`、`--diag-jsonl`（默认关）、`test_m4_preflight_and_faults.py`；`test_launch_policy.py` 保留在 `main` 例外 | 离线零外发、`--diag-jsonl` 默认关闭 | 已更新；附实拍截图 `docs/images/monocular_operator_view.jpg` | 现场相机断连与真实串口 |
| **M5** 实拍回归、一致性与 Gazebo 验收 | `94d9718` | `83cc8d1` | `eval_m5_real_video.py`；14 帧双端回放 `0 diffs (tol=0.01 cm)`；12 帧关/开评分旁路输出一致；4 组隔离无头 Gazebo 冒烟验收 | 保持 `configs/competition.yaml` 默认值不变 | 两端 README、`sim/README.md` 已更新 | 同步车心真值、3×60 s 重复巡逻、异车型/多机位留出 |
| **M6** 全量双模式校验与交付报告 | 本提交（见 `git log`） | 本提交（见 `git log`） | 本文件列入 `configs/shared_monocular_manifest.json` `pure_shared_files`（32 个纯共享文件）；两端双模式 CTest 与干净/ROS Python pytest 全通过 | 保持基线默认值 | 已同步两端根 README 与 `sim/README.md` | 见第 9 节 |

> 说明：M6 提交哈希在提交后写入 `git log`（避免纯共享报告内嵌自身提交哈希导致双端 blob 不一致）。

---

## 2. 港科广参考实现取舍（PnX-HKUST(GZ) 2026）

参考仓库 `PnX-HKUSTGZ/RoboMaster-2026-Radar-Recognition`（固定提交 `dd394aac09c36aead4c74de6426f5865786b43cd`）。全部采用设计思想在本队 C++17 / Python 接口内**独立重写**，未复制对方源码、权重、2026 地图点位或旧赛制协议：

- **已吸收（可选开关，默认关闭或兼容）**：
  - 有限历史窗口身份平滑与换号裕量（`history_window_frames`、`switch_margin`、`stale_label_timeout_s`，默认全 `0`）。
  - 盲区外推显式停止条件与不刷新实测时间/身份票约束（`blind_zone.mode`: `legacy` B0 / `pnx_fixed` B1 / `route_2027` B2）。
  - 位置滤波分离（`kalman` / `none` / `sliding_window`）与 `raw`/`filtered`/`predicted` 字段解耦。
  - 只读启动预检、离线零外发策略与故障注入测试框架。
- **未采用**：对方 Python 主运行架构、2025/2026 标定与地图点位、未经许可核实的第三方权重、旧版裁判通信协议。

---

## 3. 可复现双分支命令

```bash
# 1. 双分支纯共享文件 blob 与回放结果一致性校验（只读）
python3 tools/dual_branch_sync_check.py
python3 tools/dual_branch_sync_check.py --compare-replay "$OUT/m5_replay_main.jsonl" "$OUT/m5_replay_sim.jsonl"

# 2. 单目尺度与元数据离线探针（无需 ROS / Gazebo，预期退出码 0）
python3 docs/review/monocular_probe.py
python3 docs/review/monocular_probe.py --baseline-legacy   # 复跑 M0 历史反例

# 3. 只读预检（不打开相机、串口、ROS 发布器或 Gazebo）
python3 python/preflight_check.py --config configs/demo.yaml --json                 # main
python3 python/preflight_check.py --config configs/sim.yaml --allow-sim-modes --json # sim/gazebo

# 4. 离线消融与实拍无外发回归脚本
python3 tools/eval_m2_anchors_and_geometry.py --out "$OUT/m2_anchor_geometry_comparison.json"
python3 tools/eval_m3_ablation.py --out "$OUT/m3_ablation.json"
# 请先按独立复核准备对应的 Ultra 配置，并把 CPP_BIN 指向本分支编译的程序
python3 tools/eval_m5_real_video.py --cpp-bin "$CPP_BIN" --config "$OUT/ultra0.yaml" --video raw/ultra2025_radar_data/ultra2025_match.mp4 --frames 150 --out "$OUT/m5_real_video_regression.json"

# 5. M6 双模式构建与全套测试（任一分支根目录运行）
build_root=$(mktemp -d)
(
  set -e
  export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
  export PYTHONPATH="python:."
  if [ -d sim/scripts ]; then export PYTHONPATH="sim/scripts:$PYTHONPATH"; fi
  python3 -m pytest tests -rs -q
  for mode in OFF ON; do
    if [ "$mode" = ON ]; then source /opt/ros/humble/setup.bash; fi
    cmake -S cpp -B "$build_root/$mode" -DCMAKE_BUILD_TYPE=Release -DRADAR_ENABLE_ROS2="$mode"
    cmake --build "$build_root/$mode" -j6
    ctest --test-dir "$build_root/$mode" --output-on-failure --no-tests=error
  done
  git diff --check && git diff --cached --check
)
rm -rf "$build_root"

# 6. 仿真端无头启动（仅 sim/gazebo）
source /opt/ros/humble/setup.bash
./scripts/sim_radar.sh --side B --freeze --headless --frames 20
./scripts/sim_radar.sh --shared-neural --side B --headless --frames 30   # 使用仅限仿真的 neural_v1 权重
```

---

## 4. 默认参数与回退表

| 参数 | 当前默认值（`configs/competition.yaml`） | 可选值 / 实验开关 | 回退方法 |
| --- | --- | --- | --- |
| `projection.point_source` | `'car_bottom'` | `'car_bottom'` / `'armor_bottom'` / `'joint'`（`sim/gazebo` 另含 `'shared_crown'`/`'shared_fused'`） | 改回 `'car_bottom'` |
| `projection.car_x_ratio` / `car_y_ratio` | `0.5` / `0.92` | `(0.0, 1.0]` | 改回 `0.5` / `0.92` |
| `projection.armor_x_ratio` / `armor_y_ratio` | `0.5` / `1.5` | 任意有限比值 | 改回 `0.5` / `1.5` |
| `position_filter.type` | `'kalman'` | `'kalman'` / `'none'` / `'sliding_window'`（`window_size=5`） | 改回 `'kalman'` |
| `blind_zone.enabled` / `mode` | `false` / `'legacy'` | `'legacy'` (B0) / `'pnx_fixed'` (B1) / `'route_2027'` (B2) | 设 `enabled: false`、`mode: 'legacy'` |
| `identity.history_window_frames` / `switch_margin` / `stale_label_timeout_s` | `0` / `0` / `0` | 正整数/正浮点 | 保持 `0` 回到 I1..I4 基线 |
| `--diag-jsonl` | 关闭 | `--diag-jsonl PATH` | 不传该参数 |
| `referee.publish_policy` | `'fresh_measured_only'` | 离线演示强制关闭外发 | 保持不变 |

> 因缺少 2027 实场标定与独立车心真值，未替换比赛默认定位方案（保持 `car_bottom (0.5, 0.92)` + 双层单应性 `G0`）。

---

## 5. 定量验证结果（实测）

### 5.1 M0 失败基线、双端回放一致性与评分旁路不变性

- **M0 失败基线**（`$OUT/m0_fail_first.log`）：旧实现忽略 `car_x_ratio=0.25` 与 `point_source=armor_bottom`，第 3 帧实际输出 `anchor_px=[200.0, 330.0] source_used=car_bottom`（修复后为 `armor_bottom [170.0, 280.0]` 与 `[280.0, 170.0]`）。
- **M5 扩展 14 帧双端回放一致性**：`DUAL_BRANCH_SYNC OK: checked 31 pure-shared files`，`REPLAY_PARITY: OK (0 diffs)`（`tol=0.01 cm`）。
- **M5 评分旁路不变性**（12 帧开关 `--sim-eval-topic`）：目标输出完全一致（`0 diffs`）。

### 5.2 M1 标定探针（`docs/review/monocular_probe.py`）

- `standard_1_1`（B/R）中心 `(1400, 750)` OK。
- `half_no_meta`（B/R）显式拒绝 `calibration_scale_mismatch` OK。
- `half_with_meta`（B/R）中心 `(1400, 750)` OK。退出码 `0`。

### 5.3 M2 取点与几何对照（58 个合成解析控制点）

| 变体 | 均值 (cm) | 中位数 (cm) | P95 (cm) | 最大值 (cm) | 无效/回退 | 单点耗时 (µs) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `A0_car_bottom_092`（on G0） | 9.105 | 0.000 | 98.968 | 119.446 | 0 / 0 | 7.01 |
| `A1_car_bottom_100`（on G0） | 22.442 | 16.971 | 79.748 | 100.952 | 0 / 0 | 6.12 |
| `A2_armor_bottom_150`（on G0） | 17.206 | 10.483 | 94.180 | 113.923 | 0 / 0 | 7.01 |
| `A3_joint_armor_car`（on G0） | 13.172 | 5.282 | 96.571 | 116.665 | 0 / 0 | 7.51 |
| `G0_dual_homography`（地面/高台/坡面） | 9.105 | 0.000 | 98.968 | 119.446 | 0 / — | 4.29 |
| `G1_local_slope_planes` | 7.016 | 0.000 | 37.159 | 145.401 | 0 / — | 5.00 |
| `G2_ray_surface` | 4.190 | 0.000 | 0.000 | 121.502 | 0 / — | 112.09 |

分区均值明细（合成解析点）：`G0` 地面 `0.000` / 高台 `39.710` / 坡面 `42.676 cm`；`G1` 地面 `0.000` / 高台 `42.699` / 坡面 `5.660 cm`；`G2` 地面 `5.400` / 高台 `0.000` / 坡面 `0.000 cm`（耗时约 `G0` 的 `26×`）。因无真实 2027 现场标定与独立真值，仅作单因素机理参考，不替换默认 `G0`。

### 5.4 M3 滤波与盲区受控合成消融

| 滤波器 | 静态 RMSE (cm) | 运动 RMSE (cm) | 急停滞后 RMSE (cm) |
| --- | ---: | ---: | ---: |
| `none` | 6.927 | 6.114 | 6.720 |
| `kalman`（默认） | 3.189 | 39.530 | 18.673 |
| `sliding_window_5` | 3.245 | 20.564 | 4.912 |

盲区 15 步（3.0 s 遮挡）合成对照：`B0_legacy` 覆盖 `15/15` 均值 `210.00 cm` 最大 `420.00 cm`；`B1_pnx_fixed` 覆盖 `15/15` 均值 `210.00 cm` 最大 `420.00 cm`；`B2_route_2027` 覆盖 `15/15` 均值 `30.00 cm` 最大 `30.00 cm`。

### 5.5 M4 操作界面截图

实拍离线演示截图（CPU，`ultra2025_match.mp4` 第 15 帧并排 2027 地图，1400×422；14 稳态帧平均 `48.8 ms` / `20.48 FPS`）：

![单目雷达站操作界面实拍演示](images/monocular_operator_view.jpg)

### 5.6 M5 真实视频零外发回归（`ultra2025_match.mp4`）

视频 `sha256=ada5a15e31df26761d33f4fcb424ffe254315ddb70722442a019e7d00a751341`，总计 5557 帧（10.00 FPS），固定取 `start=0`、150 帧、纯 CPU、禁用外发。**因缺同步车心真值，厘米精度统一标为“未验证（缺同步车心真值）”**。

| 取点方案 | P50 (ms) | P95 (ms) | 平均 FPS | 车均检测数 | 活跃轨迹帧 | 装甲板总数 | 实测槽数 | 厘米误差 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `A0_car_bottom_092` | 81.31 | 100.60 | 13.61 | 3.35 | 90/150 | 0 | 0 | 未验证 |
| `A1_car_bottom_100` | 72.81 | 84.05 | 15.68 | 3.35 | 90/150 | 0 | 0 | 未验证 |
| `A2_armor_bottom_150` | 75.91 | 90.89 | 14.77 | 3.35 | 90/150 | 0 | 0 | 未验证 |
| `A3_joint_armor_car` | 74.62 | 83.76 | 15.48 | 3.35 | 90/150 | 0 | 0 | 未验证 |

### 5.7 M5 Gazebo 隔离无头冒烟验收（`sim/gazebo`）

使用 `uprising.radar.sim_eval_record.v2` 并经 `sim_eval.recompute_jsonl_summary()` 交叉核验一致。短程冒烟未运行独立可见性标注，故 `V = null`。`--shared-neural` 使用本机缓存的**仅限仿真权重 `neural_v1`**，不可部署至赛场。

| 场景 | 权重 | 阵营/帧数 | N / G / M / P / K(<80cm) | ≥160cm | P/G | K/G | K/N | 均值 / P50 / P95 / 最大 (cm) | 0ms / 130ms 对手并集易伤时长 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `blue_freeze_8car` | 旧通用模型 | B / 20 | 160 / 120 / 51 / 36 / 24 | 12 | 0.300 | 0.200 | 0.150 | 190.933 / 56.719 / 474.886 / 474.886 | 0.000 s / 0.000 s |
| `red_freeze_8car` | 旧通用模型 | R / 20 | 160 / 116 / 34 / 26 / 13 | 13 | 0.224 | 0.112 | 0.081 | 251.055 / 251.055 / 473.950 / 473.950 | 0.000 s / 0.000 s |
| `blue_shared_neural_patrol` | **仅限仿真 `neural_v1`** | B / 30 | 240 / 212 / 181 / 165 / 165 | 0 | 0.778 | 0.778 | 0.688 | 2.130 / 1.472 / 3.724 / 56.606 | 4.375 s / 0.208 s |
| `red_shared_neural_patrol` | **仅限仿真 `neural_v1`** | R / 30 | 240 / 212 / 178 / 153 / 153 | 0 | 0.722 | 0.722 | 0.638 | 2.555 / 1.616 / 5.579 / 23.213 | 2.708 s / 3.125 s |

四组规则回放（`uprising.radar.rule_replay_2027.v3`）中 `double_vulnerability_unlocks` 均为 `0`，`tx_dropped` 均为 `0`。本轮未执行红蓝各三次 ≥60 s 的重复巡逻以及异车型/多机位留出矩阵（见第 9 节）。

---

## 6. 典型失败样例

1. **旧通用模型 1/7 身份混淆（冻结仿真）**：`blue_freeze_8car` 中全部 12 次 `>=160 cm` 误差均来自 `B1`（均值 `474.886 cm`），`red_freeze_8car` 中全部 13 次 `>=160 cm` 误差均来自 `R1`（均值 `473.950 cm`），且 `B7`/`R7` 均为 `0` 实测输出。
2. **低曝光实拍视频装甲板零检出**：`ultra2025_match.mp4` 前 150 帧平均亮度约 `15.0`，在 `armor_conf_threshold=0.32` 下检出 `3.35` 车/帧但 `armors=0`（未擅自调低检测阈值掩盖）。
3. **远端敌方漏检（`red_shared_neural_patrol`）**：即使使用仿真专用 `neural_v1` 权重，远端敌方 `B1` 仍仅产生 `M=1, P=0`（`B4` 为 `10/27`）；`blue_shared_neural_patrol` 中敌方 `R1` 仅 `8/25`。

---

## 7. M6 全量验证记录（双分支、双环境、双模式）

| 检查项 | `main`（`94d9718`） | `sim/gazebo`（`83cc8d1`） |
| --- | --- | --- |
| Clean Python `pytest tests -rs -q` | **119 passed**, 0 skipped（4.32 s） | **281 passed, 5 skipped**（69.44 s） |
| ROS-sourced `pytest tests -rs -q` | **119 passed**, 0 skipped（3.90 s） | **281 passed, 5 skipped**（68.13 s） |
| CMake + CTest（`RADAR_ENABLE_ROS2=OFF`） | **32/32 passed**（0.35 s） | **52/52 passed**（3.96 s） |
| CMake + CTest（`RADAR_ENABLE_ROS2=ON`） | **32/32 passed**（0.38 s） | **52/52 passed**（3.70 s） |
| `docs/review/monocular_probe.py` | 6/6 OK（rc=0） | 6/6 OK（rc=0） |
| `python/preflight_check.py` | `ok=true, errors=0, warnings=1`（`demo.yaml`） | `ok=true`（`sim.yaml --allow-sim-modes`，M4 已验） |
| `bash -n scripts/*.sh` | OK | OK |
| `git diff --check` / `--cached --check` | OK | OK |
| 残留进程检查（`gzserver`/`gzclient`/`sim_patrol_and_eval`/`radar_vision_cpp`） | 0 | 0 |

`sim/gazebo` 5 项跳过原因（均非代码故障）：
- `tests/test_stage_e0.py:150`：`RM27_STAGE_S2_LOG_DIR not set`
- `tests/test_neural_sim.py:75`、`89`：`No module named 'torch'`
- `tests/test_e2_projection.py:54`：`No module named 'open3d'`
- `tests/test_e3_digit_verifier.py:84`：`No module named 'torch'`

（两条分支 pytest 均带 1 条原有 `PytestConfigWarning: Unknown config option: pythonpath` 提示。）

---

## 8. 分支独有例外与依据

- **`main` 独有**：`configs/competition.yaml`、`configs/demo.yaml`、`cpp/tests/test_main_contract_cpp.cpp`、`tests/test_launch_policy.py`（依赖 `main` 端 `referee_transport.FakeTransportBlockedError` 与 `configs/demo.yaml`）、`tests/test_rmuc2027_protocol.py`。
- **`sim/gazebo` 独有**：`configs/sim.yaml`、`sim/scripts/`、`sim/gazebo/`、`cpp/include/radar/sim_dotmatrix.hpp`、`cpp/src/sim_dotmatrix.cpp`。
- **说明**：`python/launch_policy.py` 与 `python/preflight_check.py` 为纯共享文件，已双端同步。

---

## 9. 未验证项与后续条件

1. **Intel NUC（Arc 核显 + AI Boost NPU）实机吞吐与热稳定性**：当前仅在本机 CPU 环境完成回归与演示。
2. **RMUC 2027 实场标定与独立车心真值**：需在正式赛场采集含留出控制点（地面/高台/坡面/边缘）的标定与同步车心真值后，方可评估是否切换默认取点或启用 `G1`/`G2`。
3. **真实裁判系统链路与串口实发**：按约定本轮未接入真实裁判与硬件串口。
4. **重复长时巡逻与留出泛化仿真**：本轮 M5 完成 4 组短程隔离无头冒烟（20/30 帧）；红蓝各 3 次 ≥60 s 巡逻、不同起点/机位/异车型留出评估及独立可见性标注 `V` 留待后续专项补齐。
