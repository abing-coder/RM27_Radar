# Gazebo 技术参考与历史实验

以下记录保留各次实验当时的参数、结果和限制。当前默认值和启动方法见 [仿真指南](README.md)，脚本选项以 `bash scripts/sim_radar.sh --help` 为准。

## 同配置复核与对照地图

控制台第 4 页可选场景、阵营、调度、机位、车模、冻结与真值对照。检测到共享 CAD 清单和完整仿真权重时优先选择共享方案，默认机位为 rm27_s98_hd_offset。无共享资产时可显式使用基础车模。帧数设为 0 可持续运行，停止按钮向本次启动脚本发送 TERM。评估器在当前回调结束后退出事件循环，再释放 ROS 上下文。主动停止脚本可能返回 143，正常达到指定帧数返回 0。命令行省略 --frames 表示不限帧，未指定 --shared-neural 时仍为基础车模。实验身份开关默认关闭。

以下命令复现第 8 节的采集条件。分别换用 B/R 与 serial/pipeline，每次使用不同运行目录、域和端口。Native GL 需要本机支持。选项 --camera-profile 放在 --shared-neural 后面。

```bash
d=$(mktemp -d)
RM27_HEADLESS_NATIVE_GL=1 RM27_GZ_CLOCK_RATE=100 ROS_LOCALHOST_ONLY=1 GAZEBO_IP=127.0.0.1 \
bash scripts/sim_radar.sh --headless --shared-neural --camera-profile rm27_s98_hd \
  --scene match_2027 --side B --schedule serial --frames 650 --no-compare-map \
  --run-dir "$d/run" --ros-domain-id 91 --gazebo-port 18991 \
  --eval-jsonl "$d/eval.jsonl" --timeline-jsonl "$d/timeline.jsonl" \
  --sim-diag-dir "$d/diag" --sim-diag-no-jpg
```

启用实验身份策略时加 `--identity-overlay-yaml configs/sim_identity_ca_h1.yaml`。移除即可回退。无界面保存对照图时用 `--compare-map --save-dir "$d/preview"` 替换 `--no-compare-map`，会增加渲染负载。[查看蓝方修复后第 60 帧](../docs/images/v1_recheck_compare_blue.png)。

四次独立 650 帧巡逻的敌方实测配对均值为蓝串行 8.49 cm、蓝流水 43.32 cm、红串行 6.84 cm、红流水 5.69 cm。蓝流水出现持续身份错误。每格仅跑一次，不能作性能排名。下方原交付表使用基础车模、通用权重与八车合计口径，不能用于计算上述方案的提速或精度提升。[统计口径与同轨迹回放](../docs/RM27_V1_DELIVERY_REPORT.md#8-双分支独立复核)。


本目录为 **珠海科技学院 征途 Uprising 战队** RM27 雷达视觉系统的 **Gazebo 11 + ROS 2 Humble** 仿真环境（开发于独立仿真分支），用于在不依赖实车与赛场硬件的情况下验证目标检测、装甲板识别、双层单应性投影与状态跟踪精度。

---

## V1.0 流水调度、逐帧时序日志与控制台集成

- **`scripts/sim_radar.sh` 新增透传参数**：`--schedule {serial|pipeline}`（默认 `serial`）与 `--timeline-jsonl PATH`（记录帧级 `img→avail`、`overlap`、`inflight_peak` 等时序字段）。
- **控制台第 4 页签（仿真与对照）**：`bash scripts/start_launcher.sh` 默认只读加载 `configs/offline_video_template.yaml`，不改动受控 YAML；在仿真分支第 4 页签可直接选择阵营、`--schedule` 与 `ros2` 源进行仿真启动和结果查看。
- **Gazebo `pipeline` 4 组实测（开发机 i9-14900HX 纯 CPU，Native GL `RM27_HEADLESS_NATIVE_GL=1 RM27_GZ_CLOCK_RATE=100.0`，`match_2027` + `rm27_s98_hd`，默认 `identity=off`）**：

| 用例 | 帧数 | N / G / M / P / K | `ge160` | 均值 / P95 (cm) | `img→avail_sim` (ms) | `stale` | `overlap` / `peak` | C++ 耗时 (FPS) | 4.8 Hz 规则回放 |
|---|---:|---|---:|---|---:|---:|---|---:|---|
| 蓝方冻结 `frz_B` | 60 | 480 / 365 / 172 / 121 / 121 | 0 | 31.86 / 58.31 | 127.67 / 165.0 | 0 | 0/60 / 1 | 79.6 ms (12.57) | — |
| 红方冻结 `frz_R` | 60 | 480 / 480 / 116 / 116 / 116 | 0 | 37.95 / 45.54 | 139.58 / 165.0 | 0 | 0/60 / 1 | 88.7 ms (11.27) | — |
| 蓝方巡逻 `pat_B` | 650 | 5200 / 4222 / 1636 / 1350 / 460 | 795 | 293.53 / 581.88 | 130.93 / 155.0 | 2 | 1/650 / 2 | 78.7 ms (12.70) | `tx=652/783, stale=131, drop=0, vuln=82.29 s, unlock=1` |
| 红方巡逻 `pat_R` | 650 | 5200 / 4219 / 1360 / 1095 / 456 | 612 | 283.88 / 789.64 | 133.43 / 165.0 | 0 | 0/650 / 1 | 83.6 ms (11.96) | `tx=699/860, stale=161, drop=0, vuln=26.75 s, unlock=0` |

- **默认值保留 `serial`**：开发机无独立 `iGPU`/`NPU`，双 OpenVINO 线程共享 CPU 核心发生争用（基准矩阵 `cpu_cpu_serial_p16` 10.07 FPS vs `cpu_cpu_pipeline_p16` 7.47 FPS；Gazebo `img→avail_sim` 由 H4 `serial` 的 55–65 ms 升至 128–140 ms）；同时 Gazebo 相机出帧间隔（100–250 ms）大于推理耗时（79–89 ms），未形成队列重叠（`overlap=0–1/650`）。待 NUC 225H 实机核验独立 `iGPU`/`NPU` 后再决定切换 `pipeline`。详表见 [RM27_V1_DELIVERY_REPORT.md](../docs/RM27_V1_DELIVERY_REPORT.md)。

---

## H0–H5 仿真时效排查与 36 组在线复测

H4 使用开发机 CPU 推理和 Native GL 渲染，按敌方有效实测配对加权，默认组 9.88 cm，候选组 5.70 cm。约两成预期槽位没有合格真值。红方部分场景退化，增强开关仍默认关闭。统计口径见完整报告 5.4。

对比离线 C++ 诊断日志可用 `python3 tools/compare_replay_outputs.py main.jsonl sim.jsonl --require-measured --json`。此选项要求双方有有效实测位置，默认关闭。空场省略此选项，纯保持或预测片段可用 `--require-positive`。Gazebo 的 `eval.jsonl` 使用下方仿真分析器。

完整数据、消融表、权衡与回退见 [IDENTITY_HANDOFF_AND_TIMING_REPORT.md](../docs/IDENTITY_HANDOFF_AND_TIMING_REPORT.md)。

- **逐跳时效分析器**：`python3 sim/scripts/analyze_sim_timing.py <run_dir...> --out-json <out.json>`（严格分离 sim 时钟与墙钟，主口径固定 `availability_mode=measured_sim_clock` 与 `0.5 s` 最大帧龄）。
- **无头时延根因与默认调整**：并行 CPU 软渲染（`llvmpipe`）、逐帧全尺寸 JPEG 编码（`30.4–47.1 ms`）与默认 `10 Hz /clock` 量化共同导致 U4 出现 `540–605 ms` sim 帧龄。已新增 `--sim-diag-no-jpg`（写盘降至 `0.33–0.54 ms`），修正 `scripts/sim_radar.sh` 参数顺序使 `RM27_GZ_CLOCK_RATE=100.0` 生效（`99.8–104.6 Hz`），`sim/scripts/run_sim_matrix.sh` 默认 `PARALLEL=1` 与 `RM27_GZ_CLOCK_RATE=100.0`；可选环境变量 `RM27_HEADLESS_NATIVE_GL=1`（默认 `0` 以兼容无 GPU CI）在 WSL2/GPU 机器上将 `img→avail` 压至 **`55–65 ms`（P95 `65–90 ms`、`10 Hz`）**。
- **36 组配对在线动态 Gazebo（`frames=650`, `drops=0`, `gt_poll=ok`, `mount_3d_raycast`）**：`tx_attempt_rate ∈ [0.9811, 1.0]`，零延迟/零丢包 **36/36** 解锁双倍易伤 1 次；3×3 链路矩阵（`measured_sim_clock`）`seed=7` 为 `90/90`、`seed=42` `cA_H1` 在 `hd`/`ho` 为 `9/9`（`off_B` `8/9`）。蓝方 `hd_B` 敌方 `>=160 cm`: `458 → 10`（`R1: 458 → 10`），未见盲测 `ho_B`: `166 → 83`（`R1: 63 → 0`）；红方 `hd_R` 微增 `49 → 59`（`B4: 49 → 54`, `B1: 0 → 5`），`off_R` `0 → 4`，`ho_R` `K/G 0.8674 → 0.8544`。**仿真身份增强默认仍保持关闭**。

## U5 后续复核

按[换绑与发送延迟复现步骤](../docs/GEMINI_HANDOFF_AND_TIMING.md)编译离线工具后，使用 `python3 sim/scripts/audit_u4_recovery.py "$U_ROOT" "$W/ablate"`。依赖 PyYAML 与原始 U4 归档，仅读取固定轨迹及规则回放数据，不启动 Gazebo。默认按 4.8 Hz、0.5 s 最大帧龄、无附加丢包与延迟运行。实测时钟为主结果，推理耗时近似和零延迟仅作诊断。原始归档未入库，见 [26 组同帧对照与 4 组时钟对照摘要](../docs/review/u4_recovery_controls.json)。仿真默认值保持不变。

## U4 评估一致性修复与未见盲测（`blind_holdout_u4_2027.json`）

- **`sim/scripts/visibility_eval.py`**：改为单次全场 1-to-1 匈牙利匹配后再按 `all`/`enemy`/`ally` 折叠（避免单框同时匹配敌我双方）；严格校验 `measured_targets.get(tgt) == tid`（缺键不再默认计入 `visible_gt_k`）；装甲可见性读取真实 `ArmorMountSpec`（`cx,cy,cz,yaw,pitch,roll`）+ 车体 RPY 并执行地形/底座/`armor_occluder_boxes`/其他车体 AABB 射线遮挡检测，输出 `armor_visibility_mode: "mount_3d_raycast"`（无挂点时回退 `"approx_pose_px"`）。
- **`sim/scripts/sim_eval.py` 与 `sim/scripts/analyze_sim_matrix.py`**：JSONL 额外写入未舍入的 `err_lt_80`/`err_ge_160` 布尔值（保留 `err_cm` 三位小数）；聚合统计新增按有效配对数加权的 `pooled_mean_cm`、`pooled_p95_cm`、重复间 `K_over_G_std`/`mean_cm_std`、`ge160_over_G_pooled`、`reject_rate_total` 与 `V_armor_total`。
- **`sim/scripts/eval_t2_identity_ablation.py`**：显式区分 `identity_only` 与 `tracker_replay` 家族（禁止混排选优），导出 overlay 不再静默注入 `restrict_lost_low_conf_reacq`/`priority_reacq_budget`，同步输出 `.effective_config.json`。配合 `tools/replay_identity_ablation.cpp` 的 1-to-1 匈牙利回放匹配与 `tracker_replay_stats`，记录 `tracker_replay` 差异来源（`missing_sim_pos_dets=20168`, `missing_plate_team_dets=20168`, `unmatched_src_tracks=279`, `unmatched_replay_tracks=2`）。
- **未见无碰撞盲测场景 `sim/scripts/blind_holdout_u4_2027.json`**：基于 `blind_crossing_2027.json` 反向、轮转起点并重排成对相位，经 `audit_field_terrain.py --robot-profile shared_2026 --step 0.02` 通过（81 碰撞网格，`0.00 mm` 穿入/悬空，`0/0` 实体占用，最小中心距 `1.3968 m >= 0.90 m`，扫掠净空 `+0.2226 m >= 0.15 m`）。
- **34 组配对动态 Gazebo 矩阵（`frames=280`, 全部 `drops=0`, `gt_poll_non_ok=0`, `span_s=139.55–208.82 s`, `mount_3d_raycast`）**：
  - `rm27_s98_hd` 蓝巡 `fused`（`n=3`）：基准 `K/G=2113/3022 (0.6992)`、`ge160=718`、`pmean=73.92 cm`（`R1: 13/750, ge160=705`）→ Cand A `K/G=2471/2913 (0.8483)`、`ge160=130`、`pmean=23.29 cm`（`R1: 540/713, ge160=110`）；Cand B `K/G=2479/2922 (0.8484)`、`ge160=120`、`pmean=22.12 cm`。
  - `rm27_s98_hd` 红巡 `fused`（`n=3`）：基准 `K/G=2878/3068 (0.9381)`、`ge160=5`（`B4: 5`）→ Cand A **`K/G=2785/2941 (0.9470)`、`ge160=0`（`B4: 0`）**；而加入 `L+pos_keep` 的 Cand B 重新退化至 `K/G=0.9316, ge160=21`（`B4: 11`）。
  - 未见盲测 `blind_holdout_u4_2027` 蓝巡（`n=3`）：基准 `K/G=2616/2944 (0.8886)`、`ge160=69`、`pmean=14.34 cm` → Cand A **`K/G=2675/2931 (0.9127)`、`ge160=24`、`pmean=7.66 cm`**（`R1: 612/765 ge160=55 → 658/751 ge160=18`）；红巡基准 `K/G=0.8560, ge160=0` → Cand A `K/G=0.8535, ge160=2`（`B4: 2`）。
  - 另见 `rm27_s98_hd_offset`（`n=3`）Cand A `K/G` 微降（蓝 `0.9286→0.9213`、红 `0.9391→0.9266`，`ge160=0`），`blind_crossing_2027`（`n=1`）蓝 `R1 K: 224→179`（`ge160: 6→1`）、红 `ge160: 0→5`。因未在全部条件保持 `K/G` 不降且 `ge160/G` 不升，且并行 CPU 仿真帧率 `1.34–2.00 Hz` 低于 0.5 s 规则持续阈值（3×3 规则回放 `vuln_s=0`），默认开关继续保持关闭。
- **U5 双端交付**：完整 U0–U5 配对提交、失败基线、三片段 × 三配置 × 双延迟 `36/36 PARITY OK`（`tol=0.01 cm`）、验证矩阵与未验证项见 [IDENTITY_RECOVERY_REPORT.md](../docs/IDENTITY_RECOVERY_REPORT.md)。

---

## 单目定位回归

**R4 错绑复核**　按[任务书的复现步骤](../docs/GEMINI_IDENTITY_RECHECK.md)编译离线 C++ 探针后，在仓库根目录执行 `python3 sim/scripts/audit_identity_age.py /path/to/probe "$R4_ROOT/ho_cam_pat_B_fus"`。需 Python 3、PyYAML 和原始 R4 运行目录。默认以 0 s 关闭超时复现已记录的实测槽位和误差，再比较 0.5、1.5、3 s，可在末尾加 `--ages 1 2`。仅适用于 R4 八车 shared_fused 固定轨迹。见[八组分项结果](../docs/review/r4_identity_age.json)。原始日志未随仓库分发，未改变在线默认值。

[Gemini 单目定位任务书](../docs/GEMINI_MONOCULAR_PLAN.md) 列出了同一帧对比车框取点、装甲外推与坡面修正的方法。默认启动仍为八车基础场景，专用神经网络模式需显式选择。回归前从仓库根目录运行 `python3 docs/review/monocular_probe.py`，无需 ROS 或 Gazebo。M1 后默认模式验证标准 `1500x2800` 与带元数据的半尺寸标定中心均正确，缺失元数据报 `calibration_scale_mismatch`，预期退出 0（加 `--baseline-legacy` 可复跑原 M0 基线探针），原因及依赖见[根 README](../README.md)。仿真评估或用法变化时同步维护本文与根 README。

M0 离线回放与双分支同步校验（无需 ROS/Gazebo）：
```bash
python3 tools/dual_branch_sync_check.py
PYTHONPATH="python:sim/scripts:." PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q tests/test_m0_replay_and_sync.py
```

## 实时查看实际位置和识别位置

本机已准备好共用车体与仿真专用网络。在仓库根目录运行以下命令，显示相机、战术地图和独立对照窗口 `sim_compare`。去掉 `--no-gazebo-gui` 可以同时观察三维世界。换用红方请加 `--side R` 代替 `--side B`。

```bash
source /opt/ros/humble/setup.bash
bash scripts/sim_radar.sh --shared-neural --side B --no-gazebo-gui
```

![Gazebo 读回与视觉估计对照](../docs/images/shared_fused_compare.png)

图中为新定位方式的蓝方第 126 帧。数字是该帧和当时的累计统计。地图上 1 像素约对应 3 厘米，小误差会让橙点落在青圈里面。

### 切换仿真定位方式

`--shared-neural` 默认选择 `--sim-localization fused`，其他启动模式保持原行为。首次更新后需从仓库根目录重新构建，本机已经完成。

```bash
source /opt/ros/humble/setup.bash
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release -DRADAR_ENABLE_ROS2=ON
cmake --build cpp/build -j6
```

| 参数 | 车心定位 | 轨迹关联 |
|---|---|---|
| `legacy` | 原双层水平投影和世界坐标滤波 | 图像几何与装甲阵营 |
| `crown` | 两个坡面求交，使用当前帧车框 | 同上 |
| `fused` | 坡面求交，装甲中心修正纵深 | 增加相邻帧场地位移约束 |

Gazebo 中局巡逻红蓝各三次，全部 9705 个有效配对均值为 **3.01 cm**，敌方 4691 个配对均值为 **3.19 cm**。有效真值中有 93.01% 的敌方车次实测误差小于 80 cm。仅适用于本机仿真。详见[定位优化实测与复现](../docs/SIM_LOCALIZATION.md)。`--scene legacy` 控制历史场景，与 `--sim-localization legacy` 的定位算法开关用途不同。

### 对照窗口图例

| 符号 | 含义 |
|---|---|
| 青色空心圈 | Gazebo 读回且与图像时间对齐的实际位置 |
| 橙色实心点 | 当前帧视觉实测位置 |
| 白色线段 | 同一编号两点之间的平面误差，错号也按所报编号计算 |
| 紫色叉号 | 遮挡保持或盲区预测，不计入均值 |

右侧显示每辆车的误差或未配对原因。只有取得同帧真值的实测才计分。没有真值时不拿巡逻指令替代。累计均值按本轮所有有效车次加权，仿真时钟回退换代后清零。对照窗读取评估器结算后的 JSONL，存在等待配对的延迟。请以图中标注的图像时间和帧号为准。超过 1.5 秒没收到新结算帧会显示暂停提示。对照数据不传入检测器、跟踪器或比赛通信。

* 按 `q` 或 Esc 关闭对照窗，终端按 Ctrl+C 退出整套仿真。用 `--no-compare-map` 禁用对照，其他模式可用 `--compare-map` 单独打开。系统 Python 需安装 OpenCV、Pillow、NumPy，中文字体使用 Ubuntu 的 `fonts-noto-cjk`。
* 使用 `--save-dir` 正常结束后保存最后已结算帧 `sim_compare.png`。无头且未指定保存目录时不打开对照。未指定 `--eval-jsonl` 时，对照日志位于运行目录，默认临时目录退出后自动清理。
* `--shared-neural` 巡逻默认使用 `match_2027`。冻结保留旧的八车检验位，指定 `--scene match_2027 --freeze` 可查看新起点。原路线可用 `--scene rules_2027_8car` 复现。

```bash
out=$(mktemp -d /tmp/rm27-map.XXXXXXXX)
bash scripts/sim_radar.sh --shared-neural --side R --headless --frames 80 \
  --run-dir "$out/run" --eval-jsonl "$out/eval.jsonl" --save-dir "$out"
# 也可从已有评估日志单独导出最后一张对照图
python3 sim/scripts/sim_compare_map.py "$out/eval.jsonl" --save "$out/replay.png"
```

### 比赛中局路线

根据本地《RMUC 2027 比赛规则手册》V1.0.0 图 4-4 和场地 CAD 安排通道。1 号英雄靠近、探出、换位和回撤，7 号哨兵沿己方通道往返。3、4 号步兵在中央高地交替越线、横移、驻留和退让。车身朝向和行进方向独立，按余弦曲线加减速。双方错开时间，步兵每 32 秒循环，蓝方英雄和哨兵分别为 36 秒和 34.5 秒。时刻与路线由脚本设定，没有使用实赛轨迹。没有模拟从基地开局、跨层爬坡、碰撞反应或自主决策。

路线、各点抵达和离开时间在 `sim/scripts/sim_scenes.py` 的 `_build_match_scene()`。运行时的 `worlds/scene.json` 保存每段行驶时间 `leg_seconds` 和出发前驻留时间 `hold_seconds`。按 0.02 m 步长检查红蓝两侧 81 个场地碰撞网格，八车均通过，最小中心距 1.686 m，最小扫掠净空 0.512 m。

### 优化前的路线基线（仅 Gazebo）

以下数据需使用 `--shared-neural --sim-localization legacy --scene match_2027` 复现。[蓝方旧算法第 106 帧](../docs/images/match_2027_compare.png)可供核对。

使用同一套仿真专用双网络和侧移高清相机。下面每一侧单独运行一次，两侧同时在隔离域内运行。N 为总车次，G 为真值有效车次，P 为同编号真值和实测成功配对的车次。均值和 P95 只统计 P。配对率不能当作可见目标召回率。

| 视角 | 图像跨度 | 帧数 | 全部 N / G / P | 全部均值 | 敌方均值 | 敌方 P95 | 敌方误差 <80 cm / G |
|---|---:|---:|---:|---:|---:|---:|---:|
| 蓝方 | 96.47 s | 295 | 2360 / 2074 / 1970 | 39.81 cm | 53.71 cm | 116.06 cm | 791/1008 |
| 红方 | 96.45 s | 302 | 2416 / 2158 / 2066 | 39.53 cm | 51.46 cm | 112.04 cm | 883/1083 |

汇总的 4036 个有效配对平均误差为 39.66 cm，其中敌方 1926 个配对均值 52.53 cm，己方 2110 个配对均值 27.93 cm。敌方仍有 25 次误差至少 160 cm。日志保存在本机 `~/.cache/rm27-radar-assets/match_v1/final/match{B,R}/eval.jsonl`。路线和停留时间与历史结果不同，不宜据此归因于算法变化。

## 八车共用一款 2026 组合车体

在仓库根目录运行。先按下文准备外部缓存并用 ROS 2 模式编译 C++。本机已准备好模型时，可直接运行以下命令。

```bash
# 推荐，使用本机训练的 OpenVINO 车体和装甲网络，蓝方八车巡逻
bash scripts/sim_radar.sh --shared-neural --side B --no-gazebo-gui

# 红方静态复核，保存相机和地图
bash scripts/sim_radar.sh --shared-neural --side R --freeze --headless \
  --frames 12 --save-dir /tmp/rm27-neural

# 以下为光学读号演示
# 蓝方静态检查，显示相机和战术地图
bash scripts/sim_radar.sh --shared-demo --side B --freeze --no-gazebo-gui

# 红方八车巡逻。去掉 --no-gazebo-gui 可同时看三维场地
bash scripts/sim_radar.sh --shared-demo --side R --no-gazebo-gui

# 无头运行并保存末帧 cpp_camera.jpg、cpp_map.jpg
bash scripts/sim_radar.sh --shared-demo --side B --freeze --headless \
  --frames 12 --save-dir /tmp/rm27-preview

# 同车体、同机位、同光照，使用原 OpenVINO 双检测器
FASTRTPS_DEFAULT_PROFILES_FILE="$PWD/sim/fastdds_hd.xml" \
bash scripts/sim_radar.sh --robot-profile shared_2026 --camera-profile rm27_s98_hd_offset \
  --lighting-profile realistic --side B --freeze --no-gazebo-gui
```

**三种模式的结果要分开看。**

* `--shared-neural` 使用仿真专用的两个 OpenVINO 网络，跟踪前核对装甲阵营。默认在 `~/.cache/rm27-radar-assets/neural_v1/models` 读取本机权重，支持 `--neural-dir DIR`。缺少权重或校验失败会停止启动。权重和 CAD 均未入库。新机器先按下文重建车体，再按[训练与验证记录](../docs/STAGE_6_REPORT.md)生成权重。冻结测试两侧各连续 8 帧同时定位 8 车，旧路线 `rules_2027_8car` 的 90 秒巡逻下敌方误差小于 80 cm 的比例分别为 70.18% 和 72.33%（分母为有效真值车次）。仅适用于该仿真配置。
* 单独传 `--robot-profile shared_2026` 只更换车体，保留原检测器。
* 带 `--shared-demo` 时，程序仍初始化已有模型，但跳过两级神经网络推理。相机左上角显示 `SIM ONLY`。该模式适合检查装甲显示、遮挡、投影与地图，不能用于评估比赛模型的召回率。不能与 `--shared-neural` 同时开启。

* 八辆车共用同一套底盘与云台网格，保留各车的红蓝灯条及 1、3、4、7 号点阵屏。装甲板宽高 140 × 125 mm，法向朝上 15°。点阵字模仍为 `sim_approx_dotmatrix_v1`，未获得官方精确字模。该组合体仅作视觉替身，不能据此判断真实装配可行性、重量或各兵种尺寸合规性。
* `rm27_s98_hd_offset` 保持 3.78 m 高度与 1.24 rad 水平视场，三脚架向蓝方世界坐标 +Y、红方 −Y 各横移 0.85 m，减少中央机构对远端装甲的遮挡。相机为 3200 × 2000、标称 10 Hz。可用 `rm27_s98_hd` 复查平台中心。相机模型和双层标定只写入运行目录。每次运行请使用不同的 `--run-dir` 或使用自动临时目录。
* 光学读号器根据两个同色灯条截取数字区，与渲染点阵屏的四张公共模板做相关匹配。缺少一根灯条、亮度不足、相关系数低于 0.72 或前两名差值低于 0.14 时拒收。每个颜色和数字组合只保留分数最高的观测，再进行多帧确认。它不读取 Gazebo 模型名称、路线、位置或真值。投影使用装甲中心下方约 100 mm 的经验取点和现有双层映射，坡面、转弯和远距离仍有偏差。
* `--sim-diag-dir` 下的光学诊断记录含 `detector=sim_dotmatrix` 和 `track_box_kind=armor_plate`。轨迹框是装甲框，`raw_car_detections` 为空，不能用于车体检测统计。HUD 的 FPS 是处理耗时的倒数。要核对实际帧率，请用 `--eval-jsonl` 中的图像时间戳。演示模式在未指定其他 DDS 配置时使用 `sim/fastdds_hd.xml`，配置每个本地参与者 64 MiB 的共享内存段及回环发现。跨机器运行请自行指定适用的 DDS 配置。

### 本地重建

机械来源为 [安徽信息工程学院 Artisans 战队 RM2026 隧道英雄](https://bbs.robomaster.com/article/1685269?source=8) 与 [浙江大学 Hello World 战队 RM2026 步兵云台](https://bbs.robomaster.com/article/1937989?source=11)。原帖分别标示 CC BY-NC-SA 4.0 与 CC BY-NC-ND 4.0，云台发布者还限定参赛队交流使用。请遵守各自的授权和署名要求。仓库仅保存转换代码，不分发 STEP、转换网格或第三方附件。

将第一篇的 `26-英雄.STEP` 与第二篇附件内的 `步兵鹅颈云台V1.3.3 Omni.STEP` 分别保存为下述文件。转换脚本会检查两个源文件的 SHA-256，防止版本变更导致轴向、尺寸或安装位置错误。

```text
~/.cache/rm27-radar-assets/Artisans_2026_hero.step
~/.cache/rm27-radar-assets/ZJU_2026_Omni.STEP
```

```bash
# 主解释器需要 NumPy 和 Open3D，独立的 STEP 解释器需要 cadquery-ocp 与 NumPy
~/miniconda3/envs/radar/bin/python sim/scripts/convert_shared_robot.py \
  --ocp-python ~/.cache/rm27-radar-assets/cad_venv/bin/python
source /opt/ros/humble/setup.bash
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release -DRADAR_ENABLE_ROS2=ON
cmake --build cpp/build -j6
```

转换保留底盘 0.30 m 以下三角面，用简化连接座安装云台。网格与带哈希的清单位于缓存的 `shared_2026/`，不依赖旧四车型清单。指定其他缓存时，请在转换与启动时分别传入 `--cache-dir` 和 `--asset-cache-dir`。文件缺失或校验失败时会停止生成。

### 原网络和光学读号器的 Gazebo 11 复测（仅仿真）

同一款 46,061 三角面的车体、相同的八车初始位姿和侧移高清相机。下表只统计敌方。N 是全部敌方车次，G 是可用真值车次，P 是完成配对的实测车次。误差按相同编号在同一图像时间的裁判坐标计算。分母 G 包含未输出车次，未计入保持或盲区预测。覆盖数不等同于可见目标召回率。

| 场景 | 图像跨度（秒） | 帧数 | N | G | P | 误差 <80 cm / G | 配对误差均值 / P95（cm） |
|---|---:|---:|---:|---:|---:|---:|---:|
| 蓝冻 OpenVINO | 3.245 | 11 | 44 | 44 | 8 | 8/44 (18.18%) | 59.68 / 59.68 |
| 红冻 OpenVINO | 3.625 | 12 | 48 | 48 | 0 | 0/48 (0.00%) | 无配对 |
| 蓝冻光学读号 | 3.680 | 12 | 48 | 48 | 40 | 40/48 (83.33%) | 33.04 / 42.00 |
| 红冻光学读号 | 3.235 | 11 | 44 | 44 | 36 | 36/44 (81.82%) | 33.04 / 42.00 |
| 蓝巡光学读号 | 60.270 | 283 | 1132 | 884 | 684 | 547/884 (61.88%) | 53.27 / 107.48 |
| 红巡光学读号 | 60.110 | 272 | 1088 | 855 | 675 | 551/855 (64.44%) | 54.10 / 105.34 |

光学模式冻结时，蓝方 12 帧中有 10 帧、红方 11 帧中有 9 帧同时得到 8 个误差小于 80 cm 的实测位置。前两帧用于确认。原网络仍会把 7 号识别为 1 号，蓝冻出现约 473 cm 的同编号位置偏差。巡逻每侧仅一次，存在丢帧、遮挡与真值无法配对的情况。若对比其他机器，请同时报告图像跨度、G/N 与 P/G。

八车在红蓝世界各以 0.02 m 步长通过地形审计，最小扫掠净空 0.2259 m。地图 42,000 点校验与旧基线相同，蓝红两侧仍分别有 509、510 个选层不一致点。此次没有改动地图、原相机标定或检测权重。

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

如需重新生成仿真机器人、World 文件与解析标定矩阵（除 `--shared-neural` 巡逻外，`sim_radar.sh` 默认 `--scene rules_2027_8car`；`generate_sim_assets.py` 支持 `--robot-profile basic|angle15|dotmatrix|cad|cad_mat`、`--camera-profile legacy_4p3m|rm27_s98`、`--lighting-profile legacy|realistic` 以及隔离 `--output-dir` / `--models-out-dir`）：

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

---

## 7. M1 单目标定元数据与尺度校验

- 仿真端同步引入 `python/calibration_solver.py` 与 `<stem>.meta.json` sidecar 元数据（`load_calibration_metadata`）；既有 `sim/calibration/arrays_sim_{red,blue}.npy` 无 sidecar 时仅在标准 `1500x2800` `map_mask27.png` 上以 `metadata_known=false` 兼容加载，非标准掩码无元数据会显式抛出 `calibration_scale_mismatch`。
- `FieldProjector` 统一使用浮点双精度投影与 `convert_map_velocity`，无效投影（退化分母 `|w|<1e-9`、非有限值、越界）设置 `valid=false` 与 `reject_reason`，不再将越界点裁成边界可发布坐标；仿真专用的 `shared_crown`/`shared_fused`（`CrownRay` 与 `refine_depth`）保留在本分支。
- 核验命令：`python3 docs/review/monocular_probe.py`、`PYTHONPATH=python:sim/scripts:. PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q tests/test_m1_calibration_solver.py tests/test_m0_replay_and_sync.py` 及双模式 CTest（含 `m1_calibration_projector`）。

---

## 8. M2 定位取点统一与 G0/G1/G2 对照

- `cpp/src/config.cpp` 完整解析 `projection.{point_source, car_x_ratio, car_y_ratio, armor_x_ratio, armor_y_ratio}`，允许本分支专用 `shared_crown`/`shared_fused`；通用 `select_projection_anchor` 仅接收同帧装甲板框（禁止复用上一帧 `last_armor_box`），无效投影不会写入 `world_measurement`。
- `tools/eval_m2_anchors_and_geometry.py --out <json>` 提供固定检测下的 `A0..A3` 与 `G0/G1/G2` 对照（当前为合成地形解析控制点，待 2027 实场标定与独立真值补齐）。

---

## 9. M3 身份平滑、位置滤波与盲区预测

- 两端共享 `tracker.{hpp,cpp}`（`I1..I4`、`C1..C3` 及默认关闭的 `history_window_frames`/`switch_margin`/`stale_label_timeout_s`）、`kalman.{hpp,cpp}`（`kalman`/`none`/`sliding_window`，图像时间戳 `dt`）与 `blind_zone.{hpp,cpp}`（`legacy` B0 / `pnx_fixed` B1 / `route_2027` B2）。
- 盲区预测不会刷新实测时间或身份票；`raw_position_cm`/`filtered_position_cm`/`predicted_position_cm` 分离输出。
- 核验命令：`python3 tools/eval_m3_ablation.py --out <json>`、pytest `tests/test_m3_identity_filter_blindzone.py` 与双模式 CTest（含 `m3_filter_and_blindzone`）。

---

## 10. M4 只读预检、诊断日志与启动策略同步

- 仿真端同步 `python/launch_policy.py` 与 `python/preflight_check.py`（检查仿真配置可传 `--allow-sim-modes`），`python/launcher.py` 启动前自动执行预检。
- `radar_vision_cpp` 支持可选 `--diag-jsonl PATH`（默认关闭，独立于 `--sim-diag-dir`），无同步真值时 `gt_error_cm` 固定为 `null`。

---

## 11. M5 双端回放、评分旁路不变性与 Gazebo 验收

**复核范围**　原 12 帧开关评分对照均无非缺失目标，4 次 Gazebo 为短程冒烟。完整多车验收待补。另一次同视频实测中，附加 `--sim-diag-dir` 和构建负载时，滤波结果发生变化。该诊断开关与评分话题开关独立。见[复现命令及待办](../docs/GEMINI_MONOCULAR_RECHECK.md)。

- `tools/eval_m5_real_video.py` 与 `main` 共享，用于实拍视频固定片段零外发回归（缺同步车心真值时仅报吞吐与检测量，不伪造 cm 误差）。
- 14 帧扩展离线回放与 `main` 逐帧一致（`tol=0.01 cm`）；12 帧开关 `--sim-eval-topic` 目标输出完全一致。
- 4 组隔离无头 Gazebo 验收（`uprising.radar.sim_eval_record.v2`，短程冒烟未跑独立可见性标注 `V`）：

| 场景 | 权重说明 | 阵营/帧数 | N / G / M / P / K(<80cm) | ≥160cm | 均值 / P50 / P95 (cm) | 0ms / 130ms 对手并集易伤时长 |
|---|---|---:|---:|---:|---:|---:|
| `blue_freeze_8car` | 通用旧模型 | B / 20 | 160 / 120 / 51 / 36 / 24 | 12 | 190.933 / 56.719 / 474.886 | 0.000 s / 0.000 s |
| `red_freeze_8car` | 通用旧模型 | R / 20 | 160 / 116 / 34 / 26 / 13 | 13 | 251.055 / 251.055 / 473.950 | 0.000 s / 0.000 s |
| `blue_shared_neural_patrol` | **仅限仿真 `neural_v1`** | B / 30 | 240 / 212 / 181 / 165 / 165 | 0 | 2.130 / 1.472 / 3.724 | 4.375 s / 0.208 s |
| `red_shared_neural_patrol` | **仅限仿真 `neural_v1`** | R / 30 | 240 / 212 / 178 / 153 / 153 | 0 | 2.555 / 1.616 / 5.579 | 2.708 s / 3.125 s |

- 旧模型冻结下的 ≥160 cm 全部来自 `B1`（12 次，均值 474.886 cm）与 `R1`（13 次，均值 473.950 cm）的 1/7 身份混淆；`neural_v1` 权重仅限仿真验证，不得部署至赛场。

---

## 12. M6 双分支交付报告与全量校验

- 完整 M0–M6 配对提交记录、参数与回退表、定量结果、失败样例、双模式 CTest（`sim/gazebo` `OFF/ON` 均为 `52/52`、`main` 均为 `32/32`）与干净/ROS Python `pytest` 记录（`sim/gazebo` `281 passed, 5 skipped`、`main` `119 passed`）及未验证项见 [MONOCULAR_DELIVERY_REPORT.md](../docs/MONOCULAR_DELIVERY_REPORT.md)。

---

## 13. R0 离线视频模板、严格失败语义与回放比较加固

- 仿真端同步纯共享 `configs/offline_video_template.yaml`（无需 `configs/demo.yaml`）、`tools/eval_m5_real_video.py`（支持 `--ultra2025 --clips 0:150,1500:150,3000:150 --cpp-bin <bin>` 与完整 SHA-256 溯源）、加固后的 `tools/compare_replay_outputs.py`（`--require-positive` 与单字段变异拒绝）及同赛季截图 [ultra2025_operator_view.jpg](../docs/images/ultra2025_operator_view.jpg)。
- `FrameSource` 与 `main.cpp` 在视频缺失/损坏/跳转失败/提前 EOF 时显式报错退出（不再静默回退到 `test_img`）。

---

## 14. R1 视频媒体时间与装甲漏斗计数统一

- 非 ROS 的 `test_video` 模式改用纯共享 `VideoMediaClock`（`clock_domain=video_media_time`），不再用 `now_mono` 驱动滤波与超时；`ros2` 模式仍保持 `/clock` 与 `Image.header.stamp` 语义。
- `--diag-jsonl` 补齐 `source_frame_idx`、`stream_generation`、`media_time_source`、`frame_sha256`、装甲漏斗（`armors=armors_in_roster`）与每目标 `anchor_px`/`source_used`/`layer`/`reject_reason`/`fallback_reason`/`observed_at`/`data_age_s`；新增 `--debug-delay-ms` 验证负载无关性，以及 `projection.allow_out_of_roster_armor_geometry`（默认 `false`）。

---

## 15. R2 标定代次哈希绑定与边界严校验

- 同步 `calibration_solver.py`（`generation_id`/`npy_sha256`/`npz_sha256` 原子先写载荷后提交元数据并支持回滚）、`preflight_check.py`、`npy_loader.{hpp,cpp}` 与 `FieldProjector` 全量校验（保留仿真端 `shared_crown`/`shared_fused` 专用分支）。
- 图像越界像素显式拒收 `image_out_of_bounds`；地面投影越界在查高地掩码前直接拒收 `out_of_bounds`。

---

## 16. R3 真实检测几何对照与编译态 C++ 跟踪消融

- 新增仅限仿真的 `sim/scripts/eval_r3_real_det_geometry.py`（依赖 `open3d`），以 5 元组连接 `matchB`/`matchR` 真实 OpenVINO 检测框（4036 条）与独立 `GetEntityState` 真值：
  - `anchors_on_G0`（`common_valid=4036`）：`A0` 均值 `33.83 cm` / P95 `90.66 cm` / `>=160=22`；`A1` `58.36` / `91.97` / `26`；`A2` `48.90` / `61.12` / `30`；`A3` `41.50` / `64.60` / `27`（`A2`/`A3` 含 262 次回退 `car_bottom`）。
  - `geometry_on_A0`（`common_valid=3860`）：`G0` 均值 `33.38 cm` / P95 `96.77 cm` / `>=160=19`；`G1` `13.11` / `21.95` / `128`；`G2` `14.15` / `24.57` / `148`（另拒收 176 条 `steep_wall_or_obstacle`）。近端 `<15 m` 下 `A0+G2` 达 `5.52 cm`（`>=160=0`），远端 `>=15 m` 仍受台阶/墙面射线跳变影响（`>=160=148`）。
- 同步纯共享 `tools/eval_r3_tracker_ablation.py`（直接驱动 `monocular_replay_cpp`）与 `tests/test_r3_ablation_and_sensitivity.py`。

---

## 17. R4 同权重 Gazebo 长程验收与全状态评分旁路不变性

> **`[SIM ONLY]` 声明**：以下主矩阵使用 `--shared-neural`（`shared_2026` 车体 + 仅限仿真的 `neural_v1` 检测权重）。`neural_v1` 不得部署至赛场 `main` 分支；`cad_mat` 异车型留出因脚本锁定 `neural_v1` 于 `shared_2026` 而采用仓库默认 OpenVINO 权重。

- **全状态阳性评分旁路不变性**（`ultra1500` 150 帧，启用 `R3` 盲区配置）：关/开 `--sim-eval-topic` 均为 `measured=481`、`occlusion_hold=60`、`blind_prediction=15`、`missing=644`、`recoveries=16`，`compare_replay_outputs.py --require-positive` 通过（`tol=0.01 cm`, `positive_slots=556`）。
- **主矩阵**（`rm27_s98_hd_offset`，冻结 `--scene rules_2027_8car --gt-rate 20 --frames 15`，巡逻 `--scene match_2027 --gt-rate 40 --frames 300`，全部 `drops_bytes=0`、`gt_poll=ok`，敌方汇总）：

| 组别（3 次重复） | 仿真时长范围 (s) | 敌方 `P/G` | 敌方 `K/G` (`<80cm`) | 敌方 `K/N` | 敌方均值 (cm) | 敌方 P95 (cm) | `>=160cm` 合计 | 保持 / 盲区 | 最差敌方角色 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 蓝冻 `legacy` | 2.6–3.4 | `0.8000±0.0` | `0.8000±0.0` | `0.8000` | `29.53±0.0` | `39.46` | 0 | 0 / 0 | R1 |
| 蓝冻 `fused` | 4.1–4.4 | `0.8000±0.0` | `0.8000±0.0` | `0.8000` | `1.81±0.0` | `3.00` | 0 | 0 / 0 | R4 |
| 红冻 `legacy` | 3.4–4.6 | `0.8000±0.0` | `0.8000±0.0` | `0.8000` | `30.05±0.0` | `40.45` | 0 | 0 / 0 | B1 |
| 红冻 `fused` | 2.6–3.6 | `0.8000±0.0` | `0.8000±0.0` | `0.8000` | `1.75±0.0` | `3.00` | 0 | 0 / 0 | B4 |
| 蓝巡 `legacy` | 87.5–91.5 | `0.8863±0.0061` | `0.7446±0.0056` | `0.6583` | `57.35±0.34` | `119.21` | 73 | 168 / 18 | R3 |
| 蓝巡 `fused` | 87.5–88.9 | `0.9286±0.0024` | `0.9286±0.0024` | `0.8097` | `3.18±0.08` | `10.22` | 0 | 156 / 0 | R4 |
| 红巡 `legacy` | 83.9–86.3 | `0.9330±0.0050` | `0.7936±0.0050` | `0.7175` | `53.56±1.13` | `113.40` | 35 | 89 / 5 | B3 |
| 红巡 `fused` | 87.4–87.7 | `0.9403±0.0040` | `0.9391±0.0037` | `0.8391` | `3.00±0.13` | `7.25` | 0 | 78 / 2 | B1/B1/B4 |

- **独立机位留出**（`rm27_s98_hd`，`--camera-profile rm27_s98_hd` 置于 `--shared-neural` 之后并校验日志）：冻结蓝/红 `legacy` 为 `57.70 / 58.64 cm`（`K/G=0.6`），`fused` 为 `2.22 / 2.02 cm`（`K/G=0.8`）；巡逻 `fused` 红方 `75.04 s` 为 `6.96 cm`（`P95=34.79`, `>=160=4`, 最差 `B1`），而蓝方 `76.42 s` 为 `70.06 cm`（`P95=302.70`, `>=160=235`，其中 **`R1` 占 `234` 次、`mean=261.37 cm`、`K=7/253`**），暴露 `shared_fused` 在未训练机位下的角色退化风险。独立机位 `legacy` 长程巡逻仍待补测。
- **异车型留出**（`cad_mat` + 仓库默认 OpenVINO 权重）：冻结蓝/红敌方 `P/G=0.4`（`33.85 / 35.38 cm`），己方 `473.51 / 473.56 cm`（`>=160=12`）；巡逻（`40` 帧，`269.7 / 259.1 s`）蓝方敌方 `P/G=0.1000`（`421.73 cm`, `>=160=13`），红方敌方 `P/G=0.0000`（`0` 配对），验证默认权重与 `cad_mat` 之间存在显著域差。
- **可见性勘误**　原统计从已有检测轨迹中计数，改称 `V_det`。主巡逻 12 组敌方 `V_det` 实际范围为 951–1008，`P/V_det` 为 0.9772–1.0362。实测配对可能落在该集合外，该比值不能表示可见目标召回率。原表的 `P/G`、`K/G` 和配对误差不受此更名影响。
- **规则回放 3×3 矩阵**（`delay ∈ {0,130,200} ms` × `loss ∈ {0,1%,3%}`, `seed=42`, `tx_rate=4.8 Hz`）：4 组代表性 85–90 s 巡逻（`pat_B_leg_1`, `pat_B_fus_1_60s`, `pat_R_leg_1`, `pat_R_fus_1`）均解锁双倍易伤 1 次（`30.000 s`），对手并集易伤时长分别为 `85.208–86.458 s`、`79.167–82.917 s`、`78.542–82.083 s`、`82.292–83.542 s`。

---

## 18. R5 整机操作规程、复核报告与最终校验

- 纯共享操作规程：[MONOCULAR_OPERATOR_SOP.md](../docs/MONOCULAR_OPERATOR_SOP.md)；R0–R5 复核交付报告：[MONOCULAR_RECHECK_REPORT.md](../docs/MONOCULAR_RECHECK_REPORT.md)。
- 仿真端独立校验包含干净与 ROS 环境 `pytest tests -rs -q`、临时目录 `RADAR_ENABLE_ROS2=OFF/ON` Release 构建与 CTest、`monocular_probe.py`、`bash -n scripts/*.sh`、`git diff --check` 及无残留仿真进程检查。

---

## 19. T0–T1 丢失重连保护、按标签新鲜度与陈旧占槽释放

- 同步纯共享 `tracker.{hpp,cpp}`、`monocular_replay_cpp.cpp`、`test_t0_identity_reacquisition_cpp.cpp` 与 `test_t0_identity_reacquisition.py`，并在仿真端 `config.{hpp,cpp}`、`pipeline.cpp`（含 `reset_tracking_state()` 与 `priority_reacq_budget`）及 `cpp/CMakeLists.txt` 对齐接线；全部新开关默认关闭。

---

## 20. T2 单因素与双端离线身份消融

- 新增纯共享 `tools/replay_identity_ablation.cpp`（支持 `identity_only` 与 `tracker_replay` 两种模式，无 GT 输入）及仿真端 `sim/scripts/eval_t2_identity_ablation.py`。
- 8 组 R4 运行 × 16 组消融行双端字节级一致（`dual_branch=128/128 exact`），基线与三档超时均逐字节对齐 `docs/review/r4_identity_age.json`。
- **`COMBO_challenger_revoke_lowonly`**（`per_label_freshness + release_stale_on_challenger + revoke_unverified_reacq + reset_filter_on_track_switch + suspicious_reacq_lost_seconds=0.0`）**同时通过全部 6 项 T2 离线门槛**（敌方 8 组 `K=7831` vs `7668`、`ge160=33` vs `239`、`mean=5.100` vs `11.955 cm`、`lost=8`、`newB=0`、`maxWB=4f` vs `234f`、`patB=2915`、`patR=3021`、`hoR=999`、`hoB_R1=178` vs `7`、己方零损失）。默认开关仍保持关闭，待 T4 端到端 Gazebo 与盲测复核。

---

## 21. T3 无检测依赖三维可见性 `V` 与身份剥离几何基准

- 新增 `sim/scripts/visibility_eval.py`、`sim/scripts/run_sim_matrix.sh`、`sim/scripts/analyze_sim_matrix.py` 与 `tests/test_t3_visibility_and_geometry.py`（干净 Python 与 `radar` Open3D 环境均 `3 passed`）；`scripts/sim_radar.sh` 的 `--identity-overlay-yaml` 现同步合并 `vehicle_tracker` 与 `armor_roi`。
- 删除全部检测后 `V_car`/`V_armor` 严格不变且全部召回率为 `0.0`，所有比值严格落在 `[0, 1]`（零分母返回 `null`）。使用 `open3d_cad_mesh+aabb` 重算 R4 8 组敌方：主机位蓝/红 `V_car=3324/3369`（匹配 `0.9952/0.9976`、正确身份 `0.9594/0.9673`）；换机位蓝方 `V_car=1088`（**车框匹配 `0.9926`，正确身份跌至 `0.7574`**，定量分离检测与身份损失）。
- 升级 `sim/scripts/eval_r3_real_det_geometry.py` 并行输出 `end_to_end_final_target`（含身份误差）与 `independent_geometry_entity`（独立 3D IoU 匹配，零 `final_target` 污染，新增 `G2_fallback_G0` 与按距离/区域拆分）：
  - `independent_geometry_entity`（`n=9314`, `common_valid=8757`）：`G0` `mean=32.07 cm` / **`>=160=4`**（端到端因身份错绑曾为 `37`）；`G1` `12.27 / >=160=263`；`G2` `20.53 / >=160=424`（`inv=557`）；`G2_fallback_G0` 全集 `mean=21.30 / p95=74.46 / >=160=424`（`fb=557`）。
  - 近端 `<15 m` 与高地层上 `G1`/`G2` 达 `5.18–7.13 cm`（`>=160=0`）；`G1`/`G2` 全部 `393/424` 次大错均集中在远端 `>=15 m` 地面层（射线先撞墙/陡坡遮挡或漏命中），维持比赛默认 `car_bottom (0.5, 0.92) + G0`。

---

## 22. T4 跨机位动态 Gazebo 验收、未调参盲测与异车型控变量隔离

> **`[SIM ONLY]` 声明**：以下主矩阵与盲测使用 `--shared-neural`（`shared_2026` 车体 + 仅限仿真的 `neural_v1` 检测权重）。全部候选开关仅通过运行期 `--identity-overlay-yaml` 注入，仓库默认值保持关闭。`neural_v1`、`blind_crossing_2027.json` 与 `rm27_s98_hd_blind` 不得用于赛场 `main` 分支。

- **阳性评分旁路不变性**（`ultra1500` 150 帧，同时开启 `blind_zone` 与 T2 候选策略 overlay）：关/开 `--sim-eval-topic /rm_radar_sim/eval_frame` 通过 `tools/compare_replay_outputs.py --require-positive --float-tol-cm 0.01`（`150` 帧完全匹配，`positive_slots=470`）。
- **56 组全量矩阵汇总**（40 组 T4 新增 + 14 组复用 R4 `rm27_s98_hd_offset`/`rm27_s98_hd` 基线 + 2 组复用 R4 `cad_mat` 默认权重运行；全部 `drops_bytes=0`、`gt_poll_non_ok=0`；`shared_2026` ≥280 帧巡逻 `effective_fps=3.07–3.98 Hz`、`RSS≈402–423 MB`；Open3D `open3d_cad_mesh+aabb` 真可见性 `V_car`）：

| 组别（`n=3`） | 时长范围 (s) | 敌方 `K/G` (`<80cm`) | `>=160cm` | 均值 / P95 (cm) | `id_rec` / `k_rec` | 己方 `ge160` |
|---|---:|---:|---:|---:|---:|---:|
| `bl_hd_B_fus`（基线） | 76.4–85.8 | `2113/3022` | **718** | `73.97 / 308.14` | `0.7435 / 0.7220` | 0 |
| `cand_hd_B_fus`（候选） | 80.8–84.0 | `2561/2948` | **47** | **`12.77 / 51.16`** | **`0.9274 / 0.9065`** | 0 |
| `bl_hd_B_leg` / `cand_hd_B_leg` | 81.7–90.9 | `2018/2898` → `2051/2898` | `12` → `8` | `53.22` → `52.10` | `0.9131` → `0.9053` | 0 / 0 |
| `bl_hd_R_fus` / `cand_hd_R_fus` | 75.0–89.4 | `2878/3068` → `2792/2985` | `5` → `12` | `6.44` → `6.97` | `0.9573` → `0.9572` | 0 / 0 |
| `bl_hd_R_leg` / `cand_hd_R_leg` | 83.1–88.3 | `2028/2974` → `2150/3029` | `179` → `85` | `74.08` → `59.57` | `0.8873` → `0.9137` | 0 / 0 |
| `bl_off_B_fus` / `cand_off_B_fus` | 83.9–89.1 | `2915/3139` → `2707/2921` | `0` → `0` | `3.18` → `2.98` | `0.9594` → `0.9601` | 0 / 0 |
| `bl_off_B_leg` / `cand_off_B_leg` | 86.4–91.5 | `2370/3183` → `2234/2885` | `73` → `45` | `57.35` → `54.53` | `0.8871` → `0.9135` | 0 / 0 |
| `bl_off_R_fus` / `cand_off_R_fus` | 83.4–87.7 | `3021/3217` → `2867/3017` | `0` → `0` | `3.00` → `3.19` | `0.9673` → `0.9669` | 0 / 0 |
| `bl_off_R_leg` / `cand_off_R_leg` | 83.9–88.5 | `2583/3255` → `2469/3003` | `35` → `31` | `53.56` → `52.15` | `0.9424` → `0.9540` | 0 / 0 |

  *注*：R4 基线单次 `300` 帧、T4 新增单次 `280` 帧（均 `>= 75 s`），跨帧数比较请以比率（`id_rec`/`k_rec`）与误差分布为准。`cand_hd_R_fus` 存在轻微副作用（敌方 `ge160`: `5` → `12`），`bl_hd_B_fus` 三次敌方全体大错为 `235/243/240`，候选降至 `12/13/22`（总数下降 `93.5%`）。其中 R1 单独为 `234/231/240` → `12/12/18`。
- **未调参盲测**（`sim/scripts/blind_crossing_2027.json` + 新增 `rm27_s98_hd_blind`：横向偏移 `±0.35 m`、偏航 `±2°`，单次 `280` 帧；*注*：`generate_sim_assets.py` 使用 `--scene-file` 时日志固定打印 `scene='rules_2027_8car'`，已核验 `eval.gt.jsonl` 实际起点与 `match_2027` 完全不同）：
  - 蓝方：`blind_B_bl` `K=868/973`、`ge160=6`、`mean=7.37 cm`、`id_rec=0.9435` → `blind_B_cand` `K=854/981`、**`ge160=0`**、**`mean=4.87 cm`**、`id_rec=0.9325`；
  - 红方：`blind_R_bl` `K=927/1024`、`ge160=0`、`mean=4.73 cm`、`id_rec=0.9430` → `blind_R_cand` `K=940/1033`、**`ge160=0`**、**`mean=4.58 cm`**、`id_rec=0.9464`。
- **同权重异车型控变量隔离**（同用仓库默认 OpenVINO 权重、`rm27_s98_hd_offset`、`40` 帧）：`iso_cad_def_{B,R}` `match=0.3725/0.2192`、`id_rec=0.0065/0.0000`（`K=1/140, 0/141`）；`iso_sh26_def_{B,R}` `match=0.4422/0.3067`、`id_rec=0.0068/0.0000`（`K=1/144, 0/132`，`eff_fps=0.19 Hz`）。证明默认权重在两款车体上均严重域差失效（`cad_mat` 匹配率低 `0.07–0.09`）；`neural_v1` 绑定 `shared_2026`，其在 `cad_mat` 上的缺口如实保留。
- **3×3 规则回放**（`delay ∈ {0, 130, 200} ms × loss ∈ {0, 1%, 3%}`, `seed=42`）：`bl_hd_B_fus_2`、`cand_hd_B_fus_1`、`pat_B_fus_1_60s`、`cand_off_B_fus_1` 及 4 组盲测全部解锁双倍易伤 `1` 次（`30.0 s`），对手并集易伤时长范围 `73.125–82.917 s`（丢包 `0–13` 次）。
- **同帧序号叠图**：已基于 `bl_hd_B_fus_2`（`243` 次大错）与 `cand_hd_B_fus_1`（`12` 次大错）生成 `compare_seq_{025,040,120}.png`（二者为独立仿真运行，时间戳相差 `0.07–0.84 s`；`seq=40` 基线 `R1=230.8 cm` 卡在底座而真车标 `unmatched_col`，候选恢复至 `1.8 cm`；`seq=120` 基线仍误测 `247.7 cm`，候选保持 `occlusion_hold`）。

---

## 23. T5 Ultra 2025 双端回放一致性与交付报告

**复核说明**　[T5 独立探针与下一轮任务](../docs/GEMINI_IDENTITY_RECOVERY.md)提供两组重认反例、一次持续投票阳性对照和六组视频配置。在仓库根目录用 `python3 docs/review/reacquisition_probe.py --help` 查看用法。加 `--check` 检查 T4/T5 候选，复核时可复现失败，默认运行仅展示结果。T4 组均值和 P95 分别是各次均值和各次 P95 的平均。旧日志 err_cm 已舍入到三位小数。车体可见性按中心射线和近似包围盒判定，装甲以朝向与估算宽度判定，均需另验局部遮挡。

- 完整 T0–T5 双分支配对交付报告见 [IDENTITY_RECHECK_REPORT.md](../docs/IDENTITY_RECHECK_REPORT.md)（已加入 `configs/shared_monocular_manifest.json` 纯共享清单）。
- 双端无 ROS Release `radar_vision_cpp` 对 `ultra2025_match.mp4` 起点 `0`、`1500`、`3000` 各 `150` 帧 × 默认关（`off`）/候选开（`cand`）× `--debug-delay-ms 0/25` 共 **24/24 组对比 `PARITY OK`**（`tol=0.01 cm`；`0` 为空场 `positive_slots=0`；`1500 off/cand` `positive_slots=569/470`；`3000 off/cand` `350/349`）。
- 缺独立车心真值且 `1500 cand` 下 `R3` 活跃帧由 `142` 降至 `43`（R3 实测 `77 → 22`，全场实测 `481 → 426`），默认开关继续保持关闭；全部 `configs/sim.yaml` 默认值不变。

---

## 24. U0 身份撤销复活与单票抢槽前置行为测试

- 同步纯共享 `cpp/tests/test_u0_identity_recovery_cpp.cpp` 与 `configs/shared_monocular_manifest.json`（修复前暂未加入 `add_test`，待 U1–U2 完成后接入 CTest）。
- 修复前 `reacquisition_probe.py --check` 在 `sim/gazebo@a7ae1ac` 退出 `1`（`reissued_without_plate: [18, 20, 22, 24]`, `one_vote_takeover: [20, 21, 22, 23, 24]`），`test_u0_identity_recovery_cpp --mode enabled` 退出 `1`（`48` 处失败，含撤销后旧票复活与单票竞争抢槽），默认关闭模式保持通过。

---

## 25. U1–U2 按标签撤销边界与竞争者五项验证（默认全关闭）

- `cpp/include/radar/tracker.hpp` 与 `cpp/src/tracker.cpp` 新增 `revoke_label`、`count_recent_distinct_frames`、`revoked_at_frame`/`post_revoke_*`/`label_recent_frames` 及 `last_confirm_step_frame`，区分首次确认、短遮挡保持、撤销后重认与竞争换绑；`u0_identity_recovery` 已接入 CTest（`ROS2=OFF` `55/55` 通过）。
- `reacquisition_probe.py --check` 退出 **`0`**（`reissued_without_plate: []`, `one_vote_takeover: []`, `sustained_takeover: [20, 21, 22, 23, 24]`）；`r4_identity_age.json` 默认关闭逐字节一致。
- 修复后重跑 Ultra 2025 `1500–1649` 七组对照（无独立 GT，仅报状态计数）：`ultra1500`/`challenge` 维持 `all_meas=481, R3=77/65/8/142`；消除第 34 帧虚假复活后 `identity` 与 `full` 均收敛为 `all_meas=425, R3=21/17/112/38`；`restrict` `428, 24/24/102/48`；`fresh` `404, 0/0/150/0`；`color3` `462, 52/17/81/69`。

---

## 26. U3 位置续跟与身份授权解耦及时间窗 `compact_pair` 复核（默认全关闭）

- 同步 `tracker.{hpp,cpp}`（`low_conf_position_keep_max_cost`，默认 `0.0`）、`vehicle_color.{hpp,cpp}`（`compact_pair_window_{enabled,frames,min_hits,require_model_agreement}`，默认关闭）、`config.{hpp,cpp}`、`pipeline.cpp`（含 `reset_tracking_state()`）、`monocular_replay_cpp.cpp`、`replay_identity_ablation.cpp` 与 CTest `u3_color_and_reacq`（`56/56` 通过）。
- Ultra 2025 `1500–1649` 对照（无独立 GT）：`off`/`challenge` `481 (R3: 77/65/8/142)`，`identity`/`full`/`pos_keep` `425 (R3: 21/17/112/38)`，`restrict` `428 (24/24/102/48)`，`pos_keep_cwin`/`id_only_cwin` **`433 (R3: 23/17/110/40, B4=122, R1=147, R4=141)`**，双端 `pos_keep_cwin` 对比通过。
