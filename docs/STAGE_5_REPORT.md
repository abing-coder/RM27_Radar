# RMUC 2027 雷达站阶段五技术报告（S5.0 → S5.1 → S5.2）

> [!IMPORTANT]
> 本报告全部定位、召回、身份准确率与规则回放指标均**仅限仿真**（Gazebo 11 + ROS 2 Humble + C++17 + OpenVINO CPU）。未包含真实赛场实拍数据与 Intel NUC GPU/NPU 实机延迟，相关结论标注为**缺数据** / **待实拍校验**。

- **仓库与分支**：单目录 `~/RM27_Radar_Vision`，工作分支 `sim/gazebo`（无新 worktree、无 push、无分支合并）
- **`main` 分支 HEAD（未改动）**：`8953a5b46786774c34544a43996f093c947249ae`
- **阶段五基线提交（Codex 审查）**：`2fc9870`
- **阶段五提交记录**：
  - **S5.0**：`ffc837a` — `fix(sim): S5.0 evaluation invariants, timing trace, and pure armor isolation`
  - **S5.1**：`81cc9de` — `feat(tracking): S5.1 opt-in identity competition fix and miss-funnel forensics`
  - **S5.2**：见本提交（`docs(sim): S5.2 live validation, 54-row rule replays, and Stage 5 report`）
- **模型权重 SHA-256（全程未修改）**：
  - `models/car_openvino_model/car.xml`：`a588bbffcc99c9205a2cb59afcdac45b9b87250fcbc028111cada4031a4e3369`
  - `models/car_openvino_model/car.bin`：`91c4a365391c9298cb4a9ab56059ff60a7c5d9ecde7194b54d70703c677a70ab`
  - `models/armor_batch_openvino_model/armor_batch.xml`：`45f70d6393c0ecfc96ffc819bcde545f70549f1aeb554c93185c929056a6112b`
  - `models/armor_batch_openvino_model/armor_batch.bin`：`721516c4924876b8c5e191404949f464d1b675e22d230dd31d7f6bb5dc4413f0`
- **默认生产配置与投影器**：`configs/sim.yaml` 与 G0 双层单应性默认投影器均**未改动**；所有 S5.1 身份竞争增强项默认关闭/为 0（保持 `I0` 逐比特兼容）。

---

## 一、失败基线复现与核心结论摘要

| 项目 | 复现结果 | 原始证据 |
|---|---|---|
| `stage4_crosscheck.py` | `EXIT=0`（32/32 中点正确，最小净空 `0.529601 m`，蓝巡 rep2/rep3 存在 2/1 次 GT 跳变） | `$OUT/baseline_crosscheck.log` |
| `stage4_p3_probe.py` | 与 Codex 基线完全一致：红巡 R1 车框召回 `162/137 = 1.1825`、`eval=3.014–3.924 Hz`、`R3/B3` 配置速度 `1.2 m/s`（非 `1.8 m/s`） | `$OUT/baseline_p3_probe.log` |
| 54 组规则回放基线 | 与 `docs/review/stage4_replay_check.csv` **逐字节一致**（`DIFF_IDENTICAL=0`，54 行，双倍易伤解锁 0，最大上界 `3.208333 s`） | `$OUT/replay54.csv` |
| S5.0 失败先行测试 | 修改实现前 `tests/test_stage5_s50_eval_and_timing.py` 实测 `6 failed in 0.44s`（`EXIT=1`） | `$OUT/s50_fail_first.log` |
| S5.1 `I0` 失败先行 C++ 复现 | 独立编译旧 `tracker.cpp` 重放红方冻结帧 3–6：`T1(weak)` 抢占 `R1`，`T2(strong)` 被提议为 `R3` 并以 `low_confidence` 拒绝（`BUG_REPRODUCED=1, EXIT=1`） | `$OUT/s51_cpp_fail_first.log` |

**阶段五三大核心发现（仅限仿真）：**
1. **远距车辆检测漏检是头号瓶颈**：12 组 V6 全量 9 阶段漏斗中，`S1→S2`（原始车框 `>=0.08`）丢失 **4,113 / 5,425（75.8%）** 敌方可见槽位（`R3=70/1356`, `B3=87/1356`, `B4=195/1356`, `R4=318/1356`）；纯离线双上区瓦片切片可使同一车辆模型召回从 **`8/48 (16.7%)`** 升至 **`20/48 (41.7%)`**。
2. **红蓝不对称源于近远端距离几何，而非 `rgb8→bgr8` 或相机侧偏色**：4 组红蓝换色/换位冻结对照证实，将对手换到近端后，对手 1 号立即被正确检测并确认（`CS_blue_color_swap`：`R1` 正确 22 帧、`en=15/61`；`CS_red_color_swap`：`B1` 正确 22 帧、`en=14/64`），而 `R7` 在近端仍被原始装甲模型 **25/25 直接分类为 `R1`**。
3. **`C3_p0.5_f0`（C1+C2 联合）可 100% 根治静态弱证据抢占，但不适合作为默认值**：实况 12 组对照中，`red_freeze`（3/3 重复）的 `R7→R1` 抢占从 **`66 → 0`**、定位误差从 **`474.465 cm → 27.659 cm`（下降 17.15×）**；但巡逻期间 `R7→R1` 仍为 **`70`（vs `73`）**，且蓝巡敌方 `<80/G` 从 **`8.61%` 降至 `5.82%`（-2.79 pp）**、红巡从 **`0.33%` 降至 `0.00%`**。因此结论是：**保留 `C3_p0.5_f0` 为 opt-in 可选开关，默认关闭（不改 `configs/sim.yaml`）**。

---

## 二、S5.0：评价不变量、时间轨迹与纯单因素装甲隔离（提交 `ffc837a`）

### 2.1 主要修复
- `sim/scripts/stage4_visibility_eval.py` 升级至 `uprising.radar.stage4_ablation.v3`（`schema_compat="v2_superset"`）：
  - 全部比率通过 `_checked_ratio` 强制校验 **`0 <= num <= den`**；
  - 将 `visible_armor_plates_visible` 从 `if tr.get("armor_queried"):` 条件块移至 `if has_diag:` 无条件块（按 `_visible_plate_bboxes(vi)` 统计），并新增 `queried_visible_armor_plates` 与 `queried_visible_armor_plate_hit_rate` 区分条件/无条件口径；
  - 一对一装甲板匹配支持 `(0.05, 0.15, 0.30)` IoU 敏感度与 `neighbor_armor_in_roi` / `off_plate_fps` / `multi_box_same_car`；
  - 修复 `gt_selected_method` 读取，并将时间戳不匹配的 `eval` 行保留在 E2E 账本 `N/G` 中。
- `sim/scripts/label_patrol_tracks_independent.py`：新增按 `(run_id, sim_epoch, target)` 分区的 `load_gt_series_partitioned` 与 `lookup_frame_gt_partitioned`（检出重复行与冲突时间戳，查表时剔除冲突点）。
- `sim/scripts/sim_patrol_and_eval.py` & `scripts/sim_radar.sh`：新增 opt-in `--timing-trace-jsonl` 与 `--identity-overlay-yaml`。
- `sim/scripts/analyze_timing_jumps.py`：使用真实配置速度（`R3/B3 = 1.2 m/s`），结合 `timing_trace.jsonl` 输出全量与剔除跳变窗口敏感度。
- `sim/scripts/run_stage4_ablation.py`：巡逻终止判据切换为同 epoch `eval_img_span_s >= 60.0 s`，分别报告 `sensor_fps_config` / `cam_rx_fps` / `cpp_proc_fps` / `eval_img_hz` / `eval_img_span_s` / `tx_rate_est_hz`；新增 `verify_sdf_whitelist_diff`（含 `.material` SHA-256）。
- `docs/STAGE_4_RECHECK_REPORT.md`：文首追加 S5.0 勘误（`1.8→1.2 m/s`、`14→3.014–3.924 Hz`、`car_recall>1`、`SF_A1→A2/A2→A3` 混杂）。

### 2.2 只读重算 P3（v3 无条件板分母，`invalid_ratios = 0`）

| P3 巡逻运行 | 敌方 `P/G` | 敌方 `<80/G` | 无条件 `vis_arm_plate` | 条件 `queried` 板命中 |
|---|---:|---:|---:|---:|
| `V6_blue_patrol_rep1` | 106/716 | 62/716 | 123/1509 (8.15%) | 123/292 (42.12%) |
| `V6_blue_patrol_rep2` | 81/622 | 17/622 | 103/1330 (7.74%) | 103/248 (41.53%) |
| `V6_blue_patrol_rep3` | 83/658 | 56/658 | 110/1393 (7.90%) | 110/264 (41.67%) |
| `V6_red_patrol_rep1` | 5/578 | 2/578 | 16/1297 (1.23%) | 16/210 (7.62%) |
| `V6_red_patrol_rep2` | 3/745 | 2/745 | 17/1652 (1.03%) | 17/270 (6.30%) |
| `V6_red_patrol_rep3` | 4/569 | 0/569 | 17/1262 (1.35%) | 17/221 (7.69%) |

### 2.3 纯单因素装甲隔离链（5 组冻结，4 项白名单 diff 全部 `passed=true`、零意外变更，仅限仿真）

- 白名单验证：`SF_ISO_0→1` 仅改 `armor_plate_size`；`1→2` 仅改 `armor_mount_xyz`；`2→3` 仅改 `armor_lightbar_size_and_offset`；`3→4` 仅改 `armor_sticker_material`、`armor_sticker_scale`、`material_sha256`（均无意外 diff，`invalid_ratios=0`）。

| 变体 | 帧数 | 敌方车框召回 | 敌方查询/非空 | `vis_arm_car` | 无条件 `vis_arm_plate` (条件) | 敌方 `P/G` (`<80/G`) | 敌方均值/P95 (cm) | 全体 `P/G` / 均值 (cm) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `SF_ISO_0_15deg_large` | 33 | 132/132 | 74/74 | 74/132 | 74/264 (74/148) | 90/132 (90/132) | 39.455 / 54.918 | 120/264 / 148.298 |
| `SF_ISO_1_housing_small` | 27 | 108/108 | 78/24 | 24/108 | 24/216 (24/156) | 48/108 (48/108) | 32.227 / 41.11 | 48/216 / 32.227 |
| `SF_ISO_2_mount_recess` | 30 | 120/120 | 120/0 | 0/120 | 0/240 (0/240) | 0/120 (0/120) | — | 0/240 / — |
| `SF_ISO_3_lightbar_small` | 29 | 58/116 | 29/0 | 0/116 | 0/232 (0/58) | 0/116 (0/116) | — | 26/232 / 475.946 |
| `SF_ISO_4_glyph_dotmatrix` | 30 | 60/120 | 13/13 | 13/120 | 13/240 (13/26) | 27/120 (27/120) | 31.145 / 31.145 | 27/240 / 31.145 |

> [!NOTE]
> `SF_ISO_2_mount_recess`（在 `basic` `0.56 m` 方块上内缩至 `mount_x=0.285 m`）直接导致 15° 仰角装甲板自裁切、`armor_nonempty=0/120`，验证了阶段四 `SF_A1→A2` 的混杂原因；同时 `SF_ISO_4` 显示无条件板命中率为 `13/240 = 5.4%`（而非被条件分母虚高至 `13/26 = 50.0%`）。

---

## 三、S5.1：全链路漏斗、换色对照、离线诊断与 C++ 身份竞争修复（提交 `81cc9de`）

### 3.1 12 组 V6（6 冻结 + 6 巡逻，1,357 帧）9 阶段漏斗（仅限仿真）

- `roi_queries_requested == roi_queries_executed` 在 **1,209/1,209** 对齐帧上 100% 成立（`pool_truncated = 0`）。

| 组别 | S1 可见体 | S2 车框 `>=0.08` | S3 `>=0.18` | S4c 已确认观测轨 | S5 请求 ROI | S6 执行 ROI | S7 本车装甲命中 | S8c 身份正确 (错) | S9 `<80 cm` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **敌方汇总** | 5425 | 1312 | 870 | 913 | 705 | 705 | 332 | 83 (62) | 59 |
| **己方汇总** | 5424 | 2439 | 2105 | 1979 | 1312 | 1312 | 1016 | 311 (111) | 201 |

- **敌方逐级损失拆解**：`no_car=4113`（占 S1 总量 75.8%）、`low_conf_no_track=269`、`tentative_not_confirmed=130`、`refresh_skip=208`、`pool_truncated=0`、`armor_empty=366`、`only_neighbor_or_offplate=7`（`neighbor_armor_in_roi=8`, `off_plate_fps=22`）。
- **逐车汇总（含敌己合并）**：
  - `R1`: S1=1357 → S2=1062 → S7=515 → S8c=201/w=35 → S9<80=130
  - `B1`: S1=1356 → S2=937 → S7=330 → S8c=168/w=12 → S9<80=109
  - `R7`: S1=1356 → S2=597 → S7=269 → **S8c=0/w=71** → S9<80=0
  - `B7`: S1=1356 → S2=485 → S7=117 → **S8c=0/w=31** → S9<80=0
  - `R4`: S1=1356 → S2=318 → S7=98 → S8c=25/w=20 → S9<80=21
  - `B4`: S1=1356 → S2=195 → S7=0 → S8c=0/w=0 → S9<80=0
  - `B3`: S1=1356 → **S2=87** → S7=14 → S8c=0/w=3 → S9<80=0
  - `R3`: S1=1356 → **S2=70** → S7=5 → S8c=0/w=1 → S9<80=0
- **`V6_red_freeze_rep1`**：敌方 4 车 `S2 = 0/96`，己方 `R1` 有 `24/24` 车框与 `23/23` 本车板，己方 `R7` 仅 `10` 次查询即通过弱证据抢占 `R1`（`S8c=0/w=8`）。

### 3.2 蓝方冻结 `R4` 逐帧审计（`$OUT/s51_blue_r4_audit.json`）
- 26 帧中，`R4` 自有车框检测 `>=0.18` 为 **0 帧**、`[0.08, 0.18)` 为 **0 帧**、全漏检 **26 帧**。
- 代表帧 `proc_seq=4`：`R4` 距离 `17.515 m`、装甲宽 `8.539 px`、`visibility_class="visible"`，`R1`/`R4` GT 框 IoU 仅 `0.012`；候选弱框 `[645.9, 285.4, 691.7, 328.4]`（`conf=0.0902`）与 `R1` GT IoU 为 `0.3794`、与 `R4` GT IoU 仅 `0.2723`，无法创建独立轨迹。

### 3.3 红蓝换色与近远换位 Gazebo 冻结对照（`$OUT/s51_color_swap/`，仅限仿真）

> [!NOTE]
> 首轮发现 `_make_swapped_world` 仅解析 `<name>` 标签而真实 `.world` 使用 `<uri>model://rm_robot_*</uri>`（无 `<name>`）；修复并补充真实 XML 回归测试后重跑 4 组完整对照，以下为修复后有效数据：

| 对照用例 | 视角 | 交换类型 | 帧数 | 敌方 `P/G` | 己方 `P/G` | 关键目标诊断 |
|---|---|---|---:|---:|---:|---|
| `CS_blue_normal` | B | 无 | 24 | 0/75 | 15/72 | `B1`：`light={'B':10,'empty':10}` `final={'B1':21}`；`B7/R1` `ne=0` |
| `CS_blue_color_swap` | B | 红蓝位姿对调 | 25 | **15/61** | 0/60 | `R1`：`light={'R':22}` `final={'R1':22}`；`R7`：**`raw={'R1':25}`**, `light={'empty':25}` |
| `CS_blue_pose_swap_1_7_3_4` | B | 1↔7、3↔4 对调 | 24 | 0/68 | 14/67 | `B1` 在 `B7` 位姿：`raw={'B1':20}` `final={'B1':21}`；`B7` 在 `B1` 位姿仍 `ne=0` |
| `CS_red_color_swap` | R | 红蓝位姿对调 | 25 | **14/64** | 0/61 | `B1`：`light={'B':11,'empty':11}` `final={'B1':22}`；`B7` `ne=0` |

**结论**：完全排除 `rgb8→bgr8` / 相机侧偏色缺陷。近远距离几何与 7 号点阵装甲自身分类混淆（近端 `R7` 仍 25/25 误判为 `R1`，`B7` 在 `B1` 近端位姿仍 `ne=0`）才是核心原因。

### 3.4 纯离线 OpenVINO 上界实验（未接入在线，匹配 C++ YOLOv5 `obj*cls` 解码）

| 实验项（12 帧跨红蓝冻结/巡逻） | 指标 | `R4` / `B3` 子项 |
|---|---|---|
| 车辆 `full_frame_low008` | **8/48 (16.67%)** | `R4=1/6`, `B3=0/6` |
| 车辆 `full_frame_high018` | 7/48 (14.58%) | `R4=1/6`, `B3=0/6` |
| 车辆 `tiled_upper_low008`（双上区重叠切片） | **20/48 (41.67%)** | `R4=3/6`, `B3=2/6` |
| 车辆 `tiled_upper_high018` | 11/48 (22.92%) | `R4=3/6`, `B3=0/6` |
| 装甲 `car_roi_m010` / `m025` / `m040` | `1/46` / `0/46` / `2/46` | `cls_ok`: `1/46` / `0/46` / `1/46` |
| 装甲 **`gt_crop_m010`** / `gt_crop_m025` | **`13/46 (28.26%)`** / `9/46 (19.57%)` | **`cls_ok`: `12/46 (26.09%)`** / `8/46 (17.39%)` |

**港科大独立数字分类器适用性审查（`缺数据`）**：已核查 `models/` 与 `~/.cache/rm27-radar-assets/`，**不存在任何合规的 2027 赛季点阵数字分类器权重**；港科大 `RM2025-Radar-Algorithm` 旧赛季权重不适用于 2027 点阵屏规范，且不可伪造或直接套用。现有 C++ `OpenVinoDigitVerifier` 接口已就绪，待合规实拍/仿真去重标注数据集补齐后再开展 `D0/D1/D2` 消融。

### 3.5 C++ 可选身份选项与 12 组离线回放消融（`replay_identity_offline_cpp`）

新增默认关闭的 `IdentityOptions`（`tracker.{hpp,cpp}`, `config.{hpp,cpp}`, `pipeline.cpp`）：
- `filter_unconfirmable_before_assign = false`（C1）
- `evidence_strength_prior = 0.0`（C2）
- `min_label_evidence_frames = 0`（按唯一 `frame_idx` 计帧，防止同帧多框重复计票）
- `unmatched_cost = 1.4`
- `test_stage5_identity_competition_cpp` 已改为不受 `-DNDEBUG` 影响的运行时 `S51_CHECK()` 宏，`s51_01` 验证：`I0` 与 `C1` 均无法阻止弱证据 `T1` 在帧 3–6 抢占 `R1`；`C2(p=0.5)` 单独使用时匈牙利仍配对 `(weak→R1, strong→R3)`；唯有 **`C3(p=0.5)`（C1+C2 联合）** 在帧 6 干净得到 `strong→R1, weak→unmatched`。
- **回放一致性**：`I0` 回放在 `V6_blue_patrol_rep1` 上得到 294 帧 measured（在线 298）、125 帧敌方 measured（在线 128），吻合度 `98.7%`。

| 变体（12 组 P3，1,357 帧） | 敌方正确/错误 (`en_acc`) | 全体 `all_acc` | 错绑事件 `wbe` | `R7→R1` | `B7→B1` | `R1` 正确 | 红冻 3 组 `R1` 正确 / `R7→R1` | `us/frame` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `I0` | 190 / 160 (`54.29%`) | `70.72%` | 52 | 165 | 69 | 515 | 0 / 63 | 2.8 |
| `C1` | 190 / 160 (`54.29%`) | `70.72%` | 52 | 165 | 69 | 515 | 0 / 63 | 9.1 |
| `C2_p0.5_f0` | 154 / 124 (`55.40%`) | `75.10%` | 37 | 158 | 37 | 491 | 0 / 48 | 2.7 |
| **`C3_p0.5_f0`** | **154 / 124 (`55.40%`)** | **`79.00%`** | **34** | **110** | **37** | **551** | **60 / 0** | **8.0** |
| `C3_p0.5_f2` | 98 / 117 (`45.58%`) | `80.37%` | 26 | 101 | 9 | 487 | 60 / 0 | 7.9 |
| `C3_p0.8_f0` | 80 / 86 (`48.19%`) | `82.11%` | 22 | 101 | 9 | 465 | 54 / 0 | 8.2 |
| `I1_C3_p0.5_f2` | 39 / 45 (`46.43%`) | `85.84%` | 11 | 64 | 0 | 352 | 60 / 0 | 8.1 |

> 仅有 `C3_p0.5_f0` 进入 S5.2 实况验证（`C3_p0.5_f2`、`p0.8`、`I1+C3` 导致敌方正确帧骤降 48%–79%）。

---

## 四、S5.2：实况 12 组对照、跳变审计与 54 组规则回放（仅限仿真）

为避免 FastDDS 端口溢出（`ROS_DOMAIN_ID <= 232`），`sim/scripts/run_stage4_ablation.py` 新增 `--base-domain-id` / `--base-gazebo-port` 并将冻结/巡逻 `max_wall_s` 设为 `110.0 s / 260.0 s`。
- `S5_base_I0`：域名 `151..162`，端口 `19151..19162`，默认 `I0`，开启 `--timing-trace`。
- `S5_cand_C3`：域名 `171..182`，端口 `19171..19182`，叠加 `$OUT/s52_cand_overlay.yaml`（`filter_unconfirmable_before_assign: true, evidence_strength_prior: 0.5, min_label_evidence_frames: 0, unmatched_cost: 1.4`），开启 `--timing-trace`。
- **全部 12 组巡逻运行均满足 `eval_img_span_s >= 60.005 s`（`eval_span_met=True`）且 `invalid_ratios = 0`**。

### 4.1 汇总对照表（汇总口径 + 3 次等权均值，仅限仿真）

| 分组 | 方案 | 敌方 `P/G` | 敌方 `<80/G` (等权均值) | 敌方 `<80/N` | `id_acc` (错ID) | `>=160 cm` | 敌方 `car` / `vis_arm_plate` | 己方 `R1 P/G` / `R7→R1` | `eval_hz` / `tx_hz` | `gz_cpu` / `cpp_cpu` (%) | `gz_rss` / `cpp_rss` (MB) | `RTF` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `blue_freeze` | `I0` | 0/356 (0.00%) | 0/356 (0.00%) | 0/360 (0.00%) | — (0) | 0 | 50.0% / 0.0% | 0/89 / 0 | 4.360 / — | 292.3 / 201.3 | 1518.8 / 470.9 | 0.830 |
| `blue_freeze` | `C3` | 0/316 (0.00%) | 0/316 (0.00%) | 0/316 (0.00%) | — (0) | 0 | 50.0% / 0.0% | 0/79 / 0 | 4.095 / — | 290.1 / 175.0 | 1514.9 / 468.1 | 0.871 |
| `red_freeze` | `I0` | 0/300 (0.00%) | 0/300 (0.00%) | 0/300 (0.00%) | — (0) | 0 | 0.0% / 0.0% | 66/75 / **66** | 3.925 / — | 270.1 / 151.6 | 1525.7 / 462.1 | 0.832 |
| `red_freeze` | **`C3`** | 0/324 (0.00%) | 0/324 (0.00%) | 0/324 (0.00%) | — (0) | 0 | 0.0% / 0.0% | **69/81 / 0** | 4.021 / — | 269.3 / 171.4 | 1518.0 / 461.6 | 1.024 |
| `blue_patrol` | `I0` | 304/2160 (14.07%) | **186/2160 (8.61%, 8.54%)** | 186/2776 (6.70%) | 64.29% (140) | 105 | 27.6% / 6.69% | 220/540 / 0 | 3.827 / 4.035 | 453.5 / 250.8 | 1529.4 / 474.0 | 1.002 |
| `blue_patrol` | `C3` | 202/2009 (10.05%) | 117/2009 (5.82%, 5.78%) | 117/2524 (4.64%) | 61.79% (94) | 79 | 27.1% / 7.96% | 175/506 / 0 | 3.486 / 3.878 | 456.0 / 237.7 | 1535.3 / 474.7 | 0.972 |
| `red_patrol` | `I0` | 23/2091 (1.10%) | 7/2091 (0.33%, 0.33%) | 7/2664 (0.26%) | 24.32% (28) | 15 | 19.1% / 1.31% | 403/519 / 73 | 3.674 / 3.901 | 429.1 / 240.8 | 1532.4 / 474.0 | 1.009 |
| `red_patrol` | `C3` | 0/1728 (0.00%) | 0/1728 (0.00%, 0.00%) | 0/2176 (0.00%) | — (0) | 0 | 18.9% / 1.22% | 325/439 / **70** | 2.980 / 3.451 | 432.2 / 193.3 | 1526.7 / 473.7 | 0.984 |

- **红方冻结逐帧误差（3/3 重复完全一致）**：`I0` `mean=p50=p95=474.465 cm`（`22/22` 均 `>=160 cm`）→ **`C3` `mean=p50=p95=27.659 cm`（`0` 个 `>=160 cm`）**。
- **传感器配置帧率**：`sensor_fps_config` 为 `rm27_s98` 标称值；实际 `eval_img_hz` 稳定在 `2.98–4.36 Hz`；`tx_hz` 按 4.8 Hz 目标节拍实发约 `3.45–4.03 Hz`。
- **蓝方巡逻逐重复敌方误差（cm）**：
  - `I0`: rep1 `mean=278.94 p50=61.13 p95=813.32` (`71/682`); rep2 `mean=153.88 p50=54.60 p95=586.71` (`114/724`); rep3 `mean=201.98 p50=51.00 p95=637.41` (`119/754`)。
  - `C3`: rep1 `mean=217.47 p50=60.70 p95=649.26` (`88/754`); rep2 `mean=177.06 p50=56.09 p95=551.86` (`55/623`); rep3 `mean=179.83 p50=59.41 p95=583.83` (`59/632`)。

### 4.2 跳变审计与 `timing_trace` 证据（`analyze_timing_jumps.py`）

| 套件 / 运行 | 跳变事件数 | `clock_bursts_gt_200ms` | 指令最大步长 vs 预期 | 剔除窗口前后敌方 `P / <80` |
|---|---:|---:|---|---|
| `I0` `blue_patrol_rep1..3` / `red_patrol_rep1` | 0 | 0 | — | 无变化 |
| `I0` `red_patrol_rep2` | 2 (`R3/B3`, `1.049 m / 75 ms`) | **0** | `0.24 m / 0.24 m`（连续） | `10/3 → 10/3`（仅 `en_G: 747→746`） |
| `I0` `red_patrol_rep3` | 4 (`R1/R7/B1/B7`, `1.10 m / 65 ms`) | **0** | `0.11 m / 0.11 m`（连续） | `8/0 → 8/0`（零影响） |
| `C3` `blue_patrol_rep2` | 1 (`B3`, `1.125 m / 80 ms`) | **0** | `0.12 m / 0.12 m`（连续） | `55/32 → 55/32`（零影响） |
| `C3` 其余 5 组巡逻 | 0 | 0 | — | 无变化 |

**根因归属**：`sample_closed_route_6dof` 与指令发出完全连续（无超过预期步长的命令），且仿真时钟无 `>200 ms` 突发；瞬时跳变系 Gazebo `SetEntityState` / 读取缓冲排空所致，对 S5.2 全部 `P` 和 `<80` 统计**影响为 0**。

### 4.3 全量 54 组规则回放（6 巡逻 × 3 延迟 × 3 丢包，`4.8 Hz`，`seed=42`）

两套套件均通过：**54/54 唯一行**、每个运行跨 9 组延迟/丢包**视觉账本完全不变**、**双倍易伤解锁均为 0**。

| 延迟 / 丢包 | `I0` 发送 / 送达 / 丢弃 | `I0` 最大 `lower` / `upper` (s) | `C3` 发送 / 送达 / 丢弃 | `C3` 最大 `lower` / `upper` (s) | 解锁数 (`I0`/`C3`) |
|---|---:|---:|---:|---:|---:|
| 0 ms / 0% | 1430 / 1430 / 0 | 0.000 / 8.333 | 1322 / 1322 / 0 | 0.000 / 0.000 | 0 / 0 |
| 0 ms / 1% | 1430 / 1414 / 16 | 0.000 / 8.333 | 1322 / 1311 / 11 | 0.000 / 0.000 | 0 / 0 |
| 0 ms / 3% | 1430 / 1390 / 40 | 0.000 / 8.333 | 1322 / 1286 / 36 | 0.000 / 0.000 | 0 / 0 |
| 130 ms / 0% | 1430 / 1430 / 0 | 0.000 / **22.000** | 1322 / 1322 / 0 | 0.000 / **6.042** | 0 / 0 |
| 130 ms / 1% | 1430 / 1414 / 16 | 0.000 / 13.375 | 1322 / 1311 / 11 | 0.000 / 6.042 | 0 / 0 |
| 130 ms / 3% | 1430 / 1390 / 40 | 0.000 / 10.750 | 1322 / 1286 / 36 | 0.000 / 6.042 | 0 / 0 |
| 200 ms / 0% | 1430 / 1430 / 0 | 0.000 / 8.667 | 1322 / 1322 / 0 | 0.000 / 0.000 | 0 / 0 |
| 200 ms / 1% | 1430 / 1414 / 16 | 0.000 / 7.125 | 1322 / 1311 / 11 | 0.000 / 0.000 | 0 / 0 |
| 200 ms / 3% | 1430 / 1390 / 40 | 0.000 / 7.125 | 1322 / 1286 / 36 | 0.000 / 0.000 | 0 / 0 |

---

## 五、负面结果、技术选型与遗留风险

1. **`C3_p0.5_f0` 不建议转为默认配置（保留 opt-in）**：
   - 正面收益：彻底根治红方静态冻结 `R7→R1` 抢占（`66→0`, `474.47→27.66 cm`），蓝巡错 ID `-32.9%`（`140→94`），`>=160 cm` `-24.8%`（`105→79`）。
   - 负面代价：蓝巡敌方 `<80/G` 从 `8.61%` 降至 `5.82%`（`-2.79 pp`），红巡从 `0.33%` 降至 `0.00%`，且巡逻 `R7→R1` 仍高达 `70`（因 7 号点阵字形在多帧下被原始模型稳定高置信判为 1 号）。
2. **尚未解决的根本问题（下一阶段优先级）**：
   - **远距车辆检测（`S1→S2` 损失 75.8%）**：需结合多尺度/瓦片切片推理（需评估 NUC GPU/NPU 延迟预算）或基于 2027 实拍+高质量仿真数据重训车辆检测器（当前**缺数据 / 待实拍校验**）。
   - **2027 点阵屏数字识别与 `7→1` 混淆**：需采集去重且训练/验证集严格隔离的 2027 点阵装甲数据，训练独立数字分类器后再执行 `D0/D1/D2` 消融（当前**缺数据**）。
   - **G0 掩码高台错层**：`rm27_map_check.py` 复现蓝/红 `cad_8` 错层 `509/510`、`P95 = 105.08 cm`，待真实相机外参就绪后重新评估 G1/G2（**待实拍校验**）。
   - **Gazebo `SetEntityState` 排空毛刺**：偶发 `1.0–1.1 m` 单步读回跳变，尽管对本轮 `P`/`<80` 零影响，后续仍可迁移至锁步物理或关节驱动以彻底消除。
   - **实机性能与延迟**：全部数据在 WSL2 CPU 上采集，Intel NUC GPU/NPU 与实机海康相机表现**缺数据 / 待实拍校验**。

---

## 六、全量验证结果与受控资产哈希

| 验证命令 | 结果 | 退出码 |
|---|---|---:|
| Conda pytest（含 `RM27_STAGE_S2_LOG_DIR`） | **`245 passed, 2 warnings`**（`35.55s`） | 0 |
| ROS2 pytest（含 `RM27_STAGE_S2_LOG_DIR`） | **`243 passed, 2 skipped, 1 warning`**（`26.91s`） | 0 |
| C++ Release `RADAR_ENABLE_ROS2=ON` + CTest | **`45/45 passed`**（`S51_CHECK` 生效） | 0 |
| C++ Release `RADAR_ENABLE_ROS2=OFF` + CTest | **`45/45 passed`**（`S51_CHECK` 生效） | 0 |
| `python3 docs/review/stage4_crosscheck.py` & `--cad` | 32/32 中点正确，净空 `0.529601 m` | 0 |
| `~/miniconda3/envs/radar/bin/python docs/review/rm27_map_check.py` | `B/R cad_8 other_layer=509/510, p95=105.08 cm` | 0 |
| `gz sdf -k`（离线 `GAZEBO_MODEL_DATABASE_URI=""` 蓝/红世界） | `Check complete` × 2 | 0 |
| `bash -n scripts/sim_radar.sh` / `git diff --check` | 均通过 | 0 |
| 残留进程检查（`gzserver|gzclient|radar_vision_cpp|sim_patrol_and_eval`） | 无残留孤儿进程 | 0 |
| 单工作树与分支核查 | 仅 `/home/abing/RM27_Radar_Vision`，`main=8953a5b` | 0 |

**6 个受控文件 SHA-256（与阶段四基线 100% 一致）：**
- `d9c7071e7acb0e774372d1b6cce422e7ce585852ec2b66d887f7233801271694  configs/sim.yaml`
- `de8ec482435323922bf5dd15ae842161ace7a210a3007cb6389b6faf499d7182  sim/gazebo/worlds/rmuc2027_radar_blue.world`
- `4eb1fa1e99a73efd6d0004b00e6fd8093f970ff148a28dc857da14f98b92dc65  sim/gazebo/worlds/rmuc2027_radar_red.world`
- `b4d4f1878b46afba6fddfdcf19346435739e900625425c3ea46f62e8a0708137  sim/calibration/arrays_sim_blue.npy`
- `d54cf0b6d004d2d2e4b6d87b152bf42090da8b8ace78801d2795ccddd1ba05d0  sim/calibration/arrays_sim_red.npy`
- `c1927a60adecbd07d4cfd2f11f847c8ffc1c3a92917b2640b72dbbd3dce20b0c  assets/maps/2027/map_mask27.png`

**关键实验产物目录**：
- `$OUT`（`scratch/stage5_logs/`）：`baseline_*.log`、`replay54.csv`、`s50_fail_first.log`、`s50_p3_recomputed_v3.json`、`s50_armor_isolation/`、`s51_cpp_fail_first.log`、`s51_miss_funnel.json`、`s51_blue_r4_audit.json`、`s51_color_swap/`、`s51_offline_upper_bound.json`、`s51_identity_offline_ablation.json`、`s52_base_i0/`、`s52_cand_c3/`、`s52_{base,cand}_{jumps,summary,replay54}.{json,csv}`、`s52_live_comparison.json`。
