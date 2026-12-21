# RMUC 2027 单目雷达站身份撤销、重认与跨机位复核报告（U0–U5）

> **后续复核**　原身份探针已通过。补充测试发现候选 A 切换轨迹时可能保留原车的滤波状态。第 5 节四组零延迟、零丢包的实测时钟回放有 2987/2997 次调度因帧龄超限跳过，尚不能归因于平均帧率。新增同帧对照、实拍 R2/R3 取证与复现命令见[换绑与延迟任务书](GEMINI_HANDOFF_AND_TIMING.md)。

本报告为 `main`（赛场）与 `sim/gazebo`（仿真）两端纯共享交付记录，对应任务书 [GEMINI_IDENTITY_RECOVERY.md](GEMINI_IDENTITY_RECOVERY.md)。所有结论均基于单目工业相机 + Intel NUC 目标架构（无双目、激光雷达或深度相机依赖），实验与验证期间严格遵守单仓库目录、不接入真实裁判链路、不以仿真真值干预在线视觉算法。

---

## 一、总览与默认安全结论

- **比赛默认配置维持不变（全部候选增强默认关闭）**：
  - 投影与滤波：`car_bottom (0.5, 0.92)` + `G0` 双层单应性 + `kalman`（`projection.allow_out_of_roster_armor_geometry=false`）。
  - 盲区：`blind_zone.enabled=false`（`main` 的 `configs/competition.yaml`；`sim/gazebo` 的 `configs/sim.yaml` 保留历史仿真默认 `mode: legacy, enabled: true`）。
  - T1 / U1–U3 新增开关默认全部关闭：`per_label_freshness=false`、`release_stale_on_challenger=false`、`revoke_unverified_reacq=false`、`reset_filter_on_track_switch=false`、`require_fresh_evidence_for_confirm=false`、`gate_color_conflict=false`、`gate_motion_unreachable=false`、`filter_unconfirmable_before_assign=false`、`restrict_lost_low_conf_reacq=false`、`low_conf_position_keep_max_cost=0.0`、`compact_pair_window_enabled=false`、`priority_reacq_budget=0`。
- **保持默认关闭的实证依据**：
  1. 实拍 Ultra 2025 `clip=1500` 与 `clip=3000` **缺少独立车心与身份人工真值**；开启 Cand A/B 后，`clip=1500` 的 `R3` 实测由 `77` 降至 `21`（活跃 `142→38`），`clip=3000` 的 `R3` 实测由 `143` 降至 `57`，无法证明减少的全部为错绑。
  2. 34 组配对动态 Gazebo 矩阵（及 28 组配对基准/T4 对照）中，Cand A 大幅降低 `rm27_s98_hd` 蓝方 `ge160`（`718→130`）、彻底消除红方 `B4` 退化（`5→0`），并在未见无碰撞盲测 `blind_holdout_u4_2027.json` 蓝方取得显著收益（`K/G: 0.8886→0.9127, ge160: 69→24`），但在 `rm27_s98_hd_offset`（蓝 `-0.73 pp`、红 `-1.25 pp`）、旧盲测 `blind_crossing_2027`（蓝 `R1 K: 224→179`、红 `ge160: 0→5`）与未见盲测红方（`K/G: 0.8560→0.8535, ge160: 0→2`）上仍未满足“全场景 `K/G` 不降且 `ge160/G` 不升”。

---

## 二、双分支配对提交记录（U0–U4）与复现命令

| 阶段 | `main` 提交 | `sim/gazebo` 提交 | 摘要 |
|---|---|---|---|
| Codex 基线 | `75e06ff` | `a7ae1ac` | 新增 `GEMINI_IDENTITY_RECOVERY.md` 与 `reacquisition_probe.py` |
| U0 | `09e1ae5` | `62889d2` | 纯共享前置失败测试 `cpp/tests/test_u0_identity_recovery_cpp.cpp` |
| U1–U2 | `d157db8` | `71ca84c` | 按 `(track, label)` 撤销边界与竞争者五项验证（全部默认关闭） |
| U3 | `aeeab2a` | `080d5f7` | 位置续跟与身份授权解耦、`compact_pair` 时间窗复核与 `u3_color_and_reacq` |
| U4 | `76e7572` | `e635ba6` | 严格 1-to-1 `tracker_replay`、去静默开关导出、全局可见性、未舍入边界与未见盲测 |

> U5 报告与双端最终同步校验随本次提交落盘，两端完整提交号见仓库 `git log`。

### 离线探针与实拍回放复现命令（仓库根目录执行，零外发）

```bash
# 1. 编译纯共享离线探针并运行行为校验（修复后退出码应为 0）
W=$(mktemp -d)
c++ -std=c++17 -O2 -Icpp/include -I/usr/include/eigen3 \
  tools/replay_identity_ablation.cpp cpp/src/{tracker,kalman,blind_zone}.cpp \
  $(pkg-config --cflags --libs opencv4) -o "$W/ablate"
python3 docs/review/reacquisition_probe.py --exe "$W/ablate" --check

# 2. 准备并执行 Ultra 2025 无外发回放（需本地录像、标定与 CPU OpenVINO 权重）
python3 docs/review/reacquisition_probe.py --prepare "$W/video"
"${RADAR_BIN:?}" --headless --config "$W/video/full.yaml" --frames 150 \
  --debug-delay-ms 0 --diag-jsonl "$W/full_d0.jsonl"
python3 tools/compare_replay_outputs.py "$W/main.jsonl" "$W/sim.jsonl" \
  --float-tol-cm 0.01 --require-positive

# 3. 核对双分支纯共享清单一致性
python3 tools/dual_branch_sync_check.py --compare-replay "$W/main.jsonl" "$W/sim.jsonl"
```

---

## 三、U0 失败基线 → U1–U2 修复前后对照

| 检查项 | 修复前（`main@75e06ff` / `sim/gazebo@a7ae1ac`） | 修复后（`main@d157db8` / `sim/gazebo@71ca84c`） |
|---|---|---|
| `reacquisition_probe.py --check` (`fresh=false`) | 退出 `1`：`reissued_without_plate=[18,20,22,24]`，`one_vote_takeover=[20,21,22,23,24]` | 退出 `0`：`reissued_without_plate=[]`，`one_vote_takeover=[]`，`sustained_takeover=[20,21,22,23,24]` |
| `reacquisition_probe.py --check` (`fresh=true`) | `reissued_without_plate=[]`，`one_vote_takeover=[]`，`sustained_takeover=[20..24]` | 退出 `0`：`reissued_without_plate=[]`，`one_vote_takeover=[]`，`sustained_takeover=[20,21,22,23,24]` |
| `test_u0_identity_recovery_cpp --mode enabled` | 退出 `1`（**48 处失败**） | 退出 `0`（双模式全通过，已接入 CTest `u0_identity_recovery`） |
| 默认关闭基线 vs `docs/review/r4_identity_age.json` | 逐字节一致 | 逐字节一致（`main` 与 `sim/gazebo` 均精确匹配） |
| Release CTest（`ROS2=OFF`） | `main 34/34` / `sim 54/54` | U1–U2 `main 35/35` / `sim 55/55`；U3–U5 `main 36/36` / `sim 56/56` |

核心机制变化：
- `IdentityTrackState` 为每个 `(track, label)` 记录 `revoked_at_frame` / `revoked_at_time_s` / `post_revoke_*` 与 `label_recent_frames`；撤销后禁止同帧、空帧、重复采集帧复用旧票或槽位奖励复活，须经过 `confirm_hits` 个不同新帧方能重认。
- `release_stale_on_challenger` 在释放陈旧持有者前执行五项验证：颜色一致、标签新鲜、多帧独立计数（`>= max(challenger_min_frames, confirm_hits)`）、分数/可确认性与可达/实际分配资格；未通过时保留当前合法保护，不因单票踢走持有者。

---

## 四、U3 Ultra 2025 `1500–1649` 状态计数与人工标注缺口

此片段无独立车心与身份真值，下列仅报告状态计数（**严禁将活跃数等同于身份正确率**）。U1–U2 修复了 Track 4 在第 34 帧无新装甲却借第 8 帧旧票复活的问题；U3 另验证位置续跟（`low_conf_position_keep_max_cost=0.35`）与时间窗 `compact_pair`（`3/8` 帧复核，错色/模型冲突清窗）：

| 配置 | 全部实测 | `R3` 实测 | `R3` 保持 | `R3` 缺失 | `R3` 活跃 | 备注 |
|---|---:|---:|---:|---:|---:|---|
| `off` / `challenge` | 481 | 77 | 65 | 8 | 142 | 原始基线（`B4=120, R1=145, R4=139`） |
| `identity`（`L=关, R=开`） | 425 | 21 | 17 | 112 | 38 | U1 修复前为 `453 (49/90/11/139)` |
| `restrict`（`L=开, R=关`） | 428 | 24 | 24 | 102 | 48 | 仅限制低分 `LOST` 重连 |
| `full`（`L=开, R=开`） | 425 | 21 | 17 | 112 | 38 | U1 修复前为 `426 (22/21/107/43)` |
| `pos_keep`（`keep_cost=0.35`） | 425 | 21 | 17 | 112 | 38 | 续跟位置但未获新装甲前不授权身份 |
| `pos_keep_cwin` / `id_only_cwin` | 433 | 23 | 17 | 110 | 40 | `B4=122, R1=147, R4=141`（双端 `positive_slots=473` 零差） |
| `fresh`（全局强制新证据） | 404 | 0 | 0 | 150 | 0 | 诊断对照，确认全局强制会阻断首确认 |
| `color3`（小灯条阈值 5→3） | 462 | 52 | 17 | 81 | 69 | 诊断对照（非拟启用默认值） |

已导出片段序号 `[4, 8, 33, 34, 39, 48, 52, 71, 116, 118, 120, 121, 140]`（共 **13 张关键帧**）与待人工标注表 `u3_ultra1500_annotation_sheet.csv`（13 行均标记 `pending human labeling (identifiable/occluded/unjudgeable)`，人工标注完成前不据此宣称 `R3` 身份正确率）。

---

## 五、U4 选型去静默开关、评估修复与配对动态 Gazebo + 未见盲测

### 5.1 R4 固定轨迹双端复核（`dual_branch=128/128 exact`）

- `sim/scripts/eval_t2_identity_ablation.py` 显式分离 `identity_only` 与 `tracker_replay` 家族（禁止混排选优），导出 overlay 不再静默注入 `restrict_lost_low_conf_reacq`/`priority_reacq_budget`，并同步输出 `.effective_config.json`（`silent_extra_switches_injected=false`）。
- 关键结果（8 组 R4 敌方合并，`main` 与 `sim/gazebo` 字节完全一致）：
  - `B0_baseline`：`P=7937, K=7668, ge160=239, mean=11.955 cm, maxWB=234f, hoB_R1 K=7`（FAIL）。
  - `M_challenger_only`（`per_label_freshness + release_stale_on_challenger`）：`P=7908, K=7845, ge160=33, mean=5.179 cm, maxWB=13f, hoB_R1 K=192`（**6/6 PASS**）。
  - `COMBO_challenger_revoke_lowonly`（**U4 Cand A**）：`P=7891, K=7841, ge160=20, mean=4.698 cm, lost=8, b2g=181, newB=0, maxWB=9f, hoB_R1 K=188`（**6/6 PASS**）。
- `tracker_replay` 差异归因（升级为带虚列严格 1-to-1 匈牙利 IoU 匹配并输出 `tracker_replay_stats`）：
  - `M_tracker_baseline` / `M_tracker_low_reacq` / `COMBO_tracker_full` 均为 `family=tracker_replay, eligible_for_identity_only_selection=false`。
  - 合计：`missing_sim_pos_dets=20168`、`missing_plate_team_dets=20168`、`unmatched_src_tracks=279`、`unmatched_replay_tracks=2`（因 `diag_frames.jsonl` 原始车框不含 `sim_position_cm` 与 `plate_team`，故不与固定轨迹混排选优）。

### 5.2 评估缺陷前置失败与修复结果

| 用例 | 修复前失败输出 | 修复后结果 |
|---|---|---|
| `test_u4_global_one_to_one_cross_team_no_double_match` | `Cross-team double match! enemy=1 ally=1` | 单次全场 1-to-1 匹配后再折叠，`enemy + ally <= 1` |
| `test_u4_missing_measured_target_key_not_default_matched` | 缺键默认等于 `tid`，误记 `visible_gt_k=1` | 严格校验 `measured_targets.get(tgt) == tid`，返回 `0` |
| `test_u4_armor_mount_3d_occlusion_and_mode_tag` | `armor_visibility_mode` 为 `None`（静默回退硬编码高度） | 使用 `ArmorMountSpec`（`cx,cy,cz,yaw,pitch,roll`）+ 车体 RPY + 地形/底座/低墙/他车 AABB 射线检测，输出 `mount_3d_raycast` |
| `test_u4_unrounded_80cm_160cm_boundary` | `KeyError: 'err_lt_80'`（按 3 位舍入 `err_cm` 误判边界） | `sim_eval.py` 写出未舍入 `err_lt_80`/`err_ge_160`；`analyze_sim_matrix.py` 优先使用 `math.hypot(vis_xy, gt_xy)` 与布尔标志，并增报合并加权均值、合并 P95 与重复间 std |

### 5.3 未见无碰撞盲测场景 `sim/scripts/blind_holdout_u4_2027.json`

由 `blind_crossing_2027.json` 反向、轮转起点并重排成对相位生成，经 `audit_field_terrain.py --robot-profile shared_2026 --step 0.02` 完整验证：**`总体通过：True`**（81 碰撞网格，8 车 100.00% 通过，`0.00 mm` 穿入/悬空，`0/0` 实体占用，最小中心距 **`1.3968 m >= 0.90 m`**，扫掠净空 **`+0.2226 m >= 0.15 m`**）。注：排查过程中发现原 `blind_crossing_2027.json` 在 `t=16.85 s` 存在 `R3/B4` 中心距 `0.119 m` 的近距离交叉。

### 5.4 62 组配对动态 Gazebo 矩阵汇总（34 组新跑 + 28 组配对基准/T4 参考）

全部 34 组 U4 新跑：`frames=280`，`drops_bytes=0`，`gt_poll_non_ok=0`，`sim_span_s=139.55–208.82 s`；全局分析后端 `open3d_cad_mesh+aabb` + `mount_3d_raycast`。Overlay 说明：**Cand A** = 精确 `COMBO_challenger_revoke_lowonly`（无隐藏 `L`/预算）；**Cand B** = Cand A + `restrict_lost_low_conf_reacq(0.6s, 0.55)` + `low_conf_position_keep_max_cost=0.35`；**T4 ref** 为历史含隐藏 `L` 与 `priority_reacq_budget=2` 对照。

| 组别 | `n` | `K/G`（合并 ± std） | `ge160`（`/G`） | 合并均值 (std) / 合并 P95 | `rej` | `V_car` / `V_armor` | `match` / `id_rec` / `k_rec` |
|---|---:|---|---:|---|---:|---:|---|
| `hd_B_bl` | 3 | `2113/3022` (`0.6992±0.0085`) | `718` (`0.2376`) | `73.92` (`3.97`) / `304.58` | `0.1215` | `3107` / `2464` | `0.9910` / `0.7435` / `0.7220` |
| `hd_B_t4` | 3 | `2561/2948` (`0.8687±0.0095`) | `47` (`0.0159`) | `12.77` (`1.53`) / `41.02` | `0.1226` | `3017` / `2408` | `0.9920` / `0.9274` / `0.9065` |
| `hd_B_cA` | 3 | `2471/2913` (`0.8483±0.0143`) | `130` (`0.0446`) | `23.29` (`4.97`) / `85.24` | `0.1330` | `3035` / `2438` | `0.9924` / `0.8896` / `0.8829` |
| `hd_B_cB` | 3 | `2479/2922` (`0.8484±0.0249`) | `120` (`0.0411`) | `22.12` (`8.36`) / `84.59` | `0.1304` | `3038` / `2441` | `0.9921` / `0.8894` / `0.8812` |
| `hd_R_bl` | 3 | `2878/3068` (`0.9381±0.0090`) | `5` (`0.0016`) | `6.46` (`0.46`) / `34.01` | `0.1081` | `3158` / `2425` | `0.9956` / `0.9573` / `0.9551` |
| `hd_R_t4` | 3 | `2792/2985` (`0.9353±0.0060`) | `12` (`0.0040`) | `6.95` (`1.10`) / `34.01` | `0.1116` | `3108` / `2353` | `0.9936` / `0.9572` / `0.9533` |
| `hd_R_cA` | 3 | `2785/2941` (`0.9470±0.0029`) | **`0`** (`0.0000`) | `6.39` (`0.07`) / `35.36` | `0.1247` | `3105` / `2345` | `0.9952` / `0.9710` / `0.9680` |
| `hd_R_cB` | 3 | `2724/2924` (`0.9316±0.0073`) | `21` (`0.0072`) | `8.79` (`1.10`) / `36.35` | `0.1298` | `3105` / `2351` | `0.9948` / `0.9578` / `0.9549` |
| `off_B_bl` | 3 | `2915/3139` (`0.9286±0.0029`) | `0` (`0.0000`) | `3.18` (`0.10`) / `10.31` | `0.1281` | `3324` / `2823` | `0.9952` / `0.9594` / `0.9572` |
| `off_B_cA` | 3 | `2668/2896` (`0.9213±0.0057`) | `0` (`0.0000`) | `3.04` (`0.12`) / `9.06` | `0.1381` | `3115` / `2680` | `0.9958` / `0.9541` / `0.9521` |
| `off_R_bl` | 3 | `3021/3217` (`0.9391±0.0045`) | `0` (`0.0000`) | `3.00` (`0.16`) / `7.21` | `0.1064` | `3369` / `2826` | `0.9976` / `0.9673` / `0.9656` |
| `off_R_cA` | 3 | `2778/2998` (`0.9266±0.0039`) | `0` (`0.0000`) | `3.13` (`0.13`) / `6.71` | `0.1077` | `3135` / `2652` | `0.9981` / `0.9573` / `0.9559` |
| `blind_B_bl` | 1 | `868/973` (`0.8921`) | `6` (`0.0062`) | `7.37` / `20.75` | `0.1313` | `1009` / `816` | `0.9891` / `0.9435` / `0.9442` |
| `blind_B_cA` | 1 | `848/992` (`0.8548`) | `1` (`0.0010`) | `6.49` / `29.58` | `0.1143` | `1004` / `822` | `0.9950` / `0.9163` / `0.9141` |
| `blind_B_cB` | 1 | `830/965` (`0.8601`) | `3` (`0.0031`) | `7.36` / `33.97` | `0.1384` | `1012` / `827` | `0.9921` / `0.9130` / `0.9078` |
| `blind_R_bl` | 1 | `927/1024` (`0.9053`) | `0` (`0.0000`) | `4.73` / `19.44` | `0.0857` | `1000` / `780` | `0.9940` / `0.9430` / `0.9496` |
| `blind_R_cA` | 1 | `899/1008` (`0.8919`) | `5` (`0.0050`) | `6.27` / `20.19` | `0.1000` | `1006` / `796` | `0.9920` / `0.9404` / `0.9361` |
| `blind_R_cB` | 1 | `910/1011` (`0.9001`) | `8` (`0.0079`) | `8.78` / `22.20` | `0.0973` | `1009` / `800` | `0.9921` / `0.9514` / `0.9527` |
| `ho_B_bl` | 3 | `2616/2944` (`0.8886±0.0158`) | `69` (`0.0234`) | `14.34` (`7.39`) / `34.06` | `0.1238` | `2968` / `2316` | `0.9990` / `0.9259` / `0.9212` |
| `ho_B_cA` | 3 | `2675/2931` (**`0.9127±0.0070`**) | **`24`** (`0.0082`) | `7.66` (`3.08`) / `19.18` | `0.1277` | `2980` / `2361` | `0.9997` / `0.9507` / `0.9474` |
| `ho_R_bl` | 3 | `2580/3014` (`0.8560±0.0021`) | `0` (`0.0000`) | `3.31` (`0.08`) / `10.17` | `0.1030` | `2889` / `2330` | `0.9969` / `0.9204` / `0.9192` |
| `ho_R_cA` | 3 | `2557/2996` (`0.8535±0.0082`) | `2` (`0.0007`) | `3.61` (`0.22`) / `11.86` | `0.1083` | `2894` / `2339` | `0.9945` / `0.9191` / `0.9211` |

### 5.5 重点单车分解（红方 `B4` 与盲测 `R1`）

- **红方 `B4`**：
  - `hd_R_bl`：`K/G=689/762`, `ge160=5`（各次 `[1,0,4]`）；`hd_R_t4`：`682/754`, `ge160=12`（`[1,9,2]`）；**`hd_R_cA`：`695/736 (0.9443)`, `ge160=0`（`[0,0,0]`）**；`hd_R_cB`：`662/727`, `ge160=11`（`[3,4,4]`）——证实是 `L+pos_keep` 重新引入了红方 `B4` 退化。
  - `off_R_cA`：`697/754`, `ge160=0`；`blind_R_cA`：`207/249`, `ge160=0`（`blind_R_cA` 的 5 次 `ge160` 来自非 `B4` 角色）；`ho_R_cA`：`664/755`, `ge160=2`（`[2,0,0]`）。
- **蓝方 `R1` / `R4`**：
  - `hd_B_bl`：`R1=13/750 (ge160=705)` → `hd_B_cA`：`R1=540/713 (ge160=110)`（`u4_hd_B_cA_1` 残余 40 帧核查显示系 `R4` 轨迹短暂持有 `R1` 槽位约 8–9 帧）。
  - `blind_B_bl`：`R1=224/250 (ge160=6)` → `blind_B_cA`：`R1=179/245 (ge160=1)`。
  - `ho_B_bl`：`R1=612/765 (ge160=55)`, `R4=620/721 (ge160=14)` → **`ho_B_cA`：`R1=658/751 (ge160=18)`, `R4=636/727 (ge160=6)`**。
- **规则回放局限**：对 `u4_ho_{B,R}_{bl,cA}_1` 运行 3×3 链路矩阵（0/130/200 ms × 0/1/3%），并行无头 CPU Gazebo 结算帧率为 `1.34–2.00 Hz`，全部 36 组结果 `vuln_s=0, dbl_unlocks=0`。

---

## 六、U5 双端三片段实拍一致性与全量验证

### 6.1 Ultra 2025 三片段 × 三配置 × 双延迟（36/36 `PARITY OK`, `tol=0.01 cm`）

18 组 `main==sim` 与 18 组同分支 `delay=0 vs delay=25` 全部通过（`clip1500` 与 `clip3000` 强制 `--require-positive`，`clip0` 为空场对照 `positive_slots=0`）：

| 片段 / 配置 | `positive_slots` | 全部实测 | `B4` (m/h/miss) | `R1` (m/h/miss) | `R3` (m/h/miss) | `R4` (m/h/miss) |
|---|---:|---:|---|---|---|---|
| `clip0` (`off`/`cA`/`cB`) | `0` | `0` | `0/0/150` | `0/0/150` | `0/0/150` | `0/0/150` |
| `clip1500_off` | `569` | `481` | `120/17/13` | `145/0/5` | `77/65/8` | `139/6/5` |
| `clip1500_cA` / `cB` | `465` | `425` | `120/17/13` | `145/0/5` | `21/17/112` | `139/6/5` |
| `clip3000_off` | `350` | `312` | `29/33/88` | `0/0/150` | `143/0/7` | `140/5/5` |
| `clip3000_cA` / `cB` | `258` | `219` | `22/17/111` | `0/0/150` | `57/17/76` | `140/5/5` |

> `clip1500` 与 `clip3000` 均无独立 GT；`cA/cB` 对 `R3` 实测分别净少 `56` 与 `86` 帧，需人工标注后方可判断收益与误删比例。

### 6.2 双分支验证矩阵

| 检查项 | `main` | `sim/gazebo` |
|---|---|---|
| `reacquisition_probe.py --check` | 退出 `0` | 退出 `0` |
| Release CTest（`ROS2=OFF`） | `36/36` 通过 | `56/56` 通过 |
| Release CTest（`ROS2=ON`） | `36/36` 通过 | `56/56` 通过 |
| 无 ROS Conda pytest (`tests`) | `144 passed` | `323 passed, 1 skipped` |
| ROS Humble pytest (`PYTHONPATH=...`) | `144 passed` | `319 passed, 5 skipped` |
| `monocular_probe.py` | `6/6 OK` | `6/6 OK` |
| `preflight_check.py` | 比赛配置预期触发 R2 缺 sidecar 守卫；离线配置 `[Preflight OK]` | `configs/sim.yaml --allow-sim-modes` `[Preflight OK]` |
| `bash -n` | `scripts/*.sh` OK | `scripts/*.sh sim/scripts/*.sh` OK |
| 默认配置未改检查 | `configs/competition.yaml` PASS | `configs/sim.yaml` T1/U1–U3 开关全 OFF（保留历史 `legacy` 盲区） |

---

## 七、回退方案与未验证项

- **回退命令**：全部 U1–U3 增强均受独立开关控制且默认关闭；如曾在临时 overlay 中启用，只需移除 overlay 文件或将对应键置回 `false` / `0.0` 即可无损恢复至原基线行为。代码级回退可按阶段 `git revert` 对应提交，禁止使用破坏用户未跟踪文件的强制清理命令。
- **未验证项清单（不得宣称已达赛场验收）**：
  1. Ultra 2025 `clip=1500` 导出的 13 张关键帧待人工标注表（`u3_ultra1500_annotation_sheet.csv`）尚未完成人工复核；`clip=3000` 同样缺独立 GT。
  2. 目标主机 **Intel NUC（Arc 核显 + NPU）** 异构 OpenVINO 推理性能与散热稳定性尚未实测。
  3. **海康 MVS 工业相机** 实机采集、硬件曝光与时间戳链路未接入验证。
  4. **RMUC 2027 正式赛场** 实拍、现场标定留出点精度与同步车心真值尚未获取。
  5. **真实裁判通信串口链路** 尚未授权连接验证。
  6. 仅限仿真的 `neural_v1` 权重在 `cad_mat` 异车型材质上的泛化能力仍受域差限制。
