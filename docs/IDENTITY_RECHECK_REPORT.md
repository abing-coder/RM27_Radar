# RMUC 2027 单目雷达站丢失重连与身份纠错交付报告（T0–T5）

> **T5 后续复核**　T2 胜出项只验证固定轨迹。T4/T5 的 overlay 额外启用了低分重连限制与优先查询预算。T5 的 R3 实测为 77 → 22，481 → 426 为全场实测。第 5 节组均值及 P95 为各次统计量的平均，V_car 和 V_armor 含几何近似。新增两项合成反例、实拍分解与复现步骤见[重认任务书](GEMINI_IDENTITY_RECOVERY.md)。

> 执行依据：`docs/GEMINI_IDENTITY_RECHECK.md`（T0 → T5）与 `AGENTS.md` 双分支维护约定。本仓库单目录依次维护 `main`（赛场）与 `sim/gazebo`（仿真），未使用额外 worktree、克隆、整分支互合、`git push` 或真实裁判硬件。
> 硬件前提：**单台单目工业相机 + Intel NUC（无独立显卡，CPU / Arc iGPU + NPU OpenVINO）**，无双目、激光雷达或深度相机依赖。

---

## 1. 双分支提交与默认状态

| 阶段 | `main`（赛场） | `sim/gazebo`（仿真） | 范围与结论 |
|---|---|---|---|
| 基线（Codex T0 前） | `f145663` | `c46dee3` | 共享 `docs/review/replay_identity_age.cpp` 与 `docs/review/r4_identity_age.json` |
| **T0–T1** 失败锁定与身份保护 | `39ab1f4` | `46b3577` | `VehicleTrackerOptions`、`IdentityOptions` 按标签新鲜度/挑战者释放/低分未核实撤销、`armor_roi.priority_reacq_budget` 与 `monocular_replay_cpp` YAML 读取；**全部默认关闭** |
| **T2** 单因素与双端离线消融 | `3403597` | `3332e77` | 纯共享 `tools/replay_identity_ablation.cpp`（`dual_branch=128/128 exact`）与仿真端 `sim/scripts/eval_t2_identity_ablation.py` |
| **T3** 真可见性 `V` 与身份剥离几何 | 仅仿真端无需修改 | `fd08ab2` | `sim/scripts/visibility_eval.py`、`run_sim_matrix.sh`、`analyze_sim_matrix.py` 与升级后的 `eval_r3_real_det_geometry.py` |
| **T4** 跨机位动态仿真、盲测与隔离 | 仅仿真端无需修改 | `ff14312` | 40 组新增 Gazebo + 16 组复用 R4 汇总（56 组）、`blind_crossing_2027.json`、`rm27_s98_hd_blind`、同权重异车型隔离、叠图与阳性旁路不变性 |
| **T5** 实拍双端回放与本报告 | 见本次提交 `docs(main): T5 ...` | 见本次提交 `docs(sim): T5 ...` | Ultra 2025 三片段 × 默认关/候选开 × `d0/d25` 双端 24/24 一致性通过，报告与 README 同步 |

**单端保留依据（`AGENTS.md`）**：
- `sim/gazebo` 独有：`configs/sim.yaml`、`sim/scripts/`、`sim/gazebo/`、仿真专用权重 `neural_v1`、`shared_2026`/`cad_mat` 车型与 `blind_crossing_2027.json`、`rm27_s98_hd_blind` 场景/相机配置。
- `main` 独有：`configs/competition.yaml`、`configs/demo.yaml`、实机海康 MVS 取图与比赛协议/启动策略测试（`tests/test_launch_policy.py`、`tests/test_rmuc2027_protocol.py`、`cpp/tests/test_main_contract_cpp.cpp`）。
- 赛场端默认配置 **完全保持不变**：`configs/competition.yaml` 维持 `projection.point_source='car_bottom' (0.5, 0.92)` + 双层单应性 `G0` + `kalman`、`blind_zone.enabled=false`（默认模式 `legacy`）、全部 T1 身份增强开关默认关闭、`projection.allow_out_of_roster_armor_geometry` 默认 `false`。

---

## 2. T0 失败基线与默认关闭等价性

### 2.1 基线复现
在修改任何实现之前，于 `main@f145663` 与 `sim/gazebo@c46dee3` 编译 `docs/review/replay_identity_age.cpp` 并运行 `sim/scripts/audit_identity_age.py` 复现 R4 八组固定轨迹：
- `cmp out_main.json out_sim.json && cmp out_sim.json docs/review/r4_identity_age.json`：**字节级完全一致**。

### 2.2 行为级失败锁定（Fail-First → Pass）
在修改生产代码前编写并运行了纯共享 C++（`cpp/tests/test_t0_identity_reacquisition_cpp.cpp`）与 Python（`tests/test_t0_identity_reacquisition.py`）最小失败用例：

| 用例 | 修改前失败输出（真实行为缺陷） | 退出码 | 修改后结果 |
|---|---|---:|---|
| Case A（6 组参数化：互换 R/B、1/3/4/7、检测顺序、track ID、赛场 `[0.10, 0.30)` 与仿真 `[0.08, 0.18)` 低分区间） | `[FAIL] comp_R1_normal ... (got takeover=-1, stale_holder_A_frames=20)` 等 6 项全部长期占槽饿死挑战者 | `1` | 全部通过（挑战者在规定确认窗口接管、同帧同身份唯一） |
| Case B（`wrong_label_refresh`：错号 `R4` 不得刷新 `R1` 新鲜度） | `[FAIL] wrong_label_refresh: R1 age=2.3s > timeout=2.0s must expire despite R4 at t=2.5s` | `1` | 通过（按标签独立维护 `label_last_time_s`） |
| Case C（`test_monocular_replay_cpp_loads_yaml_identity_options`：无 `config_overrides` 时读取 YAML `algorithm.identity.stale_label_timeout_s=1.0`） | `AssertionError: R1 must expire ... assert 'measured' != 'measured'` | `1` | 通过（`monocular_replay_cpp` 在应用覆盖前加载 YAML `identity`/`vehicle_tracker`） |

反向与保护用例（短遮挡恢复、无竞争连续可靠车框、间歇不可见、未调度 vs 已查为空、错色、一次错号、同帧多块装甲、空场、时钟回退、重复帧、跳帧、超时等号边界）在修改前后均保持通过。

### 2.3 T1 默认关闭架构
- 新增 `VehicleTrackerOptions`（`restrict_lost_low_conf_reacq`、`max_lost_low_reacq_seconds`、`lost_low_reacq_max_cost`、`suspicious_reacq_lost_seconds`）及 `VehicleTrack` 溯源字段；
- `IdentityTrackState` 独立维护 `label_last_time_s`（按标签最近有效图像时间，预测/保持/低分框/跳检/错号均不刷新）与 `reacq_empty_queries`；
- 新增 `IdentityOptions` 开关：`per_label_freshness`、`release_stale_on_challenger`（及 `challenger_*`）、`revoke_unverified_reacq`、`max_unverified_low_conf_frames`、`reacq_stale_evidence_s`、`filter_unconfirmable_confirmed_when_stale`；
- `pipeline.cpp` 同步接入 `armor_roi.priority_reacq_budget`（默认 `0`）与仿真重置 `reset_tracking_state()`；
- T1 提交后双端默认关闭回放继续与 `docs/review/r4_identity_age.json` 字节级一致（`main` CTest `34/34`，`sim/gazebo` CTest `54/54`）。

---

## 3. T2 单因素与双端离线身份消融

使用纯共享 `tools/replay_identity_ablation.cpp`（无 GT 输入）对 R4 八组 300 帧运行执行 16 组消融（`G=8466`），**双端结果 `dual_branch=128/128 exact`**（基线与三档超时逐字节对齐 `docs/review/r4_identity_age.json`，`unknown_conf_matches=0`）。

| 方案 | P | K (`<80cm`) | `>=160` | 均值 cm | 原大错→准/中/消/仍 | 新大错 | 正确损失 | maxWB (f/s) | patB K | patR K | hoR K | hoB_R1 K | 己方损失 | 6 项门槛 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `B0_baseline` | 7937 | 7668 | 239 | 11.955 | 0/0/0/0 | 0 | 0 | 234/71.13s | 2915 | 3021 | 999 | 7 | 0 | FAIL |
| `T_0.5` | 6853 | 6798 | 38 | 5.070 | 153/0/62/24 | 14 | 1026 | 11/3.45s | 2561 | 2695 | 809 | 159 | 536 | FAIL |
| `T_1.5` | 7230 | 7170 | 32 | 5.355 | 158/0/57/24 | 8 | 659 | 11/3.45s | 2706 | 2806 | 877 | 165 | 370 | FAIL |
| `T_3.0` | 7610 | 7542 | 39 | 5.836 | 161/0/52/26 | 13 | 290 | 11/3.45s | 2836 | 2914 | 944 | 168 | 121 | FAIL |
| `M_per_label_fresh_3s` | 7610 | 7577 | 4 | 3.951 | 172/0/63/4 | 0 | 266 | 3/0.45s | 2836 | 2914 | 944 | 179 | 121 | FAIL |
| `M_challenger_only` | 7918 | 7831 | 57 | 5.947 | 171/0/11/57 | 0 | 8 | 23/5.97s | 2915 | 3021 | 999 | 178 | 0 | FAIL |
| `M_challenger_reset` | 7918 | 7831 | 57 | 5.947 | 171/0/11/57 | 0 | 8 | 23/5.97s | 2915 | 3021 | 999 | 178 | 0 | FAIL |
| `M_revoke_unverified` | 7770 | 7620 | 124 | 8.075 | 0/0/115/124 | 0 | 51 | 4/1.40s | 2882 | 3012 | 1000 | 7 | 0 | FAIL |
| `M_filter_stale_prior` | 7703 | 7654 | 19 | 4.563 | 165/0/59/15 | 4 | 179 | 6/1.15s | 2895 | 2933 | 949 | 172 | 32 | FAIL |
| `M_pnx_history` | 7646 | 7609 | 7 | 4.032 | 177/0/57/5 | 2 | 239 | 6/1.12s | 2863 | 2926 | 936 | 184 | 93 | FAIL |
| `M_tracker_low_reacq` | 7601 | 7425 | 171 | 10.998 | 182/0/34/23 | 148 | 438 | 28/7.44s | 2758 | 2884 | 891 | 189 | 187 | FAIL |
| `M_tracker_baseline` | 7601 | 7425 | 171 | 10.998 | 182/0/34/23 | 148 | 438 | 28/7.44s | 2758 | 2884 | 891 | 189 | 189 | FAIL |
| `COMBO_challenger_revoke_reset` | 7856 | 7797 | 33 | 4.985 | 177/0/29/33 | 0 | 51 | 4/1.24s | 2882 | 3012 | 1000 | 184 | 0 | FAIL |
| `COMBO_tracker_full` | 7644 | 7540 | 99 | 7.164 | 178/0/38/23 | 76 | 319 | 8/3.08s | 2793 | 2919 | 934 | 185 | 164 | FAIL |
| `M_revoke_lowconf_only` | 7822 | 7668 | 124 | 8.166 | 0/0/115/124 | 0 | 0 | 4/1.40s | 2915 | 3021 | 999 | 7 | 0 | FAIL |
| **`COMBO_challenger_revoke_lowonly`** | **7894** | **7831** | **33** | **5.100** | **171/0/35/33** | **0** | **8** | **4/1.24s** | **2915** | **3021** | **999** | **178** | **0** | **PASS** |

- **门槛**：敌方 `K>=7668`、`>=160<=39`、`patB>=2915`、`patR>=3021`、`hoR>=999`、`hoB_R1>=168`。
- **关键因果**：一刀切超时（`T_0.5/1.5/3.0`）与 `M_per_label_fresh_3s` 大量误伤主机位/己方健康目标；`M_revoke_unverified`（`suspicious_reacq_lost_seconds=0.8`）误标高置信度遮挡恢复损失 `patB -33`、`patR -9`；改为仅限制低置信度未核实重连（`suspicious_reacq_lost_seconds=0.0`）并结合 `per_label_freshness + release_stale_on_challenger + revoke_unverified_reacq + reset_filter_on_track_switch` 后，**全部 6 项门槛通过**且 `new_bad=0`、己方零损失。
- T4 运行期 overlay 参数（仓库默认值仍关闭）：
  - `algorithm.identity`: `per_label_freshness=true`, `release_stale_on_challenger=true`, `revoke_unverified_reacq=true`, `reset_filter_on_track_switch=true`
  - `algorithm.vehicle_tracker`: `restrict_lost_low_conf_reacq=true`, `max_lost_low_reacq_seconds=0.6`, `lost_low_reacq_max_cost=0.55`, `suspicious_reacq_lost_seconds=0.0`
  - `algorithm.armor_roi`: `priority_reacq_budget=2`

---

## 4. T3 无检测依赖真可见性 `V` 与身份剥离几何（仅仿真端）

- `sim/scripts/visibility_eval.py` 基于 `open3d_cad_mesh+aabb` 与姿态真值独立生成 `V_car`/`V_armor`；删光全部检测后 `V` 不变且召回归零，所有比值严格落在 `[0, 1]`（零分母返回 `null`）。
- R4 8 组敌方重算：`primary_B_fused` `V_car=3324`（匹配 `0.9952`、正确身份 `0.9594`、`k_rec=0.9572`）；`primary_R_fused` `V_car=3369`（匹配 `0.9976`、正确身份 `0.9673`、`k_rec=0.9656`）；`holdout_R_fused` `V_car=1099`（匹配 `0.9955`、正确身份 `0.9554`、`k_rec=0.9493`）；`holdout_B_fused` `V_car=1088`（**车框匹配 `0.9926`，正确身份跌至 `0.7574`、`k_rec=0.7342`**，定量证明主损耗来自身份错绑而非车框漏检）。
- `sim/scripts/eval_r3_real_det_geometry.py` 分离端到端（`final_target`）与独立 3D IoU 匹配实体（`independent_geometry_entity`）：

| 口径 | `common_valid` | `G0` 均值 / P95 / `>=160` | `G1` 均值 / P95 / `>=160` | `G2` 均值 / P95 / `>=160` (拒收) | `G2_fallback_G0` 全集均值 / P95 / `>=160` (回退) |
|---|---:|---:|---:|---:|---:|
| `end_to_end_final_target`（`n=8182`） | `7522` | `32.35 / 100.39 / 37` | `10.85 / 26.80 / 163` | `19.13 / 35.80 / 296` (`inv=660`) | `26.89 / 182.15 / 530` (`fb=660`) |
| `independent_geometry_entity`（`n=9314`） | `8757` | `32.07 / 92.09 / 4` | `12.27 / 27.63 / 263` | `20.53 / 111.24 / 424` (`inv=557`) | `21.30 / 74.46 / 424` (`fb=557`) |

- 按距离/区域拆分（`independent_geometry_entity`，`A0` 取点）：
  - 近端 `<15 m`（`n=4652`）：`G0` `20.43 cm (ge160=0)`、`G1` `5.20 cm (ge160=0)`、`G2` `inv=10`；
  - 远端 `>=15 m`（`n=4662`）：`G0` `43.86 cm (ge160=4)`、`G1` **`26.29 cm (ge160=393)`**、`G2` **`inv=547`**；
  - 地面层（`n=4681`）：`G0` `23.49 cm (ge160=1)`、`G1` `24.30 cm (ge160=393)`、`G2` `inv=547`；
  - 高地层（`n=4633`）：`G0` `40.92 cm (ge160=3)`、`G1` `7.13 cm (ge160=0)`、`G2` `inv=10`；
  - `wall_or_step_edge` 在此批样本中计数为 `0`。
  - 全部 `G1`/`G2` 的大误差（`393/424`）集中于远端地面层墙面/陡坡遮挡或漏命中，维持赛场默认 `car_bottom (0.5, 0.92) + G0`。

---

## 5. T4 跨机位动态 Gazebo 验收、盲测与异车型隔离（仅仿真端）

- **声明**：主矩阵与盲测均使用 `shared_2026` 车体与仿真专用 `neural_v1` 权重（严禁部署至 `main`）。全量 **56 组**（40 组 T4 新增 + 14 组复用 R4 `rm27_s98_hd_offset`/`rm27_s98_hd` 基线 + 2 组复用 R4 `cad_mat` 默认权重运行），全部 **`drops_bytes=0`、`gt_poll_non_ok=0`**；`shared_2026` ≥280 帧巡逻 `effective_fps=3.07–3.98 Hz`、`RSS≈402–423 MB`。
- **阳性评分旁路不变性**（`ultra1500` 150 帧，同时开启 `blind_zone` 与 T2 候选 overlay）：关/开 `--sim-eval-topic /rm_radar_sim/eval_frame` 通过 `compare_replay_outputs.py --require-positive --float-tol-cm 0.01`（`150` 帧完全匹配，`positive_slots=470`）。

### 5.1 跨机位 3× 重复主矩阵（敌方汇总，Open3D 真 `V_car`）

| 组别（`n=3`） | 时长 (s) | 敌方 `K/G` | `>=160` | 均值 / P95 (cm) | `id_rec` / `k_rec` | 己方 `ge160` |
|---|---:|---:|---:|---:|---:|---:|
| **`bl_hd_B_fus`（基线）** | 76.4–85.8 | `2113/3022` | **718** | `73.97 / 308.14` | `0.7435 / 0.7220` | 0 |
| **`cand_hd_B_fus`（候选）** | 80.8–84.0 | `2561/2948` | **47** | **`12.77 / 51.16`** | **`0.9274 / 0.9065`** | 0 |
| `bl_hd_B_leg` / `cand_hd_B_leg` | 81.7–90.9 | `2018/2898` → `2051/2898` | `12` → `8` | `53.22` → `52.10` | `0.9131` → `0.9053` | 0 / 0 |
| `bl_hd_R_fus` / `cand_hd_R_fus` | 75.0–89.4 | `2878/3068` → `2792/2985` | `5` → `12` | `6.44` → `6.97` | `0.9573` → `0.9572` | 0 / 0 |
| `bl_hd_R_leg` / `cand_hd_R_leg` | 83.1–88.3 | `2028/2974` → `2150/3029` | `179` → `85` | `74.08` → `59.57` | `0.8873` → `0.9137` | 0 / 0 |
| `bl_off_B_fus` / `cand_off_B_fus` | 83.9–89.1 | `2915/3139` → `2707/2921` | `0` → `0` | `3.18` → `2.98` | `0.9594` → `0.9601` | 0 / 0 |
| `bl_off_B_leg` / `cand_off_B_leg` | 86.4–91.5 | `2370/3183` → `2234/2885` | `73` → `45` | `57.35` → `54.53` | `0.8871` → `0.9135` | 0 / 0 |
| `bl_off_R_fus` / `cand_off_R_fus` | 83.4–87.7 | `3021/3217` → `2867/3017` | `0` → `0` | `3.00` → `3.19` | `0.9673` → `0.9669` | 0 / 0 |
| `bl_off_R_leg` / `cand_off_R_leg` | 83.9–88.5 | `2583/3255` → `2469/3003` | `35` → `31` | `53.56` → `52.15` | `0.9424` → `0.9540` | 0 / 0 |

*逐次 `R1`（`rm27_s98_hd` 蓝巡 `fused`）*：基线 3 次为 `K=7/253 (ge160=234)`、`4/246 (231)`、`2/251 (240)`（均值 `261.37–265.77 cm`）；候选 3 次为 **`K=189/246 (12)`、`182/246 (12)`、`179/245 (18)`**（均值 `20.73–30.12 cm`）。*副作用与反例*：`cand_hd_R_fus` 敌方 `ge160` 由 `5` 升至 `12`（`mean: 6.44 → 6.97 cm`）。R4 基线单次 `300` 帧、T4 新增单次 `280` 帧，跨帧数以比率比较。

### 5.2 未调参盲测、控变量隔离、规则回放与叠图
- **未调参盲测**（`sim/scripts/blind_crossing_2027.json` + `rm27_s98_hd_blind` 横偏 `±0.35 m` / 偏航 `±2°`，单次 `280` 帧；注 `generate_sim_assets.py` 在 `--scene-file` 下日志固定打印 `scene='rules_2027_8car'`，已核对 `eval.gt.jsonl` 实际起点不同于 `match_2027`）：
  - `blind_B`: `K=868/973 ge160=6 mean=7.37 id_rec=0.9435`（`R1 K=224/250 ge160=6`） → 候选 `K=854/981` **`ge160=0`** **`mean=4.87`** `id_rec=0.9325`（`R1 K=198/246 ge160=0`；如实记录 `R1 K` 减少 `26` 帧、清除全部 `6` 次大错）。
  - `blind_R`: `K=927/1024 ge160=0 mean=4.73 id_rec=0.9430` → 候选 `K=940/1033` **`ge160=0`** **`mean=4.58`** `id_rec=0.9464`。
- **同权重异车型控变量隔离**（同用仓库默认 OpenVINO 权重、`40` 帧）：`iso_cad_def_{B,R}` `match=0.3725/0.2192`、`id_rec=0.0065/0.0000`（`K=1/140, 0/141`）；`iso_sh26_def_{B,R}` `match=0.4422/0.3067`、`id_rec=0.0068/0.0000`（`K=1/144, 0/132`，`eff_fps=0.19 Hz`）。证实默认权重在两款车体上均因域差严重失效（`cad_mat` 匹配率低 `0.07–0.09`）；`neural_v1` 绑定 `shared_2026`，其在 `cad_mat` 上的缺口保留。
- **3×3 规则回放**（`delay ∈ {0, 130, 200} ms × loss ∈ {0, 1%, 3%}`, `seed=42`）：`bl_hd_B_fus_2`、`cand_hd_B_fus_1`、`pat_B_fus_1_60s`、`cand_off_B_fus_1` 及 4 组盲测全部解锁双倍易伤 `1` 次（`30.0 s`），对手并集易伤时长 `73.125–82.917 s`（丢包 `0–13` 次）。
- **叠图核查**：`compare_seq_{025,040,120}.png`（`bl_hd_B_fus_2` vs `cand_hd_B_fus_1`，独立运行时间戳差 `0.07–0.84 s`）直观确认基线 `T6 R1` 长期卡在能量机关底座而真 `R1` 被标为 `unmatched_col`，候选在 `seq=40` 恢复至 `1.8 cm`（基线 `230.8 cm`），在 `seq=120` 维持 `occlusion_hold` 而非误测（基线 `247.7 cm`）。

---

## 6. T5 Ultra 2025 双端回放一致性（无独立 GT）

在 `main` 与 `sim/gazebo` 分别编译临时 Release `radar_vision_cpp`（`RADAR_ENABLE_ROS2=OFF`），对 `raw/ultra2025_radar_data/ultra2025_match.mp4` 起点 `0`、`1500`、`3000` 各 150 帧（匹配 `ultra2025` 标定与地图、CPU、零外发）运行默认关（`off`）与 T2 候选开（`cand`）× `--debug-delay-ms` `0/25` 共 24 组对比（`1500`/`3000` 强制 `--require-positive`，`0` 为空场对照）：

- **全部 24/24 对比 `PARITY OK`**（`tol=0.01 cm`；`sim d0 vs d25` 6 组、`main d0 vs d25` 6 组、`main vs sim d0/d25` 12 组全部零差异）：
  - `clip=0`（空场对照，`off/cand`）：`positive_slots=0`，`meas=0, hold=0, blind=0, miss=1200, rec=0`。
  - `clip=1500 off`：`positive_slots=569`，`meas=481, hold=88, blind=0, miss=631, rec=16`，`active_ids={'B4': 137, 'R1': 145, 'R3': 142, 'R4': 145}`。
  - `clip=1500 cand`：`positive_slots=470`，`meas=426, hold=44, blind=0, miss=730, rec=5`，`active_ids={'B4': 137, 'R1': 145, 'R3': 43, 'R4': 145}`。
  - `clip=3000 off`：`positive_slots=350`，`meas=312, hold=38, blind=0, miss=850, rec=5`，`active_ids={'B4': 62, 'R3': 143, 'R4': 145}`。
  - `clip=3000 cand`：`positive_slots=349`，`meas=308, hold=41, blind=0, miss=851, rec=7`，`active_ids={'B4': 61, 'R3': 143, 'R4': 145}`。

> **重要实证提示**：由于 `ultra2025_match.mp4` **没有独立车心真值**，严禁据此推断真实赛场厘米精度。更重要的是，`clip=1500` 开启候选策略后 **`R3` 活跃帧由 `142` 降至 `43`（`meas: 481 → 426`）**——在取得真实 2027 赛场带真值录像人工核验这 99 帧属于有效保持还是陈旧误绑之前，**不应将赛场默认值切换为开启**。

---

## 7. 回退方案、未验证项与同步状态

- **配置级即时回退**（默认即关闭）：在运行 YAML 中移除 T2 overlay 键或将 `per_label_freshness`、`release_stale_on_challenger`、`revoke_unverified_reacq`、`reset_filter_on_track_switch`、`restrict_lost_low_conf_reacq` 设为 `false`，`armor_roi.priority_reacq_budget` 设为 `0`。
- **代码级回退**：
  - `main`：`git revert 3403597 39ab1f4`（如需连本报告一并回退先 revert T5 提交）；
  - `sim/gazebo`：`git revert ff14312 fd08ab2 3332e77 46b3577`（同样先 revert T5 提交）。
- **明确未验证项**：
  1. 目标赛场 Intel NUC（Arc iGPU + NPU）实机推理吞吐与端到端延迟；
  2. 海康 MVS 工业相机（`DA7873943`）实采曝光、畸变与帧时间戳链路；
  3. RMUC 2027 真实赛场标定、独立车心真值与 `G0/G1/G2` 实场误差；
  4. 真实裁判系统串口/无线电链路与 `0x0121` / `0x020E` / `0x0305` 实机联调；
  5. `neural_v1` 仿真权重在 `cad_mat` 异车型上的表现（权重与 `shared_2026` 绑定）；
  6. Ultra 2025 `clip=1500` 中候选策略减少的 99 帧 `R3` 的真伪属性（缺独立 GT / 逐帧人工标定）。
- **同步状态**：全部通用算法、配置解析、离线回放、消融工具、失败/保护测试、清单及本报告已在 `main` 与 `sim/gazebo` 完成配对同步，无待同步通用项。
