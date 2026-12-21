# RMUC 2027 单目雷达站复核交付报告（R0–R5）

本报告对应 [docs/GEMINI_MONOCULAR_RECHECK.md](GEMINI_MONOCULAR_RECHECK.md) 的 R0–R5 全流程核查与闭环交付，沿用单个仓库目录（`main` 赛场端 / `sim/gazebo` 仿真端）、配对本地提交、不整分支互合、不推送与零真实裁判接入的维护约定。所有数据均源自本机实际运行日志与离线校验，缺失实机硬件、2027 实场标定或独立车心真值的条目均显式列为“未验证”。

> **后续复核**　R4 蓝方换机位异常已定位到低分重连后长期继承旧身份，具体误检物体仍待核实。第 6.2 节已更正可见性统计。R3 以最终身份查找真值，仍含身份误差。详见[固定轨迹实测与后续验证](GEMINI_IDENTITY_RECHECK.md)。

> 操作步骤、预检、故障恢复与回退请见 [MONOCULAR_OPERATOR_SOP.md](MONOCULAR_OPERATOR_SOP.md)。

---

## 1. 双分支配对提交与单端例外

| 阶段 | `main` 提交 | `sim/gazebo` 提交 | 交付范围与主要结论 | 单端例外说明 |
|---|---|---|---|---|
| **基线** | `049b5eb` | `1f68e58` | M6 独立复核起跑点 | — |
| **R0** | `b6b3bd0` | `aeafc80` | 严格视频读取（禁回退 `test_img`，提前 EOF/空日志退出码 `3`）、`configs/offline_video_template.yaml`、加固 `compare_replay_outputs.py`（`--require-positive`）、`eval_m5_real_video.py` SHA-256 溯源、同赛季截图 `docs/images/ultra2025_operator_view.jpg` | 无 |
| **R1** | `b1721bb` | `732b85e` | 纯共享 `VideoMediaClock` 与 `sha256.hpp`、统一 `armors=armors_in_roster`、完整装甲漏斗与 `anchor_px`/`source_used`/`layer`/`observed_at`/`data_age_s` 字段、`--debug-delay-ms` | `sim/gazebo` 保留 ROS `/clock` 语义 |
| **R2** | `fff27a7` | `e5398d7` | 标定原子包（`generation_id`/`npy_sha256`/`npz_sha256`、先写载荷后提交元数据并支持回滚）、C++ `FieldProjector` 与 `preflight_check.py` 全量校验、拒收图像越界与先验地面越界 | `sim/gazebo` 保留 `shared_crown`/`shared_fused` |
| **R3** | `81cbe5b` | `2f709c5` | `eval_m2_anchors_and_geometry.py` 敏感性参数 `--box-foot-ratio-q`、`tools/eval_r3_tracker_ablation.py`（编译态 `monocular_replay_cpp`）、`tests/test_r3_ablation_and_sensitivity.py`、`main` 补齐 `runtime_undistort` 解析 | `sim/scripts/eval_r3_real_det_geometry.py`（依赖 `open3d` 与 CAD 网格）仅限仿真端 |
| **R4** | 不适用（仅仿真） | `5c83867` | 全状态阳性评分旁路不变性、同权重（`neural_v1`、`[SIM ONLY]`）红蓝各 3 次冻结与 3 次 `83.9–91.5 s` 巡逻、独立机位 `rm27_s98_hd` 与 `cad_mat` 留出、已有轨迹可判匹配数 `V_det`、3×3 规则回放矩阵 | 场景、真值、规则回放与 `neural_v1` 权重仅限仿真端 |
| **R5** | 本提交（见 `git log`） | 本提交（见 `git log`） | 纯共享 SOP、本报告、manifest 同步、两端全量测试与最终只读核验 | 纯共享文档不内嵌自身提交哈希以保证两端 blob 完全一致 |

---

## 2. 先行失败基线（Fail-First）

| 阶段 | 失败测试/复现结果 | 暴露的旧缺陷 |
|---|---|---|
| **基线复现** | `1500–1649` `main` vs `sim`：`armors` `424 vs 416`（7 帧差）、`state_diffs=2`、`valid_diffs=1`、`filtered >0.01cm = 323`（max `3.431 cm`）；`sim` vs `trace`：`active_tracks_diffs=24`、`state_diffs=4`、`filtered >0.01cm = 334`（max `3.608 cm`） | 装甲计数位置不同；非 ROS 视频用主机墙钟驱动滤波与保持 |
| **R0** | `10 failed, 7 passed` | 缺失视频静默回退 `test_image`、空日志与 6 类单字段变异未拒收、缺共享无外发模板 |
| **R1** | `1 failed`（`steady_mono != video_media_time`） | 本地视频仍写入主机单调时间而非媒体时间 |
| **R2** | `2 failed, 1 passed` | 标定缺 `generation_id`/哈希；`preflight_check.py` 放行错赛季与 `scale_x=0.0` |
| **R3** | `tests/test_r3_ablation_and_sensitivity.py` 参数化敏感性验证 | 合成框系数 `q=0.85/0.92/1.00` 分别翻转 `A2`/`A0`/`A1` 为最优，证明合成框不可用于选型 |

---

## 3. R0–R1 Ultra 2025 三片段审计、双端零差与漏斗诊断

使用 `raw/ultra2025_radar_data/ultra2025_match.mp4`（`sha256=ada5a15e31df26761d33f4fcb424ffe254315ddb70722442a019e7d00a751341`，1300×900，10.00 FPS）与配套蓝方 `ultra2025` 标定/底图/掩码，纯 CPU、关闭预热与外发，各冷启动 150 帧（**缺同步独立车心真值，严禁报告真实厘米误差**）：

### 3.1 R1 五组对照零差结果（`compare_replay_outputs.py`）

| 对照对 | 帧数 | `span_s` | 阳性槽次 (`positive_slots`) | 结论（`tol=0.01 cm`） |
|---|---:|---:|---:|---|
| `main0` vs `sim0` | 150 | `14.900` | 0 | `PARITY OK`（仅无阳性回归） |
| `main1500` vs `sim1500` | 150 | `14.900` | 569 | `PARITY OK`（`0.0 cm` 差） |
| `main3000` vs `sim3000` | 150 | `14.900` | 350 | `PARITY OK`（`0.0 cm` 差） |
| `sim1500` vs `trace`（开 `--sim-diag-dir`） | 150 | `14.900` | 569 | `PARITY OK`（`0.0 cm` 差） |
| `main1500` vs `main1500_delay25`（`--debug-delay-ms 25`） | 150 | `14.900` | 569 | `PARITY OK`（`0.0 cm` 差） |

### 3.2 装甲漏斗诊断与失败样例

| 片段 | 灰度均值 | `cars`（高/低分） | `roi_requests` | `armors_raw` | `post_topk` | `in_roster` (`armors`) | `color_committed` | `identity_voted` | `out_of_roster` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `0–149` | `14.80` | `503`（`35 / 468`） | `90` | `0` | `0` | `0` | `0` | `0` | `0` |
| `1500–1649` | `14.76` | `866`（`696 / 170`） | `841` | `424` | `424` | `416` | `389` | `416` | `8`（`B2: 8`，7 帧） |
| `3000–3149`（留出） | `14.73` | `948`（`795 / 153`） | `881` | `571` | `546` | `224` | `167` | `224` | `322`（`R2: 288, B2: 34`，全 150 帧） |

- **`0–149` 无装甲板输出根因**：三段全局灰度均值几乎相同（`14.80 / 14.76 / 14.73`），问题并非全局低曝光，而是开场片段 `93%`（`468/503`）车框为低置信度（`<0.30`）、进入确认与 ROI 请求仅 `90` 次且 `armors_raw=0`。
- **7 帧 `B2` 差异根因**：`1500–1649` 的 `7` 帧 `[1529, 1531, 1643, 1645, 1646, 1647, 1649]` 出现 `8` 个 `B2` 候选，旧 `main` 在名册过滤前累计，R1 统一为 `armors = armors_in_roster = 416`。
- **留出片段 `3000–3149`**：`571` 个原始装甲框中有 `25` 个在 `top_k` 裁剪、`322` 个在名册外（`R2: 288`, `B2: 34`），最终有效投票 `224`；同片段 `A0..A3` 吞吐 `10.71–11.69 FPS`（`1500–1649`: `10.86–13.57 FPS`；`0–149`: `22.40–23.35 FPS`），cm 误差均标为未验证。

---

## 4. R2 标定一致性与越界校验

- `python/calibration_solver.py` 原子提交顺序：先写 `.npy`/`.npz` 载荷，再写入绑定 `generation_id`、`npy_sha256`、`npz_sha256`、`map_mask_sha256` 的 `.meta.json`；中途失败自动回滚保留上一代。
- `cpp/src/projector.cpp` 与 `python/preflight_check.py` 同步拦截：错阵营、错赛季、掩码/载荷哈希不符、尺寸或裁剪缩放不符、重复去畸变（`double_undistortion`）、`competition` 缺失 sidecar。
- 越界语义：图像像素越界显式返回 `image_out_of_bounds`（不再裁剪至边缘冒充有效）；地面投影越界在查询高地掩码前直接返回 `out_of_bounds`（避免误切 `M_height_r_`）。
- 现场多区域留出点实测 cm 精度仍为**未验证**。

---

## 5. R3 开源方案对照与选型（SHARK vs PnX vs ENTERPRIZE）

### 5.1 真实检测框几何基准（仿真端，`4036` 条 OpenVINO 实检框）

通过 5 元组关联 `matchB`/`matchR` 真实检测框与独立 `GetEntityState` 真值（CAD 网格 `open3d`，`A3` 仅为像素加权而非已校准三维车心恢复）：

- **固定 `G0` 比较取点（`common_valid=4036, invalid=0`）**：
  - `A0`（SHARK `car_bottom 0.92`）：均值 `33.83 cm` / 中位 `30.29` / P95 `90.66` / `>=160=22`
  - `A1`（`car_bottom 1.00`）：`58.36` / `62.13` / `91.97` / `26`
  - `A2`（PnX `armor_bottom 1.50`，`262` 次回退 `car_bottom`）：`48.90` / `47.85` / `61.12` / `30`
  - `A3`（联合加权，`262` 次回退 `car_bottom`）：`41.50` / `38.83` / `64.60` / `27`
- **固定 `A0` 比较几何投影（`common_valid=3860`）**：
  - `G0`（双层单应性）：均值 `33.38 cm` / 中位 `30.29` / P95 `96.77` / `>=160=19`（`invalid=0`）
  - `G1`（局部坡面）：`13.11` / `4.92` / `21.95` / `128`（`invalid=0`）
  - `G2`（ENTERPRIZE 思路射线网格）：`14.15` / `4.96` / `24.57` / `148`（全集拒收 `176` 条 `steep_wall_or_obstacle`）
- **按距离分层**：近端 `<15 m`（`2047` 条）`A0+G2` 达 **`5.52 cm`**（P95 `17.81`, `>=160=0`），明显优于 `A0+G0`（`20.22 cm`）与 `A2+G0`（`44.96 cm`）；远端 `>=15 m`（`1989` 条）`A0+G2` 因台阶/墙面射线跳变出现 `148` 次 `>=160 cm`（`A0+G0` 为 `22` 次），`G1`/`G2` 暂不适合作为默认赛场投影器。

### 5.2 编译态 C++ 跟踪、滤波与盲区消融（`monocular_replay_cpp`）

- **身份序列（含 `7→1`、交叉、遮挡、重现）**：
  - `I0_baseline`：`meas=48, wrong=7, >=160=7, recov=4, mean=82.09 cm`
  - `I1_pnx_history_w5_m015_t15`：`meas=51, wrong=4, >=160=4, recov=1, mean=33.49 cm`（显著改善错号，保持默认 `0` 待更多实赛序列确认）
  - `I2_no_reset_filter_on_switch`：`meas=48, wrong=7, mean=86.49 cm`（证实换绑清零有利）
  - `I3_no_color_gate` / `I4_no_fresh_confirm`：在该序列上与 `I0` 持平
- **位置滤波（RMSE）**：`none` `5.89 / 4.95 / 5.82 cm`（静止/移动/急停）；`kalman` `3.82 / 74.91 / 59.45 cm`；`sliding_window_5` `2.87 / 72.80 / 13.42 cm`。
- **盲区（无地图点）**：`legacy` / `pnx_fixed` / `route_2027` 均安全停机（`0/15` 预测，`missing_map: 15`）。

### 5.3 默认值决议

赛场端 `configs/competition.yaml` **保持不变**：`car_bottom (0.5, 0.92)` + `G0` + `kalman` + `blind_zone.mode='legacy'` + PnX 历史平滑参数全 `0` + `allow_out_of_roster_armor_geometry=false`。

---

## 6. R4 同权重 Gazebo 长程验收（仅限仿真）

> **`[SIM ONLY]`**：主矩阵使用 `shared_2026` 车体 + 仅限仿真的 `neural_v1` 权重，绝不进入赛场 `main` 分支。全部 34 组运行均满足 `drops_bytes=0`、`gt_poll=ok`，无残留孤儿进程。

### 6.1 全状态阳性评分旁路不变性

在 `ultra1500`（150 帧）启用 `R3` 盲区配置后，关/开 `--sim-eval-topic /rm_radar_sim/eval_frame` 输出完全一致：`measured=481`、`occlusion_hold=60`、`blind_prediction=15`、`missing=644`、`recoveries=16`，`compare_replay_outputs.py --require-positive` 通过（`positive_slots=556, tol=0.01 cm`）。

### 6.2 主矩阵汇总（`rm27_s98_hd_offset`，敌方与己方分离）

| 组别（3×） | 仿真时长 (s) | 敌方 `P/G` | 敌方 `K/G` | 敌方 `K/N` | 敌方均值 (cm) | 敌方 P95 (cm) | `>=160` | 己方均值 (cm) | 最差敌方 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 蓝冻 `legacy` | 2.6–3.4 | `0.8000±0.0` | `0.8000±0.0` | `0.8000` | `29.53±0.0` | `39.46` | 0 | `14.10` | R1 |
| 蓝冻 `fused` | 4.1–4.4 | `0.8000±0.0` | `0.8000±0.0` | `0.8000` | `1.81±0.0` | `3.00` | 0 | `0.50` | R4 |
| 红冻 `legacy` | 3.4–4.6 | `0.8000±0.0` | `0.8000±0.0` | `0.8000` | `30.05±0.0` | `40.45` | 0 | `13.72` | B1 |
| 红冻 `fused` | 2.6–3.6 | `0.8000±0.0` | `0.8000±0.0` | `0.8000` | `1.75±0.0` | `3.00` | 0 | `0.00` | B4 |
| 蓝巡 `legacy` | 87.5–91.5 | `0.8863±0.0061` | `0.7446±0.0056` | `0.6583` | `57.35±0.34` | `119.21` | 73 | `27.96` | R3 |
| 蓝巡 `fused` | 87.5–88.9 | `0.9286±0.0024` | `0.9286±0.0024` | `0.8097` | `3.18±0.08` | `10.22` | 0 | `3.03` | R4 |
| 红巡 `legacy` | 83.9–86.3 | `0.9330±0.0050` | `0.7936±0.0050` | `0.7175` | `53.56±1.13` | `113.40` | 35 | `28.60` | B3 |
| 红巡 `fused` | 87.4–87.7 | `0.9403±0.0040` | `0.9391±0.0037` | `0.8391` | `3.00±0.13` | `7.25` | 0 | `2.88` | B1/B1/B4 |

- **预测态单列（敌方合计，不计入实测误差）**：蓝巡 `legacy` `hold=168 / blind=18`、蓝巡 `fused` `hold=156 / blind=0`、红巡 `legacy` `hold=89 / blind=5`、红巡 `fused` `hold=78 / blind=2`。
- **可见性勘误**　原统计从已有检测轨迹中计数，改称 `V_det`。主巡逻 12 组敌方 `V_det` 实际范围为 951–1008，`P/V_det` 为 0.9772–1.0362。实测配对可能落在该集合外，该比值不能表示可见目标召回率。原表的 `P/G`、`K/G` 和配对误差不受此更名影响。

### 6.3 独立机位与异车型留出

- **独立机位 `rm27_s98_hd`**（已修正 `--camera-profile` 须置于 `--shared-neural` 之后并校验世界生成日志）：
  - 冻结：蓝/红 `legacy` 敌方 `57.70 / 58.64 cm`（`K/G=0.6`），`fused` 敌方 `2.22 / 2.02 cm`（`K/G=0.8`）。
  - 巡逻 `fused`：红方 `75.04 s` 为 `6.96 cm`（`P95=34.79, >=160=4`, 最差 `B1`）；蓝方 `76.42 s` 飙升至 **`70.06 cm`（`P95=302.70, >=160=235`）**，其中 **`R1` 占 `234` 次（`mean=261.37 cm, K=7/253`）**，揭示 `shared_fused` 在未训练机位下的角色退化风险。
- **异车型 `cad_mat`**（因 `neural_v1` 锁定 `shared_2026`，使用仓库默认 OpenVINO 权重）：冻结蓝/红敌方 `P/G=0.4`（`33.85 / 35.38 cm`），己方 `473.51 / 473.56 cm`（`>=160=12`）；巡逻（`40` 帧，`269.7 / 259.1 s`）蓝方敌方 `P/G=0.1000`（`421.73 cm, >=160=13`），红方敌方 `P/G=0.0000`（`0` 配对）。

### 6.4 规则回放 3×3 矩阵（`delay ∈ {0, 130, 200} ms` × `loss ∈ {0%, 1%, 3%}`, `seed=42`, `tx_rate=4.8 Hz`）

全部 4 组代表性长程巡逻在全部 9 个链路点均解锁双倍易伤 **1 次（`30.000 s`）**：
- `pat_B_leg_1`（`dur=90.0 s, sched=433, att=293, stale=140`）：对手并集易伤 `85.208–86.458 s`（`drop=0/6/12`）。
- `pat_B_fus_1_60s`（`dur=87.292 s, sched=420, att=320, stale=100`）：`79.167–82.917 s`（`drop=0/6/13`）。
- `pat_R_leg_1`（`dur=85.833 s, sched=413, att=316, stale=97`）：`78.542–82.083 s`（`drop=0/2/7`）。
- `pat_R_fus_1`（`dur=87.292 s, sched=420, att=315, stale=105`）：`82.292–83.542 s`（`drop=0/4/11`）。

---

## 7. 仍未验证与待补项

1. **Intel NUC 实机（Arc 核显 + AI Boost NPU）**：当前所有回归与 R4 均在开发机 OpenVINO CPU 下完成，实机 GPU/NPU 吞吐、延迟与设备确定性待验证。
2. **2027 赛场实机标定与独立车心真值**：缺乏 2027 真实赛场机位、多层/坡沿/远近独立留出点与同步车心真值；`ultra2025` 录像亦无独立车心真值。
3. **真实工业相机与裁判硬件链路**：本轮严格禁止连接真实串口与裁判系统，未测试海康 MVS 实机掉线恢复及 `0x0305` 实发稳定性。
4. **仿真留出补充项**：独立机位 `rm27_s98_hd` 的 `legacy` 长程巡逻、`neural_v1` 跨域（非 `shared_2026` 车型）表现、以及远端 `G1`/`G2` 跳变抑制与 `R1` 异机位退化根因仍待后续迭代。
