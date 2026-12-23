# RM27 单目雷达站身份换绑、仿真时效与盲审复核报告（H0–H5）

本文记录按 [GEMINI_HANDOFF_AND_TIMING.md](GEMINI_HANDOFF_AND_TIMING.md) 在单仓库双分支（`main` 赛场 / `sim/gazebo` 仿真）上完成的 H0–H5 修复、排查、实验数据、权衡与未验证项。本轮输入来自离线单目视频与 Gazebo。开发机为 i9-14900HX，H4 的 36 组日志均显示车体与装甲模型使用 OpenVINO CPU。Native GL 用于 Gazebo 渲染。NUC 与工业相机实测待现场完成。本轮未修改 `0.5 s` 最大帧龄、未伪造时间戳、未放宽真值条件、未连接真实裁判链路、未将模型输出写入人工标注表，也未将 `R2` 放回 2027 赛季发布名册。

---

## 1. 配对提交账本（H0–H3）

| 阶段 | `main` | `sim/gazebo` | 说明 |
|---|---|---|---|
| Codex H0 基线 | `da4c868` | `370f3bf` | 新增 `identity_handoff_probe.cpp`、`audit_u4_recovery.py`、`u4_recovery_controls.json` 与 H0–H5 任务书 |
| H0 前置失败测试 | `491c06a` | `43a845f` | 纯共享 `cpp/tests/test_h0_identity_handoff_cpp.cpp` 接入 CTest（`enabled` / `default_off`） |
| H1 换绑与滤波隔离修复 | `0f446f5` | `54f3b38` | `filter_track_id` 分离、匈牙利后延迟撤销、无投影抢槽防护、滤波/显示/盲区状态重置 |
| H2 仿真逐跳时效排查与修复 | —（仅仿真） | `7bad90c` | 逐跳 sim/wall 计时、`--sim-diag-no-jpg`、修复 `gzserver` ROS 参数顺序、`PARALLEL=1`、`RM27_GZ_CLOCK_RATE=100.0`、可选 `RM27_HEADLESS_NATIVE_GL=1` |
| H3 盲审包工具与名册外矛盾防护 | `8ff44e0` | `6aaefbb` | 新增 `tools/export_blind_review_pack.py` 与默认关闭的多帧同阵营名册外矛盾撤销开关 |

注：H5 交付提交（报告、清单与 README 同步）哈希见当轮交付说明，不在报告内自引用。赛场端 `configs/competition.yaml` 与仿真端 `configs/sim.yaml` 全部新增强开关默认维持关闭。

---

## 2. H0–H1：身份换绑与滤波状态残留修复

### 2.1 修复前失败基线（双端一致）

- `docs/review/identity_handoff_probe.cpp` 退出码 `1`：
  - `dx=80 cm, proj=1, reset=1`：换轨首帧 `filtered_raw_delta_cm=64.2325 cm`（`warm_before_update=1`）。
  - `dx=300 cm, proj=1, reset=1`：换轨首帧 `filtered_raw_delta_cm=240.872 cm`（`warm_before_update=1`）。
  - `dx=800 cm, proj=1, reset=1`：更新前仍为 `warm_before_update=1`（被 `WorldKalman` 的 `500 cm` 距离重置掩盖）。
  - `dx=80 cm, proj=0, reset=1`：无有效投影的挑战者挤掉可实测旧车主，得到 `assigned=2, measured=0`。
- `cpp/tests/test_h0_identity_handoff_cpp.cpp --mode enabled` 出现 **19 处失败**；`--mode default_off` 退出码 `0`。
- `docs/review/reacquisition_probe.py --check` 维持退出码 `0`（撤销复活与单票抢槽防护未退化）。
- `sim/scripts/audit_u4_recovery.py` 使用修复前未改动二进制复算结果与 `docs/review/u4_recovery_controls.json` 逐字节一致。

### 2.2 根因与修复要点

1. `IdentitySlot` 新增 `filter_track_id`，记录实际拥有 `world_filter` / 显示缓存 / 盲区缓存的轨迹编号；`revoke_label` 仅清除粘性 `slot.track_id`，不清除 `filter_track_id`，从而在后续换轨时仍能准确识别 `switched_track`。
2. `Step 2`（`release_stale_on_challenger`）新增投影有效性门控（`challenger_no_projection`），防止无有效投影的新轨迹挤掉仍可实测的旧持有者，并对非挑战场景的无投影抢槽同样保护。
3. 将 `revoke_label` 延迟至匈牙利 1-to-1 分配确认“有有效投影的挑战者实际赢下该角色”之后执行，并对待挑战旧持有者使用 `suppress_holder_bonuses`（保留 `+0.65 < unmatched_cost=1.4` 惩罚），确保跨类别竞争时旧持有者不会被提前误撤。
4. 换轨确认后在挑战者首次有效更新前调用 `world_filter.reset_keep_config()` 并清空 `last_measured_time`、`last_display_xy`、`guess_*`、`blind_last_progress` 与 `blind_cache`（保留滤波器类型与窗口参数配置）；同实体短遮挡重认不误清。
5. `tools/replay_identity_ablation.cpp` 同步输出 `filtered_xy` 与 `handoff_events` 以支持原始/滤波双套坐标回放对比。

### 2.3 修复后验证结果

- 双端 `identity_handoff_probe` **5/5 PASS**：
  - `dx=80/300/800, proj=1, reset=1`：`assigned=2, measured=1, warm_before_update=0, filtered_raw_delta_cm=0`。
  - `dx=80, proj=0, reset=1`：`assigned=1, measured=1, warm_before_update=1, filtered_raw_delta_cm=0`。
  - `dx=80, proj=1, reset=0`（对照）：`assigned=2, measured=1, warm_before_update=1, filtered_raw_delta_cm=64.2325`。
- 双端 `reacquisition_probe.py --check` 退出码 `0`。
- 双端 `docs/review/replay_identity_age.cpp` 与 `docs/review/r4_identity_age.json` **32/32 SHA-256 逐字节一致**（默认关闭路径零漂移）。
- CTest：H3 扩充用例后 `sim/gazebo` **58/58**、`main` **38/38** 全部通过。

---

## 3. H2：Gazebo 仿真发送延迟根因排查与真实修复（仅 `sim/gazebo`）

### 3.1 逐跳观测与根因

在 `blind_holdout_u4_2027.json`（`rm27_s98_hd_blind`, side `B`, `fused`, `drops=0`）上分别记录仿真时钟跳变与墙钟耗时（严格分域、互不相减），并保持 `0.5 s` 最大帧龄与 `measured_sim_clock` 作为主口径：

| 配置 | 帧数 | 过期帧（率） | `/clock` Hz | `img→avail` sim 中位(P95) ms | `img→rx` / `rx→ps` / `ps→av` ms | `d_img` ms | 墙钟 `inf` / `diag` ms | `TX` / 调度 | `vuln_s` | 墙钟总时长 s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `u4_ho_B_bl_1`（历史双实例 SW GL + 10Hz + JPG） | 280 | 228 (81.43%) | 未采集 | 540.0 (635.0) | 未采集 | 520.0 | 56.92 / 未采集 | 4 / 709 | 0.0 | — |
| `T_dual_base`（`parallel=2`, SW GL, 10Hz, JPG） | 150 | 24 (16.00%) | 9.94 | 455.0 (540.5) | 400.0 / 0.0 / 0.0 | 450.0 | 44.48 / 47.08 | 42 / 322 | 0.0 | 87.14 |
| `T_dual_peer`（并行对端 side `R`） | 150 | 42 (28.00%) | 10.23 | 475.0 (562.75) | 425.0 / 0.0 / 0.0 | 465.0 | 48.43 / 47.28 | 29 / 336 | 0.0 | 84.22 |
| `T_single_sw`（`parallel=1`, SW GL, 10Hz, JPG） | 150 | 2 (1.33%) | 10.43 | 257.5 (327.75) | 237.5 / 0.0 / 0.0 | 280.0 | 21.20 / 30.38 | 172 / 205 | 38.333 | 57.74 |
| `T_single_nojpg`（+ `--sim-diag-no-jpg`） | 150 | 1 (0.67%) | 10.23 | 245.0 (320.0) | 220.0 / 0.0 / 0.0 | 275.0 | 21.37 / 0.53 | 165 / 193 | 36.250 | 50.64 |
| `T_single_nojpg_clk100`（+ `publish_rate=100`） | 150 | 1 (0.67%) | 103.55 | 285.0 (320.0) | 260.0 / 0.0 / 20.0 | 260.0 | 20.84 / 0.54 | 142 / 179 | 33.542 | 47.77 |
| `T_single_gpu_nojpg_clk100`（+ `RM27_HEADLESS_NATIVE_GL=1`） | 150 | **0 (0.00%)** | 99.83 | **55.0 (65.0)** | 40.0 / 0.0 / 20.0 | **100.0** | **15.67 / 0.33** | **71 / 71** | 10.625 | **27.28** |
| `T_diag_slowrtf`（仅诊断 RTF=0.5，非验收） | 150 | 0 (0.00%) | 49.81 | 150.0 (170.0) | 135.0 / 0.0 / 10.0 | 135.0 | 21.01 / 0.50 | 100 / 100 | 16.875 | 56.61 |

根因汇总：

1. **双实例并行 CPU 软渲染（`llvmpipe` + `xvfb-run`）竞争**：在 `3200×2000` 高分相机下，`img→rx` 高达 `400–425 ms`，OpenVINO CPU 推理也被拖慢至 `44.5–56.9 ms`；仅改为单实例即降至 `257.5 ms`（`1.33%` 过期，`TX=172/205`）。
2. **无头矩阵仍逐帧编码全尺寸 JPEG**：`keep_jpg=0` 时仍执行 `cv::imwrite`，耗时 `30.38–47.08 ms`（超过推理本身）；新增 `--sim-diag-no-jpg` 后降至 `0.33–0.54 ms`（下降约 `57×`）。
3. **`/clock` 默认 10 Hz 量化**：`rx_sim` 与 `avail_sim` 被量化到 `100 ms` 桶；修正 `scripts/sim_radar.sh` 将 `$WORLD_FILE` 置于 `--ros-args --params-file ... --` 之前，使 `libgazebo_ros_init.so` 的 `publish_rate=100.0` 真实生效（实测 `99.83–104.55 Hz`）。
4. **Native GL（D3D12）渲染核验**：`RM27_HEADLESS_NATIVE_GL=1` 下 60 帧快照核验非黑且画质正常（`mean=72.64, std=70.79`），150 帧检出总量与 SW GL 接近，未证明逐帧等价（`cars=1345` vs `1385`，`armors=1112` vs `1091`，`measured=1130` vs `1141`），`img→avail` 降至 **`55.0 ms`（P95 `65.0 ms`）** 并恢复完整 `10 Hz` 相机频率。`T_diag_slowrtf` 仅作诊断列，证实软渲染耗时随 RTF 近似线性变化，未作为默认运行配置。
5. **`gt_unknown_rate` 上升原因说明**：`/clock` 提至 `100 Hz` 后 `gt_unknown_rate` 由 `0.1025` 升至 `0.1983–0.2258`，排查 `eval.gt.jsonl` 证实 `dt_med=20.0 ms, p95=25.0 ms` 不变且 `gt_gap_too_large=0`；非 `ok` 槽位全部为 `discrete_jump_unproved`——细粒度 `10 ms` 时钟更诚实地暴露了相机帧落在相邻 `20 ms` 离散巡逻位姿跳变之间的情况。
6. **已采纳默认设置**：`sim/scripts/run_sim_matrix.sh` 默认 `PARALLEL=1`、`RM27_GZ_CLOCK_RATE=100.0`、非 `keep_jpg=1` 时自动加 `--sim-diag-no-jpg`；`scripts/sim_radar.sh` 中 `RM27_HEADLESS_NATIVE_GL` 默认 `0`（保护无 GPU/显示环境的 CI），在具备 `/dev/dxg` 或 `/dev/dri` 的 WSL2/GPU 机器上按需显式开启 `=1`。`0.5 s` 最大帧龄与 `frame_source.cpp` 的 `KeepLast(1) best_effort` 均未放宽或改动。

---

## 4. H3：Ultra 2025 盲审包与可选名册外矛盾防护

### 4.1 盲审标注包导出（未伪造人工真值）

新增纯共享工具 `tools/export_blind_review_pack.py`，在 `clip1500`（`1500–1649`）与 `clip3000`（`3000–3149`）上导出：

- `orig_seq_NNN.jpg`（原图）与严格匿名的 `blind_seq_NNN.jpg`（仅绘制车框与 `T<id>`，隐藏所有类别、颜色、角色与置信度）。
- `crop_seq_NNN_tid_M.jpg`、`crop_armor_seq_NNN_tid_M.jpg` 与匿名 `summary_strip_tid_M.jpg` 联系条。
- `track_trajectories.json`（校验 `anonymous_only=true`，无任何 `R*/B*` 标签）。
- `annotation_clip{1500,3000}.csv`：`identity_legible`、`color_legible`、`occluded`、`unjudgeable`、`human_gt_role`、`reviewer_notes` **6 列全部留空**，等待人工独立审核。
- 分离的 `diagnostics_clip{1500,3000}.csv`（汇总 `off` / `challenge` / `cA_H1` 三配置轨迹证据链）。

关键证据链摘要（`clip1500`: 13 关键帧 / 75 行 / 8 轨；`clip3000`: 15 关键帧 / 86 行 / 11 轨）：

- `clip1500`：`T4` 仅在 `seq=8` 有已提交 `R3`（`0.637`），`seq=33/34/39/48/116` 无装甲检出，`seq=118/120/121` 仅低分未提交 `R3`（`0.382–0.418`）。`off` 与 `challenge` 保持 `R3=77/65/8`，`cA_H1` 撤销至 `21/17/112`。
- `clip3000`：`T1` 持续检出已提交同阵营名册外 `R2;R2`（`0.843–0.922`，画面可见顶部黄色矿块形态，但人工真值列严格留空）；`T6` 在 `seq=34` 出现 `R3`（`0.956`）。`off` 持续将 `T1` 输出为 `R3`（`143/0/7`），`challenge` 与 `cA_H1` 在 `seq=35` 切换至 `T6`（`57/17/76`）。

### 4.2 多帧同阵营名册外矛盾防护（默认关闭）

- `IdentityOptions` / `RadarConfig` 新增（默认全关闭/保底）：
  - `revoke_on_out_of_roster_conflict = false`
  - `out_of_roster_conflict_min_frames = 5`
  - `out_of_roster_holder_stale_s = 1.5`
- 仅在持有者无当帧新鲜名册内票、距上次名册内票时长 `>= out_of_roster_holder_stale_s`、且自上次名册内票（或撤销边界）后累计 `>= min_frames` 个**不同帧**的已提交同阵营名册外检测时，才以 `reject_reason = "out_of_roster_conflict"` 撤销持有者；单帧抖动、健康新鲜持有者与异阵营名册外检测均不触发，且**绝不**将 `R2` 写入分数表、槽位或发布输出。
- `cpp/tests/test_h0_identity_handoff_cpp.cpp` 新增 4 组覆盖用例（单帧不撤、新鲜持有者不撤、重复帧去重后第 5 帧撤销且零 `R2` 发布、异阵营与默认关闭不撤）。

---

## 5. H4：同帧对照、36 组在线动态 Gazebo 与三片段双端一致性

### 5.1 固定轨迹双端字节一致对照（`main` vs `sim/gazebo`）

- 修复前未改动 `ablate_pre_sim` 复跑 `audit_u4_recovery.py` 与 `docs/review/u4_recovery_controls.json` 逐字节一致（`U4_PRE_BASELINE_BYTE_EXACT_OK`）。
- R4 8 组 × 4 配置 **32/32 双端逐字节一致**；U4 26 组原生 × 4 配置 **104/104 双端逐字节一致**。下表同时报告原始 `track_xy` 与滤波 `filtered_xy`（`K < 80 cm` / `>=160 cm` / 均值 cm）：

| 数据集 | 组（`n`, `G`） | `off` RAW / FILT | `challenge` RAW / FILT | `cA_H1` RAW / FILT | `cA_H1` `ho/rst` |
|---|---|---|---|---|---|
| R4 8 组 | `r4_B` (`3, 6364`) | `P=6110, >=160=0, 3.08` / `0, 22.28` | 同 `off` | `P=6025, >=160=0, 2.98` / `0, 21.46` | `46 / 46` |
| R4 8 组 | `r4_R` (`3, 6388`) | `P=6152, >=160=0, 2.89` / `0, 22.06` | 同 `off` | `P=6119, >=160=0, 2.83` / `0, 20.74` | `61 / 61` |
| R4 8 组 | `r4_ho_B` (`1, 2072`) | `P=2012, >=160=235, 35.57` / `234, 52.00` | `P=1983, >=160=37, 10.36` / `38, 29.97` | `P=1954, >=160=1, 4.75` / `0, 22.84` | `19 / 19` |
| R4 8 组 | `r4_ho_R` (`1, 2134`) | `P=2052, >=160=4, 4.50` / `5, 24.10` | 同 `off` | `P=2050, >=160=4, 4.46` / `4, 23.46` | `12 / 12` |
| U4 26 组 | `hd_B_cA` (`3, 5769`) | `P=5415, >=160=234, 26.91` / `221, 50.52` | `P=5433, >=160=171, 17.87` / `158, 41.45` | `P=5292, >=160=92, 8.95` / `79, 30.29` | `183 / 177` |
| U4 26 组 | `hd_R_cA` (`3, 5836`) | `P=5649, >=160=0, 4.31` / `0, 28.75` | 同 `off` | `P=5529, >=160=0, 4.09` / `0, 26.39` | `159 / 159` |
| U4 26 组 | `ho_B_bl` (`3, 5953`) | `P=5623, >=160=69, 8.48` / `71, 24.38` | `P=5634, >=160=37, 5.81` / `39, 21.88` | `P=5431, >=160=2, 3.76` / `2, 17.72` | `185 / 185` |
| U4 26 组 | `ho_B_cA` (`3, 5928`) | `P=5637, >=160=54, 7.11` / `55, 24.07` | `P=5642, >=160=38, 5.85` / `39, 22.88` | `P=5459, >=160=10, 4.17` / `10, 19.96` | `138 / 137` |
| U4 26 组 | `blind_B_cA` (`1, 1996`) | `P=1815, >=160=15, 6.93` / `15, 24.02` | `P=1815, >=160=14, 6.71` / `15, 23.89` | `P=1754, >=160=0, 4.47` / `0, 19.60` | `69 / 69` |

`cA_H1_oor` 在全部 8 组 R4 与 26 组 U4 仿真录制上与 `cA_H1` 完全一致（零误撤）。注：滤波均值约 `17–30 cm` 高于原始均值约 `3–9 cm` 属既有 `WorldKalman` 运动滞后，与身份换绑独立；`cA_H1` 因 `revoke_unverified_reacq` 略微降低 `P` 覆盖量（如 `hd_B_cA`: `5415→5292`），而 `challenge` 仅释放被挑战旧槽，维持或略升 `P`（`5415→5433`）。

### 5.2 36 组配对在线动态 Gazebo 矩阵（`frames=650`, `10 Hz` Native GL, `drops=0`）

全部 36 组均 `DONE_OK=36`、`drops_bytes=0`、`gt_poll_non_ok=0`、`sim_span_s ∈ [65.215, 66.140] s`、`effective_fps ∈ [9.813, 9.952] Hz`、后端为 `open3d_cad_mesh+aabb` 与 `mount_3d_raycast`，且全部己方（ally）`>=160 cm` 均为 **`0`**：

- **时效汇总（36 组）**：`img→avail` 中位数 `[55.0, 65.0] ms`（P95 `[65.0, 90.0] ms`），`img→rx` `[35.0, 45.0] ms`，`rx→ps` `0.0 ms`，`ps→avail` `20.0 ms`，`d_img` `100.0 ms`，`clkHz` `[99.77, 104.55] Hz`，过期帧 `[0, 3]/650`，`drop_rx_seq max=1`，`tx_attempt_rate ∈ [0.9811, 1.0]`，零延迟/零丢包下 **36/36** 全部解锁双倍易伤 1 次。

| 组（`n=3` 合并） | `off` 敌方 `K/G` (`>=160`, `pmean`, `pp95`, `id_rec`) | `cA_H1` 敌方 `K/G` (`>=160`, `pmean`, `pp95`, `id_rec`) | 关键单车（`>=160`） |
|---|---|---|---|
| `rm27_s98_hd` 蓝 | `5235/6231 (0.8402)`, `458`, `29.08`, `248.36`, `0.8890` | **`5494/6189 (0.8877)`, `10`, `8.00`, `34.78`, `0.9528`** | `R1: 458 → 10` |
| `rm27_s98_hd` 红 | `6043/6464 (0.9349)`, `49`, `7.61`, `34.82`, `0.9720` | `5901/6309 (0.9353)`, **`59`**, `8.28`, `35.36`, `0.9676` | `B4: 49 → 54`, `B1: 0 → 5`（轻微退化） |
| `rm27_s98_hd_offset` 蓝 | `5654/6156 (0.9185)`, `6`, `3.37`, `9.06`, `0.9581` | **`5777/6223 (0.9283)`, `0`, `3.06`, `9.06`, `0.9649`** | `R1: 6 → 0` |
| `rm27_s98_hd_offset` 红 | `5879/6296 (0.9338)`, `0`, `2.86`, `6.32`, `0.9671` | `5738/6091 (0.9420)`, **`4`**, `3.00`, `6.32`, `0.9688` | `B4: 0 → 0`, `B1: 0 → 4`（轻微退化） |
| `blind_holdout_u4_2027` 蓝 | `5535/6231 (0.8883)`, `166`, `12.36`, `28.78`, `0.9230` | **`5578/6156 (0.9061)`, `83`, `8.34`, `13.34`, `0.9445`** | `R1: 63 → 0`, `R4: 103 → 83` |
| `blind_holdout_u4_2027` 红 | `5173/5964 (0.8674)`, `0`, `3.27`, `8.00`, `0.9394` | `5262/6159 (0.8544)`, `0`, `3.34`, `8.25`, `0.9344` | `B4: 0 → 0`（`K/G` 微降） |

**3×3 链路矩阵（`availability_mode=measured_sim_clock`, `delay={0,130,200} ms` × `loss={0,1%,3%}`, `seed=42` 与 `seed=7`）**：

- `seed=7`：所选 10 组代表运行共 **90/90** 全部解锁双倍易伤 1 次（`30.0 s`）。
- `seed=42`：`h4_hd_B_off_1` `8/9`（`0 ms / 3%` 丢包下 `vuln=59.583 s, dbl=0`），`h4_hd_B_cA_1` `9/9`（`60.8–62.1 s, tx=302–312`）；`h4_hd_R_off_1` `8/9`、`h4_hd_R_cA_1` `9/9`；`h4_off_B_off_1` `7/9`、`h4_off_B_cA_1` `8/9`；`h4_ho_B_{off,cA}_1` 与 `h4_ho_R_{off,cA}_1` 均为 `9/9`。

### 5.3 Ultra 2025 三片段双端一致性（`ROS2=OFF` Release，**20/20 PASS**）

用 `tools/compare_replay_outputs.py` 复核每对 150 帧，坐标容差为 0.01 cm。修正原表字段混用。下表的实测数要求 `state=measured`、`valid=true` 且 `position_cm` 为有限二维坐标。非缺失数是比较器原有的 `positive_slots`，还含遮挡保持与盲区预测。两列均按逐帧目标槽位累计，不能当作识别正确数。

| 片段 | 配置 | 配对数 | 每次实测 | 每次非缺失 | R3 实测 / 保持 / 缺失 |
|---|---|---:|---:|---:|---|
| 0 | off、challenge、cA_H1 | 6 | 0 | 0 | 0 / 0 / 150 |
| 1500 | off、challenge | 4 | 481 | 569 | 77 / 65 / 8 |
| 1500 | cA_H1、cA_H1_oor | 3 | 425 | 465 | 21 / 17 / 112 |
| 3000 | off | 2 | 312 | 350 | 143 / 0 / 7 |
| 3000 | challenge | 2 | 226 | 281 | 57 / 17 / 76 |
| 3000 | cA_H1 | 2 | 219 | 258 | 57 / 17 / 76 |
| 3000 | cA_H1_oor | 1 | 211 | 258 | 49 / 25 / 76 |

每套配置测 0 和 25 ms 处理延迟，`cA_H1_oor` 仅测 0 ms。空场 6 对只验证一致性。其余 14 对追加 `--require-measured` 均通过。片段 3000 开启名册外冲突防护后，非缺失数仍为 258，其中 8 个槽位从实测变为保持。该片段需要独立标注才能判断收益。

### 5.4 H5 交付后独立复算

从 `h4_manifest_36.json` 对应的 36 份 `eval.jsonl` 读取 23,400 帧。逐帧只取对方四个槽位，N 是总槽位数，G 要求 `gt_status=ok`，P 在 G 上再要求 `state=measured`。对 P 计算 `dist(vis_xy, gt_xy)`，K 只计小于 80 cm 的配对。均值按所有配对加权，每个配置合并 18 次运行。数据来自不同场次，不能当成同帧消融。

| 配置 | N | G | P | K/G | K/N | 平均误差 | ≥160 cm |
|---|---:|---:|---:|---:|---:|---:|---:|
| off | 46,800 | 37,342 | 34,355 | 89.76% | 71.62% | 9.88 cm | 679 |
| cA_H1 | 46,800 | 37,127 | 34,042 | 90.90% | 72.12% | 5.70 cm | 156 |

约两成槽位缺少合格真值。K/N 表示全部预期槽位中已证实小于 80 cm 的比例。缺真值的槽位无法判断对错。两组均值只描述有真值配对的输出。红方退化见 5.2。

逐组检查运行日志、完成标记和空的 `eval.drops.jsonl`，图像至结果可用的仿真时间中位数为 55–65 ms。用 `rule_replay_2027.replay_stage_b_jsonl` 读取各组 `eval.jsonl` 与 `eval.gt.jsonl`，使用 `measured_sim_clock`、4.8 Hz、帧龄上限 0.5 s、零附加延迟、零丢包、seed 42。共 11,348 个调度时刻，11,265 次发送尝试，83 次过期，每组解锁 1 次。该结果只覆盖离线规则回放，未发送至真实裁判系统。

---

## 6. 收益、权衡、回退与未验证项

- **已验证收益**：换轨滤波残留归零（`64.23/240.87 cm → 0.00 cm`），无投影挑战者不再抢槽；仿真时效从 `540–605 ms` / `81%+` 过期压至 `55–65 ms` / `0–0.46%` 过期并恢复 `98.1–100%` 发送尝试与规则回放中的双倍易伤解锁；蓝方 `rm27_s98_hd` 敌方 `>=160 cm` 下降 `97.8%`（`458→10`），未见盲测蓝方 `R1` 清零（`63→0`）。
- **已观察权衡 / 退化**：红方 `rm27_s98_hd` `ge160` 略增 `49→59`（`B4: 49→54`, `B1: 0→5`），`offset` 红方 `B1: 0→4`，`blind_holdout` 红方 `K/G` 微降 `0.8674→0.8544`；固定轨迹上 `cA_H1` 相比 `challenge` 略有覆盖损失。因此**赛场与仿真默认配置继续保持全关闭**。
- **回退方案**：所有新增身份/防护开关默认为 `false`；删除或置空 overlay YAML 即可瞬时回退到基线路径。如需回退代码，赛场端回退至 `0f446f5`（仅含 H1）或 `da4c868`（H0 基线），仿真端回退至 `54f3b38` / `370f3bf`。
- **尚未验证（必须由实场/人工完成）**：
  1. `annotation_clip1500.csv` 与 `annotation_clip3000.csv` 的人工独立盲审标注及基于人工 GT 的最终 `cA_H1` / `challenge` / `oor` 选型。
  2. 目标赛场 **Intel NUC**（Arc 核显 + NPU）异构 OpenVINO 编译耗时与长程热稳态。
  3. **海康威视 MVS** 工业相机实机取流、曝光、触发延迟与时间戳精度。
  4. **RMUC 2027 现场实拍标定**、实车点阵装甲识别与带同步车心真值的赛场厘米误差验收。
  5. **真实裁判系统通信链路**与现场无线丢包/延迟特性。
