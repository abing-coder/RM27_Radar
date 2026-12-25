# 精简高真实度仿真与单目身份恢复报告

本报告记录 `docs/GEMINI_MONOCULAR_REACQUISITION.md` 第零步至第四步在单目录双分支（`main` 与 `sim/gazebo`）上的实测结果、基线对照、默认开关、回退方法与未验证项。

## 1. 基线与提交记录

- 起始基线：`main@1c4be71`，`sim/gazebo@d3fcbae`。
- 第零步（只保留高真实度仿真并统一启动入口）：
  - `sim/gazebo@71a4c21`：`86` 个文件，`+1272 / -5935`（净 `-4663`）；剔除 `tests/`、`cpp/tests/` 和 `*.md` 的运行代码 `+648 / -5320`（净 `-4672`）。
  - `main@b398464`：`4` 个文件，`+329 / -52`（仅同步启动器禁用仿真页、共享清单、共享测试及根 README）。
  - 删除旧简易仿真资产与脚本（`sim_dotmatrix`、`arrays_sim_{blue,red}.npy`、旧 SDF/world、`run_stage3_regression.py`、`run_stage4_ablation.py` 等），保留 `convert_cad_robots.py`（`convert_shared_robot.py` 依赖）。
  - `sim/gazebo` 干净目录生成校验 + `gz sdf -k` 11/11 通过；`match_2027` 0.02 m 地形审计 `all_passed=True`（8 车出生 0.00 mm、8 条路线 100.00%、`mask_layer_mismatch=0`；`R3` 在双层边缘存在 149/669 个 `mask_proj_mismatch_samples`，属既有双层 H0 边界局限）。
- 第三步（默认关闭的冲突门控与入票统计）：
  - `sim/gazebo@edc79a4`：`13` 个文件，`+936 / -20`（含 `configs/sim_identity_reacq_guard.yaml`、共享 CTest 与配置/白名单 pytest）。
  - `main`：同一轮同步纯共享文件与混合文件最小改动（见最终交付提交号）。

## 2. 改动前基线复现（第 1–2 步）

### 2.1 合成探针（`docs/review/reacquisition_probe.cpp`，`c++ 11.4.0`）

`main@b398464` 与 `sim/gazebo@71a4c21` 输出逐字节一致，三种旧配置均退出码 `1`：

| 场景 | `default` | `ca_h1` | `positive_gap` (0.8s) |
| --- | --- | --- | --- |
| `weak_without_plate` | R1=12 FAIL | R1=0 PASS | R1=0 PASS |
| `strong_changed_plate` | R1=9 FAIL | R1=9 FAIL | R4=9 PASS |
| `strong_changed_twice_lost` | R1=9 FAIL | R1=9 FAIL | R4=9 PASS |
| `strong_delayed_same_plate` | R1=12 PASS | R1=12 PASS | R1=9 FAIL |
| `strong_same_plate` | R1=12 PASS | R1=12 PASS | R1=12 PASS |
| `brief_gap` | R1=12 PASS | R1=12 PASS | R1=12 PASS |

### 2.2 2675 帧固定轨迹配对基线（`~/.cache/rm27-reacq-aee4f728.tar.gz`，敌方 `G=8450`）

| 策略 | P | K (<80cm) | `>=160cm` | 相对 `ca_h1` 丢失 / 新增 K | 己方 K |
| --- | ---: | ---: | ---: | ---: | ---: |
| `default` | 7813 | 7729 | 82 | 55 / 0 | 8820 |
| `ca_h1` | 7798 | 7784 | 12 | 0 / 0 | 8820 |
| `positive_gap` | 7777 | 7777 | 0 | 35 / 28 | 8811 |

根因核查：`blue2` 轨迹 10、`blue3` 轨迹 8、`blue` 轨迹 8 在丢车重现后前 2 帧收到未提交 `R4`，随后持续收到已提交 `R4`；`ca_h1` 不暂停旧号导致全部 12 个 `>=160 cm` 错报，而 `positive_gap` 在无冲突的同车重现时也按时长撤销，造成 35 个敌方 K 与 9 个己方 K 丢失。

## 3. 最小改动候选与离线门禁（第 3 步）

- **默认保持不变**：两端默认 `algorithm.identity.reacq_conflict_guard: false`、`algorithm.vehicle_tracker.suspicious_reacq_lost_seconds: 0.8`。
- **实现要点**（无 GT 输入、无按编号/坐标特例、开启/关闭诊断输出一致）：
  - `IdentityManager::add_evidence` 返回 `AddEvidenceResult{accepted, reject_reason}`，枚举原因 `nonfinite_conf`、`not_in_roster`、`uncommitted_color`、`revoked_boundary`；`FrameDiagnostics` 保留 `armors_identity_voted` 语义并新增 `armors_identity_accepted` 与 `armors_identity_rejected`。
  - `reacq_conflict_guard: true` 时，仅在当前已确认标签非本帧新鲜且超过 `reacq_stale_evidence_s` 时生效：同号未提交不暂停；异号高分未提交（`conf >= min_confidence`）仅单帧暂停且不计票/不撤销；异号已提交首帧暂停、在 `last_cur_frame` 与 `revoked_at_frame` 之后累计 `>= max(2, confirm_hits_)` 个独立帧时撤销旧号并在无邻车可测占槽时立即切换（触发 `reset_filter_on_track_switch`）。
  - `IdentityManager::was_conflict_paused(tid)` 在诊断关闭时同样生效，供 `pipeline.cpp` 绕过 `refresh_interval` 跳检。
  - `tools/replay_identity_ablation.cpp` 增加严格键名白名单（未知字段非零退出），绑定 `reacq_conflict_guard`，并按真实 `color_committed` 传入全部名册内装甲。
  - `IdentityAssignDebug` 与仿真 `diag_frames.jsonl` 新增 `last_confirmed_label_evidence_frame`、`last_confirmed_label_age_s`、`last_reacq_gap_s`、`reacq_unverified`、`conflict_paused`。
- **改动前失败基线**：`tests/test_reacq_conflict_config.py` 3/3 失败（缺少 `reacq_conflict_guard` 成员；旧回放驱动对未知键退出码 `0`）。
- **改动后合成验证**（`test_reacq_conflict_guard_cpp`）：
  - `--mode guard`：全部通过（6 场景 `post_first_usable_stale_err` 均为 `0`，`first_correct_off` 分别为 `0 / 3 / 6 / 0 / 0 / 0`；另有单帧错读恢复、同帧多板去重、空查询跟进、邻车可测占槽保护、名册外/NaN/诊断开关一致、时钟回退与重置、`B3->B7`/`R4->R1`/`B1->B4` 换轨滤波重置）。
  - `--mode ca_h1`：仍精确在 `strong_changed_plate`、`strong_changed_twice_lost` 失败（`old=9, post_first_usable_stale_err=7, first_correct_off=-1`）。
- **2675 帧固定轨迹配对门禁**：

| 策略 | G | P | K | `>=160` | 相对 `ca_h1` 丢失 / 新增 K | 己方 K |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `default` | 8450 | 7813 | 7729 | 82 | 55 / 0 | 8820 |
| `ca_h1` | 8450 | 7798 | 7784 | 12 | 0 / 0 | 8820 |
| `positive_gap` | 8450 | 7777 | 7777 | 0 | 35 / 28 | 8811 |
| `extra`（`reacq_conflict_guard`） | 8450 | 7803 | 7803 | **0** | **9 / 28** | **8820** |

逐组明细（`extra` 相对 `ca_h1`）：
- `blue`：R1 丢 1（帧 466 未提交 R4 0.592），R7 丢 1（帧 318 未提交 R3 0.559），R4 增 7（329–331、335–338），己方 K=1852。
- `blue2`：R1 `>=160` 2→0（丢 0），R4 增 7（331–337），己方 K=1461。
- `blue3`：R1 `>=160` 7→0（丢 0），R4 增 7（334–340），己方 K=1267。
- `guard`：与 `ca_h1` 完全一致（`>=160=0`，丢 0，增 0，己方 K=1518）。
- `trialB`：R1 `>=160` 3→0（丢 1，帧 148 未提交 R4 0.628），R7 丢 2（帧 74/316 未提交 R3 0.551/0.656），R4 增 7（331–337），己方 K=1370。
- `trialR`：B1 丢 1（帧 183 未提交 B4 0.585），B7 丢 3（帧 360–362 未提交 B3 0.747/0.590/0.688），己方 K=1352。

## 4. 在线 Gazebo 交错矩阵与验证机位（第 4 步）

环境：`ROS2=ON` Release，`red_plate_probe.py --check` 退出码 `0`（`frame 4 B4=9.444 cm`，`frame 40 B4=4.389 cm`，`frame 40 B7=2.622 cm`），`--frames 535`（实测覆盖仿真时间 6.1–61.4 s，完整覆盖 39–50 s 窗口），无崩溃、无残留进程。`rm27_s98_hd_offset` 已在历史调试中看过，仅作验证集，不宣称盲测。

### 4.1 原始在线 `eval.jsonl` 汇总（16 组）

| 组别 | 敌方 `G/N` | 敌方 `P/G`（各次） | 敌方 `K/G`（汇总） | `>=160`（各次 / 合计） | 己方 `K/G` | `hold` / `miss` |
| --- | --- | --- | ---: | --- | ---: | --- |
| `hd_B_def` | 76.78–80.94% | 90.51 / 90.99 / 95.41% | 89.22% | 149 / 7 / 0（156） | 97.63% | 220 / 216 |
| `hd_B_cand` | 79.21–82.48% | 90.26 / 90.74 / 91.03% | 90.63% | **0 / 0 / 0（0）** | 97.56% | 212 / 177 |
| `hd_R_def` | 81.54–93.55% | 95.50 / 95.85 / 95.93% | 95.75% | 0 / 0 / 0（0） | 99.33% | 78 / 258 |
| `hd_R_cand` | 76.82–77.85% | 93.22 / 93.50 / 94.53% | 93.74% | **0 / 0 / 0（0）** | 99.32% | 96 / 267 |
| `off_B_def` | 82.85% | 91.94% | 91.93% | 0 | 98.82% | 68 / 96 |
| `off_B_cand` | 79.35% | 90.99% | 90.99% | 0 | 98.03% | 74 / 101 |
| `off_R_def` | 87.15% | 93.89% | 93.89% | 0 | 98.83% | 29 / 98 |
| `off_R_cand` | 81.59% | 91.81% | 91.81% | 0 | 99.14% | 38 / 113 |

注：`hd_b1_def` 均值/P95/最长连续 `>=160 cm` 为 `29.39 cm / 248.39 cm / 4.4 s`，`hd_b1_cand` 为 `5.27 cm / 31.40 cm / 0.0 s`。独立运行间红方 `P/G` 表观下降约 1.3–2.7 pp 主要受 `discrete_jump_unproved` 导致有效真值分母 `G/N` 波动影响（如 `hd_r1_def` 与 `hd_r1_cand` 的 `B1` 实际缺失帧均为 57）。

### 4.2 16 组同输入配对回放对照（`identity_only`）

| 运行 | G | `default` (P/K/`>=160`) | `ca_h1` (P/K/`>=160`) | `cand` (P/K/`>=160`) | `cand-def` K | `cand-ca` P | 己方 ΔK |
| --- | ---: | --- | --- | --- | ---: | ---: | ---: |
| `hd_b1_def` | 1698 | 1620 / 1471 / 149 | 1571 / 1571 / 0 | 1568 / 1568 / 0 | +97 | -3 | 0 |
| `hd_b1_cand` | 1728 | 1629 / 1421 / 208 | 1571 / 1571 / 0 | 1568 / 1568 / 0 | +147 | -3 | 0 |
| `hd_b2_def` | 1643 | 1487 / 1479 / 7 | 1487 / 1479 / 7 | 1484 / 1484 / 0 | +5 | -3 | 0 |
| `hd_b2_cand` | 1765 | 1598 / 1589 / 7 | 1598 / 1589 / 7 | 1593 / 1591 / 0 | +2 | -5 | 0 |
| `hd_b3_def` | 1732 | 1576 / 1576 / 0 | 1576 / 1576 / 0 | 1579 / 1579 / 0 | +3 | +3 | 0 |
| `hd_b3_cand` | 1695 | 1543 / 1536 / 7 | 1543 / 1536 / 7 | 1543 / 1543 / 0 | +7 | 0 | 0 |
| `hd_r1_def` | 1785 | 1711 / 1711 / 0 | 1711 / 1711 / 0 | 1708 / 1708 / 0 | -3 | -3 | 0 |
| `hd_r1_cand` | 1644 | 1558 / 1558 / 0 | 1558 / 1558 / 0 | 1554 / 1554 / 0 | -4 | -4 | 0 |
| `hd_r2_def` | 1745 | 1674 / 1674 / 0 | 1674 / 1674 / 0 | 1668 / 1668 / 0 | -6 | -6 | 0 |
| `hd_r2_cand` | 1666 | 1554 / 1554 / 0 | 1554 / 1554 / 0 | 1553 / 1553 / 0 | -1 | -1 | 0 |
| `hd_r3_def` | 2002 | 1912 / 1912 / 0 | 1912 / 1912 / 0 | 1908 / 1908 / 0 | -4 | -4 | 0 |
| `hd_r3_cand` | 1646 | 1543 / 1543 / 0 | 1543 / 1543 / 0 | 1539 / 1539 / 0 | -4 | -4 | 0 |
| `off_b_def` | 1773 | 1630 / 1630 / 0 | 1630 / 1630 / 0 | 1627 / 1627 / 0 | -3 | -3 | -4 |
| `off_b_cand` | 1698 | 1549 / 1549 / 0 | 1549 / 1549 / 0 | 1545 / 1545 / 0 | -4 | -4 | -3 |
| `off_r_def` | 1865 | 1751 / 1751 / 0 | 1751 / 1751 / 0 | 1737 / 1737 / 0 | -14 | -14 | -1 |
| `off_r_cand` | 1746 | 1614 / 1614 / 0 | 1614 / 1614 / 0 | 1603 / 1603 / 0 | -11 | -11 | 0 |

关键发现：
- 标准机位蓝方 6 条轨迹合计（`G=10261`）：`default ge160=378`，`ca_h1 ge160=21`，`cand ge160=0`（相对 `default` 净增 `+261 K`，相对 `ca_h1` 净增 `+10 K`，己方 0 损失）。
- 标准机位红方 6 条轨迹合计（`G=10488`）：相对 `default`/`ca_h1` 仅少 22 帧（`-0.21 pp`，低于 0.5 pp 上限），0 新增严重误差，己方 0 损失。
- 验证机位 `off_r_def` 少 14 帧（`-0.75 pp`）、`off_r_cand` 少 11 帧（`-0.63 pp`）：核查 `off_r_def` 发现其中 10 帧（帧 84–93）是低置信已提交 `('B3', 0.246, True)` 连续累加超过 `min_confidence_=0.55` 触发撤销 `B7`，直到帧 100 读到 `('B7', 0.861, True)` 才恢复。后续可评估为冲突撤销增加单帧最低置信度门限；本轮维持默认关闭。

## 5. Ultra 2025 双分支一致性与同分支策略差异

使用配套 `raw/ultra2025_radar_data/calibration/{blue.npy,map_blue.jpg,map_mask.ultra2025.png,map.jpg}`、`CPU`、`serial`、`--offline-deterministic`、各 150 帧（1500/3000 启用 `--require-measured`）：

- **跨分支一致性（`main` vs `sim/gazebo`）**：6 组全部 `PARITY OK`（`tol=0.01 cm`）：
  - `default`：`sf=0`（0/0）、`sf=1500`（`positive=569, measured=481`）、`sf=3000`（`positive=350, measured=312`）。
  - `cand`：`sf=0`（0/0）、`sf=1500`（`positive=465, measured=425`）、`sf=3000`（`positive=258, measured=218`）。
- **同分支差异（`default` vs `cand`，无人工真值，不宣称真实精度提升）**：
  - `sf=0`：`diff_slots=0`（空场）。
  - `sf=1500`：`meas 481 -> 425`，`hold 88 -> 40`，`miss 631 -> 735`，`diff_slots=118`（`voted=416, accepted=389, rej:uncommitted_color=27`）。
  - `sf=3000`：`meas 312 -> 218`，`hold 38 -> 40`，`miss 850 -> 942`，`diff_slots=152`（`voted=224, accepted=167, rej:uncommitted_color=57`）。

## 6. 构建、测试与回退

- `sim/gazebo`：`ROS2=OFF` CTest 61/61、`ROS2=ON` CTest 61/61、pytest `403 passed, 1 skipped`（跳过 `tests/test_stage_e0.py:150`，未设置 `RM27_STAGE_S2_LOG_DIR`）。
- `main`：`ROS2=OFF` CTest 41/41、`ROS2=ON` CTest 41/41、pytest `202 passed, 18 skipped`（均为 `tests/test_high_fidelity_sim_only.py` 中仿真端专用检查）。
- **回退方式**：仿真不传 `--identity-overlay-yaml configs/sim_identity_reacq_guard.yaml` 即回退默认；手动修改配置时恢复实验前的完整配置，包括旧保护项和重连间隔。

## 7. 待现场核验项

- Intel Core Ultra 5 225H NUC 实机 GPU/NPU 推理与帧龄表现（开发机数据不外推）。
- 正式比赛工业相机曝光、场地现场标定与实际点阵装甲板识别率。
- Ultra 2025 片段人工身份真值标注，以及后续对冲突撤销单帧置信度门限的独立消融。
- 真实裁判通信链路（本轮未接入）。

## 8. 单独验证冲突门控和低分误撤

独立复核基于 `main@0b2134e`、`sim/gazebo@32bd67a`。上表的 cand 是完整配置组合。`ca_h1` 也会打开四项身份保护，并把 `suspicious_reacq_lost_seconds` 从 0.8 调成 0。仅将 `reacq_conflict_guard` 设回 false 会保留这些改动。完整回退请移除整份 overlay，或恢复实验前的配置。

### Ultra 2025 录像

按第 5 节固定输入，复核原两组配置的跨分支输出，另在两端各运行两组单独开关对照。每段 150 帧，以下为实测槽位数，四种配置在相同输入下均通过两端一致性检查。

| 录像起始帧 | 默认 | 默认只加冲突门控 | ca_h1 | ca_h1 加冲突门控 |
| --- | ---: | ---: | ---: | ---: |
| 1500 | 481 | 481 | 425 | 425 |
| 3000 | 312 | 311 | 219 | 218 |

两个片段合计，默认到 ca_h1 净少 149 个实测槽位，叠加冲突门控后再少 1 个。1500 段的 ca_h1 与完整组合逐帧一致。3000 段的首处分歧在片段内 `frame_idx=94`，B4 从实测变为遮挡保持，后续位置也有差异。不能用数量差推断正确率。无独立标注时，保留默认关闭。

### 固定轨迹单因素复核

在仓库外临时编译一组对照，仅限制冲突候选资格。收到已提交且实际入票的当前帧异号证据时，要求该标签本帧至少有一票的置信度达到现有 `min_confidence_`，才允许该标签进入冲突暂停或撤销判断。普通投票、历史不同帧计数、未提交证据处理和检测阈值均沿用原实现。本实验只约束当前帧，未要求历史每帧都过线。

对前六组和第 4 节十六组分别核对原模式的在线实测分配，再比较相同输入的 `identity_only` 回放。共 11235 帧，按未滤波坐标与同帧有效真值计算。K 为误差小于 80 cm 的槽位数。

| 轨迹组 | 敌方 G | 原组合 K | 本帧限制 K | 两者 ≥160 cm | 己方 K 变化 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 早期六组 | 8450 | 7803 | 7803 | 0 / 0 | 0 |
| 标准蓝六组 | 10261 | 9333 | 9333 | 0 / 0 | 0 |
| 标准红六组 | 10488 | 9930 | 9930 | 0 / 0 | 0 |
| 偏移蓝两组 | 3471 | 3172 | 3172 | 0 / 0 | 0 |
| 偏移红两组 | 3611 | 3340 | 3361 | 0 / 0 | 0 |

相对原组合，偏移红 `off_r_def` 新增 11 个 K，`off_r_cand` 新增 10 个 K，全体未丢失原有敌方 K。对照 ca_h1 仍分别少 3 和 1 个实测。偏移组已用于发现问题，须另做独立验证。此处只验证固定输入，尚未验证闭环请求反馈和真实赛场效果，未改动运行代码。
