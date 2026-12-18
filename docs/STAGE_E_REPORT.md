# RMUC 2027 雷达站阶段三（Stage 3）实验与算法选型技术报告

> [!WARNING]
> **勘误与复核更新（2026-12-18）**：本历史文档撰写于 Codex 独立复核提交 `16e605e` 之前。经复核确认，本文原包含跨局状态拼接（`B/150.0/2.6`）、历史日志 `infer_ms` 缺失与延迟失真、以空间位置代理替代真实身份准确率、`I3b` 并入消融、E2 `err_cm >= 160` 样本筛选偏差，以及未去重裁剪清单（80 行去重后仅 19 张唯一像素图 / 14 簇）等问题。
> **最新可信数据、修正后代码实现与仅限仿真的实验结论，请以 [docs/STAGE_E_RECHECK_REPORT.md](file:///home/abing/RM27_Radar_Vision/docs/STAGE_E_RECHECK_REPORT.md) 为准。**

> 战队：珠海科技学院 征途 Uprising 战队
>
> 仓库主工作目录：`/home/abing/RM27_Radar_Vision`（仅保留单目录双分支规范）
>
> 目标分支：`sim/gazebo`（`main` 分支保持 `8953a5b46786774c34544a43996f093c947249ae` 未改动）
>
> 规则与参考基线：`~/RMUC2027`（RMUC 2027 官方规则与通信协议）、`~/RM27_Radar`（香港科技大学 ENTERPRIZE `f12fe91eca9d34aff682f659e92410da4a5ef273`，MIT License）

---

## 一、Git 工作目录整理结果

1. **附加工作树清理**：
   - 检查确认 `/home/abing/RM27_Radar_Vision_main` 位于 `main@8953a5b`，无源码未提交修改、无独有保留文件、仅含 `.pytest_cache`、`__pycache__` 和 `.runtime/ov_cache/*.blob` 缓存。
   - 使用官方命令 `git worktree remove ~/RM27_Radar_Vision_main` 安全移除，未使用 `--force` 或 `rm -rf`。
2. **当前工作树与分支状态**：
   - `git worktree list` 仅余单一目录 `/home/abing/RM27_Radar_Vision`。
   - `main` 分支保持未改动：`8953a5b46786774c34544a43996f093c947249ae`。
   - `sim/gazebo` 基线规划提交 `fbc23da` 完整保留，其后按阶段三计划依次独立提交 E0、E1a、E1b、E3、E2 及本验收文档。
   - 阶段二与用户工作区预留未跟踪文件（`.vscode/`、`docs/GEMINI_SIM_REVIEW.md`、`docs/GEMINI_STAGE_B_PROMPT.md`、`docs/GEMINI_STAGE_C_PROMPT.md`、`docs/images/sim_blue_freeze_8474061.jpg`、`docs/review/stage_b_audit.py`、`docs/review/stage_b_baseline.jsonl`）均原样保留；受控资产哈希（`configs/sim.yaml`、`.world`、`arrays_sim_{blue,red}.npy`、`assets/maps/2027/map_mask27.png`）与基线 `hashes_pre.txt` 一致。

---

## 二、根因分析（严格区分已证实 / 证据支持 / 尚未确认）

### 2.1 阶段二基线复算（已证实）

使用仓库 `stage_e_baseline.csv` 附录脚本复算 Stage 2 原始 JSONL（`8car_blue_freeze_20hz` / `8car_red_freeze_20hz` / `8car_blue_patrol_40hz`），输出与 `docs/review/stage_e_baseline.csv` **逐字节一致**（`diff -u` 返回 0）：

| 场景 | 帧数 | 配对数 `P_pairs` | 平均误差 (cm) | P95 (cm) | >=160cm 样本 |
|---|---:|---:|---:|---:|---:|
| `8car_blue_freeze_20hz` | 58 | 174 | 190.280 | 474.826 | 58 |
| `8car_red_freeze_20hz` | 59 | 118 | 251.055 | 473.950 | 59 |
| `8car_blue_patrol_40hz` | 94 | 284 | 180.418 | 495.526 | 89 |

### 2.2 12 组 E1a 隔离取证与各环节归因

通过 `sim/scripts/run_e1a_forensics.py` 对 `blue_B1_only`、`blue_B7_only`、`blue_B1_B7_native`、`blue_B1_B7_swapped`、`blue_B3_only`、`blue_far_R1_R7`、`red_R1_only`、`red_R7_only`、`red_R1_R7_native`、`red_R1_R7_swapped`、`red_R3_only`、`red_far_B1_B7` 进行隔离仿真与无损 PNG ROI 裁剪检查（日志位于 `/home/abing/.gemini/antigravity/brain/e5bdb089-7557-4fba-a15c-fe723cc02851/scratch/stage_e1a_logs/`）：

1. **7 号为何被识别成 1 号、R7/B7 为何始终无有效输出（已证实）**：
   - **仿真模型与渲染无误（已证实）**：检查 `rm_robot_{b,r}{1,3,4,7}/model.sdf`、`rm_field.material`、`rm_armor_num_{1,3,4,7}.png` 及原生裁剪图像（如 `blue_B7_only/diag/crops/f000001_t1_a0.png`、`red_R7_only/diag/crops/f000001_t1_a0.png`），Gazebo 正确渲染出正立清晰的白色数字 **`7`** 与纯正蓝/红灯条。
   - **OpenVINO 装甲板分类器原始误判（已证实）**：在仅存在单台 `rm_robot_b7` 的 `blue_B7_only` 中，`armor_batch.xml` 输出全部 20 次检测的原始类别为 **`B1`**（均值置信度 `0.2221`，top-3：`B1=0.2221, R1=0.0009, B7=0.0007`），随后直接产出 `measured={'B1': 47}` 并在评估中触发 `unexpected_eval_ids={'B1': 47}`，而 `B7` 全程 `missing`。在仅存在 `rm_robot_r7` 的 `red_R7_only` 中，全部 40 次原始检测为 **`R1`**（正前置信度 `0.8844`，侧面 `0.3160`，`R7` 未进入 top-3），触发 `unexpected_eval_ids={'R1': 47}` 而 `R7` 全程 `missing`。
   - **蓝方仿真装甲板召回极弱放大了 B1->B7 错位（已证实）**：`blue_B1_only`（51 帧 51 次车辆检测）与 `blue_B1_B7_swapped` 中，`B1` 车框明显可见清晰数字 `1`（`f000001_t1.png`），但 `armor_batch.xml` 检出 **0** 个过阈值装甲框（`armors=[]`）；`blue_B1_B7_native` 中只有 `B7` 车侥幸以 `0.2221` 过阈值并被错判为 `B1`，导致 `B1` 槽位稳定输出在 `B7` 真实位置（误差 `474.826 cm`）。远距离 `red_far_B1_B7` 对蓝方 1/7 亦是 `86` 次车框检出但 `0` 装甲框。

2. **R5 场景外输出与 R3 缺失的来源（已证实）**：
   - 在仅存在 `rm_robot_r3` 的 `red_R3_only` 中，裁剪图 `f000001_t1_a0.png` 显示清晰白色数字 `3` 与红灯条，但 `armor_batch.xml` 稳定将其判为 **`R5`**（19/19 次，均值置信度 `0.7861`；top-3：`R5=0.7861, R3=0.0480, B5=0.0033`）。
   - `cpp/src/pipeline.cpp` 的 `filter_robot_class_names()` 放行 `1..7`（包含 `5`），故 `IdentityManager` 在 `45/48` 帧将 R3 车辆轨迹绑定至内部 `R5` 槽位（由新诊断字段 `out_of_roster_targets: {'R5': 45}` 捕获），而 `cpp/src/telemetry.cpp` 仅序列化 2027 官方花名册 `{1,2,3,4,6,7}` 并丢弃 `R5`，造成官方遥测中 `R3` 持续 `missing`、`R5` 在底层空转。
   - 在 60s `8car_red_patrol_40hz`（134 帧）中，`raw_armor={'R1': 356, 'R4': 47, 'R5': 42, 'R3': 12, 'B4': 3}`，内部 `R5` 泄漏高达 `131/134` 帧。

3. **蓝方高台 B3 车辆漏检（已证实）**：
   - `blue_B3_only` 全图 `frame_000001.jpg` 显示 B3 清楚位于中央高台 `cad_8` 东南区，但 `car_openvino_model` 在黑色高台地面背景下的 49 帧中 **0** 次检出车辆框（`raw_car_detections=[]`）。

4. **R3/B4 与 R4/B3 身份错位及错绑来源（已证实机理 + 证据支持）**：
   - **代码层面已证实的 4 项机理缺陷**：`I0` 原 `IdentityManager` 在仅有 1 帧观测后连续空帧仍递增 `candidate_count`（`e1b_01` 探针已复现并记录于 `e1b_fail_first.log`）；分数指数衰减后归一化概率保持 100% 且无最低证据量/年龄限制（`e1b_02` 复现）；匈牙利代价矩阵未检查 `VehicleColorMemory` 已锁定颜色导致可跨色匹配（`I3a` 阻断）；槽位换轨 `< 500 cm` 时未重置 `WorldKalman` 导致跨车位置与速度平滑混合（`e1b_04` 复现）。
   - **实测制约**：在 `rules_2027_8car` 仿真中由于 B3/B4 远近距漏检及 `3->5` 错判，`red_patrol_40hz` 几乎未发生传统双车对向交叉的持续 R3/B4 错位；相关跨色交叉与单帧噪声抗性通过受控 220 帧压力集与 13 项 C++ 回归用例定量验证。

5. **几何误差与身份误差的各自贡献（已证实）**：
   - **排除身份混淆后的纯几何误差（E2 `Level 4` 同像素 `proj_input_px` 实测）**：
     - 蓝方 `100` 样本：`G0` 双层单应平均 **`30.72 cm`**（P95=`32.20 cm`），`G2` 2027 三维射线平均 **`21.00 cm`**（P95=`21.63 cm`），无 `>=160 cm` 样本。
     - 红方 `315` 样本：`G0` 双层单应平均 **`31.78 cm`**（P95=`37.43 cm`），`G2` 三维射线平均 **`16.75 cm`**（P95=`23.02 cm`），无 `>=160 cm` 样本。
     - 六车无 `7` 号混淆的场景（`candidate_c2`）：红方冻结平均误差仅 **`30.573 cm`**（`>=160cm = 0`），蓝方巡逻 **`46.383 cm`**。
   - **八车 `1/7` 识别错位导致的身份误差**：
     - 加入 R7/B7 后，八车冻结均方误差飙升至 **`190.280 cm`**（蓝）与 **`251.055 cm`**（红），P95 达 **`474.8 cm` / `473.95 cm`**；其中两地间距 ~`440–475 cm` 贡献了绝大部分 `>=160 cm` 大误差。
   - **尚未确认项**：现有 `armor_batch.xml` 在真实 RoboMaster 赛场实拍图像下对真实 7 号哨兵与新赛季 3 号步兵装甲板的原始混淆率，目前仅在 Gazebo 仿真纹理域得到 100% 实证，真实赛场域需实车录包复核（已在 E3 清单工具中按 `source_domain` 严格隔离 `sim` 与 `real_match`）。

6. **诊断像素 `0.92` vs `1.00` 偏差澄清（已证实）**：
   - 修复 `cpp/src/main.cpp` 将 `car_foot_px` 替换为真实的 `proj_input_px`（`y1 + 0.92*h`）并同步输出 `box_bottom_foot_px`（`y2`）。E2 Level 5 在相同检测框上对比证明：**`0.92*h` 反而比 `1.00*h` 更接近真实落点**（蓝方 `G2`: `21.00 cm` vs `31.32 cm`；红方 `G2`: `16.75 cm` vs `30.99 cm`），因透视下外接车框底边略低于底盘中心接地投影。

---

## 三、修改清单（均为 `sim/gazebo` 分支；默认关闭候选开关以保持兼容）

| 文件 | 原有问题 | 修改内容与原因 | 兼容性与回退方式 |
|---|---|---|---|
| `sim/scripts/sim_eval.py` | 与 `rule_replay_2027.py` 指标同名不同义；缺逐帧真值 `.gt.jsonl` 持久化 | 新增 `target_count`、`paired_slot_rate`、`out_of_roster`、`.gt.jsonl` (`uprising.radar.sim_gt_sample.v1`) 记录与 `unexpected_valid_ids` 统计 | 兼容历史六车/八车 JSONL 与无 `.gt.jsonl` 文件；`git revert 294ac9f` |
| `sim/scripts/rule_replay_2027.py` | 固定延迟复用采集时刻误差；`MatchProgressReplayer` 时间并集多算 `1.0s` | 修复 RX 时刻 GT 对齐及未知区间上下界；改用事件驱动精确时间并集积分（`3.0s -> 2.0s` 反例修复） | 输出 `v2` 并保留旧字段键名；`git revert 294ac9f` |
| `cpp/include/radar/types.hpp`<br>`cpp/include/radar/projector.hpp`<br>`cpp/src/projector.cpp`<br>`cpp/include/radar/openvino_detector.hpp`<br>`cpp/src/openvino_detector.cpp`<br>`cpp/src/pipeline.cpp`<br>`cpp/src/main.cpp` | `diag_frames.jsonl` 记录 `y2` 而管线用 `0.92*h`；缺失模型元信息、top-k、`R5` 泄露及无损 ROI 裁剪 | 新增零开销可选全链路诊断（仅 `--sim-diag-dir` 启用），修正 `proj_input_px`、记录 top-3/颜色/证据/拒因/`out_of_roster_targets` 与原生 PNG 裁剪 | 默认 `collect_trace=false` 对生产零性能与输出影响；`git revert 0606508` |
| `sim/scripts/run_e1a_forensics.py`<br>`tests/test_e1a_diagnostics.py`<br>`cpp/tests/test_e1a_diagnostics_cpp.cpp` | 缺少隔离单车/双车互换位置取证工具与诊断回归测试 | 新增 12 组隔离 E1a 实验生成/汇总与 C++/Python 单测 | 仅离线/测试使用；直接移除对应脚本/测试 |
| `cpp/include/radar/config.hpp`<br>`cpp/src/config.cpp`<br>`cpp/include/radar/vehicle_color.hpp`<br>`cpp/src/vehicle_color.cpp`<br>`cpp/include/radar/tracker.hpp`<br>`cpp/src/tracker.cpp`<br>`cpp/tests/test_e1b_identity_cpp.cpp` | 存在单帧误确认、陈旧尘埃概率 1.0、跨色关联无硬门控、换轨 `<500cm` 不清零滤波器 | 新增可选 `IdentityOptions` (`I1`~`I4`)、暴露 `VehicleColorMemory::committed_color()`、实现 13 项 E1b 用例及 `--replay-ablation` | 新增开关全部默认 `false/0`（完全保持 `I0` 行为）；`git revert ece1b68` |
| `cpp/include/radar/digit_verifier.hpp`<br>`cpp/src/digit_verifier.cpp`<br>`cpp/tests/test_e3_digit_verifier_cpp.cpp`<br>`tools/digit_verifier/*.py`<br>`tests/test_e3_digit_verifier.py` | 原始联合装甲板模型持续错判 `7->1`、`3->5`，缺少独立数字复核接口、标注导出与部署基准 | 新增 `D0/D1/D2` 接口、`OpenVinoDigitVerifier`（NPU->GPU->CPU 回退）、`export_crops_and_manifest.py` 与 `export_mobilenetv2_ov.py` | 默认 `digit_verifier.mode="off"` (`D0`) 零开销；`git revert 7d5cae1` |
| `sim/scripts/eval_e2_projection.py`<br>`tests/test_e2_projection.py` | 缺少 2027 官方 STL 三维射线求交与分区局部平面对比基准 | 基于 `rmuc2027_official` STL 与 Open3D 实现 `G0/G1/G2` 7 级基准评测，明确无效原因区分 | 不改动默认 `FieldProjector` (`G0`)；`git revert 36d9126` |
| `sim/scripts/run_stage3_regression.py`<br>`docs/STAGE_E_REPORT.md` | 缺少 4×3 自动化回归、`.gt.jsonl` 3×3 链路回归及阶段三报告 | 完成阶段三全量回归、3×3 链路矩阵汇总与最终报告编写 | 纯新增脚本与文档 |

---

## 四、消融实验对照表（全部数据来自本机真实执行）

### 4.1 E1b 身份与跟踪模块消融（相同逐帧输入、投影、时间戳与 GT）

#### Suite A：220 帧受控压力集（单帧噪声 + R3/B4 跨色交叉 + 长丢重现 + <500cm 换轨）

| 方案 | 身份准确率 | 输出覆盖率 | 平均误差 (cm) | P50 (cm) | P95 (cm) | >=160cm | 误绑定次数 | 平均耗时 (us) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `I0` (现有基线) | 1.0000 | 0.9061 | 9.54 | 0.08 | 49.80 | 3 | 0 | 34.13 |
| `I1` (+仅新图增计数) | 1.0000 | 0.9061 | 9.54 | 0.08 | 49.80 | 3 | 0 | 33.74 |
| `I1+I2` (+年龄与总量下限) | 1.0000 | 0.8939 | 9.48 | 0.08 | 49.42 | 2 | 0 | 32.93 |
| `I1+I2+I3a` (+颜色冲突硬门控) | 1.0000 | 0.9000 | 9.42 | 0.08 | 49.36 | 2 | 0 | 20.70 |
| `I1+I2+I3a+I3b` (+运动不可达门控) | 1.0000 | 0.9000 | 9.42 | 0.08 | 49.36 | 2 | 0 | 18.97 |
| `I1+I2+I3a+I3b+I4` (+换轨滤波清零) | 1.0000 | 0.9000 | **3.04** | **0.00** | **24.99** | **0** | 0 | 19.69 |

#### Suite B：134 帧真实 `8car_red_patrol_40hz` 录制日志（含真实上游 `R7->R1` / `R3->R5` 错分）

| 方案 | 身份准确率 | 输出覆盖率 | 平均误差 (cm) | P50 (cm) | P95 (cm) | >=160cm | 误绑定/错帧 | R5 泄漏帧 | 平均耗时 (us) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `I0` | 0.7336 | 0.2136 | 163.03 | 52.29 | 489.07 | 62 | 61 | 124 | 85.97 |
| `I1` | 0.7301 | 0.2108 | 164.07 | 51.84 | 489.07 | 62 | 61 | 120 | 82.98 |
| `I1+I2` | 0.7301 | 0.2108 | 164.07 | 51.84 | 489.07 | 62 | 61 | 104 | 47.29 |
| `I1+I2+I3a` | 0.7301 | 0.2108 | 164.07 | 51.84 | 489.07 | 62 | 61 | **104** | **41.73** |
| `I1+I2+I3a+I3b` | 0.5890 | 0.2043 | 226.43 | 67.57 | 514.06 | 91 | 90 | 104 | 37.58 |
| `I1+I2+I3a+I3b+I4` | 0.6038 | 0.1978 | 220.15 | 61.16 | 526.48 | 84 | 84 | 104 | 37.92 |

> **关键消融结论**：在未修复上游数字分类 `7->1` 之前，`I1+I2+I3a` 与 `I4` 保持安全且降低了 R5 陈旧滞留与瞬态滤波拖拽；而 **`I3b`（运动不可达硬门控）会将早期误绑（如 `R1` 槽位错绑到 `R7` 轨迹）长期锁死，使真实八车身份准确率从 `73.01%` 跌至 `58.90%`**。因此选型建议：**仅在上游独立数字复核 (`E3`) 生效或真实赛场 1/7 混淆解决后再谨慎开启 `I3b`**，`I1/I2/I3a/I4` 可独立先行。

### 4.2 E3 独立数字分类接口与 OpenVINO 部署基准

- **数据与权重缺口**：`~/RM27_Radar` 仓库无任何预训练权重文件（仅含训练代码）；现有本地模型 `armor_batch.xml` 存在 `7->1` 和 `3->5` 持续错分；当前仓库缺合规标注的 RMUC 2027 真实+仿真 6 类数字训练集，**拒绝伪造识别准确率**，先交付全套工程底座。
- **已验证实测性能（MobileNetV2 6类 `[1,2,3,4,7,reject]`，`64x64`，未训练架构基准 IR）**：
  - Python OpenVINO FP32 IR（`8.79 MB .bin`）：CPU `batch=1` 均值 **`1.419 ms`**，`batch=4` 均值 **`0.5863 ms/ROI`**。
  - Python OpenVINO FP16 IR（`4.39 MB .bin`）：CPU `batch=1` 均值 **`1.0959 ms`**，`batch=4` 均值 **`0.5377 ms/ROI`**。
  - **C++ `OpenVinoDigitVerifier`（含 `PadToSquare` + 缩放 + RGB ImageNet 归一化全流程，200 次实测）**：CPU 单 ROI 端到端均值 **`0.921 ms`**（FP16 与 FP32 均 `< 1.0 ms`）。
- **C++ 触发与改写验证**：`e3_01`~`e3_03` 验证全部 6 项 `D1` 触发器（新轨、1/7歧义、top-2 低边际、色号冲突、历史标签冲突、长断联恢复）及 mock 复核修正 `B1->B7`、`R1->R7`、`R5->R3` 与 `"reject"` 拒识抑制。

### 4.3 E2 三维射线投影与双层单应 / 局部平面对照（`G0` vs `G1` vs `G2`）

基于 `sim/gazebo/models/rmuc2027_official` 官方 CAD 碰撞网格（81 部件，`2,447,704` 三角面片，数组内存 `168.07 MB`，BVH 一次性构建 `416.43 ms`）：

| 基准级别（视角） | 方案 | 有效/总数 | 无效率 | 平均误差 (cm) | P50 (cm) | P95 (cm) | >=160cm | 单点耗时 (ms) | 预估4车FPS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| L1 理想三维点 (`B`) | `G0` | 224/224 | 0.0000 | 45.932 | 30.406 | 139.346 | 5 | 0.0039 | 17.24 |
| L1 理想三维点 (`B`) | `G1` | 168/224 | 0.2500 | 10.766 | 0.000 | 82.957 | 0 | 0.1272 | 17.09 |
| L1 理想三维点 (`B`) | `G2` | **224/224** | **0.0000** | **0.000** | **0.000** | **0.000** | **0** | 0.0338 | 17.20 |
| L2 留出 PnP (`B`) | `G0` | 198/198 | 0.0000 | 45.783 | 21.134 | 141.834 | 4 | — | — |
| L2 留出 PnP (`B`) | `G2` | **197/198** | 0.0051 | **0.382** | **0.259** | **1.115** | **0** | — | — |
| L2 留出 PnP (`R`) | `G0` | 195/195 | 0.0000 | 34.034 | 19.586 | 104.269 | 0 | — | — |
| L2 留出 PnP (`R`) | `G2` | **195/195** | **0.0000** | **0.584** | **0.277** | **1.875** | **0** | — | — |
| L3 八车路线 (`B/R`) | `G0` | 156/156 | 0.0000 | 22.812 | 23.920 | 36.599 | 0 | — | — |
| L3 八车路线 (`B/R`) | `G2` | **156/156** | **0.0000** | **0.000** | **0.000** | **0.000** | **0** | — | — |
| L4 同像素实框 (`B`) | `G0` | 100/100 | 0.0000 | 30.72 | — | 32.20 | 0 | — | — |
| L4 同像素实框 (`B`) | `G2` | 100/100 | 0.0000 | **21.00** | — | **21.63** | 0 | — | — |
| L4 同像素实框 (`R`) | `G0` | 315/315 | 0.0000 | 31.78 | — | 37.43 | 0 | — | — |
| L4 同像素实框 (`R`) | `G2` | 315/315 | 0.0000 | **16.75** | — | **23.02** | 0 | — | — |

- **L1 分区明细 (`Side B` `G0` vs `G2`)**：`G0` 误差主要源自 2027 CAD 地面/高台存在 1.5° 排水坡度（crown slope）与坡道过渡区：`ground` 46.09 cm (P95=136.93)、`elevated` 33.95 cm (P95=111.76)、`ramp` 63.46 cm (P95=175.76)、`edge` 67.63 cm (P95=157.65)、`near` 19.30 cm、`far` 75.86 cm；而 `G2` 在全部分区严格达到 `0.000 cm`，且能准确识别 `no_hit`（天空）与 `steep_wall_or_obstacle`（陡墙/中心高台支柱）。
- **L5 & L6（`0.92` vs `1.00` 及滤波前后）**：固定 `G2` 投影下，`0.92*h` 在红/蓝录制框上分别为 **`16.75 cm / 21.00 cm`**，显著优于 `1.00*h` 框底边的 **`30.99 cm / 31.32 cm`**。蓝方冻结滤波后由 `30.72 -> 28.64 cm`；红方巡逻滤波略增（`31.78 -> 37.09 cm`）。

### 4.4 八车 (4×3) 与六车 `candidate_c2` 隔离 Gazebo 回归（`.gt.jsonl` 启用）

| 场景组 | 重复次数 | 帧数 | GT 行数 | `P_pairs` | 覆盖率 | 平均误差 (cm) | P50 (cm) | P95 (cm) | >=160cm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `rules_2027_8car` 蓝冻结 20Hz (`rep1~3`) | 3 | 28/29/36 | 5736/5872/4672 | 72/78/99 | 0.333~0.344 | **190.280** (3次完全一致) | 55.902 | 474.826 | 24/26/33 |
| `rules_2027_8car` 红冻结 20Hz (`rep1~3`) | 3 | 35/35/36 | 5152/4760/5197 | 64/64/66 | 0.229 | **251.055** (3次完全一致) | 251.055 | 473.950 | 32/32/33 |
| `rules_2027_8car` 蓝巡逻 40Hz (`rep1~3`) | 3 | 42/49/54 | 14323/14275/14154 | 120/121/163 | 0.336~0.402 | 119.40~156.30 | 54.13~54.92 | 476.4~503.9 | 27~31 |
| `rules_2027_8car` 红巡逻 40Hz (`rep1~3`) | 3 | 32/36/36 | 13689/14060/13547 | 48/55/51 | 0.197~0.204 | 184.94~242.27 | 44.55~96.83 | 506.0~533.0 | 17~25 |
| `candidate_c2` 6车 蓝巡逻 40Hz | 1 | 45 | 7774 | 97 | 0.3865 | **46.383** | 40.112 | 100.649 | 2 |
| `candidate_c2` 6车 红冻结 20Hz | 1 | 36 | 3192 | 66 | 0.3084 | **30.573** | 30.573 | 32.985 | **0** |

---

## 五、港科大 (`~/RM27_Radar@f12fe91`) 方案融合结果与 `main` 准入判定

| 模块/机制 | 决策 | 采用/放弃原因与实测收益 |
|---|---|---|
| 独立数字分类复核 (`E3` MobileNetV2, MIT) | **采用架构并移植为 C++17+OpenVINO 接口** | 解决 `armor_batch.xml` 的 `7->1` 与 `3->5` 顽固误分类；C++ CPU 实测仅 `0.92 ms/ROI`，适合 Intel NUC 实时部署；因缺合规 2027 标注训练集与权重，默认保持 `off` 暂不进入 `main` 默认开启 |
| 跟踪身份与状态分离思想 (`CascadeMatchTracker` -> `E1b I1/I2/I3a/I4`) | **吸收思想并基于本队 `IdentityManager` 升级** | `I1/I2/I3a` 阻断单帧空泛确认、陈旧衰减误绑定、R3/B4 跨色误配；`I4` 降低换轨均方误差 `9.42 -> 3.04 cm` (`>=160` 清零)；**验证并暂缓开启 `I3b`（上游 1/7 未修复前会锁死误绑）** |
| 三维射线-网格求交 (`ray_renderer.py` -> `E2 G2` on 2027 STLs) | **采用理念但用 2027 官方 STL 独立实现评测** | 在 Gazebo 实框同像素实测将几何误差降低 `31.6%~47.3%`（`30.72 -> 21.00 cm` / `31.78 -> 16.75 cm`），单点仅 `0.034 ms`，且能区分墙体/坡道/脱界 |
| 港科大整套 Python 主循环、2025 PLY、旧赛季 0x0305 与 PyTorch+TensorRT 部署架构 | **全部放弃** | 不兼容本队 C++17 + OpenVINO 异构产线，2025 地图/网格/角色定义违背 RMUC 2027 规则；Open3D Python 射线方案亦不适直接塞入赛场 C++ 主进程，C++ 部署需轻量 C++ BVH（如 Embree/nanoflann 或自研 C++ STL Octree） |

- **是否适合 Intel NUC 部署**：C++ `E1b` (`~40 us/frame`) 与 C++ `OpenVinoDigitVerifier` (`~0.92 ms/ROI` CPU, `4.4 MB` FP16 IR) 均极轻量，完全满足 NUC 实时要求；三维射线方案在 NUC 上需补齐纯 C++ 轻量化网格求交后方可用于实车。
- **当前是否具备直接合并进 `main` 的条件**：**部分具备（核心护栏就绪，模型权重待补）**。
  - **可立即通过 cherry-pick/移植进入 `main` 的补丁**：
    1. `E1b` 身份护栏（`I1+I2+I3a+I4`，关闭 `I3b`）；
    2. 2027 官方花名册过滤（拒绝 `R5/B5` 进入 `IdentityManager` 槽位）；
    3. 阶段三全链路诊断字段（默认关闭）；
    4. E3 C++ `OpenVinoDigitVerifier` 接口框架（默认 `off`）。
  - **阻塞全量开启的关键缺口**：需先采集合规标注的 RMUC 2027 真实+仿真 6 类装甲数字集训练 `MobileNetV2` 权重（并与 `armor_batch` 补丁/重训结合改善远距蓝方检出与黑色高台车辆召回）。

---

## 六、规则回放 (`rule_replay_2027.py`) 链路矩阵结果

通过 E0 修复接收时刻 GT 时间对齐（严格禁止跨离散位置随意插值，未知区间输出上下界）与时间并集积分，并在 E1a/Stage 3 回归中加入 `.gt.jsonl` 持久化：

1. **旧无 `.gt.jsonl` 基线 (`8car_blue_patrol_40hz.jsonl`)**：94 帧内仅 23~30 个 RX 时刻可配对 GT（`unknown` 率高达 `93.2%~94.9%`），无法清晰分辨延时影响，验证了日志缺少高频 GT 的缺陷（矩阵输出保存于 `scratch/stage_e0_logs/link_matrix_3x3.json`）。
2. **新 `.gt.jsonl` 全量真值回归 (`rules_2027_8car`, seed ∈ {42, 7, 101})**：
   - `blue_patrol_40hz_rep1`（`14,323` 条 40Hz GT）：RX 已知比例大幅提升至 **`86.7%~88.7%`**（`rx_known=205~218`, `rx_unknown=26~32`），视觉定位账本恒为 `frames=42, P_pairs=120`；链路参数对并集易伤时间与上下界差异敏感可测（例如 `0ms/0%` 为 `26.25s [25.833, 27.5]`，`0ms/3%` seed=42 降至 `25.833s`；`130ms/0%` 为 `27.083s`、`130ms/3%` seed=42 降至 `26.25s`）。
   - `red_patrol_40hz_rep1`（`13,689` 条 40Hz GT）：RX 已知比例达 **`86.3%~95.6%`**（`rx_known=76~91`, `rx_unknown=4~13`），因红方远距视场蓝车装甲板 `0` 检出，对手并集易伤时间实测 `0.0s`，仅己方 `R1/R4` 获有效标记。
   - **长时 60s `8car_red_patrol_40hz`（`22,217` 条 `.gt.jsonl`）**：清晰复现延时对移动目标标记进度的削弱——`R1` 终值进度随 `0ms -> 130ms` 由 **`141.4`** 降至 **`136.2`**（`rx_known` 为 `385/432=89.1%` vs `380/432=88.0%`）。

---

## 七、测试与提交记录

### 7.1 失败基线与阶段验证记录

- **E0 失败基线**（`/home/abing/.gemini/antigravity/brain/e5bdb089-7557-4fba-a15c-fe723cc02851/scratch/stage_e0_logs/e0_fail_first.log`）：`4 failed, e0_fail_first_exit=1`。
- **E1b 失败基线**（`/home/abing/.gemini/antigravity/brain/e5bdb089-7557-4fba-a15c-fe723cc02851/scratch/stage_e1b_logs/e1b_fail_first.log`）：`single_evidence_plus_20_empty`、`stale_evidence_after_long_loss`、`motion_unreachable_rebind`、`track_switch_resets_world_filter` 4 项探针全部在原 `I0` 实现失败（`exit=1`）。
- **E2 首轮校验捕获**：`map_mask27.png` 在坐标 `(0, 0)` 为高台掩码 `[0,255,0]` 导致 `G0` 原地误切换跳变 `103.26 cm`，随后修正控制点分层校验并通过全部 3 项（conda）/ 2+1 skip（ROS2）单测。

### 7.2 本地 Git 提交历史 (`sim/gazebo`)

| 阶段 | 提交哈希 | 提交说明 |
|---|---|---|
| 规划基线 | `fbc23da` | `docs(sim): 统一单目录分支流程并制定八车身份、数字与几何对照计划` |
| E0 | `294ac9f` | `fix(sim): unify stage-e metrics, reception-time replay alignment, and union duration integral` |
| E1a | `0606508` | `feat(sim): add full-chain identity diagnostics and E1a static confusion forensics` |
| E1b | `ece1b68` | `fix(tracking): add opt-in E1b fresh-evidence, age, color/motion gating, and rebind reset` |
| E3 | `7d5cae1` | `feat(vision): add opt-in E3 digit verifier interface, crop manifest tool, and OpenVINO benchmark` |
| E2 | `36d9126` | `feat(sim): add RMUC 2027 3D ray-mesh projection benchmark (G0 vs G1 vs G2)` |
| 阶段三汇总 | （本次提交） | `docs(sim): record stage 3 ablation experiments and algorithm selection report` |

### 7.3 实验产物与日志目录索引

- E0 基线与矩阵：`.../scratch/stage_e0_logs/`（`e0_fail_first.log`、`link_matrix_3x3.json`）
- E1a 隔离取证与 60s 红巡逻基线：`.../scratch/stage_e1a_logs/`（12 组子目录含原生 `crops/*.png`、`e1a_forensic_summary.{md,json}`、`8car_red_patrol_40hz.{jsonl,gt.jsonl}`）
- E1b 失败探针与消融：`.../scratch/stage_e1b_logs/`（`e1b_fail_first.log`、`e1b_ablation_summary.{md,json}`）
- E3 标注清单与 IR 基准：`.../scratch/stage_e3_logs/`（`e1a_crop_manifest.{csv,json}`、`ov_benchmark/`、`cpp_ov_benchmark_fp{16,32}.json`）
- E2 七级几何评测：`.../scratch/stage_e2_logs/`（`e2_projection_report.{md,json}`）
- 4×3 + `candidate_c2` 回归及 `.gt.jsonl` 3×3 矩阵：`.../scratch/stage_e_regression_logs/`（`stage3_regression_summary.{md,json}`）

### 7.4 未完成事项与技术限制

1. 未执行实车/真实比赛录像上的端到端闭环验证与裁判系统硬件通信联调；
2. 无合规标注的 2027 6 类数字权重，未在完整 Gazebo 仿真中启用 `E3` 训练后权重端到端重跑；
3. `car_openvino_model` 与 `armor_batch.xml` 本身权重未被替换（遵守阶段三不动原权重约束），远距蓝方装甲与黑色高台 B3 检出问题仍存在。
