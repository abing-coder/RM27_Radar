# RM27_Radar — 珠海科技学院 征途 Uprising 战队 2027 赛季雷达站视觉方案

本仓库为 **珠海科技学院 征途 Uprising 战队** 面向 **RoboMaster 2027 超级对抗赛** 的雷达站视觉系统方案，针对赛场 **Intel NUC（无独立显卡，CPU / Arc 核显 + NPU 异构 OpenVINO）** 平台进行了深度适配与工程化重构。

系统采用 **C++17 实时视觉核心 + Python 标定与工具链** 的混合架构：通过架设单目工业相机俯视赛场，完成车辆检测、装甲板 ROI 异步识别、灯条颜色校验、双层单应性投影坐标解算以及卡尔曼滤波与盲区预测，最终将全场机器人坐标映射至 `2800 × 1500`（单位：cm）赛场地图并输出至裁判通信链路。

---

## V1.0 快速开始（最短路径，仿真分支 `sim/gazebo`）

```bash
# 1. 构建与单元测试（仿真默认 ROS2=ON；离线/无 ROS 可改 --ros2 off）
bash scripts/build_v1.sh --ros2 on --test

# 2. 启动五页签统一控制台（默认只读加载 configs/offline_video_template.yaml；第 4 页签提供仿真启动与评估）
bash scripts/start_launcher.sh

# 3. OpenVINO 设备探测 / 2027 协议内存回环自测 / NUC 基准矩阵 / 发布打包
./cpp/build/radar_vision_cpp --probe-devices --config configs/offline_video_template.yaml
python3 python/protocol_selftest.py --json
python3 tools/nuc_benchmark.py --out-dir .runtime/nuc_benchmark --frames 60
bash scripts/package_v1.sh --out-dir .runtime/dist
```

- 操作手册：[V1_OPERATOR_MANUAL.md](docs/V1_OPERATOR_MANUAL.md) · NUC 225H 现场上机卡：[NUC_225H_OPERATOR_CARD.md](docs/NUC_225H_OPERATOR_CARD.md) · 交付报告：[RM27_V1_DELIVERY_REPORT.md](docs/RM27_V1_DELIVERY_REPORT.md) · 仿真说明：[sim/README.md](sim/README.md)
- 控制台截图：[v1_console_view.png](docs/images/v1_console_view.png) · 视频会话截图：[v1_video_session_view.jpg](docs/images/v1_video_session_view.jpg)
- 默认配置维持 `schedule_mode: serial`、`car_bottom (0.5, 0.92)`、双层单应性 `G0` 与 `referee.transport: disabled`（离线模板）；225H `iGPU`/`NPU`、海康相机、2027 现场标定及裁判实链均标为**未上机**。

---

## V1.0 复核后的运行说明

停止仿真时评估节点先退出 ROS 事件循环，再销毁节点并释放上下文。仿真页提供共享 CAD / 基础车模、机位、冻结、对照地图和实验身份开关。安装共享资产后优先选择共享 CAD。使用 `bash scripts/sim_radar.sh --shared-neural --side B --no-gazebo-gui` 运行带真值对照的巡逻。详见 [仿真复核与截图](sim/README.md)。

- 控制台选蓝方、Ultra 2025 示例录像和起始帧 1500。已知录像按文件指纹匹配同级 calibration 目录，缺失时明确报错。其他视频请使用与实际拍摄机位匹配的标定。
- `python3 tools/nuc_benchmark.py --frames 60 --start-frame 1500` 默认使用本地 Ultra 录像。可指定 `--video 视频 --config 对应离线配置`。已纳入车体 GPU、装甲 NPU 的串行与流水对照。仅在会话、实测、设备与输出一致性均通过后按帧龄 P95 和吞吐选择，结果仅写运行目录。开发机默认保持串行，尚无新版本 225H 实机数据。
- [复核结果和限制](docs/RM27_V1_DELIVERY_REPORT.md#8-双分支独立复核)及[完整验收任务](docs/GEMINI_V1_ACCEPTANCE.md)包含同配置误差、身份错绑、时钟修复与后续实测要求。

## 单目定位与双分支同步

[单目雷达站 V1.0 整体交付任务书](docs/GEMINI_RM27_V1.md) 列出当前基础、待接通功能和开发机验收条件。H5 用开发机 CPU 完成视频与仿真验证。225H 的 GPU/NPU 流水、工业相机和现场精度仍待上机验证。

有目标的双端视频用 `python3 tools/compare_replay_outputs.py main.jsonl sim.jsonl --require-measured --json`。两份日志各需至少一个有效实测二维位置，纯保持和纯预测会返回 `NO_MEASURED_SAMPLES`。默认只检查一致性，空场省略该选项。原 `--require-positive` 仍允许保持和预测。

**H0–H5 换绑修复、仿真时效与盲审复核**见 [IDENTITY_HANDOFF_AND_TIMING_REPORT.md](docs/IDENTITY_HANDOFF_AND_TIMING_REPORT.md)。H1 分离 `IdentitySlot::filter_track_id`、将 `revoke_label` 延至匈牙利确认之后并增加无投影抢槽防护（`identity_handoff_probe` 5/5 PASS，换轨首帧滤波残留 `64.23/240.87 cm → 0.00 cm`，R4 `r4_identity_age.json` 32/32 SHA-256 逐字节一致）；H3 新增 `tools/export_blind_review_pack.py`（`clip1500`/`clip3000` 人工标注列全留空，严禁模型造真值）与默认关闭的多帧名册外矛盾撤销开关 `revoke_on_out_of_roster_conflict`（绝不发布 `R2`）。固定轨迹双端字节一致（R4-8 `32/32`、U4-26 `104/104`），Ultra 2025 三片段双端回放 `20/20 PASS`（`tol=0.01 cm`）。因红方在线 Gazebo 有轻微权衡且实拍仍缺人工真值，**比赛与仿真增强开关继续默认关闭**。

**U5 独立复核**见 [单目换绑、仿真发送延迟及 Gemini H0–H5 任务书](docs/GEMINI_HANDOFF_AND_TIMING.md)。原撤销与单票接管测试已通过，候选 A 仍可在换轨后沿用旧滤波状态。新增离线探针 `docs/review/identity_handoff_probe.cpp` 在 U5 上预期退出 1，编译与复现步骤见任务书。当前保持默认开关，实拍仍缺独立真值。

**T5 独立复核**见 [单目重认测试与 Gemini U0–U5 任务书](docs/GEMINI_IDENTITY_RECOVERY.md)。T4/T5 在 T2 固定轨迹候选上另加低分重连限制。实拍 R3 活跃帧从 142 降至 43，实测从 77 降至 22。当时观察到的无新装甲重确认已在 U1 修复。T1 增强继续默认关闭。运行 `python3 docs/review/reacquisition_probe.py --help` 查看离线探针，复现和依赖见任务书。无实拍真值，输出数不能代表正确率。

**R4 身份复核**见 [固定轨迹回放与 Gemini 下一轮任务书](docs/GEMINI_IDENTITY_RECHECK.md)。换机位蓝巡的 235 次敌方大误差中，234 次来自 R1 长期错绑。单设 3 s 超时使八组敌方 80 cm 内准确输出从 7668 降至 7542，默认超时保持关闭。旧可见性统计依赖已有检测，不能作为召回率。离线探针仅用于复核，不影响启动和发布。

**M6 独立复核**见 [同视频对照与 Gemini 下一轮任务书](docs/GEMINI_MONOCULAR_RECHECK.md)。使用配套蓝方标定回放 Ultra 2025 第 1500–1649 帧，双端 481 个实测原始坐标一致，滤波结果受处理时间影响。开场 150 帧没有装甲输出。两段均缺独立车心真值。用 `python3 docs/review/monocular_video_audit.py --help` 查看离线复核工具，依赖 Python 3、PyYAML、本地基线和配套录像。此次保留原定位默认值。

[Gemini 单目定位任务书](docs/GEMINI_MONOCULAR_PLAN.md) 记录港科广公开版取舍、双分支验收和整机联调步骤。通用算法、配置、数据接口、测试与根 README 在 `main` 和 `sim/gazebo` 同轮维护。现场设备与裁判接入留在赛场端，仿真时钟、真值及场景参数留在仿真端。任务书中的候选方案尚待验证。

**本分支为仿真端。** 默认使用 `rules_2027_8car` 场景与基础车体。显式使用 `--shared-neural` 时，巡逻默认切换为 `match_2027` 并使用 `fused` 定位。专用权重和 CAD 需要单独准备，详见 [仿真说明](sim/README.md)。

在仓库根目录运行 `python3 docs/review/monocular_probe.py` 可离线检查当前 C++ 投影器（需要 Python 3、NumPy、cv2、C++17、pkg-config、OpenCV 4 开发包及 `nlohmann/json.hpp`）。M1 后默认模式验证：标准 1500x2800 旧 `.npy` 在红蓝两侧中心均为 `(1400, 750)`；缺少 `<stem>.meta.json` 的半尺寸掩码明确报 `calibration_scale_mismatch`；显式携带 `portrait_roi` 跨度 `(750, 1400)` 元数据的半尺寸标定在红蓝两侧中心均输出 `(1400, 750)`（误差 `<= 0.01 cm`），预期退出码为 0。加 `--baseline-legacy` 可复跑原 M0 基线探针。该探针只验证坐标尺度，不衡量真实比赛精度。

M1 标定元数据与稳健求解：`python/calibration_solver.py` 为 `python/calibration.py` 提供四点兼容与多点 RANSAC+LS 精化、独立留出点 cm 误差评估（按层/远近/边缘）、共线/重复/非有限/近奇异/方向颠倒/分辨率不匹配/重复去畸变拒绝，以及 `<calib>.npy` + `<calib>.meta.json` 原子写入（失败回滚保留旧标定）。`FieldProjector` 使用浮点全链路投影与 `convert_map_velocity`，显式拒绝 `degenerate_homography_w`、`non_finite_projection`、`out_of_bounds`（不再把无效点裁成边界可发布坐标）；旧 `.npy` 无 sidecar 时仅兼容标准 `1500x2800` 掩码且标记 `metadata_known=false`。仿真端保留 `shared_crown`/`shared_fused` 专用分支。

M2 定位取点统一与防过期装甲板：`cpp/include/radar/projection_anchor.hpp`、`cpp/src/projection_anchor.cpp` 与 `python/projection_anchor.py` 统一解析 `projection.{point_source, car_x_ratio, car_y_ratio, armor_x_ratio, armor_y_ratio}`（兼容旧别名 `car`/`armor`，拒绝未知值；默认 `car_bottom (0.5, 0.92)`，`python/main.py` 缺省 `car_y_ratio` 已由 `0.95` 对齐到 `0.92`）。主链路先收集**同帧**装甲板再做每车每帧一次投影，严禁复用上一帧 `last_armor_box`，无效投影（`!proj.valid`）不写入观测与滤波。`tools/eval_m2_anchors_and_geometry.py` 提供固定检测的 `A0..A3` 与 `G0/G1/G2` 离线合成控制点对照。

M3 身份平滑、滤波与盲区恢复：两端共享 `IdentityOptions`（`I1..I4`、`C1..C3` 及可选有限历史平滑 `history_window_frames`/`switch_margin`/`stale_label_timeout_s`，默认全 0 保持基线行为）。`position_filter.type` 支持 `kalman`（默认）/`none`/`sliding_window`（`window_size=5`），基于图像时间戳 `dt` 更新并维护速度快照，无叠加平滑器；`TargetOutput` 分离 `raw_position_cm`/`filtered_position_cm`/`predicted_position_cm`。盲区预测（`blind_zone.{hpp,cpp}`、`python/blind_zone_predictor.py`）支持 `legacy`（B0，默认）/`pnx_fixed`（B1）/`route_2027`（B2），在歧义入口、逆行、低速、超时或缺少地图时停止外推，且不刷新 `last_measured_time` 与身份票、不进入 `fresh_measured_only` 输出。`tools/eval_m3_ablation.py` 输出滤波器与盲区对照报告。

M4 只读预检、诊断日志与统一启动：`python3 python/preflight_check.py --config configs/sim.yaml --allow-sim-modes [--json]` 在不打开相机、串口、ROS 发布器或 Gazebo 的前提下校验配置、标定元数据与掩码 SHA-256、模型文件、设备、时钟域与离线零外发策略；`python/launcher.py` 已同步 `launch_policy.py` 并在启动前自动执行预检。`radar_vision_cpp` 新增可选 `--diag-jsonl PATH`（默认关闭），输出逐帧耗时、`raw`/`filtered`/`predicted` 坐标与 `blind_stop_reason`，无同步真值时 `gt_error_cm` 固定为 `null`。实拍离线演示截图见 [monocular_operator_view.jpg](docs/images/monocular_operator_view.jpg)。

M5 双端回放一致性、实拍视频回归与 Gazebo 验收：`tools/eval_m5_real_video.py` 支持零外发固定片段多取点回归（`ultra2025_match.mp4` `sha256=ada5a15e31df...` 150 帧纯 CPU，缺同步车心真值故 cm 误差标为未验证）。扩展 14 帧双端 `monocular_replay_cpp` 逐帧一致性通过（`tol=0.01 cm`），12 帧“关/开评分旁路”目标输出完全一致，并完成红蓝冻结（旧模型 20 帧）与 `--shared-neural` 巡逻（仅限仿真权重 30 帧）共 4 组隔离无头 Gazebo 验收及 0/130 ms 规则回放；具体数据见 `sim/README.md` 与 `docs/MONOCULAR_DELIVERY_REPORT.md`。

M6 双分支交付报告与全量校验：完整 M0–M6 配对提交记录、参数与回退表、定量结果、失败样例、双模式 CTest/pytest 记录与未验证项见 [MONOCULAR_DELIVERY_REPORT.md](docs/MONOCULAR_DELIVERY_REPORT.md)。

R0 离线视频正负对照与回放比较加固（按 [GEMINI_MONOCULAR_RECHECK.md](docs/GEMINI_MONOCULAR_RECHECK.md)）：
- `FrameSource` 与 `radar_vision_cpp` 严禁在指定 `test.video_path` 不存在、损坏、跳转失败或提前 EOF（`frame_idx < --frames N`）时静默回退到 `test_img` 或返回 0（提前 EOF / 空诊断日志返回退出码 `3`）。
- 新增双端纯共享无外发模板 `configs/offline_video_template.yaml`（`profile=demo`、`warmup_frames=0`、`transport=disabled`）；`tools/eval_m5_real_video.py` 支持 `--clips 0:150,1500:150,3000:150 --ultra2025 --cpp-bin <bin>`，运行前执行 `preflight_check` 并写入视频、解码帧 BGR、模型、`configs/armor.yaml`、掩码、标定及有效配置 SHA-256。
- `tools/compare_replay_outputs.py` 强制校验非空文件、必填字段、单调帧号、元数据字段（`source_frame_idx`/`start_frame`/`video_sha256`/`capture_time_ns`/`point_source`）、像素 `anchor_px`、场地浮点（`<=0.01 cm`）及整厘米结果，并支持 `--require-positive` 拒绝全 `missing` 无阳性样本。
- 同赛季 `ultra2025` 地图叠加实拍截图见 [ultra2025_operator_view.jpg](docs/images/ultra2025_operator_view.jpg)（历史 `monocular_operator_view.jpg` 保留作记录，其底图为 2027 地图）。该录像缺同步车心真值，严禁据其报告真实厘米误差。

R1 离线视频媒体时间与装甲漏斗计数统一：
- 新增纯共享 `cpp/include/radar/media_clock.hpp`、`cpp/src/media_clock.cpp`（`VideoMediaClock`）与 `cpp/include/radar/sha256.hpp`：离线 `test_video` 优先采用单调 PTS（`pts_msec`），若出现恒零、非单调或无效值则在同一代内锁定回退至 `source_frame_idx / effective_fps`（杜绝零时间与帧号来回抖动），跳转/循环/回退递增 `stream_generation` 并重置追踪与滤波状态。墙钟仅用于耗时统计与非无头播放节流；实机 `hik` 与仿真 `ros2` `/clock` 语义保持不变。
- `radar_vision_cpp` 新增 `--debug-delay-ms N`（默认 `0`）验证负载无关性，`--diag-jsonl` 输出完整装甲漏斗（`armors_raw`/`armors_post_topk`/`armors_in_roster`/`armors_color_committed`/`armors_identity_voted`/`armors_used_for_projection`/`out_of_roster_armors`/`out_of_roster_labels`）、`frame_sha256` 及每目标 `anchor_px`/`source_used`/`layer`/`reject_reason`/`fallback_reason`/`observed_at`/`data_age_s`。
- 两端统一 `armors = armors_in_roster`（名册外编号如 `B2` 在进入身份投票前过滤，复现 `1500–1649` 7 帧 `B2` 差异），`projection.allow_out_of_roster_armor_geometry` 默认 `false`（允许在 R3 单独对照仅几何使用）。

R2 标定代次哈希绑定与边界严校验：
- `calibration_solver.save_calibration_bundle_atomic` 自动写入 `generation_id`、`npy_sha256`、`npz_sha256`，先落盘 `.npy`/`.npz` 再提交 `.meta.json`（失败自动回滚）。
- C++ `FieldProjector`（直接启动即生效）与 `python/preflight_check.py` 同步校验 `side`、`npy_sha256`、`map_mask_sha256`、`map_season`、`crop/scale`、`undistorted`（拒 `double_undistortion`）与 `image_width/height`；`competition` 模式拒收缺失 sidecar 的旧 `.npy`（离线/演示继续兼容标准 `1500x2800` 并标 `metadata_known=false`）。
- 图像越界像素返回 `image_out_of_bounds`（不再裁到边缘标有效），地面投影越界在查高地掩码前直接拒收 `out_of_bounds`（杜绝误切高地矩阵）。

R3 无偏几何对照与编译态 C++ 跟踪消融：
- `tools/eval_m2_anchors_and_geometry.py` 增 `--box-foot-ratio-q` 并标注“仅作敏感性演示”（`tests/test_r3_ablation_and_sensitivity.py` 证实 `q=0.85/0.92/1.00` 会翻转 `A2/A0/A1` 胜者，禁止用于选型）。
- 新增纯共享 `tools/eval_r3_tracker_ablation.py`，直接驱动编译态 `monocular_replay_cpp` 做单因素消融（PnX 历史平滑、`reset_filter_on_track_switch`、`gate_color_conflict`、`require_fresh_evidence_for_confirm`、`kalman`/`none`/`sliding_window_5`、`B0/B1/B2` 盲区 fail-safe）。
- 仿真端新增 `sim/scripts/eval_r3_real_det_geometry.py`（仅限仿真），基于 4036 条真实 OpenVINO 检测框与独立 3D 真值对照 `A0..A3` 与 `G0/G1/G2`；因远端坡沿/墙面跳变使 `G1`/`G2` 的 `>=160 cm`（128/148）高于 `G0`（19），比赛默认值维持 `car_bottom (0.5, 0.92)` + `G0`。

R4 同权重 Gazebo 长程验收（仅仿真端，详表见 [sim/README.md](sim/README.md)）：
- 启用 `R3` 盲区的 150 帧 `ultra1500` 关/开 `--sim-eval-topic` 阳性不变性通过（`measured=481`, `occlusion_hold=60`, `blind_prediction=15`, `recoveries=16`, `positive_slots=556`, `tol=0.01 cm`）。
- `--shared-neural`（**仅限仿真 `neural_v1`**）主矩阵红蓝各 3 次冻结与 3 次 `83.9–91.5 s` 巡逻（`drops_bytes=0`, `gt_poll=ok`）：敌方巡逻均值 `legacy` 为 `57.35 / 53.56 cm`（`>=160`: `73 / 35`），`fused` 为 `3.18 / 3.00 cm`（`>=160`: `0 / 0`）；独立机位 `rm27_s98_hd` 蓝巡 `fused` 因 `R1`（`234` 次 `>=160 cm`）升至 `70.06 cm`，`cad_mat` 默认权重留出显著退化；4 组 3×3 规则回放均解锁双倍易伤 1 次（`30.000 s`）。

R5 整机操作规程与复核交付报告：
- 完整单目设备预检、标定、配套录像验证、实时地图、诊断导出、异常恢复与回退流程见 [MONOCULAR_OPERATOR_SOP.md](docs/MONOCULAR_OPERATOR_SOP.md)。
- R0–R5 双分支配对提交、失败基线、Ultra 2025 三片段零差审计、R3 选型对照、R4 仿真验收与未验证项汇总见 [MONOCULAR_RECHECK_REPORT.md](docs/MONOCULAR_RECHECK_REPORT.md)。

T0–T1 丢失重连保护、按标签新鲜度与陈旧占槽释放（默认全关闭，见 [GEMINI_IDENTITY_RECHECK.md](docs/GEMINI_IDENTITY_RECHECK.md)）：
- 同步纯共享 `cpp/tests/test_t0_identity_reacquisition_cpp.cpp` 与 `tests/test_t0_identity_reacquisition.py`，覆盖低置信度 `LOST` 重连占槽饿死挑战者、错号刷新原身份新鲜度及 `monocular_replay_cpp` 读取 YAML `algorithm.identity.*`。
- `VehicleTrackerOptions`、`armor_roi.priority_reacq_budget`（默认 `0`）与 `IdentityOptions` 新开关默认全关闭；`docs/review/replay_identity_age.cpp` 基线回放继续与 `docs/review/r4_identity_age.json` 逐字节一致。

T2 单因素与双端离线身份消融：
- 新增纯共享 `tools/replay_identity_ablation.cpp`（`dual_branch=128/128 exact`），仿真端评估脚本 `sim/scripts/eval_t2_identity_ablation.py` 仅保留在 `sim/gazebo`。
- 最佳组合 `COMBO_challenger_revoke_lowonly`（`per_label_freshness + release_stale_on_challenger + revoke_unverified_reacq + reset_filter_on_track_switch + suspicious_reacq_lost_seconds=0.0`）通过全部 6 项 T2 离线门槛（`8g E: K=7831, ge160=33, mean=5.100 cm, maxWB=4f, hoB_R1 K=178`，零主机位/己方损失）；默认值维持关闭。

T3 无检测依赖三维可见性 `V` 与身份剥离几何基准（仅仿真端，详表见 [sim/README.md](sim/README.md)）：
- 新增 `visibility_eval.py`、`run_sim_matrix.sh`、`analyze_sim_matrix.py` 并升级 `eval_r3_real_det_geometry.py`：剥离身份误差后（`n=9314`）`G0` 仅 `4` 次 `>=160 cm`（端到端为 `37`），换机位蓝方真 `V_car=1088` 下车框匹配 `99.26%` 而身份召回 `75.74%`。

T4 跨机位动态 Gazebo 验收、盲测与异车型隔离（仅仿真端，详表见 [sim/README.md](sim/README.md)）：
- 56 组汇总（全部 `drops=0`, `gt_poll_non_ok=0`）：`rm27_s98_hd` 蓝巡 `fused` 三次重复下敌方 `>=160 cm` 由 `718` 降至 **`47`（`-93.5%`）**、均值 `73.97` → **`12.77 cm`**、`id_rec` `0.7435` → **`0.9274`**（`cand_hd_R_fus` 轻微副作用 `5→12`）；未调参盲测（`blind_crossing_2027` + `rm27_s98_hd_blind`）候选均 `ge160=0`；同用默认权重对比 `cad_mat`/`shared_2026` 证实域差占主导（`id_rec<=0.0068`）；开启候选 overlay 与 `blind_zone` 的 `ultra1500` 评分旁路不变性通过（`positive_slots=470`, `tol=0.01 cm`）。默认开关仍保持关闭。

T5 Ultra 2025 双端回放一致性与交付报告：
- 双端无 ROS Release `radar_vision_cpp` 对 Ultra 2025 `0/1500/3000` 三片段 × 默认关/候选开 × `delay=0/25` 共 24/24 对比全部 `PARITY OK`（`tol=0.01 cm`；`0` 为空场 `positive_slots=0`，`1500/3000` 强制 `--require-positive`，`1500 off/cand` `positive_slots=569/470`，`3000 off/cand` `350/349`）。因缺独立车心真值且 `1500 cand` 下 `R3` 活跃帧由 `142` 降至 `43`，默认保持关闭；完整 T0–T5 汇总、反例、回退命令与未验证项见 [IDENTITY_RECHECK_REPORT.md](docs/IDENTITY_RECHECK_REPORT.md)。

U0 身份撤销复活与单票抢槽前置行为测试（见 [GEMINI_IDENTITY_RECOVERY.md](docs/GEMINI_IDENTITY_RECOVERY.md)）：
- 同步纯共享 `cpp/tests/test_u0_identity_recovery_cpp.cpp`（修复后已接入 CTest `u0_identity_recovery`），修复前 `reacquisition_probe.py --check` 退出 `1`（`reissued_without_plate: [18, 20, 22, 24]`, `one_vote_takeover: [20, 21, 22, 23, 24]`），`test_u0_identity_recovery_cpp --mode enabled` 退出 `1`（`48` 处失败）。

U1–U2 按标签撤销边界与竞争者五项验证（全部开关默认关闭）：
- `IdentityTrackState` 维护 `revoked_at_frame`/`post_revoke_*`/`label_recent_frames`，撤销后禁止同帧/空帧/重复帧借旧票或槽位奖励复活，重认须经 `confirm_hits` 个不同新帧。
- `release_stale_on_challenger` 释放陈旧持有者前须通过颜色一致、新鲜、多帧独立计数（`>= max(challenger_min_frames, confirm_hits)`）、分数/可确认与可达/分配资格五项检查，阻止单票踢走持有者或空帧抢槽。
- 核验通过：`reacquisition_probe.py --check` 退出 `0`、`test_u0_identity_recovery_cpp` 双模式通过、`r4_identity_age.json` 默认关闭逐字节一致、CTest `55/55`；Ultra 2025 `1500` 消除虚假复活后 `identity`/`full` 同为 `R3: 21/17/112/38`（`off` 维持 `77/65/8/142`，`color3` 为 `52/17/81/69`）。

U3 位置续跟与身份授权解耦及时间窗 `compact_pair` 复核（全部默认关闭）：
- `VehicleTrackerOptions` 新增 `low_conf_position_keep_max_cost`（默认 `0.0`），超 `max_lost_low_reacq_seconds` 后仅在极紧代价内续跟位置并置 `reacq_unverified=true`；`VehicleColorMemory` 新增 `compact_pair_window_{enabled,frames,min_hits,require_model_agreement}`（默认关闭，错色或模型冲突立即清窗）。
- 同步纯共享 CTest `u3_color_and_reacq`（`sim/gazebo` CTest `56/56` 通过）。Ultra 2025 `1500–1649` 双端 `pos_keep_cwin` 零差通过（`433` 实测，`R3: 23/17/110/40`，`B4=122`, `R1=147`, `R4=141`）；无独立 GT，禁止以活跃数替代身份正确率。

U4 选型去静默开关、评估口径修正与未见盲测（默认开关全部保持关闭，详见 [sim/README.md](sim/README.md)）：
- 纯共享 `tools/replay_identity_ablation.cpp` 将 `tracker_replay` 升级为带虚列的严格 1-to-1 匈牙利 IoU 匹配，支持可选 `sim_position_cm`/`plate_team` 并输出 `tracker_replay_stats`。
- `sim/scripts/eval_t2_identity_ablation.py` 分离 `identity_only` 与 `tracker_replay` 家族、移除导出 overlay 的静默追加开关并生成 `.effective_config.json`；U1–U2 下 `COMBO_challenger_revoke_lowonly` 通过全部 6 项 R4 门槛（`K=7841, ge160=20, mean=4.698 cm, hoB_R1 K=188`）。
- 修正 `visibility_eval.py` 全场单次匹配、严格 `measured_targets.get(tgt)==tid` 及三维 `ArmorMountSpec` 射线遮挡（`mount_3d_raycast`），`sim_eval.py`/`analyze_sim_matrix.py` 保留未舍入 `err_lt_80`/`err_ge_160` 边界与合并加权统计。
- 新增 0.02 m CAD 审计通过的无碰撞未见盲测 `sim/scripts/blind_holdout_u4_2027.json`（`min_xy=1.3968 m`）并完成 34 组配对动态 Gazebo 验证（全部 `drops=0`）：`rm27_s98_hd` 蓝 `ge160 718→130`、红 `B4 ge160 5→0`（`K/G 0.9381→0.9470`），未见盲测蓝 `ge160 69→24`（`K/G 0.8886→0.9127`），但 `offset`/旧盲测与未见盲测红方仍有小幅权衡（`ho_R ge160 0→2`），故默认保持关闭。

U5 双端三片段实拍一致性与最终交付报告：
- 双端 Release `ROS2=OFF` `radar_vision_cpp` 对 Ultra 2025 `0/1500/3000` 三片段 × `{off, Cand A, Cand B}` × `{delay=0, 25 ms}` 共 **36/36** 对比（18 组 `main==sim` + 18 组 `d0==d25`）全部 `PARITY OK`（`tol=0.01 cm`；`clip0` 空场 `positive_slots=0`，`clip1500`: `569/465/465`，`clip3000`: `350/258/258`）。
- 全量校验：`sim/gazebo` Release CTest `ROS2=OFF/ON` 均为 `56/56`、clean conda pytest `323 passed, 1 skipped`、ROS pytest `319 passed, 5 skipped`、`monocular_probe.py` `6/6 OK`、`configs/sim.yaml` 预检通过。完整 U0–U5 报告、反例、回退方案与未验证项见 [IDENTITY_RECOVERY_REPORT.md](docs/IDENTITY_RECOVERY_REPORT.md)。

M0 双分支共享清单与离线回放工具（无 ROS 依赖，两端共用）：
- `configs/shared_monocular_manifest.json`：定义纯共享文件、混合适配文件、必需 README 与单端例外。
- `tools/dual_branch_sync_check.py`：只读核对 `main` 与 `sim/gazebo` 的纯共享文件 Git blob 一致性，支持 `--compare-replay` 逐帧比对两端回放输出。
- `tools/compare_replay_outputs.py`：逐帧比对离散状态/编号/拒绝原因、浮点误差（`<= 0.01 cm`）及整厘米结果。
- `monocular_replay_cpp`（由 `cpp/CMakeLists.txt` 构建）：读取离线检测 JSONL 并在无 ROS 环境下执行投影、跟踪与身份分配。

```bash
python3 tools/dual_branch_sync_check.py
PYTHONPATH=python:. PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q tests/test_m0_replay_and_sync.py
```

## 运行效果展示

以下为本机在 **纯 OpenVINO CPU** 模式下跑出的实际运行效果图：

### 1. 两级车辆检测 + 装甲板识别 + 灯条颜色校验

> 先用车辆模型框出全场机器人（蓝框），再把每台车裁出来送入装甲板模型认出编号（紫框），同时提取两侧灯条颜色做交叉验证，避免暗灯或数字反光导致误判阵营。

![车辆与装甲板识别效果](docs/images/vision_detection.jpg)

### 2. 多目标轨迹追踪模式（`tracker` + 动态 Batch）

> 开启 `tracker` 后，每帧先用卡尔曼滤波跟踪车框，再将所有车的 ROI 统一缩放到 `320×320` 拼成一个动态 batch（C++ 端为异步多流并行池）一次推理，相比 `1280×1280` 静态拼图大幅降低了 CPU 耗时。

![多目标追踪与动态 Batch 识别效果](docs/images/tracker_pipeline.jpg)

### 3. RMUC 2027 赛场双层单应性投影小地图

> 将识别到的机器人底部落点按地面层 / 高地层两套透视矩阵投影到赛场地图（空心圆代表己方，实心圆代表敌方）。仓库已内置 **RMUC 2027** 与 **RMUC 2026** 两套官方俯视地图与高度掩码，可在 `config.yaml` 中直接切换。

![RMUC 2027 赛场地图投影效果](docs/images/map_projection.jpg)

---

## 系统视觉链路

```mermaid
flowchart LR
  CAM["取图<br/>海康 MVS / USB / 测试视频"] --> CAR["车辆检测<br/>OpenVINO 640x640 (GPU)"]
  CAR --> ROI["裁剪每辆车 ROI"]
  ROI --> ARM["装甲板识别<br/>320x320 异步多流 (NPU/GPU)"]
  ARM --> CLR["灯条颜色校验 + 连续帧确认"]
  CLR --> PRJ["双层单应性投影<br/>地面层 / 高地层掩码"]
  PRJ --> FLT["滑窗 / 门控卡尔曼滤波 + 盲区预测"]
  FLT --> TX["坐标输出<br/>ROS 2 / 串口"]
```

### 运行方案对比

| 运行方式 | 装甲板推理方式 | 适用场景 |
| --- | --- | --- |
| **C++17 核心 `radar_vision_cpp`（主力推荐）** | `320×320` OpenVINO 异步多流并行（`THROUGHPUT`，默认 `car→GPU`、`armor→NPU` 异构分工并支持 `NPU → GPU → CPU` 自动回退） | 赛场主力运行：零 PyTorch 运行时开销，内置 `PrePostProcessor`（`u8 NHWC BGR` 硬件融合预处理）、`.runtime/ov_cache` 编译缓存、自适应半透明 HUD 与可选跳帧复检（`refresh_interval`），支持海康 MVS C++ SDK 与 ROS 2 遥测 |
| Python `python/main.py`（`tracker`） | `320×320` 动态 batch 一次推理（默认 `GPU`） | 调试对照、离线录像与比赛启动台联动 |
| Python `python/main.py`（`legacy`） | `1280×1280` 静态拼图推理 | 逐帧确认对照基线 |

### GPU + NPU 异构推理架构与历史性能（纯 FP16 无量化）

> 下表保留旧版 225H 环境记录。当前车体同步推理后，装甲模型并发处理同一帧的多个 ROI，主循环等待本帧结束。设备配置只代表请求，核对启动日志确认实际设备。跨帧推理重叠和新版 225H 性能需要另行验证。

在不做任何模型量化（保留原模型 FP16 IR 精度）的前提下，C++17 核心针对 Intel Core Ultra（Arc 核显 + AI Boost NPU）做了如下工程优化：

1. **异构设备分工（`car → GPU`、`armor → NPU`）**：
   - `car` 模型（`640×640` 单请求 `LATENCY`）计算密度高，放在 **Intel Arc GPU** 上单帧推理仅 `6.47 ms`（NPU 为 `11.51 ms`）；
   - `armor_batch` 模型（`320×320` 多车异步 `THROUGHPUT`）并发小请求多，放在 **Intel NPU** 上可避开核显调度开销，8 车异步 `22.99 ms`（4 车 `11.75 ms`、2 车 `7.18 ms`，显著快于 GPU 异步的 `32.64 ms`），同时避免与桌面渲染争抢核显队列；
   - 支持 **`NPU → GPU → CPU` 自动回退**：老款无 NPU 或未启用权限的机器也可无缝运行。
2. **零量化管线加速细节**：
   - **OpenVINO `PrePostProcessor` + 零拷贝 Letterbox**：将 BGR→RGB、转 `f32`、除以 `255` 和 NHWC→NCHW 融合进计算图内执行，CPU 侧仅做直接写入 tensor 内存的 `u8` letterbox 缩放；
   - **共享 `ov::Core` + `.runtime/ov_cache` 缓存**：避免重复初始化并缓存 GPU/NPU kernel 编译产物，显著缩短二次启动时间；
   - **确认目标跳帧复检（可选）**：通过 `algorithm.armor_roi.refresh_interval` 控制已确认身份车辆的装甲板复检间隔（`1`=每帧全检；设为 `2~3` 时未确认车辆仍每帧检测，已锁定目标间隔复检并保留证据分）；
   - **`--headless` 模式免渲染**：命令行无界面测试（且未指定 `--save-dir`）时跳过相机与地图绘图拷贝。

**实测性能对比（Intel Core Ultra 5 225H，Ubuntu 22.04，OpenVINO 2025.3，纯 FP16 无量化）**：

| 测试场景 | 优化前（纯 CPU） | 优化后（GPU + NPU，全帧全检 `refresh_interval=1`） | 开启 3 帧复检（`refresh_interval=3`） |
| --- | --- | --- | --- |
| **8 车满载静态图**（`3072×2048`，7 个确认目标完全一致） | `137.9 ms` (**7.25 FPS**) | `39.3 ms` (**25.42 FPS**，**3.5×**) | `28.5 ms` (**35.07 FPS**，**4.8×**) |
| **测试视频 `ultra2025_match.mp4`**（`1300×900`，第 100 帧起） | `70.4 ms` (**14.20 FPS**，0 装甲板) | `15.4 ms` (**64.95 FPS**，**4.6×**) | — |

可在 [config.yaml](config.yaml) 中随时调整异构设备与复检间隔：

```yaml
algorithm:
  armor_roi:
    refresh_interval: 1        # 1=每帧全检；设为 2~3 可进一步提升多车帧率

inference:
  openvino_device: 'GPU'       # Python 端推理设备，同时作为 C++ 端默认回退设备
  car_openvino_device: 'GPU'   # C++ 车辆检测设备（Core Ultra 推荐 GPU）
  armor_openvino_device: 'NPU' # C++ 装甲板异步池设备（Core Ultra 推荐 NPU，不可用自动回退 GPU/CPU）
  openvino_cache_dir: '.runtime/ov_cache'
```

---

## 快速上手

### 1. Intel 核显（iGPU）与 NPU 驱动安装（Ubuntu 22.04 + Core Ultra）

Ubuntu 22.04 默认软件源中的 OpenCL 驱动版本过旧，无法支持 Intel Core Ultra（Arrow Lake）核显与 NPU。若需启用 GPU + NPU 硬件加速，请先确保系统为 **Ubuntu 22.04（Jammy）且 Linux 内核 ≥ 6.8（HWE 内核已自带 `i915` 核显与 `intel_vpu` NPU 内核驱动）**，然后运行仓库内置脚本一键安装用户态驱动与设备权限：

```bash
sudo bash scripts/install_intel_gpu_npu.sh
# 安装完成后请重新登录终端（或执行 newgrp render）使 render 用户组权限生效
```

该脚本安装的具体驱动与权限配置如下（不修改 Linux 内核）：

| 硬件单元 | 驱动/组件包 | 版本与来源 | 作用 |
| --- | --- | --- | --- |
| **Intel Arc 核显 (iGPU)** | `intel-opencl-icd` | `25.18.33578.15-1146~22.04`（Intel 官方 `jammy unified` 源） | Intel OpenCL 核显推理运行时 |
| **Intel Arc 核显 (iGPU)** | `libze-intel-gpu1`、`libze1` | `25.18.33578.15-1146~22.04` / `1.21.9.0-1136~22.04` | Intel Level Zero 核显驱动与加载器 |
| **核显配套编译库与工具** | `libigc2`、`libigdfcl2`、`intel-igc-cm`、`libigdgmm12`、`clinfo` | Intel `jammy unified` 源 / Ubuntu Universe | OpenCL/Level Zero 内核编译、显存管理与设备查询 |
| **Intel AI Boost (NPU)** | `intel-driver-compiler-npu` | `v1.26.0`（GitHub `intel/linux-npu-driver` `ubuntu2204` 版） | NPU 模型编译器 |
| **Intel AI Boost (NPU)** | `intel-fw-npu` | `v1.26.0` | NPU 运行固件 |
| **Intel AI Boost (NPU)** | `intel-level-zero-npu` | `v1.26.0` | Level Zero NPU 用户态驱动 |
| **设备访问权限** | `usermod -aG render,video` + `/etc/udev/rules.d/10-intel-vpu.rules` | 系统配置 | 允许普通用户访问 `/dev/dri/renderD128` 与 `/dev/accel/accel0`（`root:render 0660`） |

> 注：若部署在 **Ubuntu 24.04**，需改用 `noble` 软件源和 `ubuntu2404` 对应的 NPU 安装包；若部署在无 NPU 的老款 Intel NUC 上，同样可执行该脚本启用核显，`radar_vision_cpp` 会自动将 `armor_openvino_device: 'NPU'` 回退至 `GPU`/`CPU`。

验证 OpenVINO 是否识别到 `GPU` 与 `NPU`：

```bash
source /opt/intel/openvino2025.3/setupvars.sh
python3 -c "import openvino as ov; c = ov.Core(); print(c.available_devices)"
# 预期输出包含: ['CPU', 'GPU', 'NPU']
```

### 2. 编译与运行 C++17 核心（推荐）

依赖：OpenVINO Runtime（推荐 `2025.3+` / `2026`，CMake 会自动扫描 `/opt/intel/openvino*/runtime/cmake`）、OpenCV、Eigen3、yaml-cpp、nlohmann-json；可选海康 `/opt/MVS` SDK 与 ROS 2 Humble。

```bash
# 1. 加载 OpenVINO（若使用 ROS 2 遥测，请先 source /opt/ros/humble/setup.sh）
source /opt/intel/openvino2025.3/setupvars.sh

# 2. 编译（如需开启 ROS 2 遥测发布或 Gazebo 仿真取图，追加 -DRADAR_ENABLE_ROS2=ON）
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build cpp/build -j

# 3. 运行（自动读取 config.yaml，显示 img 与 map_main 双窗口，img 左上角内置 HUD，按 q 或 Esc 退出）
./cpp/build/radar_vision_cpp --config config.yaml

# 4. 无界面测试模式（运行 15 帧并打印各阶段耗时）
./cpp/build/radar_vision_cpp --config config.yaml --headless --frames 15
```

### 3. Python 环境安装（用于标定工具、模型转换、启动台与单元测试）

```bash
git clone https://github.com/abing-coder/RM27_Radar.git
cd RM27_Radar

conda create -n radar python=3.10 -y
conda activate radar
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-nuc.txt "setuptools<81"
```

> 说明：YOLOv5 工具模块依赖 `pkg_resources`，因此需固定 `setuptools<81`。

### 4. 模型转换（仓库已内置 OpenVINO FP16 IR 模型）

```bash
python tools/onnx2openvino.py
```

会在 `models/` 下生成：
- `models/car_openvino_model/`（车辆检测）
- `models/armor_openvino_model/`（静态装甲板模型）
- `models/armor_batch_openvino_model/`（动态 batch 装甲板模型）

### 5. 切换 2027 / 2026 赛季地图

在 [config.yaml](config.yaml) 中修改 `global.map_season` 即可在 **C++ 主程序**、**Python 主程序** 和 **标定工具** 中同步切换：

```yaml
global:
  state: 'B'          # 己方阵营 'R' / 'B'
  map_season: '2027'  # 可选 '2027'（2027 新赛季）、'2026'（2026 赛季）、'ultra2025' 或留空使用 map_images
```

### 6. 赛前现场标定与 Python 调试入口

```bash
# 打开 PyQt5 双层单应性现场标定界面（支持“地图预制”快速复标）
python python/calibration.py

# 启动 Python 比赛主程序或图形化启动台
python python/main.py
python python/launcher.py

# 运行全套单元测试（若终端已 source ROS 2 Humble，需禁用 ROS 自带的 pytest 插件自动加载）
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests -v
```

### 7. Gazebo 11 + ROS 2 Humble 2027 仿真环境

仓库已集成基于官方 **RMUC 2027 3D CAD 场地** 的 Gazebo 11 + ROS 2 Humble 仿真环境（含红/蓝方雷达基座视角相机 `/radar/camera/image_raw`、默认红蓝各 1、3、4、7 号共 8 台地面机器人、精确解析标定矩阵及实时真值误差评估）：

```bash
# 1. 先开启 ROS 2 编译 C++ 核心
source /opt/ros/humble/setup.bash
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release -DRADAR_ENABLE_ROS2=ON
cmake --build cpp/build -j

# 2. 一键启动蓝方雷达基座 Gazebo 仿真 + 机器人巡逻 + C++ 视觉核心 + 真值误差评估
./scripts/sim_radar.sh --side B

# 切换红方视角 / 无界面测试 / 仅启动仿真做交互式标定演练
./scripts/sim_radar.sh --side R
./scripts/sim_radar.sh --side B --headless
./scripts/sim_radar.sh --side B --calibrate
```

---

## RMUC 2027 赛季适配清单

- [x] **Intel NUC 纯 OpenVINO 推理与 C++17 核心重构**：完成全流程 OpenVINO 适配及 C++17 异步多流实时视觉核心。
- [x] **2027 新赛季地图与高度掩码**：基于 RMUC 2027 官方场地尺寸与渲染图构建 `assets/maps/2027/`（支持与 `2026` 地图一键切换）。
- [ ] **2027 新兵种与装甲板数据集适配**：针对 2027 赛季取消 2 号工程机器人、1 号重装机器人换装小装甲板，重训并更新 `configs/armor.yaml` 与检测模型；同步升级中央 200 mm 梯形高地三层投影或 3D PnP 射线定位。
- [ ] **2027 裁判系统协议升级**：配合无线电通信端升级 `0x0121`（13 字节，支持自适应装甲加固指令）与 `0x020E`（8 字节），并补全 C++ 端异步录像与串口通信。

---

## 目录结构

```text
RM27_Radar/
├── cpp/                          # C++17 原生 OpenVINO 实时视觉核心（CMake 工程）
│   ├── CMakeLists.txt
│   ├── include/radar/            # 检测、追踪、投影、滤波、取图、遥测头文件
│   └── src/                      # 核心实现与 radar_vision_cpp 入口
├── python/                       # Python 运行时、标定、启动台与算法工具模块
│   ├── main.py                   # Python 视觉主程序
│   ├── calibration.py            # PyQt5 双层单应性现场标定界面
│   ├── launcher.py               # PyQt5 比赛启动台
│   ├── tracking/                 # Python 版轨迹追踪与流水线
│   └── ...                       # 颜色校验、串口、录像、存储与状态管理模块
├── tools/                        # 离线工具脚本（模型转换与掩码绘制）
│   ├── onnx2openvino.py          # 一键转 OpenVINO IR 模型（含动态 batch）
│   ├── onnx2engine.py            # TensorRT 转换脚本（保留兼容）
│   ├── export.py                 # YOLOv5 模型导出脚本
│   └── make_mask.py              # 交互式高度掩码绘制工具
├── assets/                       # 静态视觉资产
│   ├── maps/2027/                # RMUC 2027 俯视图、红蓝标定底图与无损高度掩码
│   ├── maps/2026/                # RMUC 2026 赛季地图资产（保留兼容）
│   ├── calibration/              # 默认仿射标定矩阵 (.npy/.npz) 与预制点位 JSON
│   └── test_images/              # 离线测试图像
├── configs/                      # 模型类别配置文件（car.yaml / armor.yaml）
├── models/                       # 检测权重与 OpenVINO IR 模型目录
├── utils/                        # YOLOv5 基础工具库
├── third_party/                  # 第三方 SDK 绑定（海康 MvImport / MvImport_Linux）
├── scripts/                      # Intel GPU/NPU 驱动安装、udev 规则与开机自启脚本
├── docs/images/                  # 文档运行效果图
├── sim/                          # RMUC 2027 Gazebo 11 + ROS 2 仿真资产、世界与真值评估节点
├── tests/                        # 单元测试集（python -m pytest tests -v）
├── raw/                          # 本地大型数据集、测试视频与官方 STEP CAD 模型（已 gitignore）
├── config.yaml                   # 全局运行配置文件
├── pyproject.toml                # pytest 配置（pythonpath = ["python", "."]）
├── requirements-nuc.txt          # Intel NUC 纯 CPU/OpenVINO 依赖清单
├── LICENSE                       # MIT 开源许可声明
└── README.md
```

---

## 开源引用与致谢

本项目由 **珠海科技学院 征途 Uprising 战队** 维护开发，遵循 **MIT License** 开源（其中 `models/`、`utils/`、`tools/export.py` 等 YOLOv5 基础组件保留原 GPL-3.0 协议声明；海康 SDK 绑定保留厂商原有版权条款）。

本项目参考、引用或集成了以下优秀开源项目，特此致谢：

1. **[JNU-SHARK/shark-radar-vision](https://github.com/JNU-SHARK/shark-radar-vision)**（MIT License）  
   本项目的上游基础工程，提供了双级 YOLO 识别、灯条几何与像素颜色防抖校验、双层单应性投影、轨迹追踪流水线、PyQt5 标定工具与比赛启动台等核心设计。
2. **HKUST ENTERPRIZE**（MIT License）  
   级联轨迹追踪与基于槽位的机器人身份分配算法参考来源。
3. **[ultralytics/yolov5](https://github.com/ultralytics/yolov5)**（GPL-3.0 License）  
   提供目标检测网络结构、预处理/后处理工具与 ONNX/OpenVINO 导出框架。
4. **[openvinotoolkit/openvino](https://github.com/openvinotoolkit/openvino)**（Apache-2.0 License）  
   提供 Intel NUC 平台高性能 CPU/iGPU 同步与异步多流深度学习推理引擎。
5. **[OpenCV](https://opencv.org/)**、**[Eigen](https://eigen.tuxfamily.org/)**、**[yaml-cpp](https://github.com/jbeder/yaml-cpp)**、**[nlohmann/json](https://github.com/nlohmann/json)**  
   为 C++17 实时视觉核心提供图像处理、矩阵滤波、配置解析与遥测序列化支持。
6. **[abing-coder/RM27_DRONE](https://github.com/abing-coder/RM27_DRONE)**  
   提供 RMUC 2027 赛季官方 STEP CAD 转换的 Gazebo 3D 场地模型与静态基础装甲板材质。
