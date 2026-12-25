# Gazebo 单目雷达仿真

仿真仅保留高真实度单模式，从雷达站高清相机观察红蓝双方各四辆车（1、3、4、7 号），同时对照 Gazebo 实际位置和视觉定位结果。先按[项目首页](../README.md)完成 ROS 2 模式 C++ 编译。以下命令从仓库根目录运行。

## 默认配置与启动

默认组合固定为：`match_2027` 比赛路线、`shared_2026` 共享 CAD 车模、`realistic` 光照、`rm27_s98_hd_offset` 侧移高清机位（3200×2000）与隔离标定、仿真专用 OpenVINO 车体/装甲双检测器、`shared_fused` 融合定位（遮挡感知默认开启）、`compare-map` 真值对照地图与 `serial` 调度。

```bash
source /opt/ros/humble/setup.bash
bash scripts/sim_radar.sh
```

`bash scripts/start_launcher.sh` 中的「仿真控制台」直接调用同一脚本，默认配置一致，不提供旧模式或自动回退。

- 青色空心圈是与图像时间对齐的实际位置，橙色点是视觉实测，白线连接同编号的两个位置，紫色叉号表示遮挡保持或盲区预测。按 Ctrl+C 退出。
- 常用参数：`--side B|R` 切换蓝/红方，`--freeze` 固定车辆（仍使用同一出生位与车模），`--no-gazebo-gui` 仅显示相机与地图，`--camera-profile rm27_s98_hd` 切换标准中心机位，`--no-occlusion-aware` 关闭遮挡关联与门控回退旧选层，`--identity-overlay-yaml configs/sim_identity_reacq_guard.yaml` 启用身份保护组合。只测试冲突门控的影响时，可用 `configs/sim_identity_ca_h1.yaml` 对照。移除整个参数及路径即可恢复默认。
- `--shared-neural` 保留为兼容空操作，不会覆盖显式 `--camera-profile`。`--scene rules_2027_8car`、`--scene candidate_c2`、`--scene legacy`、`--robot-profile basic`、`--camera-profile legacy_4p3m`、`--lighting-profile legacy`、`--shared-demo` 与 `--sim-dotmatrix-dir` 均已退役，脚本会在启动 Gazebo 前报错退出。

## 外部资产准备与缺件排查

第三方网格与仿真权重不入 Git，默认读取 `$RM27_ASSET_CACHE_DIR`（未设置时为 `~/.cache/rm27-radar-assets`），支持 `--asset-cache-dir` 与 `--neural-dir` 覆盖：

- 共享 CAD 网格（`<cache>/shared_2026/`）：需含 `manifest.json` 及 `dark.stl`、`rubber.stl`、`carbon.stl`、`aluminum.stl`、`shell.stl`（通过校验 SHA-256）。按 [REFERENCE.md](REFERENCE.md) 中本地重建步骤准备原始 STEP 文件后，运行 `sim/scripts/convert_shared_robot.py` 生成。
- 仿真检测模型（`<cache>/neural_v1/models/`）：需含 `manifest.json`（`car_hw=[480,768]`、`roi=160`）以及 `car.{xml,bin,yaml}`、`armor.{xml,bin,yaml}`。使用 `sim/scripts/collect_neural.py` 采集静止八车训练图，再用 `sim/scripts/train_neural.py` 导出 OpenVINO 模型。

CLI 与控制台共用 `sim/scripts/sim_assets.py` 做启动前校验：缺文件或校验不一致时，CLI 在启动 Gazebo 前非零退出并打印缺失路径，控制台禁用启动按钮并提示准备方法；禁止回退基础车模、旧标定或比赛权重。每次运行都会在隔离运行目录生成世界、模型与 `arrays_sim_{blue,red}.npy`，并校验 `camera_profile.json` 哈希。

## 虚拟机位标定

正常仿真使用机位对应的标定，启动时生成 `worlds/arrays_sim_blue.npy`、`worlds/arrays_sim_red.npy` 和 `worlds/camera_profile.json`。脚本核对机位与矩阵哈希，再将路径写入本次运行的 `sim.yaml`。切换阵营或机位时由脚本重新准备，无需在仓库中修改标定文件。

要练习手动选点，先按首页准备车模和权重。打开图形桌面，确保运行脚本的 Python 可同时导入 `rclpy`、`cv2` 和 `PyQt5`。给每次练习分配新目录，以便留存结果。

```bash
source /opt/ros/humble/setup.bash
out=$(mktemp -d)
echo "$out"
bash scripts/sim_radar.sh --side B --calibrate --no-gazebo-gui --run-dir "$out"
```

1. `--calibrate` 会冻结车辆，从 `/radar/camera/image_raw` 取图并启动标定程序。此时视觉主程序不运行，评估日志暂时没有视觉数据属于正常现象。
2. 本例己方蓝色，在「对方」处确认红方，按「开始标定」。在 2027 画面和对应地图各点同一个地面转角，完成白色 0–5 号点。按「切换高度」，在高台水平面重复绿色 0–5 号点。避开斜坡和车身。参见[有编号的录像示例](../docs/CALIBRATION.md)，只参考选点方法。
3. 点击「保存计算」后检查终端打印的文件路径。蓝方输出位于 `$out/worlds/`，文件为 `arrays_sim_blue.npy`、`arrays_sim_blue_points.npz`、`arrays_sim_blue.meta.json`。红方对应 `red`。
4. 手动保存会替换本次目录中对应阵营的矩阵，原机位清单记录的是自动生成时的哈希。手动结果仅留在本次目录，下一次常规启动会重新生成机位标定。请另存实验结果，避免在同一目录重复启动。

**已知问题**　在 ROS 2 Humble 和 Xvfb 下，手动标定窗口按 `Esc` 取消时可能出现 `terminate called without an active exception`，退出码为 134。启动脚本在选点前就会生成矩阵，目录中存在 `.npy` 不能证明手动保存成功。请检查终端的保存日志和配套文件。常规仿真使用自动标定即可，练习手动保存可按[离线录像教程](../docs/CALIBRATION.md)操作。

## 保存一次无界面测试

```bash
out=$(mktemp -d)
bash scripts/sim_radar.sh --side B --headless --frames 60 --compare-map \
  --run-dir "$out/run" --eval-jsonl "$out/eval.jsonl" --save-dir "$out"
echo "$out"
```

打开 `sim_compare.png` 查看最后一帧对照，用 `eval.jsonl` 逐帧核对，运行配置保存在 `run/sim.yaml`。并行运行时请另设独立的 `--ros-domain-id` 和 `--gazebo-port`。如需对比调度与帧龄，可加 `--schedule serial|pipeline`、`--timeline-jsonl "$out/timeline.jsonl"`，或通过 `RM27_RADAR_CPP_BIN` 指定构建产物。离线回放可直接运行 `./cpp/build/radar_vision_cpp --config configs/offline_video_template.yaml`（支持 `--video PATH`/`--image PATH` 并打印 `[Startup]` 摘要），共享离线复核命令为 `python3 -B tools/offline_acceptance.py --check-windows`。离线配对与回退方法见[测试与回退说明](../docs/SETUP.md)。

**怎么看误差**　均值只统计取得同帧真值的实测位置。错号会拉大误差，漏检也可能让均值看起来很小，请同时看配对数和覆盖率。没有有效配对时，空值不表示零误差。仿真结果不能代替实车测试。

巡逻时可按下表阅读终端中的 `[StageB]` 行。仿真时钟回退后会开启新的统计周期。

| 字段 | 如何理解 |
| --- | --- |
| `N`、`G`、`M`、`P` | 当前周期内按帧和车号累计的应有样本数、有有效真值的样本数、视觉实测数、配对成功数 |
| `gt_rate`、`cov` | 当前周期的真值可用率 G/N 与配对覆盖率 P/G。覆盖率受遮挡等因素影响，不能当作检测召回率 |
| `pair_rate` | 近期窗口内实测样本中成功配对的比例。该窗口与上面的累计计数可能覆盖不同时段 |
| `mean_cm`、`med_cm`、`p95_cm` | 近期窗口内已配对实测的平均误差、中位误差、95 分位误差，单位为厘米 |

遮挡时即使编号正确，车框也可能跨越两辆车。用 `python3 -B docs/review/red_plate_probe.py --check` 可离线复查红方 B4 与正常对照样本。[单目遮挡实验报告](../docs/MONOCULAR_OCCLUSION_REPORT.md)

[技术参考与历史实验](REFERENCE.md) · [机械模型与场地来源](../docs/ACKNOWLEDGMENTS.md)
