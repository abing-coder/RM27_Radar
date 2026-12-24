# Gazebo 单目雷达仿真

从雷达站相机观察红蓝双方各四辆车，同时对照 Gazebo 实际位置和视觉定位结果。先按[项目首页](../README.md)完成编译。以下命令从仓库根目录运行。

## 查看位置

```bash
source /opt/ros/humble/setup.bash
bash scripts/sim_radar.sh --side B --no-gazebo-gui --compare-map
```

青色空心圈是与图像时间对齐的实际位置，橙色点是视觉实测，白线连接同编号的两个位置。紫色叉号表示遮挡保持或盲区预测。按 Ctrl+C 结束仿真。

- 将 `--side B` 改为 `--side R` 可切换到红方机位。加 `--freeze` 可固定车辆，便于核对错号和投影。
- 默认使用 `rules_2027_8car` 和基础车模。加 `--scene match_2027` 可查看接近比赛节奏的路线。
- 加 `--shared-neural` 可使用本地共享车模和仿真专用权重，巡逻默认切换到 `match_2027`。此项需要额外资产，基础演示无需下载这些文件。仿真权重仅供本分支使用。

## 保存一次无界面测试

```bash
out=$(mktemp -d)
bash scripts/sim_radar.sh --side B --headless --frames 60 --compare-map \
  --run-dir "$out/run" --eval-jsonl "$out/eval.jsonl" --save-dir "$out"
echo "$out"
```

打开 `sim_compare.png` 查看最后一帧对照，用 `eval.jsonl` 逐帧核对。运行配置保存在 `run/sim.yaml`。并行运行时请另设独立的 `--ros-domain-id` 和 `--gazebo-port`。如需对比调度与帧龄，可加 `--schedule serial|pipeline`、`--timeline-jsonl "$out/timeline.jsonl"`，或通过 `RM27_RADAR_CPP_BIN` 指定对应分支的构建产物。离线配对测试使用本分支的二进制，省略比赛配置参数。详见[测试与回退方法](../docs/SETUP.md)。

**怎么看误差**　均值只统计取得同帧真值的实测位置。错号会拉大误差，漏检也可能让均值看起来很小。请同时看配对数和覆盖率。没有有效配对时，空值不表示零误差。仿真结果不能代替实车测试。

遮挡时即使编号正确，车框也可能跨越两辆车。用 `python3 -B docs/review/red_plate_probe.py` 可离线复查一组红方观测，需要 NumPy、SciPy 和 C++ 编译依赖。`--shared-neural` 默认的 `shared_fused` 定位已启用车板关联与地形门控选层；如需对照旧行为或一键回退，请追加 `--no-occlusion-aware`（或在配置中设 `projection.occlusion_aware: false`）。[单目遮挡实验报告](../docs/MONOCULAR_OCCLUSION_REPORT.md)

复查丢车后错号时，可加 `--identity-overlay-yaml configs/sim_identity_ca_h1.yaml`，省略即恢复默认。该配置保留低置信度重连检查，间隔设为 `0` 会关闭高置信度重连的时长检查。可用[固定轨迹回放](../docs/GEMINI_MONOCULAR_REACQUISITION.md)比较错号和漏报。

[技术参考与历史实验](REFERENCE.md) · [机械模型与场地来源](../docs/ACKNOWLEDGMENTS.md)
