# Intel Core Ultra 5 225H NUC 现场上机操作卡（单页）

本卡仅列出 **目标赛场设备** 尚待现场完成的验收项。缺少硬件时以下项目统一标记为 **未上机**，严禁以开发机 CPU 数据替代实机结论。

| 序号 | 验收项目 | 当前状态 | 现场执行命令 / 检查点 | 验收门限 |
|---:|---|---|---|---|
| 1 | NUC 225H iGPU (Arc 130T) 驱动与 OpenVINO GPU 插件 | **未上机** | `./cpp/build/radar_vision_cpp --probe-devices --config configs/offline_video_template.yaml` | 枚举列表含 `GPU` 且 `cache_writable=true` |
| 2 | NUC 225H Intel AI Boost NPU 驱动与 OpenVINO NPU 插件 | **未上机** | 同上，核对 `available_devices` | 枚举列表含 `NPU`（若未就绪须显式记录不可用，禁止伪装成 CPU） |
| 3 | NUC 异构配对基准（比较 `CPU+CPU`、`GPU+CPU`、`GPU+NPU` 的串行与流水） | **未上机** | `python3 tools/nuc_benchmark.py --mode paired --video raw/ultra2025_radar_data/ultra2025_match.mp4 --start-frame 1500 --warmup-frames 20 --frames 150 --repeats 3 --pool-size 16 --layouts CPU+CPU,GPU+CPU,GPU+NPU --deploy-config configs/competition.yaml --cpp-bin ./cpp/build/radar_vision_cpp --out-dir .runtime/nuc_bench_225h` | 实际设备与请求池一致、3 对均零差异且满足工程门槛，输出 `recommended_overlay.yaml`（`auto_apply: false`） |
| 4 | 海康工业相机 MVS SDK 安装与实机抓帧 | **未上机** | `ls /opt/MVS/lib/64/libMvCameraControl.so && bash scripts/build_v1.sh --ros2 on` | 控制台“海康工业相机”选项解锁，序列号匹配且连续 5 分钟零掉帧 |
| 5 | 2027 真实赛场双层/多区单目标定与留出验证 | **未上机** | 在控制台 Tab 3 或 `python3 python/calibration.py --config <会话副本>` 完成标定 | 生成 `.npy` 及对应 sidecar JSON（含掩码哈希、阵营、赛季），独立留出点误差可接受 |
| 6 | 无线电 ROS 2 桥接与 0x0305 / 0x020C 实机联调 | **未上机** | 在授权调试窗口内执行赛场通信联调 | 四态灯依次点亮：`进程运行 -> 遥测就绪 -> 外部桥接 -> 裁判确认`；4.8 Hz 限频生效 |
| 7 | 7 分钟连续烤机稳定性与温度/降频检查 | **未上机** | 运行连续 420 s 会话并生成 `session_report.py` 报告 | `drops=0`、无 OOM、无崩溃、FPS 波动在允许范围 |

## 设备基准

发布包不含比赛录像。使用仓库示例时将原录像与同级 calibration 文件夹一同放入 `raw/ultra2025_radar_data/`。使用自己的录像时替换 `--video`、`--start-frame` 并传 `--config 匹配标定的离线配置.yaml`。单轮 `--mode screen` 只输出初筛意见（`screen_candidate.yaml`），不生成正式推荐文件。正式选型必须使用 `--mode paired --repeats 3 --warmup-frames 20 --frames 150`，严格校验实际设备、实际请求池、帧序时间戳和 `compare_replay_outputs.py --require-measured` 一致性。两阶段先比较各布局的 `serial`，再比较胜出布局的 `pipeline`；帧龄定义仅量到软件发布打点（非裁判接收延迟）。无合格参照或样本不足时清理旧推荐并返回非零退出码。日志见输出目录下的 `benchmark.json`、`benchmark.csv` 与 `benchmark_summary.md`。

## 现场上机最短流程
1. 拉取发布包并校验 `MANIFEST.json` 中 SHA-256。
2. 安装/检查 `/opt/MVS`、OpenVINO Runtime 及 GPU/NPU 驱动。
3. 运行 `bash scripts/build_v1.sh --ros2 on --test`（或直接使用已验证发布包）。
4. 运行 `--probe-devices` 与上表第 3 项 `--mode paired` 命令确定设备布局与调度。
5. 运行 `python3 python/protocol_selftest.py --json` 确认协议回环全通过。
6. 完成 2027 场地标定并核验 sidecar 元数据，**不覆盖**受控历史标定备份。
7. 执行 420 s 稳定性测试与（授权后）裁判链路联调，填写实测记录并归档 `.runtime/sessions/`。

## 回退策略
- 任一 `pipeline` 或异构设备异常：立即切回 `--schedule serial --car-device CPU --armor-device CPU`。
- 任一新标定异常：在 Tab 3 或文件层面恢复上一份经过校验的 `.npy` + sidecar 备份。
- 任一外部桥接异常：保持 `referee.transport: disabled` 进行离线录播排查，严禁盲目接入正式裁判链路。
