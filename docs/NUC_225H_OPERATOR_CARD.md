# Intel Core Ultra 5 225H NUC 现场上机操作卡（单页）

本卡仅列出 **目标赛场设备** 尚待现场完成的验收项。缺少硬件时以下项目统一标记为 **未上机**，严禁以开发机 CPU 数据替代实机结论。

| 序号 | 验收项目 | 当前状态 | 现场执行命令 / 检查点 | 验收门限 |
|---:|---|---|---|---|
| 1 | NUC 225H iGPU (Arc 130T) 驱动与 OpenVINO GPU 插件 | **未上机** | `./cpp/build/radar_vision_cpp --probe-devices --config configs/offline_video_template.yaml` | 枚举列表含 `GPU` 且 `cache_writable=true` |
| 2 | NUC 225H Intel AI Boost NPU 驱动与 OpenVINO NPU 插件 | **未上机** | 同上，核对 `available_devices` | 枚举列表含 `NPU`（若未就绪须显式记录不可用，禁止伪装成 CPU） |
| 3 | NUC 异构并发基准矩阵 （车体在前，优先比较 GPU+NPU、GPU+CPU 和 CPU+CPU 的串行与流水） | **未上机** | `python3 tools/nuc_benchmark.py --out-dir .runtime/nuc_bench_225h --frames 150` | 稳态 FPS 满足现场需求，`serial` vs `pipeline` 输出一致，选定配置写入独立 overlay YAML |
| 4 | 海康工业相机 MVS SDK 安装与实机抓帧 | **未上机** | `ls /opt/MVS/lib/64/libMvCameraControl.so && bash scripts/build_v1.sh --ros2 on` | 控制台“海康工业相机”选项解锁，序列号匹配且连续 5 分钟零掉帧 |
| 5 | 2027 真实赛场双层/多区单目标定与留出验证 | **未上机** | 在控制台 Tab 3 或 `python3 python/calibration.py --config <会话副本>` 完成标定 | 生成 `.npy` 及对应 sidecar JSON（含掩码哈希、阵营、赛季），独立留出点误差可接受 |
| 6 | 无线电 ROS 2 桥接与 0x0305 / 0x020C 实机联调 | **未上机** | 在授权调试窗口内执行赛场通信联调 | 四态灯依次点亮：`进程运行 -> 遥测就绪 -> 外部桥接 -> 裁判确认`；4.8 Hz 限频生效 |
| 7 | 7 分钟连续烤机稳定性与温度/降频检查 | **未上机** | 运行连续 420 s 会话并生成 `session_report.py` 报告 | `drops=0`、无 OOM、无崩溃、FPS 波动在允许范围 |

## 设备基准

发布包不含比赛录像。使用仓库示例时将原录像与同级 calibration 文件夹一同放入 `raw/ultra2025_radar_data/`。使用自己的录像时增加 `--video 文件路径 --start-frame 起始帧 --config 匹配标定的离线配置.yaml`。选取有车辆实测的片段，至少两帧。基准以 CPU 串行作为一致性参照。只有通过设备、时序、实测和逐帧输出检查的非录像负载才参与排序，优先低帧龄 P95，再比较吞吐量。无合格项时退出码非零，不产生推荐文件。日志见输出目录下的 benchmark.json、benchmark.csv 与 benchmark_summary.md。

## 现场上机最短流程
1. 拉取发布包并校验 `MANIFEST.json` 中 SHA-256。
2. 安装/检查 `/opt/MVS`、OpenVINO Runtime 及 GPU/NPU 驱动。
3. 运行 `bash scripts/build_v1.sh --ros2 on --test`（或直接使用已验证发布包）。
4. 运行 `--probe-devices` 与 `python3 tools/nuc_benchmark.py --frames 150` 确定最佳设备布局。
5. 运行 `python3 python/protocol_selftest.py --json` 确认协议回环全通过。
6. 完成 2027 场地标定并核验 sidecar 元数据，**不覆盖**受控历史标定备份。
7. 执行 420 s 稳定性测试与（授权后）裁判链路联调，填写实测记录并归档 `.runtime/sessions/`。

## 回退策略
- 任一 `pipeline` 或异构设备异常：立即切回 `--schedule serial --car-device CPU --armor-device CPU`。
- 任一新标定异常：在 Tab 3 或文件层面恢复上一份经过校验的 `.npy` + sidecar 备份。
- 任一外部桥接异常：保持 `referee.transport: disabled` 进行离线录播排查，严禁盲目接入正式裁判链路。
