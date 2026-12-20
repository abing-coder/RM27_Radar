# 八车共用 2026 车体的 OpenVINO 识别验证

本次只验证 `shared_2026` 车体、`rm27_s98_hd_offset` 相机、`realistic` 光照和 `rules_2027_8car` 场景。复现这组历史结果请显式选旧路线，运行 `bash scripts/sim_radar.sh --shared-neural --sim-localization legacy --scene rules_2027_8car --side B --no-gazebo-gui`。红方改为 `--side R`，冻结另加 `--freeze`。机位、CAD 来源、安装方法及其他模式见 [sim/README.md](../sim/README.md)。

**结论**　统一机械外形后，原网络仍会漏车、把 7 号读成 1 号。换用仿真图像训练的车体和装甲网络后，红蓝冻结各连续 8 帧八车全对。运动中仍有交叉错配、遮挡和投影误差。此结果只用于本场景的联调，不能推断真实赛场识别率。未改变默认算法、原权重、地图、仓库标定或赛场分支。

## 同一批图片上的比较

训练集为蓝侧 70 + 90 帧，共 1,280 车次。按帧打乱八车 ID 与路线的对应关系，随机选择各自在路线上的位姿。采集前先读回位置和四元数，再等图像时间超过最新读回至少 150 ms。根据相机与车体几何生成车框和朝向相机的一块装甲框，38 个数字区过暗的裁剪作为负例。车体网络输入 768 × 480，装甲网络输入 160 × 160，分别训练 1,400 步。推理只读相机图像，不读取编号模板、路线或真值。

红侧另外采集 36 帧，按图像哈希检查与训练集无重复。验证与训练共享场地、路线、材质和近似字模。使用 FFV1 无损回放，解码后逐帧核对像素哈希。四组均运行 C++，设装甲刷新间隔为 1。对观测车框与几何车框做一对一匈牙利匹配，IoU 至少 0.30。首选装甲框与该车目标装甲的 IoU 也须至少 0.30，最后检查原始类别。分母含遮挡和漏检。这一比较只评价逐帧检测，随机摆位序列不用于评价连续跟踪。

| 配置 | 匹配车框 | 同车装甲 | 阵营和编号都正确 / 288 | 7 误读为 1 |
|---|---:|---:|---:|---:|
| 原双网络 | 125 | 119 | 91 (31.60%) | 25 |
| 只换车体网络 | 284 | 237 | 180 (62.50%) | 49 |
| 换两个网络 | 284 | 273 | 268 (93.06%) | 0 |
| 新双网络并启用装甲筛选和阵营核对 | 284 | 274 | 269 (93.40%) | 0 |

最终组 B7 和 R7 各正确 33/36。全部 288 车次里有 4 次车框未匹配，10 次匹配车框后未匹配装甲，5 次匹配装甲后类别错误。只换车体网络增加了 7 号的检出次数，但原装甲网络仍无法可靠读号。

## Gazebo 11 与 ROS 2 Humble 实跑

两级 OpenVINO 均运行在 CPU。新模式在几何匹配前批量查询装甲，再复用这一批结果。按车框宽高归一化，保留中心横向偏移不超过 0.36、纵向位置在 [0.55, 1.05] 的首选装甲。双方均有可信阵营且冲突时禁止匹配。未知时仍用几何匹配。车体低高门槛 0.08/0.18、装甲 0.22、身份 0.55 均保留。此处理由运行目录中的 `algorithm.vehicle_tracker.associate_plate_team` 显式开启。

两次冻结各记录 11 帧。从第 4 帧起，连续 8 帧中每帧 8 个编号均有实测位置且误差小于 80 cm。蓝侧最大误差 39.46 cm，红侧 40.45 cm。计入启动阶段，各侧敌方均为 32/44。

巡逻表仅统计敌方。N 为四个敌方编号乘以帧数，G 为图像时刻有有效真值的车次，P 为其中有同编号实测位置的车次。保持和预测不算实测。均值、P95 和大误差次数只在 P 上计算。误差小于 80 cm 的比例以 G 为分母，包含未输出车次，不能当作可见目标召回率。

| 运行名 | 阵营核对 | 图像跨度 s | N | G | P | <80 cm / G | 均值 / P95 cm | ≥160 cm |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| netB60 | 关 | 60.100 | 1172 | 932 | 837 | 602/932 | 78.30 / 318.05 | 75 |
| netR60 | 关 | 60.415 | 1176 | 934 | 827 | 585/934 | 82.76 / 296.48 | 68 |
| teamNetB60 | 开 | 60.490 | 1120 | 911 | 858 | 632/911 | 57.16 / 100.59 | 8 |
| teamNetR60 | 开 | 60.160 | 928 | 742 | 697 | 531/742 | 55.47 / 100.04 | 2 |
| liveNetB90 | 开 | 90.100 | 1352 | 1063 | 1000 | 746/1063 (70.18%) | 57.48 / 98.38 | 11 |
| liveNetR90 | 开 | 90.295 | 1328 | 1048 | 1005 | 758/1048 (72.33%) | 55.15 / 98.59 | 4 |

所有巡逻均使用新网络。每条件每侧一次，未逐帧配对，开关同时影响装甲筛选和查询频率。长巡逻有约 21% 的敌方车次缺少严格对齐真值。蓝侧 338 帧中仅 24 帧同时八车小于 80 cm，红侧为 28/332。蓝侧仍有 R4 被关联至 R1 的情况，红侧也出现 B4 被关联至 B1。实测处理约 3.7 帧/仿真秒，低于相机标称 10 Hz。

按仓库 2027 规则引擎，以 4.8 Hz 仅发送新实测，随机种子 42，回放延迟 0/130/200 ms 与丢包 0/1/3% 的九种组合。每次检查视觉统计不变。启用阵营核对的 60 秒记录在零延迟零丢包下均未解锁双倍易伤。90 秒记录每侧九种组合均解锁一次，理想链路下敌方易伤并集时间上下界分别为蓝侧 80.83–86.46 s、红侧 80.42–86.46 s。区间来自未知真值。每侧九组共用同一段录像时间线，不能当作九场独立比赛。

## 复现

在仓库根目录，先按 README 准备外部 CAD 和 ROS 2 版 C++ 程序。训练和验证请用新目录，避免覆盖本机已验证的模型。

```bash
base=$(mktemp -d /tmp/rm27-neural.XXXXXXXX)
(
  source /opt/ros/humble/setup.bash
  python3 sim/scripts/collect_neural.py "$base/train" --domain 172 --port 19172 --side B --count 70 --seed 2027
  python3 sim/scripts/collect_neural.py "$base/train2" --domain 174 --port 19174 --side B --count 90 --seed 743
  python3 sim/scripts/collect_neural.py "$base/valid" --domain 173 --port 19173 --side R --count 36 --seed 427
)

# 使用含 PyTorch、OpenVINO、OpenCV、SciPy、NumPy、PyYAML 的解释器，系统需要 ffmpeg
py=~/miniconda3/envs/radar/bin/python
"$py" sim/scripts/train_neural.py --train "$base/train" "$base/train2" \
  --valid "$base/valid" --out "$base/models"
cmake -S cpp -B "$base/build" -DCMAKE_BUILD_TYPE=Release -DRADAR_ENABLE_ROS2=OFF
cmake --build "$base/build" -j6
"$py" sim/scripts/compare_neural.py "$base/valid" "$base/models" "$base/final_compare" \
  --binary "$base/build/radar_vision_cpp"
```

初次采集在 70 帧后遇到服务超时，保留已核验帧并用另一种子补充 90 帧。当前脚本对相同静态位姿请求最多尝试三次。训练支持 CUDA BF16 和 CPU，重新采集及训练可能产生不同结果。输出包含车体和装甲各自的 XML、BIN、类别文件及哈希清单。启动时检查尺寸声明、类别顺序和六个文件的 SHA-256。

```bash
# 按需切换至红侧并换一个记录目录，按 Ctrl+C 结束，时长以 eval.jsonl 图像时间为准
out="$base/patrolB"
mkdir -p "$out"
bash scripts/sim_radar.sh --shared-neural --sim-localization legacy --scene rules_2027_8car --neural-dir "$base/models" --side B --headless \
  --gt-rate 40 --run-dir "$out/run" --sim-diag-dir "$out/diag" --eval-jsonl "$out/eval.jsonl"
for delay in 0 130 200; do
  for loss in 0 0.01 0.03; do
    "$py" sim/scripts/rule_replay_2027.py "$out/eval.jsonl" --gt-jsonl "$out/eval.gt.jsonl" \
      --link-delay-ms "$delay" --loss "$loss" --tx-rate 4.8 --seed 42 \
      --json-out "$out/replay-${delay}-${loss}.json"
  done
done
```

本机缓存根目录为 `~/.cache/rm27-radar-assets/neural_v1/`。已验证的权重在 `models/`，静态截图在 `verifiedB/` 和 `verifiedR/`，同图对照在 `final_compare/summary.json`。实跑诊断和逐帧真值在 `runs/<运行名>/`，汇总在根目录同名 JSON，回放在 `neural_replays.json` 和 `long_replays.json`。缓存不随 Git 分发。

回归结果为 Conda pytest 261 项通过，ROS 2 pytest 257 项通过、4 项因缺少 Open3D 或 PyTorch 跳过，两环境各有一条警告。Release 构建的 CTest 在 ROS 2 开启和关闭时分别通过 47/47。
