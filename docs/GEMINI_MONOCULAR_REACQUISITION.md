# Gemini 执行任务书 · 精简高真实度仿真与单目身份恢复

在仓库里直接实施、测试和本地提交。先完成第零步，只保留高真实度仿真，统一脚本和控制台的默认启动方式，独立提交。再按第一至第四步减少丢车后把旧编号贴在场地结构或邻车上的情况，同时保住同车恢复时的有效定位。两项分别验证，统一交付，不必逐步等待确认。

## 已核实的边界

基线是 `main@57b25b8` 和 `sim/gazebo@1732983` 后附带本任务书的提交。先记录实际 HEAD、起始分支、`git status -sb` 和 `git worktree list`。读 AGENTS.md、GEMINI.md（若存在）、[遮挡实验](MONOCULAR_OCCLUSION_REPORT.md)、[身份复核](IDENTITY_RECHECK_REPORT.md) 与 [身份换绑](IDENTITY_HANDOFF_AND_TIMING_REPORT.md)。只在当前单目录依次切换，保护既有改动。禁止整分支合并、新工作树、强制切换、清理用户文件、推送和实接裁判。

- 上轮红方 B4 固定样本误差由 251.397 降至 9.444 cm。保留仿真 `shared_fused` 遮挡默认开启、实车默认关闭。不要改地图、地形判定、权重、阈值、标定、协议或 OpenVINO 调度。继续 `serial` 和帧内异步装甲请求。设备仅单目，开发机数据不外推至 225H。
- 标准机位蓝方三次巡逻的 R1 严重误差分两组。第一组在固定物体附近，第二组靠近 R4。历史坐标只能用来追溯样本。运行时禁止读 GT、按编号或坐标设特例、预知路线、回填未来信息。
- 新蓝方实跑 `neural-sim-1798118536-409432` 的轨迹 10 在帧 300–323 丢失，324–325 有未提交的 R4，326–328 再丢，329–333 连续读到已提交 R4，却仍绑定 R1。第 332 帧 `image_stamp_ns=40955000000`，原始 R4 置信度 0.816，R4/R1 累积分为 2.634/0.959。实测 R1 报 (1149,540)，距真 R1 293.25 cm，距真 R4 1.41 cm。此时 R4 为 `occlusion_hold`。`last_evidence_frame=332` 只能证明该轨迹有新证据。
- 另一组 `neural-sim-1798118659-410690` 的轨迹 9 在固定结构附近连续观测 113 帧，已有 `ca_h1` 未赋号。同轨迹关掉保护后产生 70 个有效真值上的严重错报。不能据此认定历史 120 帧逐帧根因相同。

## 第零步　只保留高真实度仿真

用户要求减少维护代码量。删除简易八车仿真的运行路径，保留比赛场景的红蓝各四辆车（1、3、4、7 号）。完成后，从仓库根目录运行 `bash scripts/sim_radar.sh` 或直接点击控制台仿真页的「启动仿真脚本」，无需勾选模式、追加预设或手动切换场景。两种入口的有效配置必须一致。

### 统一启动行为

- 沿用现有高真实度组合。默认蓝方、`match_2027` 比赛路线、`shared_2026` 共享 CAD 车模、`realistic` 光照、`rm27_s98_hd_offset` 机位及配套标定、仿真专用车体和装甲 OpenVINO 模型、`shared_fused` 融合定位、遮挡处理与真值对照地图开启。保留 `serial` 和帧内异步。冻结只停止运动，仍使用同一场景的出生位和相同车模。保留红蓝切换、无头、限帧、标定、诊断、停止清理和隔离运行目录。
- `scripts/sim_radar.sh` 只构造这一套默认值。去掉 `SCENE_EXPLICIT` 与冻结时回到旧场景的分支、基础车模路径和简化识别演示。原 `--shared-neural` 可保留为兼容空操作，不能覆盖显式参数。显式指定 `--camera-profile rm27_s98_hd` 要在两种参数顺序下都生效，后文标准机位实验依赖它。只保留高真实度场景所需的机位、路线和诊断覆盖。明确拒绝 `--scene rules_2027_8car`、`--robot-profile basic`、`--shared-demo` 等退役请求，说明新用法，不悄悄换场景。
- 在两端同步修改 `python/launcher.py` 的 `_build_tab_sim` 和 `_run_simulation_ui`。去掉基础车模选项、旧场景选择、无资产时自动改用 `legacy_4p3m` 的逻辑。只有一种模式时直接显示简短说明。按钮调用同一脚本，避免复制一份默认预设。保留机位对照和真值显示开关。若还有其他脚本页、快捷命令或保存的旧偏好，一并清理。实车 `main` 的仿真页继续禁用，不检查本机仿真资产，不切分支。
- 复用同一份资产检查。核对 `RM27_ASSET_CACHE_DIR`、`--asset-cache-dir`、`--neural-dir` 的实际解析，检查共享 CAD 清单和引用网格、模型清单及 car/armor 的 XML、BIN、YAML。缺文件时 CLI 在启动 Gazebo 前非零退出，界面提示缺失路径和准备方法并阻止启动。生成后校验相机对应的独立标定，禁止回退基础模型、旧标定或比赛权重。不得把第三方网格、模型权重、缓存及运行产物提交到仓库。

### 实际删减与迁移

1. 先写失败测试，记录当前脚本裸启动、冻结、控制台无资产回退、旧参数仍可用的基线。用 `git grep` 盘点旧场景、模型、生成器、测试、数据采集和启动入口，列出可删除项和共享依赖。删除只服务于简易仿真的实现、重复预设、专用生成分支以及确认没有高真实度依赖的旧 SDF、world 和维护脚本。不要只隐藏控件、改默认值或将旧代码复制到归档目录。
2. 核查 `sim/scripts/sim_scenes.py`、`generate_sim_assets.py`、`sim_patrol_and_eval.py`、`audit_field_terrain.py`、`robot_profiles.py` 的独立默认值与可选项。移除旧的内置简易场景入口。保留真实场地图、材质、相机、比赛路线、独立验证路线与取证所需的自定义场景。先验证生成器能从干净目录创建完整世界，再删除确属旧模式专用的模板。共享几何原语、碰撞模型及历史 JSONL 离线读取仍可保留。
3. 特别检查 `collect_neural.py` 对 `rules_2027_8car` 的调用，迁移到高真实度路线或独立采样数据，验证采集可用，不重训、不换权重。迁移 `tests/test_match_sim.py`、`test_neural_sim.py`、`test_route_sampler_p0.py` 等对旧场景的依赖。用小型纯数值夹具保留跨段、坡度、八车评估与错号回归。不要靠删断言、全局跳过或保留另一条简易仿真链路来通过测试。

### 先验收仿真，再改身份算法

- 用临时空缓存和缺单个文件的缓存验证失败路径，不动用户缓存。用有效资产检查脚本帮助、参数顺序、控制台实际生成的命令和停止行为。用 Qt 离屏测试验证启动按钮。核对启动日志、运行 YAML、生成的世界与模型路径，确认命中真实 CAD 与两套仿真检测器。
- 在 `sim/gazebo` 验证裸启动和控制台直接启动，两者都应进入高真实度巡逻。无显示器可用虚拟显示。另在隔离目录顺序跑蓝、红巡逻和蓝、红冻结，省略全部车模和场景参数。每组至少 60 帧，检查八车实际位姿、运动或冻结、相机图像、同帧真值、识别输出与对照地图。运行 `gz sdf -k` 和比赛路线 0.02 m 地形审计。禁止仅凭启动命令成功就判定模型已正确加载。
- 两份根 README 随对应入口更新，仿真端同步更新 `sim/README.md` 和 `sim/REFERENCE.md` 中的现行用法。首页只给最短启动命令和资产准备链接，详细页写清本地 CAD 转换、仿真权重准备、路径、缺件排查与验证范围。保留来源和许可致谢，不使用版本号命名。历史报告可保留旧参数并标明适用提交。
- 单独提交并报告删改文件清单、`git diff --numstat` 中运行代码净变化、保留依赖的用途、两端测试及启动结果。仿真脚本、场景、资产检查实现和仿真评估留在 `sim/gazebo`。共享启动器、相应测试与提示文档同步到 `main`，不让实车端依赖 Gazebo。后续身份对照以本步完成后的高真实度配置为基线。

## 第一步　先复现错误与反例

两分支分别从源码编译以下独立探针。保留 stdout、退出码、编译器与提交号。先写失败测试，再动实现。

```bash
out=$(mktemp -d)
build_review() {
  c++ -std=c++17 -O1 -Icpp/include -I/usr/include/eigen3 "$1" \
    cpp/src/tracker.cpp cpp/src/kalman.cpp cpp/src/blind_zone.cpp \
    $(pkg-config --cflags --libs opencv4) -o "$2"
}
build_review docs/review/reacquisition_probe.cpp "$out/probe" || exit 1
for mode in default ca_h1 positive_gap; do
  rc=0
  "$out/probe" "$mode" > "$out/$mode.log" || rc=$?
  cat "$out/$mode.log"
  echo "$mode rc=$rc"
done
```

这是合成场景，直接调用真实 VehicleTracker 与 IdentityManager，不加载 YAML 或神经网络。预热 12 帧后计数 12 个有车体位置的观测。表内均为分配帧数。三种旧配置各有至少一个反例，预期均退出 1。严禁删断言或用旧模式失败冒充新策略通过。

| 输入 | 默认 | ca_h1 | positive_gap |
| --- | --- | --- | --- |
| 低置信度重连，无装甲 | 误报旧号 12 | 0 | 0 |
| 高置信度重连，新号前两帧未提交 | 旧 9 / 新 0 | 旧 9 / 新 0 | 旧 0 / 新 9 |
| 上述情况再丢 3 帧 | 旧 9 / 新 0 | 旧 9 / 新 0 | 旧 0 / 新 9 |
| 同车重连，原号前两帧未提交 | 保住 12 | 12 | 9 |
| 同车立即确认、短失联无板 | 各 12 | 各 12 | 各 12 |

`ca_h1` 对应仿真 `configs/sim_identity_ca_h1.yaml` 的四项身份保护，`suspicious_reacq_lost_seconds=0` 关闭高置信度按时长标疑。低置信度重新关联仍标疑。`positive_gap` 仅将该值改为 0.8。默认配置虽也为 0.8，但未打开相同保护。旧研究已记录盲目按时长撤销导致蓝、红巡逻有效样本分别损失 33、9 的反例。

## 第二步　固定输入，检查统计与诊断

仅在 `sim/gazebo` 运行以下命令。沿用上一节的函数和输出目录。开发机本地留有 6 组纯数值日志缓存，不提交到 Git。需要 nlohmann/json.hpp。先验证摘要，解压到空目录。

```bash
archive="$HOME/.cache/rm27-reacq-aee4f728.tar.gz"
echo "aee4f7283d4b75c79baa16f9f8e75742057e44f9ed2d1f5135f1062be27deeea  $archive" | sha256sum -c - || exit 1
data=$(mktemp -d)
tar -xzf "$archive" -C "$data" || exit 1
build_review tools/replay_identity_ablation.cpp "$out/replay" || exit 1
runs=(default="$data/blue" default="$data/blue2" default="$data/blue3"
      ca_h1="$data/guard" positive_gap="$data/trialB" positive_gap="$data/trialR")
python3 -B docs/review/reacquisition_audit.py "$out/replay" "${runs[@]}" > "$out/paired.jsonl" || exit 1
tail -1 "$out/paired.jsonl"
```

程序以 `run_id, sim_epoch, proc_seq, image_stamp_ns` 严格关联，先核对生成该日志的模式能否复现在线实测的编号和轨迹，再将同一输入交给所有配置。`identity_only` 使用未滤波 `track_xy`，仅统计 `gt_status=ok` 的槽位 G、有位置的分配 P、误差 <80 cm 的 K、误差 ≥160 cm 的严重错报。真值只在 C++ 回放结束后用于打分。六组共 2675 帧，敌方 G=8450。五蓝一红且策略来源混合，只用于配对诊断。

| 固定轨迹 | 敌方 P | K | 严重 | 相对 ca_h1 丢失 / 新增 K | 己方 K |
| --- | ---: | ---: | ---: | ---: | ---: |
| 默认 | 7813 | 7729 | 82 | 55 / 0 | 8820 |
| ca_h1 | 7798 | 7784 | 12 | 0 / 0 | 8820 |
| positive_gap | 7777 | 7777 | 0 | 35 / 28 | 8811 |

若本机没有缓存，跳过解压，用第四步命令重新采集并记录新基线。缺少重现的场景用第一步固定向量补足，不能把不同运行的帧号强行配对。原始数据不可改写。没有有效 GT 的帧可以查证冲突，不进入误差分母。

## 第三步　优先检验现有保护能否组合解决

1. 在两端补共享 CTest 和 Python 配置测试。除表中六例，再覆盖单帧错读后恢复、不同号连续多帧、同帧多板重复、无查询与空结果、旧号真实再现、邻车已占槽、名册外号码、时钟回退与重置。交换红蓝和车号重复。检查轨迹仍在、错号不被当作实测、同槽唯一、换轨滤波重置、保持和盲区预测不计入实测。
2. 审计 `cpp/src/pipeline.cpp` 和 `cpp/src/tracker.cpp`。当前 `armors_identity_voted` 在调用 `add_evidence` 后累加，但后者可能因颜色未提交、过期或非法标签早退。查明所有消费者，保留既有接口语义，另记实际入票及拒绝原因。区分最后一次任意证据与当前标签证据，记录丢失间隔、重连标志、是否查询、原始/解析编号、颜色提交、撤销理由、最终槽位与状态。诊断关开须输出一致，避免在热路径无条件分配日志。
3. 先复用 `per_label_freshness`、`revoke_unverified_reacq`、`release_stale_on_challenger`、`reset_filter_on_track_switch` 与现有重新查询机制。逐一对比默认、ca_h1、positive_gap 和最小改动候选。高置信度重连时，检查旧标签年龄、独立帧的新号证据与同号恢复。试验在有可信冲突时暂停旧号输出，保留几何轨迹，保留短时恢复能力。区分临时停止上报、撤销旧号和确认新号。不得靠一次低分读数直接换号，重复票不得延长旧标签寿命。
4. 前两帧颜色尚未确认时，同车和异车在现有投票层可能完全不可区分。要量化证据出现前的风险窗口和出现后的恢复帧数。未经确认的观测可用于请求复核，不得直接变成身份票。若无法同时保住两个目标，报告代价并保持默认。不得读未来帧或把不确定位置改名为实测。
5. 仅在现有配置不足时增加一个默认关闭、可回退的共享选项。打通两端解析、配置模板、实际 pipeline、离线回放和测试。检查 `tools/replay_identity_ablation.cpp` 是否真的传入所需信息，它目前会跳过未提交的装甲。给新候选增加 `--extra "$out/candidate.json"` 的平铺参数，验证驱动确实消费新增字段，未知字段需报错。若改变 ROI 调度或检测关联，固定轨迹回放无法证明闭环效果，必须再实跑。旧模式须仍能重现原始基线。

## 第四步　只让通过离线筛选的方案进入仿真

- 先看配对结果。建议候选在上述固定输入上敌方严重错报低于 12，目标 0。敌方 K 至少 7784、己方 K 至少 8820。还要列出每组每车丢失和新增 K，逐段解释新错报，禁止只看总和。对六个合成场景另外汇报首个可用新证据之后的旧号错误和首个正确实测帧。不能兼顾时保留为可选研究，明确列出失败项，不为过门槛调低标准。
- 在仿真分支单独构建 ROS2=ON，指定正确 `RM27_RADAR_CPP_BIN`。先跑 `python3 -B docs/review/red_plate_probe.py --check` 确认 B4 与两个正常对照。以下为单次蓝方基线示例，启动前检查域和端口空闲。每次换临时目录，保存有效配置、参数及日志。若已有缓存，不重复采集历史六组。

```bash
source /opt/ros/humble/setup.bash
run=$(mktemp -d)
export ROS_LOCALHOST_ONLY=1 GAZEBO_IP=127.0.0.1 RM27_HEADLESS_NATIVE_GL=1 RM27_GZ_CLOCK_RATE=100.0
bash scripts/sim_radar.sh --camera-profile rm27_s98_hd \
  --side B --headless --schedule serial --frames 535 --ros-domain-id 90 --gazebo-port 17890 \
  --run-dir "$run/run" --eval-jsonl "$run/eval.jsonl" --sim-diag-dir "$run/diag" --sim-diag-no-jpg
```

- 原保护组追加 `--identity-overlay-yaml configs/sim_identity_ca_h1.yaml`。0.8 秒组复制该 YAML 到临时目录只改 `vehicle_tracker.suspicious_reacq_lost_seconds`。检查最终 `run/sim.yaml`。新候选同理。先做红蓝各一组预跑，确认覆盖仿真时间 39–50 s 窗口，帧数不足就延长。只冻结一个候选与当前默认做标准机位红蓝各三组交错重复，再用已有 `rm27_s98_hd_offset` 各做一组对照。这个机位已看过数据，归为验证集。不要拿它宣称盲测。
- 在线按原始 `eval.jsonl` 另列每侧每车 N、G/N、P/G、K/G、≥160/G、有效误差均值与 P95、无真值原因、保持和缺失、最长连续错误时长。时长用图像时间，遇到无真值标记中断。监控 R1/R4、B4、B1 和两方 7 号。固定轨迹与在线结果分表，报告单次分布。建议各侧 P/G、K/G 降幅均不超过 0.5 个百分点，蓝方严重错误率下降，红方不新增严重错误。若基线没有出现目标错误、有效时间窗不重叠或 G/N 明显失衡，注明证据不足，不能据此改默认。
- 两端用同一 Ultra 录像 0、1500、3000 起始帧各 150 帧，固定 CPU 和确定性配置。分别比旧策略、候选的跨分支结果，使用 `tools/compare_replay_outputs.py`，非空片段加 `--require-measured`。另列同分支策略差异、轨迹及槽位变化。空场只验一致性。无人工真值不得声称真实精度变好。

## 交付

本轮保留比赛和仿真身份策略默认值，给出最优候选和回退方法。通用修复、配置语义、测试及回放工具在两端同轮本地提交。仿真真值、日志核查工具与专用 overlay 仅在仿真端。功能变化同步两份根 README，保持简洁，不用版本名，不删开源致谢。仿真参数与评估同步 sim/README.md。详细结果单列 docs 报告。

使用隔离构建目录对两端分别做 ROS2 ON/OFF Release 构建与 CTest，核对实际用例数。正确设置 `RM27_RADAR_CPP_BIN` 和 `PYTHONPATH` 做 pytest，解释跳过。最后检查 `git diff --check`、`python3 -B tools/dual_branch_sync_check.py`、工作区、残留进程与受控文件，回到起始分支。交付两端提交号、复现命令、失败到修复的证据、未通过项、默认值、验证范围和回退方式。不要等实机或赛场数据，明确哪些结论仍待用户现场核验。
