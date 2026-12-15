# 给 Gemini 的阶段三实验任务书

你负责 RMUC 2027 雷达站的离线实验与 Gazebo 验证。先读[融合总计划](GEMINI_RM27_HKUST_PLAN.md)、[规则审查](RMUC2027_RADAR_AUDIT.md)和本文。前两份文档里的旧分支问题按当前提交重新核实。本轮从阶段二的实测结果出发，先交付可复现的失败和对照，再决定哪些候选值得移植。本文下达的是后续执行任务，所有候选目前均未验收。

## 0　Gemini 先处理旧工作树，之后只使用一个项目目录

本队代码只保留 `~/RM27_Radar_Vision` 一个工作目录。禁止再建 worktree、重复 clone 或导出整份项目。保留 `main` 和 `sim/gazebo` 两个分支及所有本地提交。`~/RM27_Radar` 为港科大参考仓库，`~/RMUC2027` 为规则目录，两处保持原样。

**先做一次清理。** 先在原仓库运行以下检查。附加目录已移除且不再注册时直接跳过清理。路径异常、锁定、分支不符、存在本地工作或有进程使用时保留该目录，报告具体原因，继续在原目录完成独立任务。不要创建替代目录。

```bash
cd "$HOME/RM27_Radar_Vision" || exit 1
extra="$HOME/RM27_Radar_Vision_main"
git worktree list --porcelain
git rev-parse main sim/gazebo
git status --short --branch
# 仅在上方清单中确有该附加工作树时检查
git -C "$extra" status --short --branch --untracked-files=all
git -C "$extra" ls-files --others --ignored --exclude-standard
git -C "$extra" rev-parse --path-format=absolute --git-common-dir
git -C "$extra" rev-parse HEAD
```

复核时附加目录检出 `main@8953a5b`，领先远端 1 个提交，未提交改动及非忽略未跟踪文件均为空。忽略项只有 pytest、Python 字节码及 OpenVINO 编译缓存。**执行时重新核验**，确认只含可重建缓存，无录制、标定、权重、配置或其他独有文件，无正在运行的构建、测试、终端或服务使用该目录。检查文件夹自身不为符号链接，Git 公共目录相同，目标为清单中的附加工作树。满足条件时自行执行以下移除，不需要推送或删除分支。

```bash
(
  set -eu
  cd "$HOME/RM27_Radar_Vision"
  extra="$HOME/RM27_Radar_Vision_main"
  test ! -L "$extra"
  test "$(git branch --show-current)" = sim/gazebo
  before="$(git rev-parse main sim/gazebo)"
  test "$(git -C "$extra" rev-parse --show-toplevel)" = "$extra"
  test "$(git -C "$extra" rev-parse --path-format=absolute --git-common-dir)" = "$(git rev-parse --path-format=absolute --git-common-dir)"
  test "$(git -C "$extra" branch --show-current)" = main
  test "$(git -C "$extra" rev-parse HEAD)" = "$(git rev-parse main)"
  changes="$(git -C "$extra" status --porcelain=v1 --untracked-files=all)"
  test -z "$changes"
  ignored="$(git -C "$extra" ls-files --others --ignored --exclude-standard)"
  if [ -n "$ignored" ]; then
    while IFS= read -r file; do
      case "$file" in
        .pytest_cache/*|*/__pycache__/*.pyc|.runtime/ov_cache/*.blob) ;;
        *) echo "保留附加工作树，发现未核准的文件 $file" >&2; exit 1 ;;
      esac
    done <<< "$ignored"
  fi
  git worktree remove "$extra"
  test ! -e "$extra"
  test "$before" = "$(git rev-parse main sim/gazebo)"
  git worktree list
  git status --short --branch
)
```

禁止 `--force`、`rm -rf`、删除分支、重置或清理用户文件。移除后确认清单只保留原仓库。无需为验证而切换分支。今后只读比较用 `git show` / `git diff`。需要在另一分支开发时，先提交已验收的本轮改动，确认不会覆盖用户文件，再在原目录 `git switch main` 或 `git switch sim/gazebo`。两分支分别使用自己的构建缓存。任务日志和仿真运行目录仅存放产物。

## 1　先看证据，再决定实验顺序

固定初始参照为 `sim/gazebo@377efc4`、`main@8953a5b`、[港科大 RM2025 Radar](https://github.com/hkustenterprize/RM2025-Radar-Algorithm/tree/f12fe91eca9d34aff682f659e92410da4a5ef273)（本地 `~/RM27_Radar`）。本轮只在仿真分支开发。只读比对赛场分支使用 `git show main:路径` 和 `git diff main HEAD -- 路径`。比赛要求依据 `~/RMUC2027` 内规则手册 V1.0.0 第 113–115 页、通信协议 V1.0.0 表 1-36。若后续版本改变相应条款，先给出差异。

### 1.1 已复核的观测

对三份 `sim_eval_record.v2` 和各自的 `diag_frames.jsonl` 做了离线核验。每组内按 `(sim_epoch, proc_seq, rx_seq, image_stamp_ns)` 连接，61、62、94 帧均能一一对应。原诊断记录不含 run_id，必须先按目录与评估文件建立一对一清单。原始数据在本机 Gemini 工作目录下的 `scratch/stage_s2_logs`，未纳入仓库。逐角色结果见 [stage_e_baseline.csv](review/stage_e_baseline.csv)。下表以采集时刻同名 GT 重新计算欧氏距离，单位 cm。

| 组别 | 帧 | N / G / M / P_pairs | <80 / [80,160) / ≥160 | 均值 / P95 | ≥160 的输出角色 |
|---|---:|---|---|---|---|
| 蓝冻结 20 Hz | 61 | 488 / 488 / 174 / 174 | 116 / 0 / 58 | 190.280 / 474.826 | B1 全部 58 次 |
| 红冻结 20 Hz | 62 | 496 / 496 / 118 / 118 | 59 / 0 / 59 | 251.055 / 473.950 | R1 全部 59 次 |
| 蓝巡逻 40 Hz | 94 | 752 / 680 / 304 / 284 | 172 / 23 / 89 | 180.418 / 495.526 | B1 占 70 次，R1 占 19 次 |

**三个场景的 206 个大误差样本全部落在 1 号输出槽。** 其中 181 次距同色 7 号有效 GT 小于 80 cm，另 25 次没有满足该诊断条件。三组 R7、B7 均为零实测。蓝巡逻 R3、R4 共 129 个同名配对均小于 160 cm。历史六车错位仍需回归，无法解释这三组的主要误差。冻结重复帧不能当成独立实验。

- 蓝冻结第 4–61 帧的 B1 为 T3，坐标 (2248,536)，B1 GT (2220,1010)，B7 GT (2220,530)。红冻结第 4–62 帧的 R1 为 T1，坐标 (550,963)，R1 GT (580,490)，R7 GT (580,970)。两组从首次输出就发生异常，应先查首认。
- 用 `sim_scenes.get_scene("rules_2027_8car")` 的出生位姿与 `audit_field_terrain.CameraMaskProjector` 的相机参数前向投影。两侧己方 7 号底座中心约 (482,731) px，1 号约 (1176,733) px。第 4 帧两侧己方 1 号输出的车框都覆盖前者，横向约 416–544 px。该检查支持车框与身份错位假设，仍需隔离渲染和原始分类证据定位首次分歧。
- 红冻结还有 **59 个内部 R5 实测**，输出 (1135,1016)，靠近 R3 GT (1170,1020)。`cpp/src/telemetry.cpp::build_robots_json` 固定枚举 1/2/3/4/6/7，遗漏内部 5 类。红冻结历史主表仍按 118 对保留，另记 59 个场景外输出。检查从模型到角色再到序列化的每一层，禁止把 R5 硬改为 R3，禁止以最近 GT 改写身份或分数。

### 1.2 执行顺序与停止条件

| 顺序 | 问题 | 本轮选择 | 什么证据可以改变选择 |
|---|---|---|---|
| E0 | 计分、时间和诊断是否可信 | 先固定输入并修复指标与回放反例 | 接收时 GT 不足只暂停规则排名，继续离线视觉实验 |
| E1a | 静态 7→1、3→5 从哪一步开始 | 双方单车、互换位置、原始 ROI 与角色分配追踪 | 若贴图、标签次序或 ROI 回填错误，先单修并重建基线 |
| E1b | 交叉、遮挡后谁继承旧角色 | 保留本队两轮车辆关联，逐项测试新鲜证据和换绑约束 | 若错在短轨关联，单测运动关联，避免仅在身份层掩盖 |
| E3 | 原始数字是否持续错分 | E1a 确认首认错分后优先做条件复核 | 缺合法权重或标注仅交付接口与数据缺口，不启用模型 |
| E2 | 同一落点下三维几何是否胜出 | 控制点实验可与 E1 独立开展，保留双层默认值 | 只有同像素、身份已核对的盲测有稳定收益才考虑切换 |

E3 可以早于 E2 的整链评测。若 E1a 表明原始数字正确而绑定错误，先做 E1b。禁止同时更换分类器、关联、投影或调检测阈值。每次对照只改一个因素，报告依赖关系。保持现有比赛入口、默认权重和发布策略。暂缓 E4。

## 2　E0 先写失败用例，保存旧实现输出

先记录分支、完整 SHA、工作区差异、模型 XML/BIN/YAML、地图、标定、场景和输入哈希。所有改实现的步骤都要先运行最小测试，记录旧行为、期望、命令、退出码、日志路径。对已通过的保护性测试据实记录。不得通过导入不存在的接口制造失败。

### E0.1 统一两份视觉统计

`sim_eval.py` 的 N 为累计期望槽位，G 为有效 GT 数，M 为全部 measured 数，P_pairs 为两者交集。`rule_replay_2027.py` 当前把 N 写成目标种类数，coverage 写作 P_pairs/N总槽，pair_rate 写作 P_pairs/G，导致同名量含义改变。蓝巡逻必须覆盖如下断言。

| 字段 | 期望 |
|---|---|
| target_count / frames / N / G / M / P_pairs | 8 / 94 / 752 / 680 / 304 / 284 |
| gt_pair_rate / coverage / pair_rate | 680/752 / 284/680 / 284/304，分别约 0.9043、0.4176、0.9342 |
| 全槽成功配对占比 | 284/752 ≈ 0.3777，单列并明确命名 |
| 未配对实测 | 20，不能并入 missing。无分母时为 null |

保留旧版读取兼容，版本化新输出。写一帧 G、M、P_pairs 互不相等的最小夹具，覆盖单车、六车、八车、零分母、场景外角色与重复帧。另设 `out_of_roster` 表记录内部输出、被序列化过滤的角色、未匹配轨迹以及丢弃原因。覆盖率不能称为召回率。

### E0.2 接收时刻与区间积分

旧版 `replay_stage_b_jsonl` 用图像时间节流，在图像时间上加固定延迟，直接复用采集帧的 `err_cm`。以蓝巡逻 4.8 Hz、seed 42、fresh_measured_only 实测，79 次尝试。固定丢包率为 0，延迟 0、130、200 ms 的并集时长均为 12.675 s，R1 峰值均为 120.1。单改丢包为 1% 和 3%，在 0 ms 下已得到 12.420 s 和 11.885 s。旧数据只证明丢包序列改变了结果，不能据此判断时延损失。

1. 写一个明确可判别的移动样例。在采集时 GT 为 (100,100)，发送同一点，已证实接收时 GT 为 (190,100)，则视觉误差 0、接收误差 90 cm。静止对照两者相等。接收端无有效 GT 时为 unknown，不允许退到采集误差。为保持、盲预测分别用实际发送的坐标和接收 GT 算账。
2. 分开记录采集、推理完成可用、虚拟发送、接收、真值采样与独立比赛起止时间。使用同一仿真时间域，禁止直接混用 wall_mono_s。按固定发送刻度选当时已可用且符合策略的最新结果，显式定义过期、重复和积压策略。按时间处理到达与超时，跨 run、epoch、阵营分段，暂停/倒退时清空历史。丢包只推进时间。记录每个实际写出包或明确标注为模拟估计，限制 0x0305 ≤5 Hz。
3. 补录独立带时间戳的 GT 轨迹。离散 SetEntityState 跳变区间无法证明位置时保持未知，不能跨跳变插值。未知计入上下界，报告未知占比。保留规则第 114 页序列、0.5 s 同刻顺序、复活和并集上限测试。
4. `MatchProgressReplayer.step` 另有可复现的跨间隔错误。蓝方仅 R1，t=0 到 3.25 s 每 0.25 s 一个准确点，共 14 个，P=105。到 6.25 s 再收到准确点，默认到达优先。3.75、4.25、4.75、5.25 s 的 P 依次为 104.2、102.6、100.2、97。并集应为 **2.0 s**，当前为 **3.0 s**。按每车真实超时边界分段积分，包含下一步有新包的车。测试插入空事件前后结果不变。
5. 用同一发送时间表跑延迟 {0,130,200} ms × 丢包 {0,1%,3%} 全因子矩阵。固定 seed 42 复现，再换种子报告离散性。视觉账本必须不变，规则账本允许非单调。未过上述测试前，禁止用规则进度给候选排序。

## 3　E1 先区分首认错误、短轨串车和角色换绑

### E1a 首认和场景外角色

1. 固定相机、朝向、光照与模型。每侧先做己方 1 单车、7 单车、1+7 原位、1+7 对调位置四组。红方另做 R3 单车及对侧镜像 B3 单车。再用两侧相机分别拍对方 1/7，排除近远尺度影响。用 `sim_scenes.save_scene_json` 和 `--scene-file` 让 world、GT 与期望名单一致。互换时保持场地位置对应的完整姿态与支撑面。若需只换数字贴图，使用独立的生成目录并明确标为合成诊断。单车 7 被输出成 1 时同时记录 7 漏报和额外 1，不能因评估表只含 7 就丢掉错报。
2. 核对 `generate_sim_assets.py`、SDF 四面材质、OGRE 的 `RM/ArmorNum7` 和实际渲染的原尺寸裁剪图。检查水平翻转、裁切、遮挡、数字可辨性和实际板宽高。原始标签由隔离场景或人工确认，标注不可见、不可辨与歧义。禁止直接用空间最近目标生成训练标签。
3. `openvino_detector.cpp::load_class_names` 优先读 XML 同名 YAML，再回退到 `configs/armor.yaml`。当前两者顺序均为 B1/B2/B3/B4/B5/B7/R1/R2/R3/R4/R5/R7，索引 5、11 对应 B7、R7。验证模型输出维度、导出时类别顺序和实际加载路径。保留完整原始类别，另建 2027 有效角色白名单 R/B 各 1、3、4、7。超集类别保留诊断，不能把 2/5/6 强转到有效数字。单独检验 ROI 剪裁、letterbox 逆变换、异步请求顺序、超过池容量和空 ROI 的回填。
4. 扩展仅仿真启用的诊断。逐帧记录所有车框，包括未确认、未获角色、被拒绝轨迹。每条保留检测索引、短轨 ID、关联代价、是否观测、ROI 请求 ID、裁剪变换、原始类别 top-k 与分数、板框像素、灯色、颜色保持及提交标志、原始与解析标签、各角色未归一化分数、最近独立证据时间、候选计数、分配前后 ID、拒绝原因、角色滤波前后坐标、最终状态和序列化结果。区分空帧、跳检、请求失败与检测无结果。记录原始模型分数的含义，槽位 confidence=1 不能代表分类器置信度。
5. 交付首次错误帧及前后连续窗口。若单车原始 top-1 已持续为 1 或 5，转 E3。若 top-1 正确而输出错误，追查颜色记忆、证据分配、回填与过滤。若连车框或板框都没有，分开登记车辆检测与板检测缺口，禁止用分类器处理不存在的 ROI。

### E1b 交叉与遮挡

回放[历史样本](review/stage_c_forensic.csv)中 R3/B4 的第 38、46、[57](images/stage_c_frame_000057.jpg) 帧，以及 R4/B3 的第 80、[87](images/stage_c_frame_000087.jpg) 帧，保留中间未配对帧。分别追踪 T16 持续与 T27→T19 变化。截图无法恢复历史状态时补录完整输入。旧场景只作故障回归，在地形通过的场景另做同色交叉、跨色交叉、短遮挡、掉帧和重新出现。

| 组 | 固定项与唯一变化 | 要证伪的假设 |
|---|---|---|
| I0 | 现有 `VehicleTracker` 两轮关联与 `IdentityManager` | 保存完全相同输入的可重复基线 |
| I1 | 在 I0 上只允许不同采集帧的新证据增加确认次数 | 归一化后的单票在无新板框时仍被多次计票 |
| I2 | 固定 I1，单加证据年龄与未归一化总量门槛 | 陈旧身份在遮挡后无证据继续占用新车 |
| I3 | 固定胜出版本，单加匹配前颜色冲突或运动不可达门控，两个因素分跑 | 分配后再拒绝造成正确候选失配 |
| I4 | 固定前组，只改变确认换轨时角色滤波器重置条件 | 正确身份仍输出旧车位置 |

借鉴港科大 `tracker/CascadeMatchTracker/type.py` 和 `tracker.py` 的有限历史与分级关联。本队 `IdentityManager::assign` 已有 m+n 列以及代价 1.4 的未匹配列，复用它们。先查 `begin_frame`、`add_evidence` 和 `assign` 的调用时序。保持身份与新增确认分开，未知颜色与明确冲突分开。不引入第二套并行跟踪器。

最小反例为确认轨得到一帧有效板检测后 20 个空证据帧，期间保持车框观测，确认阈值为 2。不得由同一票创建新身份。另测同帧双板、重复帧、计划跳检、切换需多票、长时失联、短轨 ID 回收、跨 epoch、重启和空候选。对关联算法的修改从相同车检测序列重放，对身份算法的修改从相同短轨及原始证据重放。最后用相同图像跑整链，单列身份变化对 refresh_interval=3 查询频率的反馈。

## 4　E3 有条件地增加独立数字复核

沿用本队 OpenVINO 车辆与板框推理、异步请求池和灯色证据。参考港科大 `model/armor_detector.py` 的 ROI 对应方式以及 `model/digit_classifier/{model,predictor,transform}.py`，优先试 MobileNetV2 小模型。港科大 predictor 默认标签含 1、2、3、4、S、Q，不可直接当成本赛季数字索引。核对权重来源、许可、训练类别、输入色序、缩放与归一化。没有明确语义的 S/Q 一律拒绝自动映射。

- D0 用原有联合类别，D1 只对新轨首次确认前、冲突、低差距、失联重获的可用板框复核，D2 对所有有效板框复核，作为成本及收益对照。D1 特别覆盖高置信度稳定错分的 1/7，即使灯色无冲突也要检查首认。触发条件只使用推理时已知信息。
- 独立数字结果为 1/3/4/7 或拒识，颜色仍由独立证据确定。单个图像只投一次身份票。首先只记录旁路输出，后做融合对照。超时、空框、越界、过小、乱序、旧轨回包及低质量分别统计。异常时回到基线或未决，不阻塞下一帧。
- 提交样本清单与数据划分哈希，按整段运行、比赛局和拍摄条件隔离，静态重复帧去重。分仿真与实拍报告原始数字、颜色、最终角色三张混淆矩阵，含未决、背景及场景外类。按 ROI 尺度分组，重点列 7→1、1→7、3→5、3↔4。单列无板框占比、复核触发率、每帧请求量、拒识率和新增时延。
- 无合规数据或权重时交付裁剪清单、接口和可重复的模拟输出测试，明确不具备选型证据。禁止把模拟输出计入效果表，禁止为跑港科大仓库引入赛场 CUDA 依赖。

## 5　E2 同像素比较定位方案

**先消除诊断偏差。** 当前 `cpp/src/pipeline.cpp` 实际使用 `cx, y1+0.92×h`，`cpp/src/main.cpp` 的 `car_foot_px` 和 `raw_proj_*` 却以 `cx,y2` 重新计算。蓝冻结第 4 帧 B1 的这两个 y 约为 748.11 和 756.65 px。两者的差异不能直接归因于滤波。给同一车框写比对测试，由真实投影调用点记录输入像素、选层、未裁剪坐标、有效性、滤波前裁判坐标。旧字段显式标为框底诊断。检查 `point_source`、`car_x_ratio` 实际使用情况。核对地形审计的 round 和生产路径整数截断在掩码边缘的差别。

| 组 | 投影器 | 实验控制 |
|---|---|---|
| G0 | 本队 `FieldProjector` 双层 NPY + 2027 掩码 | 保留旧输出并标出越界夹取 |
| G1 | 分区局部平面，包含场地横坡 | 与 G0 相同像素、坐标约定、有效区 |
| G2 | 港科大 `transform/solvepnp.py`、`ray_renderer.py` 的去畸变与三角网格求交思路 | 只用 2027 网格，先做 CPU 离线参考，保留最近可见交点和可行驶面分类 |

1. 统一 K、畸变、分辨率、裁切与缩放、相机外参、坐标轴和 m→cm 变换。仿真真外参作为上限，独立标定外参另组测试。PnP 使用 2027 标志点，训练点与留出点分离。检查蓝红镜像只转换一次。禁用港科大旧场地 PLY 与标定点。
2. 先用独立三维控制点测往返，再用人工核对的图像接地点，最后才用检测框。现有八车路线集中在 cad_0 和 cad_8，另补坡面、边界两侧、遮挡、墙体、多解、无命中、视野外、近平行和不同距离。保留无效原因，不穿过遮挡取后方地面。新增场景先通过地形与间距审计。
3. 对所有 G 组锁定同一批像素与身份。再锁定胜出投影器，单测 0.92 与框底 1.00。最后单测滤波增量。分别给出共同有效点误差、只在一组有效的数量、全部样本有效率、各区 P50/P95、≥160 比例、耗时及内存。理想平面控制点 ≤2 cm 仅用于数值自检。保留几何最优和整链最优的不同结论。

## 6　运行矩阵、选型门槛与交付

先复核上一轮原始数据，再补红方巡逻。统一记录蓝红冻结 20 Hz、蓝红巡逻 40 Hz 的八车场景，频率指 GT 轮询。保留六车 candidate_c2 回归。每组至少三次独立启动，改变预先登记的路线初相或遮挡片段。固定同一输入给各候选，不能把两次独立实跑的均值直接相减。冻结重复的相同画面只用于稳定性。每个候选至少两次离线回放核验一致性。原有 JPG 可供取证，重新编码后的推理不能称为原帧精确复现。新录制保存无损输入、帧时间、可用时间、原始检测和独立 GT。

以下为补采红方巡逻的命令示例。先确认 ROS 域和端口空闲，按本机环境加载 ROS 2、Gazebo、OpenVINO。先完成诊断与 GT 记录扩展再采正式数据。示例只使用现有参数。

```bash
out="$(mktemp -d)" || exit 1
ROS_LOCALHOST_ONLY=1 GAZEBO_IP=127.0.0.1 timeout -k 10s -s INT 60s \
  ./scripts/sim_radar.sh --headless --scene rules_2027_8car --side R \
  --gt-rate 40 --motion-mode discrete --ros-domain-id 91 --gazebo-port 17491 \
  --run-id e0-red-patrol-01 --run-dir "$out/run" --keep-run-dir \
  --sim-diag-dir "$out/diag" --eval-jsonl "$out/eval.jsonl" > "$out/console.log" 2>&1
echo "exit=$? output=$out"
```

超时退出 124 仅表示计时器触发。检查有效帧数、GT 读回、八车运动、时钟、错误日志、残留进程和受控文件前后哈希。不得连接实物通信口或改写比赛标定。

**以下为本轮建议的实验门槛，均非官方比赛条款。** 先用开发集确定容差、冻结清单与参数，再开盲测。样本不足时保留原默认并报告缺什么。

- E1/E3 主指标为人工标注的可见角色正确输出数除以可见角色机会数，另报错绑时长、错绑次数、恢复时间、漏报、场景外角色及每个数字的混淆。候选需降低对应错绑时长，同时不降低正确输出率。按双方、角色与场景分层，单车隔离不得稳定输出另一角色。禁止通过沉默降低平均误差。
- E2 只在独立确认身份且同一输入的样本上比较几何。要求共同有效样本 P95 下降、全样本有效率不降、关键区域无新增系统性偏差。任何收益都要在整链重测。若同等效果，保留简单的双层方案。
- 整链比较每组正确且 <80 cm 的输出占可见有效 GT 的比例、≥160 cm 次数和持续时间、实测覆盖率、各车最差表现及接收时规则进度上下界。旁路和实测分开。按独立序列做配对差值和区间估计，冻结逐帧不得充当独立样本。结论冲突、区间过宽或缺红方/实拍/目标机数据时，不进入 main。
- 记录 OpenVINO 实际设备、热身、P50/P95/P99、采集到可用的年龄、排队、丢帧、内存及整局运行稳定性。关闭重诊断再测资源。CPU 实验仅供选型初筛。到目标 NUC 再核 GPU/NPU 和回退。通过后只提交移植清单，赛场分支继续保留 M1/M2 的启动保护、队列、协议与时间信息。

每个独立阶段交付旧版失败输出、最小数据夹具、修复或候选、测试、命令与退出码、前后对照表、未验证项和一键关闭方法。跑完整 pytest、ROS2 开关两套 Release 构建、CTest 并确认发现数、脚本语法及 `git diff --check`。阶段二复核参考为仿真 pytest 180 项、已有构建 CTest 14 项、main 协议探针 6 项。不要硬编码测试数量作为成功条件。

**自行本地提交。** 先按路径检查差异，隔离原有未跟踪文件与已暂存的用户修改。E0 计分、诊断、E1、E3 和 E2 分别提交，实验失败也保存可重现的证据和结论。只提交本轮相关路径，提交前执行 `git diff --cached --check`，随后核对 `git show --stat -1`、`git status -sb` 和 `git worktree list`。不 push、不合并、不提交原始日志与权重。首次执行先报告第 0 节的清理结果，再完成 E0 最小反例和 E1a 取证。

## 附录　复算阶段二逐角色基线

三份输入文件的 SHA-256 如下。若本机没有原始文件，按新采集命名并建立新基线。不得把新样本声称为历史帧。

```text
e9f7777333234099d71ff9926553388d228840e0aa6087be0663b4f17f7863f2  8car_blue_freeze_20hz.jsonl
e6d79b6de0c3ab4b792cfd97d59982652c05b79bf565647e752bd39d573923ea  8car_red_freeze_20hz.jsonl
3330fce220471dadc0bb9c0ef26dced37d16445a29f0ca44a6d79c67171fda37  8car_blue_patrol_40hz.jsonl
```

将 `LOGS` 设为上述三份文件所在目录。末列只统计同名误差 ≥160 cm 且距其他有效 GT 不足 80 cm 的样本。`B1~B7` 表示 B1 输出落在 B7 附近。空统计量留空。该脚本只重算八车历史 CSV，场景外输出需要另读诊断记录。

```bash
result="$(mktemp)" || exit 1
python3 - "${LOGS:?请指定阶段二日志目录}" > "$result" <<'PY'
import csv, json, math, statistics, sys
from collections import Counter
from pathlib import Path

root = Path(sys.argv[1])
w = csv.writer(sys.stdout, lineterminator="\n")
w.writerow("run,role,N,G,M,P_pairs,lt80,80_to_lt160,ge160,mean_cm,p50_cm,p95_cm,ge160_near_other_lt80".split(","))
for name in ("8car_blue_freeze_20hz","8car_red_freeze_20hz","8car_blue_patrol_40hz"):
    rows = list(map(json.loads, (root/(name+".jsonl")).read_text().splitlines()))
    ids = [c+n for c in "RB" for n in "1347"]
    assert all(set(r["robots"]) == set(ids) for r in rows)
    for role in ["ALL"] + ids:
        keys = ids if role == "ALL" else [role]
        err, near = [], Counter()
        G = M = 0
        for row in rows:
            gt = {t:v["gt_xy"] for t,v in row["robots"].items()
                  if v["gt_status"] == "ok" and v["gt_xy"] is not None}
            for t in keys:
                v = row["robots"][t]
                G += t in gt
                M += v["state"] == "measured"
                if t not in gt or v["state"] != "measured":
                    continue
                d = math.dist(v["vis_xy"], gt[t])
                assert abs(d-v["err_cm"]) <= 0.00051
                err.append(d)
                if d >= 160:
                    gap, other = min(((math.dist(v["vis_xy"],xy),s)
                                      for s,xy in gt.items() if s != t), default=(math.inf,""))
                    if gap < 80:
                        near[t+"~"+other] += 1
        stats = [""]*3
        if err:
            p95 = statistics.quantiles(err,n=100,method="inclusive")[94] if len(err)>1 else err[0]
            stats = [f"{x:.3f}" for x in (statistics.mean(err),statistics.median(err),p95)]
        w.writerow([name,role,len(rows)*len(keys),G,M,len(err),sum(x<80 for x in err),
                    sum(80<=x<160 for x in err),sum(x>=160 for x in err),*stats,
                    " ".join(f"{k}={n}" for k,n in sorted(near.items()))])
PY
diff -u docs/review/stage_e_baseline.csv "$result"
```
