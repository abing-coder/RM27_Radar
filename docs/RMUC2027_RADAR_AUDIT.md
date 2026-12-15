# RMUC 2027 雷达站规则核对与方案取舍

2026-12-15 · [交给 Gemini 的执行提示词](GEMINI_RM27_HKUST_PLAN.md) · [离线协议探针](review/rmuc2027_contract_probes.py)

**建议暂缓赛场版本放行。** 视觉工程已有双方坐标、目标状态和 ROS 2 接口。旧 Python 直连串口实现有明确的 2027 协议缺口。默认 radio_ros 的最终串口发送端不在本仓库，本次无法判定其合规性。没有硬件检录、场地标定和真实线路记录，不能据此判整机违规或通过。下面的判定只针对指定版本。

## 1. 复核对象和证据范围

| 对象 | 固定版本与边界 |
| --- | --- |
| 比赛程序 | 本仓库 `main@c21e827caf8b0c645edb295caee311dee8ed956d`，从 git archive 独立导出。下文 main 的行号指此版本。 |
| 仿真 | `sim/gazebo@847406187c6f91e90eee7ff9c58ab67d666b6297` 及未提交工作区，含 C2 文件。两分支 merge-base 是上述 main。不要从当前工作区的源码推断 main 已有同样能力。 |
| 港科大 | [ENTERPRIZE RM2025](https://github.com/hkustenterprize/RM2025-Radar-Algorithm/tree/f12fe91eca9d34aff682f659e92410da4a5ef273)，本机 `~/RM27_Radar` 的 origin、干净工作区与远端 HEAD 已核对。与 `RM/港科广雷达站-独立版` 分开。 |
| 审查方法 | 港科大 131 个跟踪文件建清单，84 个 Python 文件完成语法树扫描。重点沿入口和调用链复核项目代码、配置、训练流程、32 页开源报告、运行脚本。内嵌 YOLO 工具和厂商 MVS 绑定按依赖审查，未对第三方实现逐行背书。仓库未随附配置中所需的全套权重，未运行其完整推理。 |

规则按 `~/RMUC2027` 提供的四份 V1.0.0 核对。下表均用 **PDF 阅读器从 1 开始的页码**。未把这些离线版本视作后续勘误版。

| 简称 | 文件及定位 |
| --- | --- |
| 规则 | `RoboMaster 2027 机甲大师超级对抗赛比赛规则手册V1.0.0（20261015）.pdf`，29、34、43、72、113–115、119–121、129 页 |
| 制作 | `RoboMaster 2027 机甲大师高校系列赛机器人制作规范手册V1.0.0（20261015）.pdf`，21–22、25、42–44、52、57–58 页 |
| 协议 | `RoboMaster 2027 机甲大师高校系列赛通信协议 V1.0.0（20261029）.pdf`，5–8、21–26、32–33、35–37、68–69、80–81 页 |
| 参赛 | `RoboMaster 2027 机甲大师超级对抗赛参赛手册V1.0.0（20261015）.pdf`，22–23、29 页。评奖指标与上场检录分开。 |

## 2. 必须先解决的项目

| 规则依据 | 代码证据 | 判定和处置 |
| --- | --- | --- |
| 协议表 1-5、1-36，`0x0305` 上限 5 Hz、48 B | `config.yaml:149–152` 约定 ROS 内部 20 Hz、外端 4.8 Hz。`cpp/src/telemetry.cpp:96–139` 仅发布 JSON，`python/referee_transport.py:94–110` 通过其他节点收发。 | **外端未验收**。20 Hz 内部消息可保留。4.8 Hz 是配置注释中的约定。必须在实际写出端验证唯一发送者、频率、帧长、顺序和掉线处理。 |
| 同表，保留位不承载机器人坐标 | `python/RM_serial_py/ser_api.py:108–130` 的 `build_data_radar_all` 把 2、6 放入双方保留槽。`config.yaml:213` 仍有 2 号猜点。 | **直连编码不符合字段定义**。注入 2、6 坐标，保留位实际非零。兼容内部 v1 时可保留键，但生产端强制无效，最终编码器再独立清零。 |
| 协议表 1-22、1-24，`0x020C` 2 B、`0x020E` 8 B，均 1 Hz | `python/main.py:1736–1755` 仅取前 6 位并将标志乘 120，读取 020E 首字节。C++ 发布器不负责此接收。 | **旧接收不完整**。020C 是双方阈值标志，不能恢复精确 P。外端是否已正确处理有待核对。 |
| 协议表 1-25、1-34，`0x0301` 内 `0x0121` 内容 13 B | `python/RM_serial_py/ser_api.py:141–168` 仍拼 8 B 内容，另有 6 B 交互头。 | **旧编码不兼容**。现有交互数据 14 B，规范对应 19 B。若不实现可选功能，禁用旧版请求路径并明确标记。不得仅改长度字段。 |
| 规则表 3-10，自动运行，多机数据可发己方全体，只能从哨兵接收 | `python/launcher.py:858` 仍启动 Python，README 推荐 C++。CMake 默认 ROS2 关闭，C++ 遥测初始化失败时可继续处理视频。 | **入口与就绪条件缺口**。选定赛场入口、锁阵营和相机、阻止双发布，桥端按来源过滤多机交互。裁判系统下行消息另行解析。 |
| 规则 `5.7.4`，准确性按发送坐标与实际平面位置比较 | `cpp/include/radar/types.hpp:107` 非 missing 且有坐标即 valid。`cpp/src/telemetry.cpp:41–61` 让保持与猜点也可有效，observed_at 填发布时刻。Python 构造器不直接使用 valid_names 做最终有效性判断。 | **存在过期风险**。保持、预测并非规则一律禁止。融合时默认只让新鲜确认观测参评，保留状态和原始观测时刻。对猜点另做回放，不以 valid 代替新鲜度。 |
| 规则第 34 页、协议第 21 页 | `cpp/src/projector.cpp` 采用地面反投影、掩码和第二平面，越界点可被夹到地图内。场地向两边倾斜 1°–2°。 | **坐标与精度待标定**。第 21 页坐标注释属于相关位置数据，需用 0305 实际显示再核对。现有 2800×1500 cm 属工程坐标约定。不得因相机换边重复镜像，也不能将裁剪后的数值作为有效性证明。 |

### 2.1 发包契约

按表 1-36 的字节偏移核对，坐标每个分量 uint16，单位 cm。每格为 x、y 两个分量的起始偏移。保留位写零作为工程约定。

| 方向 | 1 号 | 保留 | 3 号 | 4 号 | 保留 | 7 号 |
| --- | --- | --- | --- | --- | --- | --- |
| 对方 | 0 / 2 | 4 / 6 | 8 / 10 | 12 / 14 | 16 / 18 | 20 / 22 |
| 己方 | 24 / 26 | 28 / 30 | 32 / 34 | 36 / 38 | 40 / 42 | 44 / 46 |

- (0,0) 表示未发送该车，单轴为零仍可有效。附录全局 ID、模型标签、内部 JSON 名字、串口槽位、选手端 `RadarInfoToClient` 是不同接口。附录列有 5 号、6 号不代表允许写入以上保留位。禁止将 5 改名为 6。
- `0x020C` 的对方标志位为 0、2、3、5，己方为 6、8、9、11，分别对应 1、3、4、7。其余位按保留处理。`0x020E` 包含状态及区域数据，后者采用 mm。`0x0121` 内容内偏移 8、9、11 是新增字段，不能混用 0305 的 cm。机器人交互 `0x0301` 的全类型上行总上限另为 30 Hz。雷达 ID 9/109，服务器 ID 0x8080。
- `main` 的 `models/armor_batch_openvino_model/armor_batch.yaml` 有 2、5，内部遥测有 2、6。应按实际模型元数据建立显式映射，额外类别有明确拒绝原因。旧测试只检查 12 个内部键和排除 B5，覆盖不到最终字节流。

### 2.2 比赛效果应怎样验证

规则表 5-29、5-30 以每车独立进度为依据。准确 d < 80 cm，半准确 80 ≤ d < 160 cm，错误 d ≥ 160 cm。准确或半准确连续时分别对 x 加 1 或 0.5，打断后从 1 或 0.5 起。错误连续时减 0.8，打断后从 −0.8 起。每累计 0.5 s 未收到该车坐标按一次错误。每次先更新 x，再把 P+x 限制到 0–150。复活保留 P，x 清零。应以裁判接收记录或明确标注的代理时刻回放，不得按每帧推理重复累计。

验收序列直接取第 114 页。5 Hz 连续准确 15 次到 120，连续 5 次错误到 108，随后 1 秒中断到 97.6，连续两次准确到 100.6。额外测 79.99、80、159.99、160 cm，丢帧跨多个 0.5 秒、复活、上限和下限。表 5-30 的对方阈值 100、120，己方阈值 50。第 72 页定位模块离线和第 115 页等级差异会影响判定或效果，条件未知时标记为假设。不能把模型估计进度当成裁判真实 P。第 114 页双倍效果机会按有效时间并集累计，60 s 一次、每局最多两次、每次 30 s，独立于识别算法。信息波相关功能和额外决策不属于本次视觉代码已验收能力。

### 2.3 实物、部署与归属核对

| 类别 | 按本地手册核对的内容 | 尚需证据 |
| --- | --- | --- |
| 运算端 | 制作 S60、S96–100。开源操作系统，全自动，调试遥控器最多 1 个。运算端尺寸不超过 600×350×600 mm，总功率上限 750 W，供电按手册 220 V / 50 Hz。无线设备不得安装使用，不能拆除的须在系统禁用。 | 整机尺寸、功率记录、开源系统和无线设备状态。WSL 开发环境不证明现场主机达标。`radio_ros` 这个名字也不能证明现场使用了无线网卡。 |
| 传感端 | 制作 S96、S98、S101–104，规则 `4.2.5`。有线连接、能显示调试画面。平台 3.4×1.16 m，距地约 2.4 m，传感端不超平台、总高不超 1500 mm，最大工作电压 60 V，固定与防护、无线接收装置位置需核对。 | 实测支架与光心位置、实际线缆和 1920×1080 HDMI 显示。仿真相机 z=4.3 m 不能直接当现场高度，先统一高度参考面。 |
| 接入与赛前 | 制作 S110、S112，规则 119–121 页与 R23。按正式比赛指定主控方案，核验电源管理模块和有线接口可达性，准备阶段结束按要求放置遥控器。 | 检录照片、台架连通测试、三分钟准备演练、赛中无人干预记录。 |
| 开源与参赛 | 制作 `2.2`、S61–64 及参赛手册第 22–23、29 页。涉及整机或构型再设计时按适用条款留存材料，单纯参考算法不直接等同于整机构型复用。 | 记录来源、原作与本队改动、权重和数据授权范围。评奖中的时均表现指标不作为软件合规门槛。 |


## 3. 两套实现的逐模块取舍

取舍顺序为 2027 字段与自动运行要求、可复现的比赛指标、目标机时延和资源、维护成本。没有同机同输入结果时先指定生产基线和实验候选，不声称候选已胜出。

| 领域 | 港科大可借鉴之处与源码局限 | 给本队的决定 |
| --- | --- | --- |
| 入口与运行平台 | [main.py](https://github.com/hkustenterprize/RM2025-Radar-Algorithm/blob/f12fe91eca9d34aff682f659e92410da4a5ef273/main.py) 组装相机、通信和 UI，[主循环](https://github.com/hkustenterprize/RM2025-Radar-Algorithm/blob/f12fe91eca9d34aff682f659e92410da4a5ef273/main_event_loop.py#L306) 分离后台处理。配置依赖 CUDA、engine 和本机路径，演示默认视频，启动会初始化通信。 | **本队优先**。以 `cpp/src/main.cpp` 和 OpenVINO 为赛场数据路径，保留 Python 标定与启动台。新增显式比赛、离线、仿真配置。预热使用隔离状态，不能把预热检测计入比赛。 |
| 相机与录像 | [hik.py](https://github.com/hkustenterprize/RM2025-Radar-Algorithm/blob/f12fe91eca9d34aff682f659e92410da4a5ef273/driver/hik_camera/hik.py#L44) 让推理、显示等按消费组读取最新帧，但用槽位判断更新，绕环有歧义。录像启动路径还重建了无界队列。 | **融合设计**。主线程只消费单调序号的新帧，像素与时间戳同源，推理和录像分开，录像有界并记丢帧。`main` 的 `frame_source.cpp:110–125` 指定序列号未命中仍可能使用第 0 台，赛场配置应拒绝。 |
| 车辆框 | [PredictorWithTracker](https://github.com/hkustenterprize/RM2025-Radar-Algorithm/blob/f12fe91eca9d34aff682f659e92410da4a5ef273/model/yolov12/predictor_with_tracker.py#L45) 调用持久跟踪，[botsort.yaml](https://github.com/hkustenterprize/RM2025-Radar-Algorithm/blob/f12fe91eca9d34aff682f659e92410da4a5ef273/config/botsort.yaml) 配置了外观关联。配置打开不证明目标环境已运行该能力。 | **保留本队两轮高低置信度匹配**。现有 `VehicleTracker` 已有短轨和匈牙利分配。先验证短轨身份独立性，再对遮挡样本单独评估外观特征。避免两套车辆跟踪器串联。 |
| 分类与训练 | [配置](https://github.com/hkustenterprize/RM2025-Radar-Algorithm/blob/f12fe91eca9d34aff682f659e92410da4a5ef273/config/params.yaml) 默认 enhanced two_step。实际是车框、车内板框及颜色、批量数字分类。[armor_detector.py](https://github.com/hkustenterprize/RM2025-Radar-Algorithm/blob/f12fe91eca9d34aff682f659e92410da4a5ef273/model/armor_detector.py#L149) 使用数字最大置信度，颜色与编号按旧类表偏移。另有灯条、PFA YOLOv5 分支。 | **保留本队异步 ROI 为主**。`openvino_detector.cpp:317,387–391` 已使用 batch=1 多请求池。优先对歧义样本追加轻量数字复核，保留各项置信度。用明确类名映射 7 号，验证颜色顺序、无效裁剪与负类。不得直接复制 2025 的加 5、加 10 索引。 |
| 数据与域差异 | [数字训练代码](https://github.com/hkustenterprize/RM2025-Radar-Algorithm/blob/f12fe91eca9d34aff682f659e92410da4a5ef273/model/digit_classifier/train.py) 和 [增强](https://github.com/hkustenterprize/RM2025-Radar-Algorithm/blob/f12fe91eca9d34aff682f659e92410da4a5ef273/model/digit_classifier/transform.py) 涵盖类别权重、遮挡与扰动。报告还强调真实遮挡样本。 | **吸收方法**。按比赛局、采集时段、机位分组隔离训练验证，留独立 2027 实拍集，仿真仅作对照。统计各车、跨色、无数字和混淆样本，禁止把同一连续片段随机拆帧后报告泛化效果。 |
| 身份与短轨 | [tracker.py](https://github.com/hkustenterprize/RM2025-Radar-Algorithm/blob/f12fe91eca9d34aff682f659e92410da4a5ef273/tracker/CascadeMatchTracker/tracker.py#L109) 将短轨 ID、IoU、空间距离和近期类别历史用于全局分配。[type.py](https://github.com/hkustenterprize/RM2025-Radar-Algorithm/blob/f12fe91eca9d34aff682f659e92410da4a5ef273/tracker/CascadeMatchTracker/type.py#L61) 使用有界历史。但未知票均摊、更新常传 1.0，置信度与归一化数组共用引用，匈牙利后才拒绝高代价匹配。 | **融合到现有 IdentityManager**。本队已有角色槽与全局匹配。为未知增加显式未分配选项，把不可行配对在求解前屏蔽。保留证据总量和时效，禁止历史单票在空帧反复确认。换绑时独立审计。 |
| 运动与缺失 | 港科大 [Kalman](https://github.com/hkustenterprize/RM2025-Radar-Algorithm/blob/f12fe91eca9d34aff682f659e92410da4a5ef273/tracker/CascadeMatchTracker/kalman.py) 分图像和场地空间。[追踪循环](https://github.com/hkustenterprize/RM2025-Radar-Algorithm/blob/f12fe91eca9d34aff682f659e92410da4a5ef273/tracker/CascadeMatchTracker/tracker.py#L200) 将预测框反投影后又更新场地滤波器。[猜点](https://github.com/hkustenterprize/RM2025-Radar-Algorithm/blob/f12fe91eca9d34aff682f659e92410da4a5ef273/tracker/CascadeMatchTracker/guess_pts.py#L72) 考虑方向和距离，主循环可能将猜点设为有效。 | **保留两域，隔离预测**。时间步用采集时间，一份新观测更新一次。缺失只预测、协方差扩张。旧地图猜点、固定帧 TTL 和预测自更新不迁入。盲区策略仅在离线对照中保留。 |
| 标定工具 | [UI](https://github.com/hkustenterprize/RM2025-Radar-Algorithm/blob/f12fe91eca9d34aff682f659e92410da4a5ef273/interface/core.py#L2140) 引导关键点、显示误差，[solvepnp.py](https://github.com/hkustenterprize/RM2025-Radar-Algorithm/blob/f12fe91eca9d34aff682f659e92410da4a5ef273/transform/solvepnp.py#L144) 中第 144 行同名方法覆盖第 42 行实现，实际优先执行 ITERATIVE。 | **采用引导与残差验收**。按 2027 实测相机内参、畸变和具名三维点标定。另行实现有测试的鲁棒拟合与留出点验收，不假设原版 RANSAC 已生效。保留本队双层 NPY，标定输出完整验证后再原子替换。 |
| 坐标与非平面场地 | [ray_renderer.py](https://github.com/hkustenterprize/RM2025-Radar-Algorithm/blob/f12fe91eca9d34aff682f659e92410da4a5ef273/transform/ray_renderer.py#L69) 去畸变、相机射线、网格求交。[detector.py](https://github.com/hkustenterprize/RM2025-Radar-Algorithm/blob/f12fe91eca9d34aff682f659e92410da4a5ef273/tracker/CascadeMatchTracker/detector.py#L85) 未命中改为三维零向量，经 [solidwork2uwb.py](https://github.com/hkustenterprize/RM2025-Radar-Algorithm/blob/f12fe91eca9d34aff682f659e92410da4a5ef273/transform/solidwork2uwb.py) 可能变成场地中心。2025 模型和阵营变换不适用本队场景。 | **2027 射线方案为优先实验，双层为当前默认**。独立区分接地点、可见面与行驶面。无交点和歧义明确无效。先同输入离线对照，再评估 CPU 查表或加速结构。禁止直接使用 2025 PLY、外参或镜像公式。 |
| 通信与显示 | [旧消息](https://github.com/hkustenterprize/RM2025-Radar-Algorithm/blob/f12fe91eca9d34aff682f659e92410da4a5ef273/driver/referee/serial_protocol.py#L442) 只有一侧 12 个 uint16，共 24 B。[消息线程](https://github.com/hkustenterprize/RM2025-Radar-Algorithm/blob/f12fe91eca9d34aff682f659e92410da4a5ef273/driver/referee/referee_comm.py#L196) 按旧周期调度。UI 含裁判状态、曝光和标定面板。 | **采用本队 ROS 2 边界与 2027 专用适配**。仅借用状态面板和心跳思想。严禁直接复用 2025 包结构、发送周期、旧角色、未知阵营默认红方或调试时自动打开比赛串口。 |

补充证据见[上轮取证 CSV](review/stage_c_forensic.csv)。第 57 帧 R3 保持短轨 16 但框落在 B4，87 帧 R4 已换成短轨 19 且框在 B3。两种现象需要分别检验短轨串车和角色换绑。真实根因需补充候选矩阵及当前帧证据。仅改数字识别或投影无法覆盖两者。

港科大 [README](https://github.com/hkustenterprize/RM2025-Radar-Algorithm/blob/f12fe91eca9d34aff682f659e92410da4a5ef273/README.md) 与 [LICENSE](https://github.com/hkustenterprize/RM2025-Radar-Algorithm/blob/f12fe91eca9d34aff682f659e92410da4a5ef273/LICENSE) 要求关注来源署名。若移植源码，保留原版权及许可文本，记录修改文件与上游 SHA。SDK、内嵌第三方、模型和数据另列出处与授权状态。建议优先独立实现接口与算法实验，避免整库复制。

## 4. 本轮复测与复现

| 环境 | 本轮结果 |
| --- | --- |
| main 干净导出 | Python 82 通过。ROS2=ON、Release 构建成功，宏已开启，CTest 发现 0 项。默认运行回落 CPU，因 `raw/ultra2025_radar_data/calibration/blue.npy` 缺失退出。临时配置指向内置测试矩阵并关闭通信，静态图跑完 2 帧。只证明输入链可启动。 |
| sim/gazebo 工作区 | ROS2=ON、Release 的 CTest 14/14 通过。`tests` 加上轮探针 170 通过、2 失败。初查时缺 status 和 audit_pose_3d，工作区更新后复测发现 `test_field_terrain_audit.py:112` 将实心占用判为 unknown，`:200` 将净空不足判为 solid_occupied。现有 `sim_scenes.py` 已有 legacy 与 candidate_c2，不能视为 C2 已验收。 |
| 本轮新增直连探针 | 2 通过、4 失败。红蓝布局与零轴用例通过。两侧保留位注入均读回 (123,456)，两侧决策内容均出现 `assert 8 == 13`。探针单独运行，未计入上述常规项。 |

```bash
# 在本仓库根目录运行，保持当前分支和未跟踪文件不变
d="$(mktemp -d)"
mkdir -p "$d/main"
git archive c21e827 | tar -x -C "$d/main"
(cd "$d/main" && PYTHONPATH="python:.:$PYTHONPATH" PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest tests -q)
RM27_SOURCE_ROOT="$d/main" PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q --tb=line docs/review/rmuc2027_contract_probes.py
# 上行在旧版预期返回 1
source /opt/ros/humble/setup.bash
source /opt/intel/openvino_2026/setupvars.sh
cmake -S "$d/main/cpp" -B "$d/build" -DCMAKE_BUILD_TYPE=Release -DRADAR_ENABLE_ROS2=ON
cmake --build "$d/build" -j6
ctest --test-dir "$d/build" -N
```

本轮没有真实比赛通信端抓包、目标 NUC 的 GPU/NPU 性能实测、港科大权重对跑或重新启动 Gazebo。任何尚无直接证据的性能结论均需后续对照。
