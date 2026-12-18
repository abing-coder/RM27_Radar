# 给 Gemini 的执行任务　RMUC 2027 机器人外观与地图校准

请在 `~/RM27_Radar_Vision` 的 `sim/gazebo` 分支完成机器人模型升级和地图复核。审查基线为 `0677655`，先读 [Stage E 复核报告](STAGE_E_RECHECK_REPORT.md)。保留唯一工作树。`main@8953a5b` 只读，不创建副本。完成每项独立验收后自行按路径本地 commit。禁止 push、合并、清理用户未跟踪文件或将大型第三方素材打包进项目。

**优先级**　先建立合规相机和点阵装甲对照，再接入整车机械外形，最后检验识别与定位收益。模型细节、相机外参、光照、投影器、权重、检测阈值分别做对照。旧实验只能代表旧外观域，尤其是 B3 无正样本、B4 仅 6 条和小于 16 px 的数字。暂缓用旧贴图大规模重训。

## 1　已经准备好的机械资源

本机素材缓存为 `~/.cache/rm27-radar-assets/`，下面的本地路径相对此目录。第三方素材留在缓存中，路径可通过 CLI 参数覆盖。缓存中的 HTML 和下载片段不作为工程依赖。只使用已核验的资源，不运行第三方包自带的控制器、插件或二进制文件。

| 用途 | 原作品、格式与核实范围 | 实施选择 |
|---|---|---|
| 3/4 步兵 | [DynamicX / rm_description](https://github.com/rm-controls/rm_description/tree/a4b31828bf964e491d3ba5a731d12c1213562feb)，BSD-3-Clause，[许可文本](review/DynamicX-LICENSE.txt)。`rm_description.zip` 已验，`visuals/standard3.urdf`、`standard4.urdf` 和相应 SDF 均已生成 | 优先用 standard3 的全向轮和结构外观做小规模验证。3、4 的零姿态尺寸与几何资源高度重复，不能当成独立车型训练。再做不同外壳或实车扫描版 |
| 7 哨兵 | [盐城工学院 SaltWave RM2026 半舵半全向哨兵](https://bbs.robomaster.com/article/1883272?source=4)，`哨兵机械件.zip` 内的 `哨兵机械件/半舵哨兵.STEP`。已按公开 ZIP 目录取出整车文件并验证成员 CRC32 `31e88fe9`，缓存 `SaltWave_2026_sentry.step`，386126020 B | 作为轮式哨兵首选 CAD。DynamicX sentry 上下双云台旧结构只作差异对照。原 CAD 尚未做装配可用性及尺寸验收 |
| 1 重装 | [安徽信息工程学院 Artisans RM2026 隧道英雄](https://bbs.robomaster.com/article/1685269?source=8)，附件 `26-英雄.STEP`，缓存 `Artisans_2026_hero.step`，229436838 B，附件 MD5 已核对。另有 `visuals/hero.urdf` | 以旧英雄提供结构尺度参考。按 2027 制作规范 `2.4.1` 和实际重装外观补充收纳及工作姿态，不能直接标成 2027 实车 |
| 港科大机械备选 | [RM2026 过洞哨兵](https://bbs.robomaster.com/article/2018237?source=1)、[RM2026 串联腿步兵](https://bbs.robomaster.com/article/1938220)、[RM2025 舵轮英雄](https://bbs.robomaster.com/article/761377) | 前两包已查 ZIP 中央目录。哨兵主装配 `Tunnel_Sentry_Full.SLDASM`，步兵压缩包 `HKUST_RM26_Infantry.zip`。两包仅有局部 STEP，整车需 SolidWorks 或兼容工具。英雄页提供 SLDPRT 与 RAR。未下载三套完整装配 |
| 旧模块参考 | [RoboMaster OSS](https://github.com/robomaster-oss/rmoss_gz_resources/tree/20530be7afda1c6a15cab90a46706aa58463acba/resource/models)，Apache-2.0，`rmoss_gz_resources.zip` 内有 rm22_armor_module 和 rmua19_standard_robot 的 SDF、DAE | 参考模块拆分和材质处理。旧屏幕、贴纸、板型和布局不可直接复用为 2027 真值 |
| 已排查的导航包 | [北极熊 PB_RM_Simulation](https://github.com/LihanChen2004/pb_rm_simulation/tree/457cae56c33e2eb407ad412608b02e2c2c716286)，MIT，`pb_rm_simulation.zip` | 有 Xacro，随包 STL 主要为旧地图和 Mid360，未找到所需的精细哨兵整车网格，排除作为主模型 |

SaltWave、Artisans 和港科大 2026 哨兵帖标有 CC BY-NC-SA 4.0。文章声明和附件授权分别核对，保留作者与来源，未经确认不重新发布 CAD 或转换后的网格。上述附有许可的代码包也要核实第三方网格的单独声明。使用港科大串联腿整车还需核实与预期角色和场景的匹配程度。

```text
缓存 STEP 的 SHA-256
05531b366ff775a945b514e37d2c72c7fd8a51404fb998c4e87bb1ee77015167  SaltWave_2026_sentry.step
71d6ddb07672028613c03ab2abca508cd616f93a3e2b5481b6696a063b86dd6e  Artisans_2026_hero.step
```

### 已验证的 Gazebo 预览

![Gazebo Classic 近距相机实拍的五个无贴图静态模型](images/dynamicx_gazebo_preview.png)

前排从左到右是 hero、standard3、standard4，后排是 standard5、sentry。standard5 仅用于观察同系列差异。已验证 ROS 2 Humble Xacro 展开、视觉 STL 引用、五个 SDF 语法和 Gazebo Classic 11.10.2 无头 ROS 图像回读。预览采用近距镜头、无车队涂装、无点阵模块，白色仅为查看结构。该次短测出现 Gazebo 本地位姿队列告警，未评估实时性能。

| 模型 | 零关节姿态视觉包围盒 XYZ，米 | 实例化 STL 三角面数 |
|---|---|---:|
| hero | 0.630 × 0.544 × 0.619 | 314470 |
| standard3 / standard4 各 | 0.491 × 0.553 × 0.483 | 388712 |
| standard5 | 0.491 × 0.553 × 0.483 | 327380 |
| sentry | 0.550 × 0.395 × 0.752 | 269586 |

`visuals/inventory.json` 保存精确结果。[准备脚本](review/prepare_dynamicx_visuals.py)展开零关节姿态并合并到单个静态 link，保留各 STL 自带比例。模型最低点只用于预览归零，不能作为车轮接地点。URDF 依赖缓存内的 ROS 包。SDF 用本地 file URI，移动缓存后重新生成。只将视觉部分用于后续适配，不要直接替换巡逻模型。

```bash
cd "$HOME/RM27_Radar_Vision" || exit 1
source /opt/ros/humble/setup.bash
source /usr/share/gazebo/setup.sh
cache="$HOME/.cache/rm27-radar-assets"
export GAZEBO_MODEL_PATH="$PWD/sim/gazebo/models:${GAZEBO_MODEL_PATH:-}"
export GAZEBO_MODEL_DATABASE_URI=""
export AMENT_PREFIX_PATH="$cache/visuals:$AMENT_PREFIX_PATH"
gz sdf -k "$cache/visuals/preview.world"
# 仅需重建时执行，输出指向新目录，脚本核对选定文件内容摘要
# mkdir -p "$cache"
# curl -fL https://codeload.github.com/rm-controls/rm_description/zip/a4b31828bf964e491d3ba5a731d12c1213562feb -o "$cache/rm_description.zip"
# python3 docs/review/prepare_dynamicx_visuals.py --out "$cache/rebuilt-visuals"
```

## 2　地图复核与待修项

### 2.1 已经核对

[官方场地图纸](https://bbs.robomaster.com/article/1970956?source=1) 中 RMUC2027_V1.0.0.stp 与本地 `raw/cad/RMUC2027_V1.0.0.stp` 长度 653443279 B、MD5 `3d3d6a411f44e9a4983794261b3f0bf7` 一致。SHA-256 与场地 manifest 及本机 RM27_DRONE 原件一致。两仓库导出场地目录逐文件相同。保留当前 RMUC 底图，勿使用 RMUL 或旧赛季场地。

- 81 个实例引用 43 份 DAE、40 份 STL。每个实例在相同局部坐标下视觉与碰撞网格 AABB 最大端点差 0.00324 mm。这里只核对外包络，不能证明每个三角面和材质都一致。
- 两张阵营图与掩码均为宽 1500、高 2800，横版底图 2800×1500。红图转 180°、横图顺时针转 90°与蓝图的通道均值绝对差分别约 0.56、0.55（0–255）。两侧 NPY 与当前名义相机及 0/0.30 m 平面计算一致。该项无法证明实场标定准确。
- 原项目说明中的 STEP 重建脚本、`official_layout.yaml` 实际位于本机 `~/RM27_DRONE/ws/src/rm_field_gazebo/`。将这些路径标成可选来源，避免运行时依赖另一个仓库。
- `scripts/sim_radar.sh` 缺省场景仍为 legacy。以 5 mm 容差检查，R3/B3 出生点分别穿入 282.90/286.67 mm，其余四车悬空 51.75–67.66 mm。红蓝八车世界以 0.02 m 步长重测均通过，八车最小中心距 1.5955 m。旧车是运动学模型，无 collision 标签。路线结论仅对当前手工车体包络成立。

### 2.2 识别风险

1. **相机高度**　比赛规则 V1.0.0 `4.2.5` 图 4-18 的平台相对场地约 2.4 m。制作规范 S98 表 2-14 限传感器端总高 1500 mm。当前光心 `x=±14.8 m, z=4.3 m`，较名义平台加设备总高约高 0.4 m。需要先统一 CAD 和图纸的高度基准，计入相机外壳、支架和栏杆遮挡。不要把 3.9 m 直接当成实际光心或把 4.3 m 当成已测值。
2. **装甲**　[制作规范 `2.1.4`](https://bbs-web-static.robomaster.com/fe96f58dd62543caa97436a233ec3aab1792048283121/RoboMaster%202027%20%E6%9C%BA%E7%94%B2%E5%A4%A7%E5%B8%88%E9%AB%98%E6%A0%A1%E7%B3%BB%E5%88%97%E8%B5%9B%E6%9C%BA%E5%99%A8%E4%BA%BA%E5%88%B6%E4%BD%9C%E8%A7%84%E8%8C%83%E6%89%8B%E5%86%8CV1.0.0%EF%BC%8820261015%EF%BC%89.pdf#page=16) 指明 2027 受击面为点阵屏，可显示编号或图案，V1.0.0 说明具体样式后续更新。当前 `generate_sim_assets.py` 用 OpenCV Hershey 字体和固定灯条，八车用同一个 28 visual 模板。S120 的法向与上方向夹角 75°，对应向上 15°。现有局部 +X 为板面法向，pitch −0.44 rad 对应约 25.21°。应先将几何与图案分开改，禁止把未核实的点阵字形标为官方样式。
3. **双层选层**　[只读审计脚本](review/rm27_map_check.py)在 28×15 m 内取 42000 个 10 cm 单元中心，先向下求与场地网格第一交点，仅保留 cad_0 和 cad_8 符合 1.5° 横坡、名义层高偏差 <5 mm 的 22018 点。再从实际配置的相机光心检查视锥与静态场地遮挡，首交点误差不超过 1 cm。按现有 C++ 的浮点投影、整数截断、夹取及黑色选层规则复算。结果保存在[审计 JSON](review/rm27_map_baseline.json)。

| 视角 | 可见地面点 / 选到另一层 | 可见高台点 / 选到另一层 | 地面 P95 | 高台 P95 |
|---|---|---|---:|---:|
| 蓝 | 8477 / 139 | 4761 / 509 | 54.57 cm | 105.08 cm |
| 红 | 8471 / 138 | 4765 / 510 | 54.51 cm | 105.08 cm |

约 10.7% 的可见高台网格点选到另一层。这是理想接地点的投影诊断，未加入车框、机器人遮挡或可通行性筛选。偏差包含地面假设、横坡和相机透视，不能简单归咎于 PNG。不要直接涂改掩码。

## 3　按顺序实施，先写失败用例再改实现

### A　恢复可信场地

- 锁定旧配置和 SHA-256。保留 `--scene legacy` 回归入口。将无参数正常演示引导到已验收的 `rules_2027_8car`，同时检查脚本、帮助、README、world 生成、预期名单及现有 CI 调用。显式场景参数优先，不能静默改变旧夹具。
- 建立共用相机描述，驱动 SDF、生成器、标定、地形审计、独立标注和 E2。保留 4.3 m 历史对照。按规则图 4-18/19 建立雷达基座、栏杆与场地边界的相对位置，检查现场安装范围、镜头视锥、实际畸变、近端盲区和对侧板框宽度。用实测安装数据时记录来源和误差，无数据时标为假设。每次改变外参，在运行目录生成专用 NPY，禁止覆盖受控标定。
- 对地图分别核对实体、可见表面、可行驶面、裁判坐标与 UI。旧双层、局部坡面、三维网格按相同像素与身份对比。列出地面和高台错层分布、P50/P95、无效点、夹取点和开销。独立检查红蓝基地、前哨、台边、斜坡和边界。地图尺寸或旋转一致无法代替地标控制点验收。

### B　装甲与整车

- 用本地 `~/RMUC2027` 制作规范 S120–S130 的各角色适用条款核验四面朝向、板高、遮挡和尺寸。通过局部坐标变换逐面测试法向。使用官方发布图样或经授权实拍。若缺图样，以独立可替换的点阵近似材质做实验，单独保存像素间距、显示内容、亮度、灯条和版本。车体底色、号码与灯色分离，禁止用夸大的数字和倾角提高检出。
- 先用 DynamicX 的 standard3 验证导入，然后在运行目录用 Open CASCADE 或 FreeCAD 读取两份 STEP，核验单位、装配关系与朝向。删除隐藏内件和重复机构，保留外轮廓、轮组、镂空、结构层次、面板与遮挡。记录简化前后面数和多视角轮廓差。为轮胎、金属、外壳和屏幕分配材质，避免纯白 STL。按距离准备简化版本，远处仍保留点阵和灯条 UV。移除旧板几何或遮蔽重复表面，防止穿插和闪烁。
- 提供显式选择旧模型与候选的 CLI，建议 `--robot-profile basic|cad`。保持实体名与 GT 语义不变。输出目录与 Gazebo 资源路径按运行隔离，避免旧同名模型优先加载。缺少资产时报告具体路径与原因，不能静默沿用旧模型并打上新标签。
- 预览 SDF 采用 static，仅用于外观检查。巡逻适配需保留 SetEntityState 链路并定义车体原点、支撑平面、轮子实际接触点、包络、装甲锚点、定位点与活动部件范围。先做冻结，再做巡逻。独立测试模型转向、切边、时钟回退与遮挡后的框位置。
- 同步改 `audit_field_terrain.py` 的固定轮位、轮缘与保险杠采样，`label_patrol_tracks_independent.py` 的统一半宽 0.28 m 和高度 0.50 m。用每种模型的几何和完整姿态生成独立投影框，核查被遮挡部分。不能继续用统一方盒评估不同形态。按实际包络重验出生点、整圈和转弯间距。GT 仅用于离线验收。

### C　验收、证据与回退

同一相机和场地先分别只改板角、点阵、车体，之后单独换相机、照明、投影器。固定车辆位姿时间表、种子、渲染设置和模型权重。每个视觉域保存无损相机图、车板裁剪、完整真值、角色、模型及标定哈希。对照组使用相同车位和相机，涉及相机变更时按同一世界点比较。禁止用旧画面和新画面的不同检测子集直接相减。

至少覆盖红蓝 1、3、4、7 的单车正侧视、远近、相邻、交叉、遮挡和八车冻结/巡逻。重跑 B3 没车框、B1 没板框、7→1、3→5。分别报告独立可见车召回、条件装甲召回、数字混淆、错误持续时间、覆盖率、定位分位数、真实时间系数、有效相机 FPS、推理时延和内存。按板宽 <16、16–23、≥24 px 分组。用独立实拍与相同姿态渲染比较轮廓、目标像素尺度、灯距、点阵外观、地面材质和遮挡。没有实拍时只结论到仿真域，列出需采集的支架高度、内外参、地标、车体和板面样本。

复算本轮地图对照可执行以下命令。地形脚本以报告中的总体通过字段判定，退出码 0 不能代表几何通过。

```bash
cd "$HOME/RM27_Radar_Vision" || exit 1
out="$(mktemp -d)" || exit 1
"$HOME/miniconda3/envs/radar/bin/python" docs/review/rm27_map_check.py > "$out/map.json"
python3 sim/scripts/generate_sim_assets.py --worlds-only --scene rules_2027_8car --output-dir "$out"
for side in blue red; do
  python3 sim/scripts/audit_field_terrain.py --scene rules_2027_8car --step 0.02 \
    --world "$out/rmuc2027_radar_$side.world" --json-out "$out/$side.json"
done
python3 sim/scripts/audit_field_terrain.py --scene legacy --step 0.05 \
  --world sim/gazebo/worlds/rmuc2027_radar_blue.world --json-out "$out/legacy.json"
```

提交前运行相关 pytest、ROS2 开关两套 CTest、脚本语法和 `git diff --cached --check`。提交报告附实际命令、失败输出、前后数据、原始图路径、授权记录、尚未验证项和切回旧配置的命令。不要将无材质预览当成可训练资产。
