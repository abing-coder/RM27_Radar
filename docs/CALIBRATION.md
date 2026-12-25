# 单目场地标定

本教程适用于 `main` 和 `sim/gazebo` 的离线录像。现场使用固定相机时，选点和验收方法相同。Gazebo 正常启动会为虚拟机位准备标定，手动练习请使用独立运行目录。

标定程序为地面和高台分别求一张从相机图像到地图的单应性矩阵。每层至少需要 4 对分散的点，建议在地标清晰时选 6 对，让程序有机会识别误点。当前双层投影可以直接使用原始图像，不强制提供相机内参。图像裁剪、缩放、去畸变方式须与运行时一致。

## 怎样选点

[![Ultra 2025 蓝方录像第 100 帧与配套地图，白色为地面，绿色为高台](images/ultra2025_calibration.png)](images/ultra2025_calibration.png)

点开原图，在数字左下方找小圆点。**同一高度的左右两列按编号配对。** 同一个数字会在另一层再次出现。示例来自[成都大学 Ultra 公开数据集](https://github.com/NGC2237plus/Ultra-Radar-Dataset-2025)，像素坐标以各自原图左上角为原点，向右为 x 正方向，向下为 y 正方向。表中坐标用于核对日志，窗口缩放后请按地标点选。

| 层与编号 | 相机中可辨认的地标 | 相机像素 (1300 × 900) | 地图像素 (1500 × 2800) |
| --- | --- | --- | --- |
| 地面 0 | 远端蓝方基地白色轮廓靠近镜头的一边，左折角 | (664, 357) | (829, 2380) |
| 地面 1 | 同一轮廓最右侧尖角 | (785, 345) | (545, 2576) |
| 地面 2 | 画面右侧黑色地板上白色框线的左上折角 | (1071, 607) | (261, 920) |
| 地面 3 | 中央高台前方黑色地板上白框下沿左折角 | (520, 592) | (801, 889) |
| 地面 4 | 画面底部中央偏左，红色长斜线的近端转角 | (450, 830) | (747, 485) |
| 地面 5 | 同一条红色长斜线的右端转角 | (1018, 723) | (360, 678) |
| 高台 0 | 蓝方前哨站左侧，台面白线的尖角 | (390, 399) | (1227, 1676) |
| 高台 1 | 台面远侧白色长线由横向转为斜向的位置 | (769, 405) | (580, 1686) |
| 高台 2 | 红方前哨站右侧，台面白线向下转折处 | (1026, 513) | (264, 1129) |
| 高台 3 | 红方前哨站左后方，台面白色斜线与横线的连接处 | (904, 429) | (379, 1540) |
| 高台 4 | 台面近侧白色长线左端，斜线转横线处 | (478, 495) | (908, 1120) |
| 高台 5 | 同一条台面白色长线右端折角 | (658, 502) | (687, 1120) |

## 复现录像示例

先从[项目首页](../README.md)完成 C++ 构建，按[设备与工具](SETUP.md#设备与工具)安装 Python 依赖并激活对应环境。下列命令在仓库根目录、同一个 Bash 终端中执行。需要图形桌面、PyQt5，以及[配套录像与地图](SETUP.md#ultra-示例录像)。原始录像未随仓库分发。

### 1. 准备独立配置

脚本校验蓝方示例录像指纹和配套文件，为本次练习创建新目录。它把新标定路径同时写进练习配置，保存后可以直接用这份配置回放。第一次保存前该路径下没有矩阵，先做输入检查。

```bash
mkdir -p .runtime
out=$(mktemp -d "$PWD/.runtime/calibration.XXXXXX")
echo "$out"
PYTHONPATH=python python3 -B - "$out" <<'PY'
from pathlib import Path
import sys, yaml
from launch_policy import video_profile, write_effective_config

out = Path(sys.argv[1]).resolve()
cfg = yaml.safe_load(Path("configs/offline_video_template.yaml").read_text())
cfg["global"]["test"]["video_path"] = "raw/ultra2025_radar_data/ultra2025_match.mp4"
cfg = video_profile(cfg, Path.cwd())
if cfg["global"]["map_season"] != "ultra2025":
    raise SystemExit("未匹配到示例录像，请核对文件名、内容和配套地图")
cfg["calibration"] = {"points_per_layer": 6, "run_after_save": False}
cfg["global"]["test"]["start_frame"] = 100
cfg["paths"]["calibration"]["blue"] = str(out / "blue.npy")
write_effective_config(cfg, out / "practice.yaml")
PY
python3 -B python/calibration.py --config "$out/practice.yaml" --check-input-only
```

应看到 `side=B`、`shape=1300x900` 和本次目录下的 `blue.npy`。检查失败时先核对录像和地图，不能用 2027 地图代替。

### 2. 在窗口中操作

```bash
python3 -B python/calibration.py --config "$out/practice.yaml" --no-update-config
```

1. 本例己方为蓝，窗口的「对方」应选红方。确认右图与截图一致，再按「开始标定」。开始后阵营锁定。
2. 默认是高度 0。在左图点击地面 0，紧接着在右图点击对应的 0。按上表完成白色 0–5。左右编号各自递增，错一位会影响后面的配对。
3. 按一次「切换高度」，用同样方法完成高台绿色 0–5。点错可拖动已有点，或按「撤回」、`Z`、退格键。撤回后看日志确认当前高度。
4. 按「保存计算」。检查终端中两行 `height=0` 和 `height=1`。示例中两层均显示 `RANSAC+LS(6/6)`，表示 6 对点全部参与最终拟合。若有点被排除，先检查编号和所在平面。

同一赛季、同一朝向的地图可提前用「地图预制」保存右侧地图点。导入前核对底图、阵营、每层点数及编号顺序。导入后仍需逐层点击相机画面。地图点可复用，移动机位后相机点要重新采集。

### 3. 复查并回放

```bash
ls "$out"/blue.npy "$out"/blue_points.npz "$out"/blue.meta.json
python3 -B python/preflight_check.py --config "$out/practice.yaml" --json
./cpp/build/radar_vision_cpp --config "$out/practice.yaml" --start-frame 1500
```

预检通过后核对 `[Startup]` 里的 `map_season=ultra2025` 与 `calib=` 路径。三个文件分别保存双层矩阵、点对数据和元数据，备份与恢复时整组保留。示例的两层平均拟合残差约为 1.59 和 1.81 个地图像素。手动点击会产生差异，这两个数值不能代表机器人定位的厘米误差。

## 换到自己的赛场

1. **固定成像条件。** 锁紧镜头和支架，确定分辨率、裁剪与对焦。选点前检查近端和远端地标是否可辨，尽量让点围住机器人活动区域。避免点排成一线或集中在同一角落。
2. **准备本地配置。** 录像使用 `global.camera_mode: test` 和 `global.test.video_path`，海康相机使用 `hik` 并填写本机序列号。核对 `global.state`、`global.map_season`、对应赛季底图与掩码。配置副本的顶层 `calibration` 控制点数，`paths.calibration.blue` 或 `red` 指向本次可写的 `.npy`。详见[现场设备检查](MONOCULAR_OPERATOR_SOP.md)。
3. **重新标定。** 将上面命令的配置路径换成自己的副本。若另用 `--output` 指定保存路径，运行前也要更新副本中对应阵营的标定路径。`--side B` 指己方蓝色，`--no-update-config` 避免阵营选择写回配置。
4. **独立验证。** 每层另留几个未参与拟合的已知地标，覆盖近端、远端和边缘。核对地标投影和机器人在已知位置停靠时的落点。各层分别记录偏差，只有可靠的场地坐标才能用于报告厘米误差。斜坡不属于两个水平面，单独观察过渡区。
5. **发现偏差时定位原因。** 整场方向颠倒先查阵营和地图朝向。只有高台偏移先查选层和掩码。边缘偏差大先查点的分布、畸变、裁剪和分辨率。移动相机、调整焦距或改变图像几何后重新标定。
