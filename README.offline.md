# 征途 Uprising · 单目雷达站离线包

本包用于在装好运行依赖的 Linux 主机上检查设备和回放视频。解压后从包根目录运行，先用自带测试图确认 CPU 推理可用。

```bash
./cpp/build/radar_vision_cpp --config configs/offline_video_template.yaml
```

回放本地录像或图片可追加 `--video PATH` 或 `--image PATH`（互斥，仅限零外发离线模式）。在包根目录执行 `python3 -B tools/offline_acceptance.py` 可复跑离线预检、坏输入拒收、协议自检、合成媒体校验与静态图确定性对照。

程序直接打开识别画面和地图，按 `q`、`Esc` 或关闭窗口退出。查看[录像配置](docs/SETUP.md#直接回放录像)可以切换到自己的录像。默认按帧调度，装甲区域异步推理。离线模板关闭裁判通信。包内不含原始录像、Gazebo 场景、驱动或系统运行库。

[依赖与设备检查](docs/SETUP.md) · [第三方来源](docs/ACKNOWLEDGMENTS.md) · [许可](LICENSE)
