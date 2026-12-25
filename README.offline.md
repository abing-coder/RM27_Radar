# 征途 Uprising · 单目雷达站离线包

本包用于在装好运行依赖的 Linux 主机上检查设备和回放视频。解压后从包根目录运行，先用自带测试图确认 CPU 推理可用。

```bash
./cpp/build/radar_vision_cpp --config configs/offline_video_template.yaml
```

程序直接打开识别画面和地图，按 `q` 或 `Esc` 退出。查看[录像配置](docs/SETUP.md#直接回放录像)可以切换到自己的录像。默认按帧调度，装甲区域异步推理。离线模板关闭裁判通信。包内不含原始录像、Gazebo 场景、驱动或系统运行库。

[依赖与设备检查](docs/SETUP.md) · [第三方来源](docs/ACKNOWLEDGMENTS.md) · [许可](LICENSE)
