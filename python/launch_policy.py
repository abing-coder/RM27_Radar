from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import os
from pathlib import Path
import sys
from typing import Any, Mapping, Optional

import yaml


CONTROLLED_YAML_RELPATHS = (
    "config.yaml",
    "configs/competition.yaml",
    "configs/demo.yaml",
    "configs/sim.yaml",
    "configs/offline_video_template.yaml",
)


@dataclass(frozen=True)
class VisionLaunchSpec:
    executable: str
    args: list[str]
    env: dict[str, str]
    is_official_publisher: bool
    mode: str


def find_cpp_binary(project_root: Path | str) -> Optional[Path]:
    root = Path(project_root)
    candidates = [
        root / "cpp" / "build" / "radar_vision_cpp",
        root / "build" / "radar_vision_cpp",
    ]
    for path in candidates:
        if path.is_file() and os.access(path, os.X_OK):
            return path
    return None


def default_offline_config_path(project_root: Path | str) -> Path:
    """Pure-shared default offline template path available on both main and sim/gazebo."""
    return Path(project_root) / "configs" / "offline_video_template.yaml"


def _deep_merge(base: dict[str, Any], overrides: Mapping[str, Any]) -> dict[str, Any]:
    out = deepcopy(base)
    for k, v in overrides.items():
        if isinstance(v, Mapping) and isinstance(out.get(k), Mapping):
            out[k] = _deep_merge(dict(out[k]), v)
        else:
            out[k] = deepcopy(v)
    return out


def write_effective_config(
    base_cfg: Mapping[str, Any],
    out_path: Path | str,
    overrides: Mapping[str, Any] | None = None,
    *,
    project_root: Path | str | None = None,
) -> Path:
    """Write a merged runtime/session YAML outside controlled repository configs."""
    target = Path(out_path).resolve()
    root = Path(project_root).resolve() if project_root is not None else Path(__file__).resolve().parents[1]
    protected = {(root / rel).resolve() for rel in CONTROLLED_YAML_RELPATHS}
    if target in protected:
        raise ValueError(f"Refusing to overwrite controlled YAML config: {target}")

    merged = dict(deepcopy(dict(base_cfg)))
    if overrides:
        merged = _deep_merge(merged, overrides)

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(
        yaml.safe_dump(merged, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    os.replace(tmp, target)
    return target


def resolve_vision_launch_command(
    project_root: Path | str,
    config: Mapping | None = None,
    *,
    config_path: str = "config.yaml",
    python_exe: str | None = None,
    prefer_cpp: bool = True,
    reference_python: bool = False,
) -> VisionLaunchSpec:
    """Resolve the single official vision publisher process (C++ primary, Python reference-only)."""
    root = Path(project_root)
    cfg = config or {}
    runtime_cfg = cfg.get("runtime") or {}
    profile = str(runtime_cfg.get("profile") or "offline").strip().lower()
    cpp_bin = find_cpp_binary(root)
    cfg_arg = str(Path(config_path) if Path(config_path).is_absolute() else (root / config_path))

    if prefer_cpp and not reference_python:
        if cpp_bin is not None:
            return VisionLaunchSpec(
                executable=str(cpp_bin),
                args=["--config", cfg_arg],
                env={},
                is_official_publisher=True,
                mode="cpp",
            )
        if profile == "competition":
            raise RuntimeError(
                f"Competition profile requires compiled C++ executable at {root / 'cpp/build/radar_vision_cpp'}; "
                "refusing to start Python as official publisher"
            )

    py = python_exe or sys.executable
    return VisionLaunchSpec(
        executable=py,
        args=["-u", str(root / "python" / "main.py")],
        env={"RM27_DISABLE_OFFICIAL_PUBLISH": "1"},
        is_official_publisher=False,
        mode="python_reference",
    )


def build_readiness_status(
    vision_running: bool,
    transport_snapshot: Mapping | None,
    *,
    telemetry_ready: bool = False,
) -> dict[str, bool]:
    """Separate process alive, telemetry emitted, ROS bridge heartbeat, TX ACK, and referee RX."""
    snap = transport_snapshot or {}
    last_ack = snap.get("last_ack") or {}
    return {
        "vision_running": bool(vision_running),
        "telemetry_ready": bool(vision_running and telemetry_ready),
        "bridge_online": bool(snap.get("radio_online", False)),
        "tx_written": bool(last_ack.get("written") is True),
        "referee_confirmed": snap.get("last_referee_packet_at") is not None,
    }


ULTRA_VIDEO_HASH = "ada5a15e31df26761d33f4fcb424ffe254315ddb70722442a019e7d00a751341"


def video_profile(config: dict[str, Any], project_root: Path) -> dict[str, Any]:
    """Match the known blue demo recording only. Never change a calibration job."""
    import hashlib

    g = config.get("global", {})
    if config.get("runtime", {}).get("profile") != "demo" or g.get("camera_mode") != "test":
        return config
    path = Path(g.get("test", {}).get("video_path") or "")
    video = project_root / path
    if path.name != "ultra2025_match.mp4" or not video.is_file():
        return config
    digest = hashlib.sha256()
    with video.open("rb") as src:
        for chunk in iter(lambda: src.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != ULTRA_VIDEO_HASH:
        return config
    if g.get("state") != "B":
        raise ValueError("Ultra 2025 示例仅提供蓝方标定，请选择蓝方。")
    if g.get("map_season") == "ultra2025":
        return config
    folder = path.parent / "calibration"
    maps = {"red": str(folder / "map.jpg"), "blue": str(folder / "map_blue.jpg"),
            "mask": str(folder / "map_mask.ultra2025.png"), "backup": str(folder / "map.jpg")}
    blue = str(folder / "blue.npy")
    for asset in (blue, *maps.values()):
        if not (project_root / asset).is_file():
            raise FileNotFoundError(f"Ultra 2025 缺少配套标定或地图文件 {asset}")
    return _deep_merge(config, {
        "global": {"map_season": "ultra2025"},
        "paths": {"map_images": maps, "map_presets": {"ultra2025": maps},
                  "calibration": {"season": "ultra2025", "blue": blue}},
    })
