from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import sys
from typing import Mapping, Optional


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

    if prefer_cpp and not reference_python:
        if cpp_bin is not None:
            return VisionLaunchSpec(
                executable=str(cpp_bin),
                args=["--config", str(root / config_path)],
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
) -> dict[str, bool]:
    """Separate process alive, ROS bridge heartbeat, serial TX ACK, and referee downlink RX."""
    snap = transport_snapshot or {}
    last_ack = snap.get("last_ack") or {}
    return {
        "vision_running": bool(vision_running),
        "bridge_online": bool(snap.get("radio_online", False)),
        "tx_written": bool(last_ack.get("written") is True),
        "referee_confirmed": snap.get("last_referee_packet_at") is not None,
    }
