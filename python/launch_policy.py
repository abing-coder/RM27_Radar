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
