#!/usr/bin/env python3
"""Physical & visual geometry profile for the high-fidelity shared_2026 Gazebo robot."""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import sim_armor_module as sam

DEFAULT_CACHE_DIR = Path.home() / ".cache" / "rm27-radar-assets"
ROBOT_PROFILES = ("shared_2026",)


@dataclass(frozen=True)
class RobotGeometrySpec:
    profile: str
    role: str
    bbox_min_xyz: Tuple[float, float, float]
    bbox_max_xyz: Tuple[float, float, float]
    bumper_half_xy: Tuple[float, float]
    wheel_contacts_local: Tuple[Tuple[str, float, float, float], ...]
    wheel_edges_local: Tuple[Tuple[str, float, float, float], ...]
    body_envelope_local: Tuple[Tuple[str, float, float, float], ...]
    armor_mounts_local: Tuple[sam.ArmorMountSpec, ...]
    required_headroom_m: float
    swept_radius_m: float
    mass_kg: float
    is_cad_backed: bool = True


def list_robot_profiles() -> List[str]:
    return list(ROBOT_PROFILES)


def role_from_target_or_model(name: str) -> str:
    txt = str(name or "").strip()
    if txt and txt[-1] in ("1", "3", "4", "7"):
        return txt[-1]
    return "3"


def require_shared_manifest(asset_cache_dir: Optional[Path] = None) -> Dict[str, Any]:
    root = Path(asset_cache_dir or DEFAULT_CACHE_DIR) / "shared_2026"
    path = root / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run sim/scripts/convert_shared_robot.py first.")
    data = json.loads(path.read_text(encoding="utf-8"))
    meshes = data.get("roles", {}).get("shared", {}).get("meshes", {})
    if data.get("schema") != "shared_2026.v1" or set(meshes) != {"dark", "rubber", "carbon", "aluminum", "shell"}:
        raise ValueError(f"Incomplete shared robot manifest: {path}")
    for bucket, item in meshes.items():
        mesh = root / f"{bucket}.stl"
        if not mesh.is_file():
            raise FileNotFoundError(f"Missing shared robot mesh: {mesh}")
        if item["lod0_stl"] != mesh.name or hashlib.sha256(mesh.read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError(f"Shared robot mesh mismatch: {mesh}")
        item["lod0_stl"] = str(mesh.resolve())
    return data


def _build_wheel_edges(contacts: Sequence[Tuple[str, float, float, float]]) -> Tuple[Tuple[str, float, float, float], ...]:
    edges: List[Tuple[str, float, float, float]] = []
    for label, wx, wy, wz in contacts:
        if label == "center":
            continue
        if abs(wy) >= abs(wx):
            sgn = 1.0 if wy >= 0.0 else -1.0
            edges.append((f"{label}_in", wx, wy - 0.025 * sgn, wz))
            edges.append((f"{label}_out", wx, wy + 0.025 * sgn, wz))
        else:
            sgn = 1.0 if wx >= 0.0 else -1.0
            edges.append((f"{label}_in", wx - 0.025 * sgn, wy, wz))
            edges.append((f"{label}_out", wx + 0.025 * sgn, wy, wz))
    return tuple(edges)


def _build_body_envelope(
    bx_h: float, by_h: float, max_z: float
) -> Tuple[Tuple[str, float, float, float], ...]:
    top_z = round(max(0.35, max_z - 0.015), 4)
    turret_xy = round(min(bx_h, by_h) * 0.45, 4)
    return (
        ("chassis_center", 0.0, 0.0, 0.16),
        ("turret_center", 0.0, 0.0, round(top_z * 0.78, 4)),
        ("chassis_fwd", round(bx_h * 0.52, 4), 0.0, 0.16),
        ("chassis_back", round(-bx_h * 0.52, 4), 0.0, 0.16),
        ("chassis_left", 0.0, round(by_h * 0.52, 4), 0.16),
        ("chassis_right", 0.0, round(-by_h * 0.52, 4), 0.16),
        ("bumper_fl", bx_h, by_h, 0.080),
        ("bumper_fr", bx_h, -by_h, 0.080),
        ("bumper_rl", -bx_h, by_h, 0.080),
        ("bumper_rr", -bx_h, -by_h, 0.080),
        ("bumper_fm", bx_h, 0.0, 0.095),
        ("bumper_rm", -bx_h, 0.0, 0.095),
        ("bumper_lm", 0.0, by_h, 0.095),
        ("bumper_rm2", 0.0, -by_h, 0.095),
        ("turret_fl", turret_xy, turret_xy, top_z),
        ("turret_fr", turret_xy, -turret_xy, top_z),
        ("turret_rl", -turret_xy, turret_xy, top_z),
        ("turret_rr", -turret_xy, -turret_xy, top_z),
        ("barrel_tip", round(min(bx_h + 0.06, bx_h * 1.15), 4), 0.0, round(min(top_z - 0.04, 0.48), 4)),
    )


def get_robot_geometry_spec(
    profile: str = "shared_2026",
    role: str = "3",
    *,
    asset_cache_dir: Optional[Path] = None,
    manifest: Optional[Dict[str, Any]] = None,
) -> RobotGeometrySpec:
    p = str(profile or "shared_2026").strip()
    if p != "shared_2026":
        raise ValueError(f"Unsupported robot profile {profile!r}; only 'shared_2026' is retained")
    r = role_from_target_or_model(role)
    man = manifest if manifest is not None else require_shared_manifest(asset_cache_dir)
    ri = man["roles"]["shared"]
    bmin = tuple(float(v) for v in ri["bbox_min_xyz"])
    bmax = tuple(float(v) for v in ri["bbox_max_xyz"])
    bhx, bhy = float(ri["bumper_half_xy"][0]), float(ri["bumper_half_xy"][1])
    contacts = tuple((str(c[0]), float(c[1]), float(c[2]), float(c[3])) for c in ri["wheel_contacts_local"])
    edges = _build_wheel_edges(contacts)
    body = _build_body_envelope(bhx, bhy, bmax[2])
    cfg = sam.ArmorModuleConfig()
    mounts = tuple(
        sam.ArmorMountSpec(a["name"], float(a["cx"]), float(a["cy"]), float(a["cz"]), float(a["yaw"]), cfg.pitch_rad, 0.0, a["side"])
        for a in ri["armor_mount_anchors"]
    )
    return RobotGeometrySpec(
        profile="shared_2026",
        role=r,
        bbox_min_xyz=bmin,  # type: ignore[arg-type]
        bbox_max_xyz=bmax,  # type: ignore[arg-type]
        bumper_half_xy=(bhx, bhy),
        wheel_contacts_local=contacts,
        wheel_edges_local=edges,
        body_envelope_local=body,
        armor_mounts_local=mounts,
        required_headroom_m=float(ri["required_headroom_m"]),
        swept_radius_m=float(ri["swept_radius_m"]),
        mass_kg=float(ri["mass_kg"]),
        is_cad_backed=True,
    )
