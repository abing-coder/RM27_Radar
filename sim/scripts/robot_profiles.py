#!/usr/bin/env python3
"""Per-role physical & visual robot geometry profiles for Stage 4 Gazebo simulation.

Unifies robot bounding envelopes, wheel ground contacts, swept turning radii,
required overhead headroom, and S120-S130 armor mount anchors across:
  * generate_sim_assets.py (world & model SDF generation)
  * audit_field_terrain.py (3D CAD solid occupancy & route audit)
  * label_patrol_tracks_independent.py (independent 6-DOF GT box & armor px labeling)
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import sim_armor_module as sam

DEFAULT_CACHE_DIR = Path.home() / ".cache" / "rm27-radar-assets"
ROBOT_PROFILES = (
    "basic",
    "angle15_large",
    "sf_housing_small",
    "sf_mount_recess",
    "sf_lightbar_small",
    "sf_glyph_dotmatrix",
    "angle15",
    "dotmatrix",
    "cad",
    "cad_mat",
    "shared_2026",
)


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
    is_cad_backed: bool = False


def list_robot_profiles() -> List[str]:
    return list(ROBOT_PROFILES)


def role_from_target_or_model(name: str) -> str:
    txt = str(name or "").strip()
    if txt:
        ch = txt[-1]
        if ch in ("1", "3", "4", "7"):
            return ch
    return "3"


def require_shared_manifest(asset_cache_dir: Optional[Path] = None) -> Dict[str, Any]:
    root = Path(asset_cache_dir or DEFAULT_CACHE_DIR) / "shared_2026"
    path = root / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run sim/scripts/convert_shared_robot.py first.")
    data = json.loads(path.read_text())
    meshes = data.get("roles", {}).get("shared", {}).get("meshes", {})
    if data.get("schema") != "shared_2026.v1" or set(meshes) != {"dark", "rubber", "carbon", "aluminum", "shell"}:
        raise ValueError(f"Incomplete shared robot manifest: {path}")
    for bucket, item in meshes.items():
        mesh = root / f"{bucket}.stl"
        if item["lod0_stl"] != mesh.name or hashlib.sha256(mesh.read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError(f"Shared robot mesh mismatch: {mesh}")
        item["lod0_stl"] = str(mesh.resolve())
    return data


def load_converted_manifest(asset_cache_dir: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    cache_root = Path(asset_cache_dir) if asset_cache_dir is not None else DEFAULT_CACHE_DIR
    man_path = cache_root / "converted" / "manifest.json"
    if not man_path.is_file():
        return None
    return json.loads(man_path.read_text(encoding="utf-8"))


def require_converted_manifest(asset_cache_dir: Optional[Path] = None) -> Dict[str, Any]:
    cache_root = Path(asset_cache_dir) if asset_cache_dir is not None else DEFAULT_CACHE_DIR
    man_path = cache_root / "converted" / "manifest.json"
    if not man_path.is_file():
        raise FileNotFoundError(
            f"Missing converted CAD manifest at {man_path}. "
            f"Run: ~/miniconda3/envs/radar/bin/python sim/scripts/convert_cad_robots.py --cache-dir '{cache_root}'"
        )
    man = json.loads(man_path.read_text(encoding="utf-8"))
    roles = man.get("roles") or {}
    for role in ("1", "3", "4", "7"):
        r_info = roles.get(role)
        if not r_info:
            raise FileNotFoundError(
                f"Converted manifest {man_path} missing role {role!r}. Re-run convert_cad_robots.py."
            )
        for m_info in (r_info.get("meshes") or {}).values():
            p0 = Path(m_info["lod0_stl"])
            if not p0.is_file():
                raise FileNotFoundError(
                    f"Missing converted LOD0 mesh {p0} listed in {man_path}. Re-run convert_cad_robots.py."
                )
    return man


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


def _legacy_basic_spec(profile: str, role: str) -> RobotGeometrySpec:
    contacts = (
        ("center", 0.0, 0.0, 0.0),
        ("wheel_fl", 0.21, 0.28, 0.0),
        ("wheel_fr", 0.21, -0.28, 0.0),
        ("wheel_rl", -0.21, 0.28, 0.0),
        ("wheel_rr", -0.21, -0.28, 0.0),
    )
    edges = (
        ("wheel_fl_in", 0.21, 0.25, 0.0),
        ("wheel_fl_out", 0.21, 0.31, 0.0),
        ("wheel_fr_in", 0.21, -0.25, 0.0),
        ("wheel_fr_out", 0.21, -0.31, 0.0),
        ("wheel_rl_in", -0.21, 0.25, 0.0),
        ("wheel_rl_out", -0.21, 0.31, 0.0),
        ("wheel_rr_in", -0.21, -0.25, 0.0),
        ("wheel_rr_out", -0.21, -0.31, 0.0),
    )
    body = (
        ("chassis_center", 0.0, 0.0, 0.15),
        ("turret_center", 0.0, 0.0, 0.40),
        ("chassis_fwd", 0.15, 0.0, 0.15),
        ("chassis_back", -0.15, 0.0, 0.15),
        ("chassis_left", 0.0, 0.15, 0.15),
        ("chassis_right", 0.0, -0.15, 0.15),
        ("bumper_fl", 0.315, 0.275, 0.075),
        ("bumper_fr", 0.315, -0.275, 0.075),
        ("bumper_rl", -0.315, 0.275, 0.075),
        ("bumper_rr", -0.315, -0.275, 0.075),
        ("bumper_fm", 0.315, 0.0, 0.095),
        ("bumper_rm", -0.315, 0.0, 0.095),
        ("bumper_lm", 0.0, 0.275, 0.095),
        ("bumper_rm2", 0.0, -0.275, 0.095),
        ("turret_fl", 0.16, 0.16, 0.534),
        ("turret_fr", 0.16, -0.16, 0.534),
        ("turret_rl", -0.16, 0.16, 0.534),
        ("turret_rr", -0.16, -0.16, 0.534),
        ("barrel_tip", 0.40, 0.0, 0.395),
    )
    if profile == "basic":
        p_rad = -0.44
        mounts = (
            sam.ArmorMountSpec("front", 0.315, 0.0, 0.175, 0.0, p_rad, 0.0, "+X"),
            sam.ArmorMountSpec("back", -0.315, 0.0, 0.175, math.pi, p_rad, 0.0, "-X"),
            sam.ArmorMountSpec("left", 0.0, 0.275, 0.175, math.pi / 2.0, p_rad, 0.0, "+Y"),
            sam.ArmorMountSpec("right", 0.0, -0.275, 0.175, -math.pi / 2.0, p_rad, 0.0, "-Y"),
        )
    elif profile in ("angle15_large", "sf_housing_small"):
        p_rad = -math.radians(15.0)
        mounts = (
            sam.ArmorMountSpec("front", 0.315, 0.0, 0.175, 0.0, p_rad, 0.0, "+X"),
            sam.ArmorMountSpec("back", -0.315, 0.0, 0.175, math.pi, p_rad, 0.0, "-X"),
            sam.ArmorMountSpec("left", 0.0, 0.275, 0.175, math.pi / 2.0, p_rad, 0.0, "+Y"),
            sam.ArmorMountSpec("right", 0.0, -0.275, 0.175, -math.pi / 2.0, p_rad, 0.0, "-Y"),
        )
    else:
        mounts = tuple(sam.default_basic_armor_mounts())
    return RobotGeometrySpec(
        profile=profile,
        role=role,
        bbox_min_xyz=(-0.315, -0.275, 0.0),
        bbox_max_xyz=(0.315, 0.275, 0.534),
        bumper_half_xy=(0.315, 0.275),
        wheel_contacts_local=contacts,
        wheel_edges_local=edges,
        body_envelope_local=body,
        armor_mounts_local=mounts,
        required_headroom_m=0.58,
        swept_radius_m=round(math.hypot(0.315, 0.275), 4),
        mass_kg=18.0,
        is_cad_backed=False,
    )


def get_robot_geometry_spec(
    profile: str = "basic",
    role: str = "3",
    *,
    asset_cache_dir: Optional[Path] = None,
    manifest: Optional[Dict[str, Any]] = None,
) -> RobotGeometrySpec:
    p = str(profile or "basic").strip()
    if p not in ROBOT_PROFILES:
        raise ValueError(f"Unknown robot profile {profile!r}; expected one of {ROBOT_PROFILES}")
    r = role_from_target_or_model(role)

    if p in (
        "basic",
        "angle15_large",
        "sf_housing_small",
        "sf_mount_recess",
        "sf_lightbar_small",
        "sf_glyph_dotmatrix",
        "angle15",
        "dotmatrix",
    ):
        return _legacy_basic_spec(p, r)

    key = "shared" if p == "shared_2026" else r
    man = manifest
    if man is None:
        man = require_shared_manifest(asset_cache_dir) if p == "shared_2026" else load_converted_manifest(asset_cache_dir)
    if man is not None and (key == "shared" or key in man["roles"]):
        ri = man["roles"][key]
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
            profile=p,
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

    # Static geometry reference fallback ONLY for unit/audit specs when manifest path not present;
    # generate_sim_assets.py explicitly enforces require_converted_manifest() before creating SDFs.
    import convert_cad_robots as ccr

    rm = ccr.ROLE_ROBOT_METADATA[r]
    bhx, bhy = float(rm["bumper_half_xy"][0]), float(rm["bumper_half_xy"][1])
    fallback_top = {"1": 0.545, "3": 0.483, "4": 0.558, "7": 0.467}[r]
    contacts = tuple((str(c[0]), float(c[1]), float(c[2]), float(c[3])) for c in rm["wheel_contacts_local"])
    cfg = sam.ArmorModuleConfig()
    mounts = tuple(
        sam.ArmorMountSpec(a["name"], float(a["cx"]), float(a["cy"]), float(a["cz"]), float(a["yaw"]), cfg.pitch_rad, 0.0, a["side"])
        for a in rm["armor_mount_anchors"]
    )
    return RobotGeometrySpec(
        profile=p,
        role=r,
        bbox_min_xyz=(-bhx, -bhy, 0.0),
        bbox_max_xyz=(bhx, bhy, fallback_top),
        bumper_half_xy=(bhx, bhy),
        wheel_contacts_local=contacts,
        wheel_edges_local=_build_wheel_edges(contacts),
        body_envelope_local=_build_body_envelope(bhx, bhy, fallback_top),
        armor_mounts_local=mounts,
        required_headroom_m=round(fallback_top + 0.05, 4),
        swept_radius_m=round(math.hypot(bhx, bhy), 4),
        mass_kg=float(rm["mass_kg"]),
        is_cad_backed=False,
    )
