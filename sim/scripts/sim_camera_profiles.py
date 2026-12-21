#!/usr/bin/env python3
"""Shared RMUC 2027 radar camera, pedestal, railing, and lighting profiles.

Provides a single source of truth shared across:
  * World SDF generation (generate_sim_assets.py)
  * Calibration matrix generation (arrays_sim_{blue,red}.npy in isolated dirs)
  * E2 geometric projection & raycasting (eval_e2_projection.py)
  * Independent GT track labeling (label_patrol_tracks_independent.py)
  * 3D CAD terrain & mask audit (audit_field_terrain.py, audit_map_projectors.py)
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

Pose6D = Tuple[float, float, float, float, float, float]


@dataclass(frozen=True)
class CameraProfile:
    name: str
    source_status: str
    notes: str
    width: int
    height: int
    hfov: float
    fps: float
    dist_coeffs: Tuple[float, ...]
    poses: Dict[str, Pose6D]  # {"blue": ..., "red": ...}
    has_pedestal: bool
    pedestal_spec: Dict[str, Any]


LEGACY_4P3M_PROFILE = CameraProfile(
    name="legacy_4p3m",
    source_status="historical_stage_a_nominal_above_s98",
    notes=(
        "Historical Stage A-C radar pose (|X|=14.8m, Z=4.3m, pitch=0.38rad). "
        "Exceeds RMUC 2027 Rule 4.2.5 deck (2.40m) + Spec S98 max sensor height (1.50m => 3.90m) by +0.40m; "
        "preserved strictly as historical regression reference."
    ),
    width=1600,
    height=1000,
    hfov=1.24,
    fps=20.0,
    dist_coeffs=(0.0, 0.0, 0.0, 0.0, 0.0),
    poses={
        "blue": (14.8, 0.0, 4.3, 0.0, 0.38, math.pi),
        "red": (-14.8, 0.0, 4.3, 0.0, 0.38, 0.0),
    },
    has_pedestal=False,
    pedestal_spec={
        "deck_z_m": 2.40,
        "railing_top_z_m": 3.50,
        "platform_len_y_m": 3.40,
        "platform_width_x_m": 1.16,
        "sensor_top_z_m": 4.34,
    },
)

RM27_S98_PROFILE = CameraProfile(
    name="rm27_s98",
    source_status="assumed_from_rmuc2027_fig4_18_19_and_s98",
    notes=(
        "Derived from RMUC 2027 Rule 4.2.5 Fig 4-18/4-19 (3.40m x 1.16m radar platform at Z=2.40m, "
        "1.10m perimeter railing up to Z=3.50m, 0.425m gap outside X=+-14.0m perimeter wall) and "
        "Robot Spec S98 (recommended tripod >=1.20m, max total sensor height <=1.50m above deck => <=3.90m). "
        "Optical center at |X|=14.68m, Y=0.0m, Z=3.78m (housing top 3.84m <= 3.90m), pitch=0.34rad. "
        "Not field-measured extrinsics; replace via real-arena PnP/homography calibration before competition."
    ),
    width=1600,
    height=1000,
    hfov=1.24,
    fps=20.0,
    dist_coeffs=(0.0, 0.0, 0.0, 0.0, 0.0),
    poses={
        "blue": (14.68, 0.0, 3.78, 0.0, 0.34, math.pi),
        "red": (-14.68, 0.0, 3.78, 0.0, 0.34, 0.0),
    },
    has_pedestal=True,
    pedestal_spec={
        "platform_inner_x_m": 14.425,
        "platform_outer_x_m": 15.585,
        "platform_width_x_m": 1.16,
        "platform_len_y_m": 3.40,
        "deck_z_m": 2.40,
        "deck_thickness_m": 0.16,
        "railing_height_m": 1.10,
        "railing_top_z_m": 3.50,
        "railing_bar_m": 0.04,
        "railing_post_spacing_m": 0.20,
        "perimeter_wall_x_m": 14.00,
        "perimeter_wall_top_z_m": 2.41,
        "tripod_foot_x_m": 14.68,
        "tripod_foot_radius_m": 0.035,
        "sensor_top_z_m": 3.84,
    },
)

RM27_S98_NOPEDESTAL_PROFILE = CameraProfile(
    name="rm27_s98_nopedestal",
    source_status="single_factor_ablation_s98_pose_without_pedestal",
    notes=(
        "Exact same camera pose/intrinsics as rm27_s98 (|X|=14.68m, Z=3.78m, pitch=0.34rad) "
        "with has_pedestal=False strictly for single-factor railing/pedestal ablation."
    ),
    width=1600,
    height=1000,
    hfov=1.24,
    fps=20.0,
    dist_coeffs=(0.0, 0.0, 0.0, 0.0, 0.0),
    poses=dict(RM27_S98_PROFILE.poses),
    has_pedestal=False,
    pedestal_spec=dict(RM27_S98_PROFILE.pedestal_spec),
)

RM27_S98_RAILING_POSITIVE_TEST_PROFILE = CameraProfile(
    name="rm27_s98_railing_positive_test",
    source_status="test_only_positive_control_below_railing",
    notes=(
        "Test-only positive control lowering camera behind the 3.50m railing (Z=3.20m) "
        "to confirm railing/pedestal occlusion raycasting detects real obstructions. "
        "Never use as a competition/formal simulation profile."
    ),
    width=1600,
    height=1000,
    hfov=1.24,
    fps=20.0,
    dist_coeffs=(0.0, 0.0, 0.0, 0.0, 0.0),
    poses={
        "blue": (14.68, 0.0, 3.20, 0.0, 0.34, math.pi),
        "red": (-14.68, 0.0, 3.20, 0.0, 0.34, 0.0),
    },
    has_pedestal=True,
    pedestal_spec=dict(RM27_S98_PROFILE.pedestal_spec),
)

BUILTIN_CAMERA_PROFILES: Dict[str, CameraProfile] = {
    "legacy_4p3m": LEGACY_4P3M_PROFILE,
    "rm27_s98": RM27_S98_PROFILE,
    "rm27_s98_hd": replace(RM27_S98_PROFILE, name="rm27_s98_hd", width=3200, height=2000, fps=10.0),
    "rm27_s98_hd_offset": replace(
        RM27_S98_PROFILE, name="rm27_s98_hd_offset", width=3200, height=2000, fps=10.0,
        notes="S98 HD on the same deck, with the tripod moved 0.85 m laterally to reduce occlusion.",
        poses={side: (x, 0.85 if side == "blue" else -0.85, *rest)
               for side, (x, _, *rest) in RM27_S98_PROFILE.poses.items()},
    ),
    "rm27_s98_hd_blind": replace(
        RM27_S98_PROFILE, name="rm27_s98_hd_blind", width=3200, height=2000, fps=10.0,
        notes="T4 unseen blind-test S98 HD pose shifted +0.35 m laterally and +/-2 deg yaw.",
        poses={side: (x, (0.35 if side == "blue" else -0.35), z, roll, pitch,
                      yaw + (math.radians(2.0) if side == "blue" else -math.radians(2.0)))
               for side, (x, _, z, roll, pitch, yaw) in RM27_S98_PROFILE.poses.items()},
    ),
    "rm27_s98_nopedestal": RM27_S98_NOPEDESTAL_PROFILE,
    "rm27_s98_railing_positive_test": RM27_S98_RAILING_POSITIVE_TEST_PROFILE,
}


def list_camera_profiles() -> List[str]:
    return sorted(BUILTIN_CAMERA_PROFILES.keys())


def get_camera_profile(name: str = "legacy_4p3m") -> CameraProfile:
    key = str(name or "legacy_4p3m").strip()
    if key not in BUILTIN_CAMERA_PROFILES:
        raise ValueError(
            f"Unknown camera profile {name!r}; expected one of {list_camera_profiles()}"
        )
    return BUILTIN_CAMERA_PROFILES[key]


def rot_z(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def rot_y(pitch: float) -> np.ndarray:
    c, s = math.cos(pitch), math.sin(pitch)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def rot_x(roll: float) -> np.ndarray:
    c, s = math.cos(roll), math.sin(roll)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def camera_matrices_from_profile(
    profile: CameraProfile,
    side: str,
    *,
    cx_override: Optional[float] = None,
    cy_override: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (K, R_ow, t_ow, cam_origin_world) for side 'B'/'R'/'blue'/'red'."""
    s = str(side or "").strip().lower()
    if s in ("b", "blue"):
        side_key = "blue"
    elif s in ("r", "red"):
        side_key = "red"
    else:
        raise ValueError(f"Unsupported side {side!r}; expected B/blue or R/red")

    cam_x, cam_y, cam_z, roll, pitch, yaw = profile.poses[side_key]
    fx = (profile.width / 2.0) / math.tan(profile.hfov / 2.0)
    cx = (profile.width / 2.0) if cx_override is None else float(cx_override)
    cy = (profile.height / 2.0) if cy_override is None else float(cy_override)
    K = np.array([[fx, 0.0, cx], [0.0, fx, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    r_wc = rot_z(yaw) @ rot_y(pitch) @ rot_x(roll)
    r_opt_cam = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]], dtype=np.float64)
    r_ow = r_opt_cam @ r_wc.T
    origin = np.array([cam_x, cam_y, cam_z], dtype=np.float64)
    t_ow = -r_ow @ origin
    return K, r_ow, t_ow, origin


def world_to_vertical_map_cm(wx: float, wy: float, side_char: str) -> Tuple[float, float]:
    ref_x = (wx + 14.0) * 100.0
    ref_y = (wy + 7.5) * 100.0
    if side_char == "B":
        return ref_y, ref_x
    return 1500.0 - ref_y, 2800.0 - ref_x


def compute_homography_for_profile(
    profile: CameraProfile, side: str, z_plane: float
) -> np.ndarray:
    side_norm = "B" if str(side).strip().lower() in ("b", "blue") else "R"
    K, r_ow, t_ow, _ = camera_matrices_from_profile(profile, side_norm)
    sample_world_xy = [(-8.0, -4.5), (-8.0, 4.5), (8.0, -4.5), (8.0, 4.5), (0.0, 0.0)]
    src_pts: List[List[float]] = []
    dst_pts: List[List[float]] = []
    for wx, wy in sample_world_xy:
        p_w = np.array([wx, wy, z_plane], dtype=np.float64)
        p_o = r_ow @ p_w + t_ow
        assert p_o[2] > 0.5, f"Sample point {(wx, wy, z_plane)} behind camera on side={side}"
        uv_h = K @ p_o
        src_pts.append([float(uv_h[0] / uv_h[2]), float(uv_h[1] / uv_h[2])])
        mx, my = world_to_vertical_map_cm(wx, wy, side_norm)
        dst_pts.append([mx, my])

    h, _ = cv2.findHomography(np.array(src_pts, dtype=np.float64), np.array(dst_pts, dtype=np.float64), 0)
    src_h = np.hstack([np.array(src_pts), np.ones((len(src_pts), 1))])
    pred = (h @ src_h.T).T
    pred_xy = pred[:, :2] / pred[:, 2:3]
    err = float(np.linalg.norm(pred_xy - np.array(dst_pts), axis=1).max())
    assert err < 1e-3, f"Homography reprojection error too high: {err}"
    return h.astype(np.float64)


def write_isolated_calibration(out_dir: Path, profile: CameraProfile) -> Dict[str, Any]:
    """Write isolated arrays_sim_{blue,red}.npy and camera_profile.json into out_dir."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    hashes: Dict[str, str] = {}
    for side_key, side_char in (("blue", "B"), ("red", "R")):
        h_g = compute_homography_for_profile(profile, side_char, z_plane=0.0)
        h_e = compute_homography_for_profile(profile, side_char, z_plane=0.30)
        arr = np.stack([h_g, h_e], axis=0).astype(np.float64)
        out_npy = out_dir / f"arrays_sim_{side_key}.npy"
        np.save(out_npy, arr)
        hashes[out_npy.name] = hashlib.sha256(out_npy.read_bytes()).hexdigest()

    meta = {
        "schema": "uprising.radar.sim_camera_profile.v1",
        "profile": profile.name,
        "source_status": profile.source_status,
        "notes": profile.notes,
        "width": profile.width,
        "height": profile.height,
        "hfov": profile.hfov,
        "fps": profile.fps,
        "dist_coeffs": list(profile.dist_coeffs),
        "poses": {k: list(v) for k, v in profile.poses.items()},
        "has_pedestal": profile.has_pedestal,
        "pedestal_spec": profile.pedestal_spec,
        "calibration_sha256": hashes,
    }
    meta_path = out_dir / "camera_profile.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return meta


def pedestal_occlusion_boxes(side_key: str, profile: CameraProfile) -> List[Dict[str, Any]]:
    """Return axis-aligned occlusion boxes (xmin,xmax,ymin,ymax,zmin,zmax,tag) for side pedestal & railing."""
    if not profile.has_pedestal:
        return []
    sp = profile.pedestal_spec
    sign = 1.0 if side_key == "blue" else -1.0
    x_in = float(sp["platform_inner_x_m"]) * sign
    x_out = float(sp["platform_outer_x_m"]) * sign
    px_min, px_max = min(x_in, x_out), max(x_in, x_out)
    half_y = float(sp["platform_len_y_m"]) * 0.5
    deck_z = float(sp["deck_z_m"])
    deck_th = float(sp["deck_thickness_m"])
    rail_top = float(sp["railing_top_z_m"])
    bar = float(sp["railing_bar_m"])
    spacing = float(sp["railing_post_spacing_m"])
    wall_x = float(sp["perimeter_wall_x_m"]) * sign
    wall_top = float(sp["perimeter_wall_top_z_m"])

    boxes: List[Dict[str, Any]] = []
    # 1. Pedestal lower support column & top deck
    boxes.append({
        "name": f"pedestal_body_{side_key}",
        "kind": "pedestal",
        "bounds": (px_min, px_max, -half_y, half_y, 0.0, deck_z),
        "material": "RM/FieldBarrier",
    })
    # 2. Front railing top horizontal rail (along arena-facing edge of platform)
    rx0 = x_in - (0.02 if sign > 0 else bar - 0.02)
    rx1 = rx0 + bar
    boxes.append({
        "name": f"railing_top_front_{side_key}",
        "kind": "railing",
        "bounds": (min(rx0, rx1), max(rx0, rx1), -half_y, half_y, rail_top - bar, rail_top),
        "material": "RM/FieldHardware",
    })
    # Mid horizontal rail
    mid_z = deck_z + 0.55
    boxes.append({
        "name": f"railing_mid_front_{side_key}",
        "kind": "railing",
        "bounds": (min(rx0, rx1), max(rx0, rx1), -half_y, half_y, mid_z - 0.5 * bar, mid_z + 0.5 * bar),
        "material": "RM/FieldHardware",
    })
    # Side railing top rails (north & south)
    for tag, yy in (("n", half_y - bar * 0.5), ("s", -half_y + bar * 0.5)):
        boxes.append({
            "name": f"railing_top_side_{tag}_{side_key}",
            "kind": "railing",
            "bounds": (px_min, px_max, yy - 0.5 * bar, yy + 0.5 * bar, rail_top - bar, rail_top),
            "material": "RM/FieldHardware",
        })
    # Vertical balusters along front edge
    n_posts = int(round((2.0 * half_y) / spacing)) + 1
    for i in range(n_posts):
        py = -half_y + i * spacing
        if py > half_y + 1e-6:
            break
        boxes.append({
            "name": f"railing_post_{i}_{side_key}",
            "kind": "railing",
            "bounds": (min(rx0, rx1), max(rx0, rx1), py - 0.5 * bar, py + 0.5 * bar, deck_z, rail_top - bar),
            "material": "RM/FieldHardware",
        })
    # 3. Arena perimeter fence / wall frame along X=±14.0m (Z <= 2.41m)
    wx0, wx1 = (wall_x - 0.03, wall_x + 0.03)
    boxes.append({
        "name": f"perimeter_wall_{side_key}",
        "kind": "perimeter_wall",
        "bounds": (wx0, wx1, -4.5, 4.5, 0.0, wall_top),
        "material": "RM/FieldBarrier",
    })
    # 4. Tripod mast from deck_z up to cam_z - 0.04
    cam_x, cam_y, cam_z, _, _, _ = profile.poses[side_key]
    r_mast = float(sp.get("tripod_foot_radius_m", 0.035))
    mast_top = max(deck_z + 0.05, cam_z - 0.045)
    boxes.append({
        "name": f"tripod_mast_{side_key}",
        "kind": "tripod",
        "bounds": (cam_x - r_mast, cam_x + r_mast, cam_y - r_mast, cam_y + r_mast, deck_z, mast_top),
        "material": "RM/FieldHardware",
    })
    return boxes


def build_pedestal_sdf_xml(side_key: str, profile: CameraProfile) -> str:
    """Return <model> XML string representing the Rule 4.2.5 pedestal, railing, fence & S98 mast."""
    boxes = pedestal_occlusion_boxes(side_key, profile)
    if not boxes:
        return ""
    visuals: List[str] = []
    for b in boxes:
        x0, x1, y0, y1, z0, z1 = b["bounds"]
        cx, cy, cz = 0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1)
        sx, sy, sz = max(1e-3, x1 - x0), max(1e-3, y1 - y0), max(1e-3, z1 - z0)
        mat = b["material"]
        visuals.append(
            f"""      <visual name="{b['name']}">
        <pose>{cx:.4f} {cy:.4f} {cz:.4f} 0 0 0</pose>
        <geometry><box><size>{sx:.4f} {sy:.4f} {sz:.4f}</size></box></geometry>
        <material><script><uri>model://rm_field/materials/scripts</uri><name>{mat}</name></script></material>
      </visual>"""
        )
    return f"""    <model name="radar_pedestal_{side_key}">
      <static>true</static>
      <link name="pedestal_link">
{chr(10).join(visuals)}
      </link>
    </model>"""


def ray_intersects_aabb(
    origin: np.ndarray, direction: np.ndarray, bounds: Tuple[float, float, float, float, float, float], max_t: float
) -> Optional[float]:
    """Slab intersection test returning hit distance t in (1e-4, max_t) or None."""
    x0, x1, y0, y1, z0, z1 = bounds
    bmin = (x0, y0, z0)
    bmax = (x1, y1, z1)
    tmin = 1e-4
    tmax = max_t
    for i in range(3):
        d = float(direction[i])
        o = float(origin[i])
        if abs(d) < 1e-12:
            if o < bmin[i] or o > bmax[i]:
                return None
        else:
            inv_d = 1.0 / d
            t1 = (bmin[i] - o) * inv_d
            t2 = (bmax[i] - o) * inv_d
            if t1 > t2:
                t1, t2 = t2, t1
            tmin = max(tmin, t1)
            tmax = min(tmax, t2)
            if tmin > tmax:
                return None
    if tmin > 1e-4 and tmin < max_t:
        return tmin
    return None


def pedestal_occlusion_metrics(side: str, profile: CameraProfile) -> Dict[str, Any]:
    """Compute railing/pedestal occlusion metrics, near blind zone, and opposite small armor width."""
    side_u = "B" if str(side).strip().lower() in ("b", "blue") else "R"
    side_key = "blue" if side_u == "B" else "red"
    K, r_ow, t_ow, origin = camera_matrices_from_profile(profile, side_u)
    r_wo = r_ow.T
    k_inv = np.linalg.inv(K)

    boxes = pedestal_occlusion_boxes(side_key, profile)
    # 1. Near-field ground visibility cutoff along Y=0 inside camera vertical FOV
    d_bot = r_wo @ (k_inv @ np.array([profile.width * 0.5, profile.height - 1.0, 1.0], dtype=np.float64))
    d_bot /= np.linalg.norm(d_bot)
    t_gnd = (0.0 - float(origin[2])) / float(d_bot[2])
    near_fov_x = float(origin[0]) + t_gnd * float(d_bot[0])

    # 2. Opposite-side small armor pixel width (e.g. X=±7.0 m..±12.0 m baseline reference)
    sign = 1.0 if side_u == "B" else -1.0
    opp_x = -8.2 * sign  # typical opponent lane on far half
    dist_opp = abs(float(origin[0]) - opp_x)
    fx = float(K[0, 0])
    # Real 2027 small armor active width = 0.135 m total light-bar spacing (~0.140 m outer)
    opp_small_armor_width_px = round(fx * 0.140 / dist_opp, 2)
    far_baseline_armor_width_px = round(fx * 0.140 / abs(float(origin[0]) - (-11.5 * sign)), 2)

    if not profile.has_pedestal:
        return {
            "profile": profile.name,
            "side": side_u,
            "has_pedestal": False,
            "near_blind_x_world_m": round(near_fov_x, 3),
            "near_blind_depth_from_wall_m": round(14.0 - abs(near_fov_x), 3),
            "in_fov_occluded_rays": 0,
            "railing_occluded_rays": 0,
            "opp_small_armor_width_px": opp_small_armor_width_px,
            "far_baseline_armor_width_px": far_baseline_armor_width_px,
        }

    # 3. Check in-FOV sampled pixel rays (every 20 px, bottom half of FOV) against railing/wall boxes
    in_fov_hits = 0
    for v in range(profile.height // 2, profile.height, 20):
        for u in range(0, profile.width, 20):
            d = r_wo @ (k_inv @ np.array([float(u), float(v), 1.0], dtype=np.float64))
            d /= np.linalg.norm(d)
            for b in boxes:
                if b["kind"] in ("railing", "perimeter_wall"):
                    if ray_intersects_aabb(origin, d, b["bounds"], 20.0) is not None:
                        in_fov_hits += 1
                        break

    # 4. Check 3D lines of sight from camera to near-field arena floor grid (X within 6m of radar wall, Y in [-3,3])
    railing_world_blocked = 0
    for gx in np.linspace(8.0 * sign, 13.8 * sign, 24):
        for gy in np.linspace(-3.0, 3.0, 13):
            target = np.array([float(gx), float(gy), 0.0], dtype=np.float64)
            vec = target - origin
            dist = float(np.linalg.norm(vec))
            d = vec / dist
            for b in boxes:
                if b["kind"] in ("railing", "pedestal", "perimeter_wall"):
                    if ray_intersects_aabb(origin, d, b["bounds"], dist - 1e-3) is not None:
                        railing_world_blocked += 1
                        break

    return {
        "profile": profile.name,
        "side": side_u,
        "has_pedestal": True,
        "near_blind_x_world_m": round(near_fov_x, 3),
        "near_blind_depth_from_wall_m": round(14.0 - abs(near_fov_x), 3),
        "in_fov_occluded_rays": in_fov_hits,
        "railing_occluded_rays": railing_world_blocked,
        "opp_small_armor_width_px": opp_small_armor_width_px,
        "far_baseline_armor_width_px": far_baseline_armor_width_px,
    }
