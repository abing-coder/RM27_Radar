#!/usr/bin/env python3
"""RMUC 2027 Gazebo 场地碰撞网格、实体占用、出生点与六车巡逻路线三维静态审计工具。"""

from __future__ import annotations

import argparse
import csv
import json
import math
import struct
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import robot_profiles as rp  # noqa: E402
import sim_eval  # noqa: E402
import sim_scenes  # noqa: E402

OFFICIAL_MODEL_DIR = REPO_ROOT / "sim" / "gazebo" / "models" / "rmuc2027_official"
BLUE_WORLD_PATH = REPO_ROOT / "sim" / "gazebo" / "worlds" / "rmuc2027_radar_blue.world"
MASK_PATH = REPO_ROOT / "assets" / "maps" / "2027" / "map_mask27.png"
MODELS_DIR = REPO_ROOT / "sim" / "gazebo" / "models"

WHEEL_CENTERS_LOCAL: List[Tuple[str, float, float, float]] = [
    ("center", 0.0, 0.0, 0.0),
    ("wheel_fl", 0.21, 0.28, 0.0),
    ("wheel_fr", 0.21, -0.28, 0.0),
    ("wheel_rl", -0.21, 0.28, 0.0),
    ("wheel_rr", -0.21, -0.28, 0.0),
]

WHEEL_EDGE_OFFSETS_LOCAL: List[Tuple[str, float, float, float]] = [
    ("wheel_fl_in", 0.21, 0.25, 0.0),
    ("wheel_fl_out", 0.21, 0.31, 0.0),
    ("wheel_fr_in", 0.21, -0.25, 0.0),
    ("wheel_fr_out", 0.21, -0.31, 0.0),
    ("wheel_rl_in", -0.21, 0.25, 0.0),
    ("wheel_rl_out", -0.21, 0.31, 0.0),
    ("wheel_rr_in", -0.21, -0.25, 0.0),
    ("wheel_rr_out", -0.21, -0.31, 0.0),
]

BODY_ENVELOPE_LOCAL: List[Tuple[str, float, float, float]] = [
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
]

REQUIRED_HEADROOM_M = 0.58
MAX_DRIVABLE_SLOPE_DEG = 25.0
MIN_INTER_ROBOT_SEP_M = 0.90


def rpy_to_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """SDF extrinsic XYZ RPY = Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz @ ry @ rx


def load_binary_stl_triangles(path: Path) -> np.ndarray:
    """Load binary STL file into float64 array of shape (N_tri, 3, 3)."""
    data = path.read_bytes()
    if len(data) < 84:
        raise ValueError(f"STL file too small: {path}")
    tri_count = struct.unpack("<I", data[80:84])[0]
    expected_bytes = 84 + tri_count * 50
    if len(data) < expected_bytes:
        raise ValueError(f"Truncated binary STL {path}: {len(data)} < {expected_bytes}")
    tri_dtype = np.dtype([("normal", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
    arr = np.frombuffer(data, dtype=tri_dtype, count=tri_count, offset=84)
    return arr["v"].astype(np.float64)


def parse_pose(text: Optional[str]) -> Tuple[float, float, float, float, float, float]:
    vals = [float(x) for x in (text or "0 0 0 0 0 0").split()]
    if len(vals) != 6:
        raise ValueError(f"Expected 6-DOF pose, got: {text!r}")
    return vals[0], vals[1], vals[2], vals[3], vals[4], vals[5]


def classify_surface_z(z_m: Optional[float], slope_deg: Optional[float]) -> str:
    if z_m is None:
        return "void"
    if slope_deg is not None and slope_deg > 5.0:
        if slope_deg > 45.0:
            return "steep_wall"
        return "ramp"
    if abs(z_m - 0.0) <= 0.03:
        return "ground_0m"
    if abs(z_m - 0.20) <= 0.03:
        return "mid_20cm"
    if abs(z_m - 0.30) <= 0.03:
        return "high_30cm"
    return f"other_{z_m:.3f}m"


def query_mask_layer(mask_img: Optional[np.ndarray], wx: float, wy: float, side: str = "B") -> str:
    if mask_img is None:
        return "no_mask"
    ref_x = (wx + 14.0) * 100.0
    ref_y = (wy + 7.5) * 100.0
    if side == "B":
        mx, my = ref_y, ref_x
    else:
        mx, my = 1500.0 - ref_y, 2800.0 - ref_x
    ix = int(min(max(round(mx), 0), mask_img.shape[1] - 1))
    iy = int(min(max(round(my), 0), mask_img.shape[0] - 1))
    bgr = mask_img[iy, ix]
    if bgr[0] == 0 and bgr[1] == 0 and bgr[2] == 0:
        return "ground_layer"
    return "elevated_layer"


class CameraMaskProjector:
    """Project real 3D ground contact points into camera pixel and sample map_mask27 as C++ does."""

    def __init__(self, mask_img: Optional[np.ndarray], *, camera_profile: str = "legacy_4p3m") -> None:
        self.mask_img = mask_img
        self.camera_profile = camera_profile
        self._cams: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        if mask_img is None:
            return
        import sim_camera_profiles as scp

        prof = scp.get_camera_profile(camera_profile)
        self._width = prof.width
        self._height = prof.height
        for side_key, side_char in (("blue", "B"), ("red", "R")):
            k, r_ow, t_ow, _ = scp.camera_matrices_from_profile(prof, side_char)
            h0 = scp.compute_homography_for_profile(prof, side_char, z_plane=0.0)
            self._cams[side_char] = (k, r_ow, t_ow, h0)

    def mask_at_projected(self, wx: float, wy: float, wz: float, side: str) -> str:
        if self.mask_img is None or side not in self._cams:
            return "no_mask"
        k, r_ow, t_ow, h0 = self._cams[side]
        p_o = r_ow @ np.array([wx, wy, wz], dtype=np.float64) + t_ow
        if p_o[2] <= 0.1:
            return "invisible"
        uv = k @ p_o
        u, v = uv[0] / uv[2], uv[1] / uv[2]
        if u < 0.0 or u >= float(self._width) or v < 0.0 or v >= float(self._height):
            return "out_of_fov"
        mp = h0 @ np.array([u, v, 1.0], dtype=np.float64)
        mx, my = mp[0] / mp[2], mp[1] / mp[2]
        ix = int(min(max(round(mx), 0), self.mask_img.shape[1] - 1))
        iy = int(min(max(round(my), 0), self.mask_img.shape[0] - 1))
        bgr = self.mask_img[iy, ix]
        return "ground_layer" if (bgr[0] == 0 and bgr[1] == 0 and bgr[2] == 0) else "elevated_layer"


def verify_robot_sdf_geometry(models_dir: Path = MODELS_DIR) -> Dict[str, Any]:
    """Read wheel & bumper geometry from simulated robot SDF to cross-check audit envelope."""
    sample_sdf = models_dir / "rm_robot_r3" / "model.sdf"
    if not sample_sdf.exists():
        return {"source": "nominal", "wheel_radius": 0.085, "wheel_width": 0.060}
    root = ET.parse(sample_sdf).getroot()
    wheels: Dict[str, Any] = {}
    bumper = None
    max_z = 0.0
    for vis in root.findall("./model/link/visual"):
        name = vis.get("name", "")
        px, py, pz, _r, _p, _y = parse_pose(vis.findtext("pose"))
        if name.startswith("wheel_"):
            rad = float(vis.findtext("geometry/cylinder/radius") or 0.085)
            length = float(vis.findtext("geometry/cylinder/length") or 0.060)
            wheels[name] = {"x": px, "y": py, "z": pz, "radius": rad, "length": length, "bottom_z": round(pz - rad, 6)}
        elif name == "bumper_ring":
            sx, sy, sz = [float(v) for v in (vis.findtext("geometry/box/size") or "0.63 0.55 0.04").split()]
            bumper = {"size": [sx, sy, sz], "z_bottom": round(pz - sz * 0.5, 6), "z_top": round(pz + sz * 0.5, 6)}
        box_sz = vis.findtext("geometry/box/size")
        if box_sz:
            sz = [float(v) for v in box_sz.split()][2]
            max_z = max(max_z, pz + sz * 0.5)
    return {"source": str(sample_sdf), "wheels": wheels, "bumper": bumper, "max_z_m": round(max_z, 4)}


def _parse_world_field_pose(world_path: Optional[Path]) -> Tuple[np.ndarray, np.ndarray]:
    if world_path is None or not world_path.exists():
        return np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64)
    root = ET.parse(world_path).getroot()
    for inc in root.findall("./world/include"):
        uri = (inc.findtext("uri") or "").strip()
        if uri == "model://rmuc2027_official":
            x, y, z, r, p, yaw = parse_pose(inc.findtext("pose"))
            return rpy_to_matrix(r, p, yaw), np.array([x, y, z], dtype=np.float64)
    return np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64)


class FieldCollisionAudit:
    """Vectorized 3D solid-interval & vertical/steep collision audit over SDF STL meshes."""

    def __init__(self, model_dir: Path = OFFICIAL_MODEL_DIR, world_path: Optional[Path] = None) -> None:
        self.model_dir = model_dir
        self.world_path = world_path
        self.meshes: List[Dict[str, Any]] = []
        self._load_model(model_dir, world_path)

    def _load_model(self, model_dir: Path, world_path: Optional[Path]) -> None:
        sdf_path = model_dir / "model.sdf"
        tree = ET.parse(sdf_path)
        root = tree.getroot()
        model_el = root.find("model")
        if model_el is None:
            raise ValueError(f"No <model> element in {sdf_path}")
        world_rot, world_trans = _parse_world_field_pose(world_path)

        stl_cache: Dict[Path, np.ndarray] = {}
        for link in model_el.findall("link"):
            link_name = link.get("name", "unknown")
            lx, ly, lz, lr, lp, lyaw = parse_pose(link.findtext("pose"))
            link_rot = rpy_to_matrix(lr, lp, lyaw)
            link_trans = np.array([lx, ly, lz], dtype=np.float64)

            for col in link.findall("collision"):
                col_name = col.get("name", "collision")
                uri = col.findtext("geometry/mesh/uri")
                if not uri:
                    continue
                rel = uri.replace("model://rmuc2027_official/", "")
                mesh_path = model_dir / rel
                scale_txt = col.findtext("geometry/mesh/scale")
                scale = np.array([float(v) for v in scale_txt.split()], dtype=np.float64) if scale_txt else np.ones(3)
                cx, cy, cz, cr, cp, cyaw = parse_pose(col.findtext("pose"))
                col_rot = rpy_to_matrix(cr, cp, cyaw)
                col_trans = np.array([cx, cy, cz], dtype=np.float64)

                if mesh_path not in stl_cache:
                    stl_cache[mesh_path] = load_binary_stl_triangles(mesh_path)
                tris = stl_cache[mesh_path]
                if tris.shape[0] == 0:
                    continue

                local_tris = (tris * scale[None, None, :]) @ col_rot.T + col_trans[None, None, :]
                model_tris = local_tris @ link_rot.T + link_trans[None, None, :]
                world_tris = model_tris @ world_rot.T + world_trans[None, None, :]

                v0 = world_tris[:, 0, :]
                v1 = world_tris[:, 1, :]
                v2 = world_tris[:, 2, :]
                normals = np.cross(v1 - v0, v2 - v0)
                norms = np.linalg.norm(normals, axis=1)
                valid = norms > 1e-12
                if not np.any(valid):
                    continue
                world_tris = world_tris[valid]
                unit_n = normals[valid] / norms[valid, None]
                xmin = world_tris[:, :, 0].min(axis=1)
                xmax = world_tris[:, :, 0].max(axis=1)
                ymin = world_tris[:, :, 1].min(axis=1)
                ymax = world_tris[:, :, 1].max(axis=1)
                zmin = world_tris[:, :, 2].min(axis=1)
                zmax = world_tris[:, :, 2].max(axis=1)

                self.meshes.append(
                    {
                        "entity": f"{link_name}/{col_name}/{mesh_path.name}",
                        "link": link_name,
                        "collision": col_name,
                        "mesh": mesh_path.name,
                        "tris": world_tris,
                        "nz": unit_n[:, 2],
                        "xmin": xmin,
                        "xmax": xmax,
                        "ymin": ymin,
                        "ymax": ymax,
                        "zmin": zmin,
                        "zmax": zmax,
                        "box_min_x": float(xmin.min()),
                        "box_max_x": float(xmax.max()),
                        "box_min_y": float(ymin.min()),
                        "box_max_y": float(ymax.max()),
                        "box_min_z": float(zmin.min()),
                        "box_max_z": float(zmax.max()),
                    }
                )

    def vertical_hits(
        self, px: float, py: float, *, min_abs_nz: float = 0.05, dedup: bool = True
    ) -> List[Dict[str, Any]]:
        """Return triangle hits along vertical line (px, py, z) sorted descending by z."""
        raw_hits: List[Dict[str, Any]] = []
        eps = 1e-9
        for entry in self.meshes:
            if (
                px < entry["box_min_x"] - eps
                or px > entry["box_max_x"] + eps
                or py < entry["box_min_y"] - eps
                or py > entry["box_max_y"] + eps
            ):
                continue
            cand = (
                (px >= entry["xmin"] - eps)
                & (px <= entry["xmax"] + eps)
                & (py >= entry["ymin"] - eps)
                & (py <= entry["ymax"] + eps)
                & (np.abs(entry["nz"]) >= min_abs_nz)
            )
            idxs = np.flatnonzero(cand)
            if idxs.size == 0:
                continue
            tris = entry["tris"][idxs]
            nzs = entry["nz"][idxs]
            x0, y0, z0 = tris[:, 0, 0], tris[:, 0, 1], tris[:, 0, 2]
            x1, y1, z1 = tris[:, 1, 0], tris[:, 1, 1], tris[:, 1, 2]
            x2, y2, z2 = tris[:, 2, 0], tris[:, 2, 1], tris[:, 2, 2]

            dx1, dy1 = x1 - x0, y1 - y0
            dx2, dy2 = x2 - x0, y2 - y0
            det = dx1 * dy2 - dy1 * dx2
            nondeg = np.abs(det) > 1e-12
            if not np.any(nondeg):
                continue
            px0 = px - x0[nondeg]
            py0 = py - y0[nondeg]
            inv_det = 1.0 / det[nondeg]
            u = (px0 * dy2[nondeg] - py0 * dx2[nondeg]) * inv_det
            v = (dx1[nondeg] * py0 - dy1[nondeg] * px0) * inv_det
            inside = (u >= -1e-7) & (v >= -1e-7) & (u + v <= 1.0 + 1e-7)
            if not np.any(inside):
                continue

            z_hit = (
                z0[nondeg][inside]
                + u[inside] * (z1[nondeg][inside] - z0[nondeg][inside])
                + v[inside] * (z2[nondeg][inside] - z0[nondeg][inside])
            )
            hit_nz = nzs[nondeg][inside]
            for zv, nzv in zip(z_hit.tolist(), hit_nz.tolist()):
                slope_deg = math.degrees(math.acos(min(1.0, abs(nzv))))
                raw_hits.append(
                    {
                        "z_m": round(zv, 6),
                        "normal_z": round(nzv, 6),
                        "slope_deg": round(slope_deg, 3),
                        "entity": entry["entity"],
                        "link": entry["link"],
                        "collision": entry["collision"],
                        "mesh": entry["mesh"],
                        "surface": classify_surface_z(zv, slope_deg) if nzv > 0 else "downward_face",
                    }
                )

        if not dedup:
            raw_hits.sort(key=lambda h: h["z_m"], reverse=True)
            return raw_hits

        # Deduplicate seam/diagonal double-hits belonging to the same entity and normal direction
        raw_hits.sort(key=lambda h: (h["entity"], h["z_m"]))
        deduped: List[Dict[str, Any]] = []
        for h in raw_hits:
            if deduped:
                prev = deduped[-1]
                if (
                    prev["entity"] == h["entity"]
                    and abs(prev["z_m"] - h["z_m"]) <= 2e-4
                    and (prev["normal_z"] >= 0) == (h["normal_z"] >= 0)
                ):
                    continue
            deduped.append(h)
        deduped.sort(key=lambda h: h["z_m"], reverse=True)
        return deduped

    def entity_solids_at(self, px: float, py: float, *, hits: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        """Group hits per entity into watertight solid intervals [z_bot, z_top] vs unknown/open entities."""
        all_hits = hits if hits is not None else self.vertical_hits(px, py, min_abs_nz=0.05, dedup=True)
        by_entity: Dict[str, List[Dict[str, Any]]] = {}
        for h in all_hits:
            by_entity.setdefault(h["entity"], []).append(h)

        solids: List[Dict[str, Any]] = []
        ambiguous_entities: List[str] = []
        for entity, ehits in by_entity.items():
            asc = sorted(ehits, key=lambda x: x["z_m"])
            if len(asc) % 2 != 0:
                ambiguous_entities.append(f"{entity}:odd_hits={len(asc)}")
                continue
            valid_pairs = True
            ent_intervals: List[Dict[str, Any]] = []
            for i in range(0, len(asc), 2):
                bot, top = asc[i], asc[i + 1]
                if not (bot["normal_z"] < 0.0 and top["normal_z"] > 0.0):
                    valid_pairs = False
                    break
                ent_intervals.append(
                    {
                        "entity": entity,
                        "link": top["link"],
                        "mesh": top["mesh"],
                        "z_bot": bot["z_m"],
                        "z_top": top["z_m"],
                        "slope_deg": top["slope_deg"],
                        "normal_z": top["normal_z"],
                        "surface": top["surface"],
                    }
                )
            if not valid_pairs:
                ambiguous_entities.append(f"{entity}:non_alternating_normals")
            else:
                solids.extend(ent_intervals)

        # Exposed upward surfaces (top of a solid that is not strictly buried inside another solid)
        exposed_upward: List[Dict[str, Any]] = []
        for iv in solids:
            zt = iv["z_top"]
            buried = any(
                (other is not iv) and (other["z_bot"] + 0.002 < zt < other["z_top"] - 0.002)
                for other in solids
            )
            if not buried:
                exposed_upward.append(iv)
        exposed_upward.sort(key=lambda iv: iv["z_top"], reverse=True)
        return {
            "solids": solids,
            "exposed_upward": exposed_upward,
            "ambiguous": ambiguous_entities,
            "hits": all_hits,
        }

    def steep_wall_hits(
        self, px: float, py: float, z_lo: float, z_hi: float, *, tol_xy: float = 0.005
    ) -> List[Dict[str, Any]]:
        """Exact 3D check whether nearly-vertical wall triangles pass within tol_xy of (px, py) over [z_lo, z_hi]."""
        walls: List[Dict[str, Any]] = []
        eps = 1e-4

        def _clip_z(poly: List[Tuple[float, float, float]], z_cut: float, keep_ge: bool) -> List[Tuple[float, float, float]]:
            if not poly:
                return []
            out: List[Tuple[float, float, float]] = []
            for idx in range(len(poly)):
                a = poly[idx]
                b = poly[(idx + 1) % len(poly)]
                fa = (a[2] >= z_cut) if keep_ge else (a[2] <= z_cut)
                fb = (b[2] >= z_cut) if keep_ge else (b[2] <= z_cut)
                if fa:
                    out.append(a)
                if fa != fb:
                    dz = b[2] - a[2]
                    t = (z_cut - a[2]) / dz if abs(dz) > 1e-12 else 0.0
                    t = max(0.0, min(1.0, t))
                    out.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), z_cut))
            return out

        def _point_seg_dist2(px_: float, py_: float, ax: float, ay: float, bx: float, by: float) -> float:
            dx, dy = bx - ax, by - ay
            l2 = dx * dx + dy * dy
            if l2 <= 1e-18:
                return (px_ - ax) ** 2 + (py_ - ay) ** 2
            t = max(0.0, min(1.0, ((px_ - ax) * dx + (py_ - ay) * dy) / l2))
            cx, cy = ax + t * dx, ay + t * dy
            return (px_ - cx) ** 2 + (py_ - cy) ** 2

        tol2 = tol_xy * tol_xy
        for entry in self.meshes:
            if (
                px < entry["box_min_x"] - tol_xy - eps
                or px > entry["box_max_x"] + tol_xy + eps
                or py < entry["box_min_y"] - tol_xy - eps
                or py > entry["box_max_y"] + tol_xy + eps
                or z_hi < entry["box_min_z"] - eps
                or z_lo > entry["box_max_z"] + eps
            ):
                continue
            cand = (
                (px >= entry["xmin"] - tol_xy - eps)
                & (px <= entry["xmax"] + tol_xy + eps)
                & (py >= entry["ymin"] - tol_xy - eps)
                & (py <= entry["ymax"] + tol_xy + eps)
                & (z_hi >= entry["zmin"] - eps)
                & (z_lo <= entry["zmax"] + eps)
                & (np.abs(entry["nz"]) < 0.05)
            )
            idxs = np.flatnonzero(cand)
            hit = False
            for tid in idxs.tolist():
                tri = entry["tris"][tid]
                poly = [(float(tri[i, 0]), float(tri[i, 1]), float(tri[i, 2])) for i in range(3)]
                poly = _clip_z(poly, z_lo, True)
                poly = _clip_z(poly, z_hi, False)
                if len(poly) < 2:
                    continue
                if len(poly) >= 3:
                    # Point-in-polygon in XY (in case wall tilts slightly)
                    inside = False
                    j = len(poly) - 1
                    for i in range(len(poly)):
                        yi, yj = poly[i][1], poly[j][1]
                        if (yi > py) != (yj > py):
                            x_int = (poly[j][0] - poly[i][0]) * (py - yi) / (yj - yi) + poly[i][0]
                            if px < x_int:
                                inside = not inside
                        j = i
                    if inside:
                        hit = True
                        break
                for i in range(len(poly)):
                    a = poly[i]
                    b = poly[(i + 1) % len(poly)]
                    if _point_seg_dist2(px, py, a[0], a[1], b[0], b[1]) <= tol2:
                        hit = True
                        break
                if hit:
                    break
            if hit:
                walls.append({"entity": entry["entity"], "link": entry["link"], "mesh": entry["mesh"]})
        return walls


def _transform_points(
    rot: np.ndarray, origin: np.ndarray, pts_local: Iterable[Tuple[str, float, float, float]]
) -> List[Tuple[str, float, float, float]]:
    out = []
    for name, lx, ly, lz in pts_local:
        w = rot @ np.array([lx, ly, lz], dtype=np.float64) + origin
        out.append((name, float(w[0]), float(w[1]), float(w[2])))
    return out


def audit_pose_3d(
    engine: FieldCollisionAudit,
    x: float,
    y: float,
    z: float,
    roll: float = 0.0,
    pitch: float = 0.0,
    yaw: float = 0.0,
    *,
    tol_m: float = 0.005,
    prev_support_z: Optional[float] = None,
    robot_geom: Optional[rp.RobotGeometrySpec] = None,
) -> Dict[str, Any]:
    """Audit full 3D robot pose (solid occupancy, exposed support, slope, headroom, bounds, unknown)."""
    rot = rpy_to_matrix(roll, pitch, yaw)
    origin = np.array([x, y, z], dtype=np.float64)

    if robot_geom is not None:
        wheel_contacts = list(robot_geom.wheel_contacts_local)
        wheel_edges = list(robot_geom.wheel_edges_local)
        body_local = list(robot_geom.body_envelope_local)
        req_headroom = float(robot_geom.required_headroom_m)
    else:
        wheel_contacts = list(WHEEL_CENTERS_LOCAL)
        wheel_edges = list(WHEEL_EDGE_OFFSETS_LOCAL)
        body_local = list(BODY_ENVELOPE_LOCAL)
        req_headroom = REQUIRED_HEADROOM_M
    wheel_contact_labels = {c[0] for c in wheel_contacts}

    bottom_pts = _transform_points(rot, origin, wheel_contacts + wheel_edges)
    body_pts = _transform_points(rot, origin, body_local)

    max_pen_m = 0.0
    max_hover_m = 0.0
    solid_occupied = False
    center_solid = False
    wheel_solid = False
    body_solid = False
    oob = False
    unknown_reasons: List[str] = []
    occupied_entities: List[str] = []
    wheel_supports: Dict[str, Dict[str, Any]] = {}
    support_zs: List[float] = []
    min_headroom_m: Optional[float] = None
    max_slope_deg = 0.0
    no_support = False

    # Inspect all bottom contact checkpoints first (center + 4 wheels + 8 wheel inner/outer edges)
    for idx, (label, wx, wy, wz) in enumerate(bottom_pts):
        if abs(wx) > 14.0 or abs(wy) > 7.5:
            oob = True
        sec = engine.entity_solids_at(wx, wy)
        if sec["ambiguous"]:
            unknown_reasons.extend(sec["ambiguous"])

        # 1. Solid occupancy check across closed entities
        pt_pen_solid = 0.0
        for iv in sec["solids"]:
            if iv["z_bot"] + tol_m < wz < iv["z_top"] - tol_m:
                solid_occupied = True
                pt_pen_solid = max(pt_pen_solid, iv["z_top"] - wz)
                occupied_entities.append(f"{label}@{iv['entity']}")
                if idx == 0:
                    center_solid = True
                else:
                    wheel_solid = True
        max_pen_m = max(max_pen_m, pt_pen_solid)

        # 2. Vertical wall encroachment check in wheel/chassis lower layer [wz + 0.02, wz + 0.25]
        walls = engine.steep_wall_hits(wx, wy, wz + 0.02, wz + 0.25)
        if walls:
            solid_occupied = True
            occupied_entities.extend(f"{label}@wall:{w['entity']}" for w in walls)
            if idx == 0:
                center_solid = True
            else:
                wheel_solid = True

        # 3. Exposed unobstructed support selection below headroom roof
        ref_z = prev_support_z if prev_support_z is not None else wz
        candidates = [
            iv
            for iv in sec["exposed_upward"]
            if iv["z_top"] < wz + req_headroom
        ]
        # Prefer drivable slopes (<= 30 deg), fall back to steepest available if none
        drivable = [iv for iv in candidates if iv["slope_deg"] <= 30.0]
        pool = drivable or candidates
        sup = min(pool, key=lambda iv: abs(iv["z_top"] - ref_z)) if pool else None

        if sup is None:
            no_support = True
            if label in wheel_contact_labels:
                wheel_supports[label] = {"mesh": None, "link": None, "z_m": None, "slope_deg": None}
        else:
            sz = sup["z_top"]
            max_slope_deg = max(max_slope_deg, sup["slope_deg"])
            support_zs.append(sz)
            delta = sz - wz
            if delta > tol_m:
                max_pen_m = max(max_pen_m, delta)
            elif -delta > tol_m:
                max_hover_m = max(max_hover_m, -delta)
            if label in wheel_contact_labels:
                wheel_supports[label] = {
                    "mesh": sup["mesh"],
                    "link": sup["link"],
                    "z_m": sz,
                    "slope_deg": sup["slope_deg"],
                }

            # Check overhead headroom directly above selected support
            above_faces = [h["z_m"] for h in sec["hits"] if h["z_m"] > sz + 0.01]
            if above_faces:
                clearance = min(above_faces) - sz
                min_headroom_m = clearance if min_headroom_m is None else min(min_headroom_m, clearance)

    # Check upper body envelope checkpoints (bumper, turret top, barrel tip)
    for label, bx, by, bz in body_pts:
        if abs(bx) > 14.0 or abs(by) > 7.5:
            oob = True
        sec = engine.entity_solids_at(bx, by)
        if sec["ambiguous"]:
            # Only flag unknown if an open entity lies close to body height range [z - 0.1, z + 0.65]
            near_open = [
                h for h in sec["hits"] if z - 0.10 <= h["z_m"] <= z + 0.65
            ]
            if near_open:
                unknown_reasons.extend(sec["ambiguous"])
        for iv in sec["solids"]:
            if iv["z_bot"] + tol_m < bz < iv["z_top"] - tol_m:
                solid_occupied = True
                body_solid = True
                max_pen_m = max(max_pen_m, iv["z_top"] - bz)
                occupied_entities.append(f"{label}@{iv['entity']}")
        walls = engine.steep_wall_hits(bx, by, bz - 0.03, bz + 0.03)
        if walls:
            solid_occupied = True
            body_solid = True
            occupied_entities.extend(f"{label}@wall:{w['entity']}" for w in walls)

    # Determine status & pass/fail strictly by risk category
    headroom_fail = min_headroom_m is not None and min_headroom_m < req_headroom
    steep_fail = max_slope_deg > MAX_DRIVABLE_SLOPE_DEG
    pen_fail = max_pen_m > tol_m
    hover_fail = max_hover_m > tol_m

    if oob:
        status, reason = "out_of_bounds", "robot checkpoint outside [-14,14]x[-7.5,7.5]"
    elif solid_occupied:
        status, reason = "solid_occupied", ";".join(sorted(set(occupied_entities))[:3])
    elif unknown_reasons:
        status, reason = "unknown", ";".join(sorted(set(unknown_reasons))[:3])
    elif no_support:
        status, reason = "no_support", "missing upward drivable face"
    elif headroom_fail:
        status, reason = "no_headroom", f"overhead_clearance={min_headroom_m:.3f}m < {req_headroom:.3f}m"
    elif steep_fail:
        status, reason = "steep_slope", f"slope={max_slope_deg:.2f}deg > {MAX_DRIVABLE_SLOPE_DEG}deg"
    elif pen_fail:
        status, reason = "penetration", f"max_pen={max_pen_m*1000:.2f}mm > {tol_m*1000:.1f}mm"
    elif hover_fail:
        status, reason = "hover", f"max_hover={max_hover_m*1000:.2f}mm > {tol_m*1000:.1f}mm"
    else:
        status, reason = "ok", ""

    center_sup = wheel_supports.get("center", {})
    return {
        "passed": status == "ok",
        "status": status,
        "reason": reason,
        "solid_occupied": solid_occupied,
        "wheel_only_solid": wheel_solid and not center_solid,
        "body_solid": body_solid,
        "oob": oob,
        "support_z_m": center_sup.get("z_m"),
        "support_mesh": center_sup.get("mesh"),
        "support_surface": classify_surface_z(center_sup.get("z_m"), center_sup.get("slope_deg")),
        "max_penetration_mm": round(max_pen_m * 1000.0, 2),
        "max_hover_mm": round(max_hover_m * 1000.0, 2),
        "max_slope_deg": round(max_slope_deg, 3),
        "min_headroom_m": round(min_headroom_m, 4) if min_headroom_m is not None else None,
        "wheel_supports": wheel_supports,
    }


def _parse_world_spawns_6dof(world_path: Path) -> Dict[str, sim_scenes.Pose6D]:
    tree = ET.parse(world_path)
    out: Dict[str, sim_scenes.Pose6D] = {}
    for inc in tree.findall("./world/include"):
        uri = inc.findtext("uri") or ""
        if uri.startswith("model://rm_robot_"):
            name = uri.removeprefix("model://")
            out[name] = parse_pose(inc.findtext("pose"))
    return out


def compute_min_inter_robot_separation(
    specs: Dict[str, sim_scenes.RobotRouteSpec],
    dt: float = 0.05,
    *,
    robot_geoms: Optional[Dict[str, rp.RobotGeometrySpec]] = None,
    min_clearance_m: float = 0.15,
) -> Dict[str, Any]:
    """Sample all robots simultaneously over 60 s and record minimum XY, 3D center distance, and swept clearance."""
    min_xy = float("inf")
    min_3d = float("inf")
    min_clearance = float("inf")
    min_pair = ("", "", 0.0)
    min_clr_pair = ("", "", 0.0)
    models = list(specs.keys())
    steps = int(round(60.0 / dt)) + 1
    for k in range(steps):
        t = k * dt
        poses = {
            m: sim_scenes.sample_robot_pose(specs[m], t)
            for m in models
        }
        for i in range(len(models)):
            for j in range(i + 1, len(models)):
                mi, mj = models[i], models[j]
                a, b = poses[mi], poses[mj]
                dxy = math.hypot(a[0] - b[0], a[1] - b[1])
                d3d = math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)
                if dxy < min_xy:
                    min_xy = dxy
                    min_pair = (specs[mi].target, specs[mj].target, round(t, 3))
                if d3d < min_3d:
                    min_3d = d3d
                if robot_geoms is not None:
                    ri = robot_geoms[mi].swept_radius_m
                    rj = robot_geoms[mj].swept_radius_m
                    clr = dxy - (ri + rj)
                    if clr < min_clearance:
                        min_clearance = clr
                        min_clr_pair = (specs[mi].target, specs[mj].target, round(t, 3))
    passed = min_xy >= MIN_INTER_ROBOT_SEP_M
    out: Dict[str, Any] = {
        "min_xy_m": round(min_xy, 4),
        "min_3d_m": round(min_3d, 4),
        "pair": [min_pair[0], min_pair[1]],
        "time_s": min_pair[2],
        "passed": passed,
    }
    if robot_geoms is not None:
        clr_ok = min_clearance >= min_clearance_m
        out["min_swept_clearance_m"] = round(min_clearance, 4)
        out["clearance_pair"] = [min_clr_pair[0], min_clr_pair[1]]
        out["clearance_time_s"] = min_clr_pair[2]
        out["passed"] = bool(passed and clr_ok)
    return out


def _interp_angle(a0: float, a1: float, t: float) -> float:
    diff = (a1 - a0 + math.pi) % (2.0 * math.pi) - math.pi
    return a0 + t * diff


def audit_all(
    step_m: float = 0.10,
    *,
    scene: str = "legacy",
    scene_file: Optional[Path | str] = None,
    world_path: Optional[Path] = None,
    tol_mm: float = 5.0,
    robot_profile: str = "basic",
    asset_cache_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    tol_m = tol_mm / 1000.0
    effective_world = Path(world_path) if world_path is not None else BLUE_WORLD_PATH
    engine = FieldCollisionAudit(OFFICIAL_MODEL_DIR, world_path=effective_world)
    mask_img = cv2.imread(str(MASK_PATH)) if MASK_PATH.exists() else None
    mask_proj = CameraMaskProjector(mask_img)
    robot_sdf_geom = verify_robot_sdf_geometry(MODELS_DIR)

    specs = sim_scenes.get_scene(scene, scene_file)
    role_geoms: Optional[Dict[str, rp.RobotGeometrySpec]] = (
        {
            m: rp.get_robot_geometry_spec(robot_profile, rspec.target, asset_cache_dir=asset_cache_dir)
            for m, rspec in specs.items()
        }
        if robot_profile != "basic"
        else None
    )
    spawns_override = _parse_world_spawns_6dof(effective_world) if (world_path is not None or (scene == "legacy" and scene_file is None)) else {}

    point_rows: List[Dict[str, Any]] = []
    spawn_rows: List[Dict[str, Any]] = []

    for model_name, rspec in specs.items():
        rgeom = role_geoms[model_name] if role_geoms is not None else None
        sx, sy, sz, sr, sp, syaw = spawns_override.get(model_name, rspec.spawn_pose)
        r = audit_pose_3d(engine, sx, sy, sz, sr, sp, syaw, tol_m=tol_m, robot_geom=rgeom)
        hits_c = engine.vertical_hits(sx, sy)
        up_c = [h for h in hits_c if h["normal_z"] >= 0.5]
        hi_c = max(up_c, key=lambda h: h["z_m"]) if up_c else None

        mw_b = query_mask_layer(mask_img, sx, sy, "B")
        mw_r = query_mask_layer(mask_img, sx, sy, "R")
        mp_b = mask_proj.mask_at_projected(sx, sy, sz, "B")
        mp_r = mask_proj.mask_at_projected(sx, sy, sz, "R")

        wp0 = rspec.waypoints[0]
        spawn_to_wp0_m = round(math.sqrt((sx - wp0[0]) ** 2 + (sy - wp0[1]) ** 2 + (sz - wp0[2]) ** 2), 5)

        ws = r["wheel_supports"]
        spawn_entry = {
            "target": rspec.target,
            "model": model_name,
            "scene": scene,
            "spawn_pose": [round(sx, 6), round(sy, 6), round(sz, 6), round(sr, 6), round(sp, 6), round(syaw, 6)],
            "spawn_to_wp0_m": spawn_to_wp0_m,
            "passed": r["passed"],
            "status": r["status"],
            "reason": r["reason"],
            "solid_occupied": r["solid_occupied"],
            "wheel_only_solid": r["wheel_only_solid"],
            "mask_blue_layer": mw_b,
            "mask_red_layer": mw_r,
            "mask_proj_blue": mp_b,
            "mask_proj_red": mp_r,
            "center_support_z_m": r["support_z_m"],
            "center_support_mesh": r["support_mesh"],
            "center_support_surface": r["support_surface"],
            "center_highest_upward_z_m": hi_c["z_m"] if hi_c else None,
            "center_highest_upward_mesh": hi_c["mesh"] if hi_c else None,
            "max_penetration_mm": r["max_penetration_mm"],
            "max_hover_mm": r["max_hover_mm"],
            "max_slope_deg": r["max_slope_deg"],
            "min_headroom_m": r["min_headroom_m"],
            "wheel_supports": ws,
        }
        spawn_rows.append(spawn_entry)
        point_rows.append({
            "scene": scene,
            "vehicle": rspec.target,
            "seg_idx": "spawn",
            "arc_m": 0.0,
            "time_s": 0.0,
            "x": round(sx, 5), "y": round(sy, 5), "z": round(sz, 5),
            "roll": round(sr, 5), "pitch": round(sp, 5), "yaw": round(syaw, 5),
            "fl_mesh": (ws.get("wheel_fl") or ws.get("wheel_f") or {}).get("mesh"),
            "fl_z": (ws.get("wheel_fl") or ws.get("wheel_f") or {}).get("z_m"),
            "fr_mesh": (ws.get("wheel_fr") or ws.get("wheel_r") or {}).get("mesh"),
            "fr_z": (ws.get("wheel_fr") or ws.get("wheel_r") or {}).get("z_m"),
            "rl_mesh": (ws.get("wheel_rl") or ws.get("wheel_l") or {}).get("mesh"),
            "rl_z": (ws.get("wheel_rl") or ws.get("wheel_l") or {}).get("z_m"),
            "rr_mesh": (ws.get("wheel_rr") or ws.get("wheel_r2") or {}).get("mesh"),
            "rr_z": (ws.get("wheel_rr") or ws.get("wheel_r2") or {}).get("z_m"),
            "pen_mm": r["max_penetration_mm"],
            "hover_mm": r["max_hover_mm"],
            "solid_occupied": r["solid_occupied"],
            "slope_deg": r["max_slope_deg"],
            "headroom_m": r["min_headroom_m"],
            "oob": r["oob"],
            "mask_world_b": mw_b, "mask_world_r": mw_r,
            "mask_proj_b": mp_b, "mask_proj_r": mp_r,
            "status": r["status"], "reason": r["reason"],
        })

    profiles = {}
    for key, (px, py) in (("R3_spawn", (-3.2, 2.6)), ("B3_spawn", (3.2, -2.6))):
        hits = engine.vertical_hits(px, py)
        profiles[key] = {"x": px, "y": py, "center_hits": hits}

    route_summaries: List[Dict[str, Any]] = []
    for model_name, rspec in specs.items():
        rgeom = role_geoms[model_name] if role_geoms is not None else None
        wps = rspec.waypoints
        n_wp = len(wps)
        speed = rspec.speed_mps
        surf_counter: Counter = Counter()
        status_counter: Counter = Counter()
        mask_world_mismatch = 0
        mask_proj_mismatch = 0
        mask_world_vs_proj_diff = 0
        overhead_multi_hit = 0
        wheel_only_solid = 0
        solid_samples = 0
        pen_samples = 0
        hover_samples = 0
        oob_samples = 0
        no_headroom_samples = 0
        no_support_samples = 0
        unknown_samples = 0
        steep_samples = 0
        max_pen_mm = 0.0
        max_hover_mm = 0.0
        max_slope_deg = 0.0
        worst_pose: Optional[Dict[str, Any]] = None
        worst_score = -1.0

        prev_sup_z: Optional[float] = None
        cum_arc = 0.0
        total_samples = 0

        for seg_idx in range(n_wp):
            a = wps[seg_idx]
            b = wps[(seg_idx + 1) % n_wp]
            seg_len = math.hypot(b[0] - a[0], b[1] - a[1])
            heading_seg = math.atan2(b[1] - a[1], b[0] - a[0])
            a_prev = wps[(seg_idx - 1) % n_wp]
            heading_prev = math.atan2(a[1] - a_prev[1], a[0] - a_prev[0])

            # 1. Corner turning sweep at vertex a (incoming heading -> outgoing heading)
            for cstep in range(1 if rspec.leg_seconds else 5):
                alpha = cstep / 4.0
                yaw_sweep = _interp_angle(heading_prev, heading_seg, alpha)
                if rspec.leg_seconds:
                    rc, pc, yc = a[3:]
                elif abs(a[3]) < 1e-9 and abs(a[4]) < 1e-9:
                    rc, pc, yc = 0.0, 0.0, yaw_sweep
                else:
                    m_a = sim_scenes.rpy_to_matrix(a[3], a[4], a[5])
                    rc, pc, yc = sim_scenes.surface_aligned_rpy(yaw_sweep, (m_a[0][2], m_a[1][2], m_a[2][2]))
                res_c = audit_pose_3d(engine, a[0], a[1], a[2], rc, pc, yc, tol_m=tol_m, prev_support_z=prev_sup_z, robot_geom=rgeom)
                status_counter[res_c["status"]] += 1
                total_samples += 1
                if res_c["solid_occupied"]:
                    solid_samples += 1
                if res_c["wheel_only_solid"]:
                    wheel_only_solid += 1
                if res_c["max_penetration_mm"] > tol_mm:
                    pen_samples += 1
                if res_c["max_hover_mm"] > tol_mm:
                    hover_samples += 1
                max_pen_mm = max(max_pen_mm, res_c["max_penetration_mm"])
                max_hover_mm = max(max_hover_mm, res_c["max_hover_mm"])
                max_slope_deg = max(max_slope_deg, res_c["max_slope_deg"])
                sev = res_c["max_penetration_mm"] + res_c["max_hover_mm"] + (0.0 if res_c["passed"] else 100.0)
                if sev > worst_score:
                    worst_score = sev
                    worst_pose = {"seg": f"corner_{seg_idx}", "x": round(a[0], 4), "y": round(a[1], 4), "z": round(a[2], 4), "yaw": round(yc, 4), "status": res_c["status"], "pen_mm": res_c["max_penetration_mm"], "hover_mm": res_c["max_hover_mm"], "reason": res_c["reason"]}

            # 2. Segment samples at step_m
            n_steps = max(2, int(math.ceil(seg_len / step_m)))
            for k in range(n_steps):
                t = k / float(n_steps)
                px = a[0] + t * (b[0] - a[0])
                py = a[1] + t * (b[1] - a[1])
                pz = a[2] + t * (b[2] - a[2])
                arc_here = cum_arc + t * seg_len
                t_sec = arc_here / max(speed, 1e-3)
                if rspec.leg_seconds:
                    start = sum(rspec.leg_seconds[:seg_idx]) + sum(rspec.hold_seconds[:seg_idx+1])
                    t_sec = start + rspec.leg_seconds[seg_idx] * math.acos(1 - 2 * t) / math.pi
                    px, py, pz, pr, pp, pyaw = sim_scenes.match_leg_pose(rspec, seg_idx, t)
                elif abs(a[3]) < 1e-9 and abs(a[4]) < 1e-9 and abs(b[3]) < 1e-9 and abs(b[4]) < 1e-9:
                    pr, pp, pyaw = 0.0, 0.0, heading_seg
                else:
                    m0 = sim_scenes.rpy_to_matrix(a[3], a[4], a[5])
                    m1 = sim_scenes.rpy_to_matrix(b[3], b[4], b[5])
                    nx = (1.0 - t) * m0[0][2] + t * m1[0][2]
                    ny = (1.0 - t) * m0[1][2] + t * m1[1][2]
                    nz = (1.0 - t) * m0[2][2] + t * m1[2][2]
                    pr, pp, pyaw = sim_scenes.surface_aligned_rpy(heading_seg, (nx, ny, nz))

                res = audit_pose_3d(engine, px, py, pz, pr, pp, pyaw, tol_m=tol_m, prev_support_z=prev_sup_z, robot_geom=rgeom)
                if res["support_z_m"] is not None:
                    prev_sup_z = res["support_z_m"]
                total_samples += 1
                status_counter[res["status"]] += 1
                surf_counter[res["support_surface"]] += 1

                if res["oob"]:
                    oob_samples += 1
                if res["status"] == "unknown":
                    unknown_samples += 1
                if res["status"] == "no_support":
                    no_support_samples += 1
                if res["status"] == "no_headroom":
                    no_headroom_samples += 1
                if res["status"] == "steep_slope":
                    steep_samples += 1
                if res["solid_occupied"]:
                    solid_samples += 1
                if res["wheel_only_solid"]:
                    wheel_only_solid += 1
                if res["max_penetration_mm"] > tol_mm:
                    pen_samples += 1
                if res["max_hover_mm"] > tol_mm:
                    hover_samples += 1

                max_pen_mm = max(max_pen_mm, res["max_penetration_mm"])
                max_hover_mm = max(max_hover_mm, res["max_hover_mm"])
                max_slope_deg = max(max_slope_deg, res["max_slope_deg"])

                # Overhead non-empty hits above support
                hits_c = engine.vertical_hits(px, py)
                if any(h["normal_z"] >= 0.5 and res["support_z_m"] is not None and h["z_m"] > res["support_z_m"] + 0.08 for h in hits_c):
                    overhead_multi_hit += 1

                mw_b = query_mask_layer(mask_img, px, py, "B")
                mw_r = query_mask_layer(mask_img, px, py, "R")
                mp_b = mask_proj.mask_at_projected(px, py, pz, "B")
                mp_r = mask_proj.mask_at_projected(px, py, pz, "R")
                expected_elevated = pz >= 0.15
                if (expected_elevated and mw_b == "ground_layer") or (not expected_elevated and mw_b == "elevated_layer"):
                    mask_world_mismatch += 1
                if mp_b in ("ground_layer", "elevated_layer"):
                    if (expected_elevated and mp_b == "ground_layer") or (not expected_elevated and mp_b == "elevated_layer"):
                        mask_proj_mismatch += 1
                    if mp_b != mw_b:
                        mask_world_vs_proj_diff += 1

                sev = res["max_penetration_mm"] + res["max_hover_mm"] + (0.0 if res["passed"] else 100.0)
                if sev > worst_score:
                    worst_score = sev
                    worst_pose = {"seg": seg_idx, "arc_m": round(arc_here, 3), "x": round(px, 4), "y": round(py, 4), "z": round(pz, 4), "yaw": round(pyaw, 4), "status": res["status"], "pen_mm": res["max_penetration_mm"], "hover_mm": res["max_hover_mm"], "reason": res["reason"]}

                ws = res["wheel_supports"]
                point_rows.append({
                    "scene": scene,
                    "vehicle": rspec.target,
                    "seg_idx": f"{seg_idx}{' (close)' if seg_idx == n_wp - 1 else ''}",
                    "arc_m": round(arc_here, 3),
                    "time_s": round(t_sec, 3),
                    "x": round(px, 5), "y": round(py, 5), "z": round(pz, 5),
                    "roll": round(pr, 5), "pitch": round(pp, 5), "yaw": round(pyaw, 5),
                    "fl_mesh": (ws.get("wheel_fl") or ws.get("wheel_f") or {}).get("mesh"),
                    "fl_z": (ws.get("wheel_fl") or ws.get("wheel_f") or {}).get("z_m"),
                    "fr_mesh": (ws.get("wheel_fr") or ws.get("wheel_r") or {}).get("mesh"),
                    "fr_z": (ws.get("wheel_fr") or ws.get("wheel_r") or {}).get("z_m"),
                    "rl_mesh": (ws.get("wheel_rl") or ws.get("wheel_l") or {}).get("mesh"),
                    "rl_z": (ws.get("wheel_rl") or ws.get("wheel_l") or {}).get("z_m"),
                    "rr_mesh": (ws.get("wheel_rr") or ws.get("wheel_r2") or {}).get("mesh"),
                    "rr_z": (ws.get("wheel_rr") or ws.get("wheel_r2") or {}).get("z_m"),
                    "pen_mm": res["max_penetration_mm"],
                    "hover_mm": res["max_hover_mm"],
                    "solid_occupied": res["solid_occupied"],
                    "slope_deg": res["max_slope_deg"],
                    "headroom_m": res["min_headroom_m"],
                    "oob": res["oob"],
                    "mask_world_b": mw_b, "mask_world_r": mw_r,
                    "mask_proj_b": mp_b, "mask_proj_r": mp_r,
                    "status": res["status"], "reason": res["reason"],
                })
            cum_arc += seg_len

        ok_count = status_counter.get("ok", 0)
        pass_rate = ok_count / total_samples if total_samples > 0 else 0.0
        route_summaries.append(
            {
                "target": rspec.target,
                "model": model_name,
                "scene": scene,
                "support_zone": rspec.support_zone,
                "speed_mps": speed,
                "loop_length_m": round(cum_arc, 3),
                "sample_interval_m": step_m,
                "total_samples": total_samples,
                "passed_samples": ok_count,
                "pass_rate": round(pass_rate, 6),
                "passed": ok_count == total_samples,
                "status_counts": dict(status_counter),
                "surfaces": dict(surf_counter),
                "solid_occupied_samples": solid_samples,
                "wheel_only_solid_samples": wheel_only_solid,
                "penetration_samples": pen_samples,
                "hover_samples": hover_samples,
                "out_of_bounds_samples": oob_samples,
                "no_headroom_samples": no_headroom_samples,
                "no_support_samples": no_support_samples,
                "steep_slope_samples": steep_samples,
                "unknown_samples": unknown_samples,
                "max_penetration_mm": round(max_pen_mm, 2),
                "max_hover_mm": round(max_hover_mm, 2),
                "max_penetration_cm": round(max_pen_mm / 10.0, 2),
                "max_hover_cm": round(max_hover_mm / 10.0, 2),
                "max_slope_deg": round(max_slope_deg, 2),
                "mask_layer_mismatch_samples": mask_world_mismatch,
                "mask_proj_mismatch_samples": mask_proj_mismatch,
                "mask_world_vs_proj_diff_samples": mask_world_vs_proj_diff,
                "overhead_multi_hit_samples": overhead_multi_hit,
                "worst_pose": worst_pose,
            }
        )

    separation = compute_min_inter_robot_separation(specs, robot_geoms=role_geoms)
    all_passed = (
        all(row["passed"] for row in spawn_rows)
        and all(r["passed"] for r in route_summaries)
        and separation["passed"]
    )

    return {
        "scene": scene,
        "scene_file": str(scene_file) if scene_file else None,
        "world_path": str(effective_world),
        "robot_profile": robot_profile,
        "sample_step_m": step_m,
        "grounding_tol_mm": tol_mm,
        "mesh_count": len(engine.meshes),
        "robot_sdf_geometry": robot_sdf_geom,
        "spawns": spawn_rows,
        "profiles": profiles,
        "routes": route_summaries,
        "inter_robot_separation": separation,
        "all_passed": all_passed,
        "point_rows": point_rows,
    }


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def format_markdown(report: Dict[str, Any]) -> str:
    lines = [f"# RMUC 2027 场地几何与路线三维审计 (`scene={report['scene']}`)\n"]
    lines.append(
        f"- 碰撞网格实例数：{report['mesh_count']} | 采样步长：{report['sample_step_m']} m | 接地容差：{report['grounding_tol_mm']} mm | 总体通过：{report['all_passed']}\n"
    )
    sep = report["inter_robot_separation"]
    n_cars = len(report["spawns"])
    lines.append(
        f"- {n_cars}车同时运行最小中心距：{sep['min_xy_m']} m (pair={sep['pair']}, t={sep['time_s']}s, >= {MIN_INTER_ROBOT_SEP_M} m: {sep['passed']})\n"
    )

    lines.append(f"## 1. {n_cars}车初始出生点（含中心、轮底、轮缘与整车包络）\n")
    lines.append("| 目标 | 出生位姿 (x,y,z,r,p,yaw) | 状态 | 最大穿入 (mm) | 最大悬空 (mm) | 最大坡度 | 左前轮/左后轮支撑 | 掩码 世界vs反投 (B) | 原因 |")
    lines.append("| --- | --- | --- | ---: | ---: | ---: | --- | --- | --- |")
    for row in report["spawns"]:
        ws = row["wheel_supports"]
        w1 = ws.get("wheel_fl") or ws.get("wheel_f") or {}
        w2 = ws.get("wheel_rl") or ws.get("wheel_l") or {}
        wtxt = f"{w1.get('mesh')}({w1.get('z_m')}) / {w2.get('mesh')}({w2.get('z_m')})"
        lines.append(
            f"| {row['target']} | {row['spawn_pose']} | {row['status']} | {row['max_penetration_mm']:.2f} | {row['max_hover_mm']:.2f} | {row['max_slope_deg']:.2f}° | {wtxt} | {row['mask_blue_layer']} / {row['mask_proj_blue']} | {row['reason']} |"
        )

    lines.append(f"\n## 2. {n_cars}车闭合巡逻路线审计（含入段/出段/拐点旋转扫掠与闭合段）\n")
    lines.append("| 目标 | 步长 (m) | 总姿态 | 通过率 | 实体占用 / 仅轮占用 | 最大穿入 (mm) | 最大悬空 (mm) | 最大坡度 | 掩码 世界不一致 / 投影不一致 | 最差状态与位置 |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
    for r in report["routes"]:
        wp = r["worst_pose"] or {}
        lines.append(
            f"| {r['target']} | {r['sample_interval_m']:.2f} | {r['total_samples']} | {r['pass_rate']*100:.2f}% | {r['solid_occupied_samples']} / {r['wheel_only_solid_samples']} | {r['max_penetration_mm']:.2f} | {r['max_hover_mm']:.2f} | {r['max_slope_deg']:.2f}° | {r['mask_layer_mismatch_samples']} / {r['mask_proj_mismatch_samples']} | {wp.get('status')}@({wp.get('x')},{wp.get('y')},{wp.get('z')}) |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description="Audit RMUC 2027 Gazebo field collision geometry")
    p.add_argument("--scene", default="legacy", choices=sorted(sim_scenes.BUILTIN_SCENES), help="Scene preset name")
    p.add_argument("--scene-file", type=Path, default=None, help="Optional scene JSON path")
    p.add_argument("--world", type=Path, default=None, help="Optional Gazebo .world path")
    p.add_argument("--step", type=float, default=0.10, help="Path sampling step in meters (default 0.10)")
    p.add_argument("--tol-mm", type=float, default=5.0, help="Grounding/solid tolerance in mm (default 5.0)")
    p.add_argument("--robot-profile", default="basic", choices=rp.list_robot_profiles(), help="Robot geometry profile")
    p.add_argument("--asset-cache-dir", type=Path, default=None, help="External CAD cache dir")
    p.add_argument("--json-out", type=Path, default=None, help="Optional JSON output path")
    p.add_argument("--md-out", type=Path, default=None, help="Optional Markdown table output path")
    p.add_argument("--csv-out", type=Path, default=None, help="Optional detailed per-point CSV path")
    args = p.parse_args()

    report = audit_all(
        step_m=args.step,
        scene=args.scene,
        scene_file=args.scene_file,
        world_path=args.world,
        tol_mm=args.tol_mm,
        robot_profile=args.robot_profile,
        asset_cache_dir=args.asset_cache_dir,
    )
    md = format_markdown(report)
    if args.csv_out:
        write_csv(args.csv_out, report["point_rows"])
    if args.json_out:
        summary_json = {k: v for k, v in report.items() if k != "point_rows"}
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(summary_json, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.md_out:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
