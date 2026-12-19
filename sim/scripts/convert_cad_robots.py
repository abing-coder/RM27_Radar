#!/usr/bin/env python3
"""Offline CAD (STEP) & URDF robot converter for high-realism RMUC 2027 Gazebo simulation.

Converts external cached assets under ~/.cache/rm27-radar-assets/ into simplified,
material-bucketed binary STL/DAE meshes (LOD0 & LOD1) inside
~/.cache/rm27-radar-assets/converted/, keeping all third-party CAD/STL data out of git.

Subprocess orchestration:
  - Run with ~/miniconda3/envs/radar/bin/python (uses Open3D + OpenCV + NumPy).
  - Automatically invokes ~/.cache/rm27-radar-assets/cad_venv/bin/python with
    --ocp-extract-only when extracting STEP B-Rep geometry via cadquery-ocp.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import struct
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

DEFAULT_CACHE_DIR = Path.home() / ".cache" / "rm27-radar-assets"
REPO_ROOT = Path(__file__).resolve().parents[2]


PROVENANCE: Dict[str, Dict[str, Any]] = {
    "1": {
        "name": "rm27_heavy_cad_from_artisans2026",
        "source_title": "安徽信息工程学院 Artisans RM2026 隧道英雄",
        "source_url": "https://bbs.robomaster.com/article/1685269?source=8",
        "source_file": "Artisans_2026_hero.step",
        "source_sha256": "71d6ddb07672028613c03ab2abca508cd616f93a3e2b5481b6696a063b86dd6e",
        "license": "CC BY-NC-SA 4.0",
        "redistributable": False,
        "is_2027_real_robot": False,
        "note": "2026 Hero CAD used as structural/scale reference; adapted with RMUC 2027 S120-S130 4x small armor modules and compact modular 42mm turret proxy.",
    },
    "3": {
        "name": "rm27_standard3_cad_dynamicx",
        "source_title": "DynamicX rm_description (standard3)",
        "source_url": "https://github.com/rm-controls/rm_description/tree/a4b31828bf964e491d3ba5a731d12c1213562feb",
        "source_file": "rm_description.zip / visuals/standard3.sdf",
        "source_commit": "a4b31828bf964e491d3ba5a731d12c1213562feb",
        "license": "BSD-3-Clause",
        "redistributable": True,
        "is_2027_real_robot": False,
        "note": "Converted from pinned DynamicX standard3 Xacro/STL visuals with wheel bottom aligned to Z=0 and S120-S130 small dot-matrix armor mounts.",
    },
    "4": {
        "name": "rm27_standard4_cad_differentiated",
        "source_title": "DynamicX rm_description (standard4) + custom mechanical fairing/turret cowl",
        "source_url": "https://github.com/rm-controls/rm_description/tree/a4b31828bf964e491d3ba5a731d12c1213562feb",
        "source_file": "rm_description.zip / visuals/standard4.sdf",
        "source_commit": "a4b31828bf964e491d3ba5a731d12c1213562feb",
        "license": "BSD-3-Clause",
        "redistributable": True,
        "is_2027_real_robot": False,
        "note": "Differentiated mechanically from standard3 via widened track/bumper fenders, rear capacitor bay, and raised armored turret cowl so 3 & 4 are distinct silhouettes.",
    },
    "7": {
        "name": "rm27_sentry_cad_from_saltwave2026",
        "source_title": "盐城工学院 SaltWave RM2026 半舵半全向哨兵",
        "source_url": "https://bbs.robomaster.com/article/1883272?source=4",
        "source_file": "SaltWave_2026_sentry.step",
        "source_sha256": "05531b366ff775a945b514e37d2c72c7fd8a51404fb998c4e87bb1ee77015167",
        "license": "CC BY-NC-SA 4.0",
        "redistributable": False,
        "is_2027_real_robot": False,
        "note": "Converted from SaltWave half-swerve/half-omni sentry STEP (+Y-up mm -> +Z-up m), stripped floor reference block & old armor plates, mounted 4x RMUC 2027 S120-S130 small dot-matrix armors.",
    },
}


def write_binary_stl_triangles(path: Path, tris: np.ndarray) -> None:
    """Write shape (N, 3, 3) float triangles to binary STL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.asarray(tris, dtype=np.float32)
    if t.ndim != 3 or t.shape[1:] != (3, 3):
        raise ValueError(f"Expected (N,3,3) triangles, got {t.shape}")
    v0, v1, v2 = t[:, 0, :], t[:, 1, :], t[:, 2, :]
    n = np.cross(v1 - v0, v2 - v0)
    norms = np.linalg.norm(n, axis=1, keepdims=True)
    n = np.where(norms > 1e-12, n / np.maximum(norms, 1e-12), 0.0).astype(np.float32)
    rec = np.zeros(len(t), dtype=[("normal", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
    rec["normal"] = n
    rec["v"] = t
    header = f"RM27 CAD converted mesh ({len(t)} tris)".encode("ascii", "ignore")[:80].ljust(80, b"\x00")
    with path.open("wb") as fh:
        fh.write(header)
        fh.write(struct.pack("<I", len(t)))
        fh.write(rec.tobytes())


def load_stl_triangles_any(path: Path) -> np.ndarray:
    """Load binary or ASCII STL triangles via Open3D."""
    import open3d as o3d

    m = o3d.io.read_triangle_mesh(str(path))
    if not m.has_triangles():
        return np.zeros((0, 3, 3), dtype=np.float64)
    v = np.asarray(m.vertices, dtype=np.float64)
    f = np.asarray(m.triangles, dtype=np.int64)
    return v[f]


def box_triangles(bounds: Tuple[float, float, float, float, float, float]) -> np.ndarray:
    x0, x1, y0, y1, z0, z1 = bounds
    p000, p100, p110, p010 = (x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0)
    p001, p101, p111, p011 = (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)
    return np.array(
        [
            (p001, p101, p111), (p001, p111, p011),
            (p000, p110, p100), (p000, p010, p110),
            (p100, p110, p111), (p100, p111, p101),
            (p000, p001, p011), (p000, p011, p010),
            (p010, p011, p111), (p010, p111, p110),
            (p000, p100, p101), (p000, p101, p001),
        ],
        dtype=np.float64,
    )


def decimate_triangles(tris: np.ndarray, target_tris: int, *, boundary_weight: float = 0.0) -> np.ndarray:
    """Decimate triangle soup cleanly via progressive vertex clustering + quadric decimation."""
    import open3d as o3d

    if len(tris) <= target_tris or target_tris < 12:
        return tris
    pts = tris.reshape(-1, 3)
    quant = np.round(pts, 4)
    _, idx_unique, idx_inv = np.unique(quant, axis=0, return_index=True, return_inverse=True)
    verts = pts[idx_unique]
    faces = idx_inv.reshape(-1, 3)
    ok = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 2] != faces[:, 0])
    faces = faces[ok]
    if len(faces) == 0:
        return tris[:target_tris]
    if len(faces) <= target_tris:
        return verts[faces]

    mesh = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(verts),
        o3d.utility.Vector3iVector(faces),
    )
    mesh.remove_duplicated_vertices()
    mesh.remove_duplicated_triangles()
    mesh.remove_degenerate_triangles()

    vc_cap = max(int(target_tris * 1.8), 12000)
    if len(mesh.triangles) > int(target_tris * 1.5):
        for vs in (0.003, 0.004, 0.005, 0.006, 0.007, 0.009, 0.011, 0.014, 0.018, 0.024, 0.032, 0.040):
            cand = mesh.simplify_vertex_clustering(
                voxel_size=vs,
                contraction=o3d.geometry.SimplificationContraction.Quadric,
            )
            cand.remove_duplicated_triangles()
            cand.remove_degenerate_triangles()
            if len(cand.triangles) > 0:
                mesh = cand
            if len(mesh.triangles) <= vc_cap:
                break

    if len(mesh.triangles) > target_tris:
        simp = mesh.simplify_quadric_decimation(
            target_number_of_triangles=int(target_tris),
            boundary_weight=float(boundary_weight),
        )
        simp.remove_duplicated_triangles()
        simp.remove_degenerate_triangles()
        if len(simp.triangles) > 0:
            mesh = simp

    # Final safety guard if non-manifold slivers still keep count above target
    if len(mesh.triangles) > int(target_tris * 1.25):
        for vs in (0.010, 0.014, 0.018, 0.026, 0.036, 0.050):
            cand = mesh.simplify_vertex_clustering(
                voxel_size=vs,
                contraction=o3d.geometry.SimplificationContraction.Average,
            )
            cand.remove_duplicated_triangles()
            cand.remove_degenerate_triangles()
            if len(cand.triangles) >= 12:
                mesh = cand
            if len(mesh.triangles) <= int(target_tris * 1.25):
                break

    sv = np.asarray(mesh.vertices, dtype=np.float64)
    sf = np.asarray(mesh.triangles, dtype=np.int64)
    if len(sf) == 0:
        return tris[:target_tris]
    return sv[sf]


def _render_silhouette(tris: np.ndarray, view: str, size: int = 240, extent_m: float = 0.65) -> np.ndarray:
    """Rasterize triangles orthogonally into binary mask for fast silhouette IoU."""
    import cv2

    if len(tris) == 0:
        return np.zeros((size, size), dtype=np.uint8)
    if len(tris) > 120000:
        step = max(1, len(tris) // 120000)
        tris = tris[::step]
    pts = tris.reshape(-1, 3)
    if view == "front":
        u_raw, v_raw = pts[:, 1], pts[:, 2]
        v_center = 0.28
    elif view == "side":
        u_raw, v_raw = pts[:, 0], pts[:, 2]
        v_center = 0.28
    elif view == "oblique":
        a = math.radians(45.0)
        el = math.radians(22.0)
        xr = pts[:, 0] * math.cos(a) - pts[:, 1] * math.sin(a)
        yr = pts[:, 0] * math.sin(a) + pts[:, 1] * math.cos(a)
        u_raw = xr
        v_raw = pts[:, 2] * math.cos(el) - yr * math.sin(el)
        v_center = 0.25
    elif view == "top":
        u_raw, v_raw = pts[:, 0], pts[:, 1]
        v_center = 0.0
    else:
        raise ValueError(view)

    scale = (size * 0.85) / (2.0 * extent_m)
    u = np.clip(np.round(size * 0.5 + u_raw * scale).astype(np.int32), 0, size - 1)
    v = np.clip(np.round(size * 0.5 - (v_raw - v_center) * scale).astype(np.int32), 0, size - 1)

    mask = np.zeros((size, size), dtype=np.uint8)
    n_t = len(tris)
    u3 = u.reshape(n_t, 3)
    v3 = v.reshape(n_t, 3)
    # Vectorized fill using triangle bounding polys via OpenCV for exact filled silhouette
    poly_pts = np.stack([u3, v3], axis=-1)
    for tri_p in poly_pts:
        cv2.fillConvexPoly(mask, tri_p, 255)
    return mask


def compute_multiview_silhouette_iou(
    orig_tris: np.ndarray, dec_tris: np.ndarray, *, extent_m: float = 0.65
) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for view in ("front", "oblique", "side", "top"):
        a = _render_silhouette(orig_tris, view, extent_m=extent_m) > 0
        b = _render_silhouette(dec_tris, view, extent_m=extent_m) > 0
        inter = float(np.logical_and(a, b).sum())
        union = float(np.logical_or(a, b).sum())
        out[view] = round(inter / union if union > 0 else 1.0, 4)
    out["mean"] = round(sum(out.values()) / 4.0, 4)
    return out


def render_robot_preview_grid(
    buckets: Sequence[Tuple[str, np.ndarray]], out_png: Path, title: str
) -> None:
    """Save 2x2 orthographic shade preview (front/oblique/side/top) of transformed local robot."""
    import cv2

    color_bgr = {
        "rubber": (45, 45, 48),
        "carbon": (70, 74, 78),
        "aluminum": (195, 198, 205),
        "dark": (105, 108, 114),
        "shell": (60, 75, 205),
    }
    views = ("front", "oblique", "side", "top")
    panel = 320
    canvas = np.full((panel * 2, panel * 2, 3), 24, dtype=np.uint8)
    for idx, view in enumerate(views):
        img = np.full((panel, panel, 3), 28, dtype=np.uint8)
        v_center = 0.28 if view in ("front", "side") else (0.25 if view == "oblique" else 0.0)
        scale = (panel * 0.80) / 1.25
        draw_list: List[Tuple[float, np.ndarray, Tuple[int, int, int]]] = []
        for bname, tris in buckets:
            if len(tris) == 0:
                continue
            pts = tris.reshape(-1, 3)
            if view == "front":
                u_r, v_r, d_r = pts[:, 1], pts[:, 2], pts[:, 0]
            elif view == "side":
                u_r, v_r, d_r = pts[:, 0], pts[:, 2], -pts[:, 1]
            elif view == "oblique":
                a = math.radians(45.0)
                el = math.radians(22.0)
                xr = pts[:, 0] * math.cos(a) - pts[:, 1] * math.sin(a)
                yr = pts[:, 0] * math.sin(a) + pts[:, 1] * math.cos(a)
                u_r = xr
                v_r = pts[:, 2] * math.cos(el) - yr * math.sin(el)
                d_r = -(yr * math.cos(el) + pts[:, 2] * math.sin(el))
            else:
                u_r, v_r, d_r = pts[:, 0], pts[:, 1], pts[:, 2]
            u = np.clip(np.round(panel * 0.5 + u_r * scale).astype(np.int32), 0, panel - 1)
            v = np.clip(np.round(panel * 0.5 - (v_r - v_center) * scale).astype(np.int32), 0, panel - 1)
            polys = np.stack([u.reshape(-1, 3), v.reshape(-1, 3)], axis=-1)
            depths = d_r.reshape(-1, 3).mean(axis=1)
            # Compute simple normal shading
            v0, v1, v2 = tris[:, 0, :], tris[:, 1, :], tris[:, 2, :]
            n = np.cross(v1 - v0, v2 - v0)
            nn = np.linalg.norm(n, axis=1, keepdims=True)
            n = n / np.maximum(nn, 1e-12)
            shade = np.clip(0.55 + 0.45 * np.abs(n[:, 2]), 0.35, 1.0)
            base_c = np.array(color_bgr.get(bname, (150, 150, 150)), dtype=np.float32)
            for p_tri, dep, sh in zip(polys, depths.tolist(), shade.tolist()):
                c = tuple(int(max(0, min(255, ch * sh))) for ch in base_c)
                draw_list.append((dep, p_tri, c))
        draw_list.sort(key=lambda item: item[0])
        for _, p_tri, c in draw_list:
            cv2.fillConvexPoly(img, p_tri, c)
        cv2.putText(img, f"{title} [{view}]", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (235, 235, 240), 1, cv2.LINE_AA)
        r0 = (idx // 2) * panel
        c0 = (idx % 2) * panel
        canvas[r0 : r0 + panel, c0 : c0 + panel] = img
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_png), canvas)


# ---------------------------------------------------------------------------
# Role-specific STEP OCP extraction (invoked inside cad_venv)
# ---------------------------------------------------------------------------
def _bucket_hero_part(name: str) -> Optional[str]:
    lo = name.lower()
    if any(k in lo for k in ("大装甲", "装甲支架", "灯条模块", "地面")):
        return None
    if any(k in lo for k in ("螺丝", "螺钉", "螺母", "垫片", "m3x", "m4x", "m2.5", "pin", "gb_")):
        return None
    if any(k in lo for k in ("麦轮", "履带")):
        return "rubber"
    if any(k in lo for k in ("碳", "地板", "拨盘", "垫块", "装甲板固定")):
        return "carbon"
    if any(k in lo for k in ("打印", "图传", "云台侧板", "保护")):
        return "shell"
    if any(k in lo for k in ("电机", "摩擦", "测速", "轴承", "链", "4310")):
        return "dark"
    return "aluminum"


def _bucket_sentry_part(name: str) -> Optional[str]:
    lo = name.lower()
    if any(k in lo for k in ("地面", "小装甲板模块", "装甲板支架", "装甲板固定板", "装甲板连接件", "灯条模块", "17mm小弹丸")):
        return None
    if any(k in lo for k in ("螺丝", "螺钉", "螺母", "垫片", "xt30", "m3x", "m4x", "m2.5", "螺母", "弹簧", "球头")):
        return None
    if any(k in lo for k in ("聚氨酯", "滚子")):
        return "rubber"
    if any(k in lo for k in ("底板", "防撞栏", "弹仓", "侧板", "横板")):
        return "carbon"
    if any(k in lo for k in ("打印", "顶盖", "保护", "摄像头设备舱")):
        return "shell"
    if any(k in lo for k in ("电机", "3508", "镜头", "滑环", "6020", "蚊香")):
        return "dark"
    return "aluminum"


def _ocp_extract_step(
    role: str, step_path: Path, work_dir: Path, deflection_mm: float = 2.8
) -> None:
    """Extract, transform, filter & bucket STEP solids into binary STLs in work_dir."""
    from OCP.STEPCAFControl import STEPCAFControl_Reader
    from OCP.TDocStd import TDocStd_Document
    from OCP.TCollection import TCollection_ExtendedString, TCollection_AsciiString
    from OCP.TDF import TDF_LabelSequence, TDF_Label, TDF_Tool
    from OCP.TDataStd import TDataStd_Name
    from OCP.XCAFDoc import XCAFDoc_DocumentTool
    from OCP.TopLoc import TopLoc_Location
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.BRep import BRep_Tool
    from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS

    t0 = time.monotonic()
    print(f"[OCP] Reading {step_path.name} for role {role}...", flush=True)
    reader = STEPCAFControl_Reader()
    reader.SetNameMode(True)
    reader.SetColorMode(True)
    status = reader.ReadFile(str(step_path))
    doc = TDocStd_Document(TCollection_ExtendedString("BinXCAF"))
    if not reader.Transfer(doc):
        raise RuntimeError(f"STEP transfer failed ({status}) for {step_path}")

    st = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    seq = TDF_LabelSequence()
    st.GetFreeShapes(seq)

    def name_of(lbl: TDF_Label) -> str:
        attr = TDataStd_Name()
        if lbl.FindAttribute(TDataStd_Name.GetID_s(), attr):
            return attr.Get().ToExtString()
        s = TCollection_AsciiString()
        TDF_Tool.Entry_s(lbl, s)
        return s.ToCString()

    bucket_fn = _bucket_hero_part if role == "1" else _bucket_sentry_part
    kept: List[Tuple[str, str, Any, TopLoc_Location]] = []
    stats = {"total_leaf": 0, "dropped_by_name": 0, "dropped_small": 0, "kept": 0}

    def walk(lbl: TDF_Label, loc: TopLoc_Location) -> None:
        actual = lbl
        if st.IsReference_s(lbl):
            ref = TDF_Label()
            st.GetReferredShape_s(lbl, ref)
            actual = ref
            loc = loc.Multiplied(st.GetLocation_s(lbl))
        parts = TDF_LabelSequence()
        st.GetComponents_s(actual, parts, False)
        if parts.Length():
            for i in range(1, parts.Length() + 1):
                walk(parts.Value(i), loc)
            return
        shp = st.GetShape_s(actual)
        if shp.IsNull():
            return
        stats["total_leaf"] += 1
        nm = name_of(actual)
        b = Bnd_Box()
        BRepBndLib.Add_s(shp.Moved(loc), b, False)
        if b.IsVoid():
            return
        bx = b.Get()
        sp = [bx[3] - bx[0], bx[4] - bx[1], bx[5] - bx[2]]
        diag = math.sqrt(sp[0] ** 2 + sp[1] ** 2 + sp[2] ** 2)
        bkt = "aluminum" if role == "omni" else bucket_fn(nm)
        if bkt is None:
            stats["dropped_by_name"] += 1
            return
        if max(sp) < 22.0 or diag < 26.0:
            stats["dropped_small"] += 1
            return
        stats["kept"] += 1
        kept.append((nm, bkt, shp, loc))

    for i in range(1, seq.Length() + 1):
        walk(seq.Value(i), TopLoc_Location())

    print(f"[OCP] Walked {stats}, meshing {len(kept)} kept instances (deflection={deflection_mm}mm)...", flush=True)
    # Cache triangulation per underlying TShape to speed up repeated instances massively
    tri_cache: Dict[Any, np.ndarray] = {}
    bucket_tris: Dict[str, List[np.ndarray]] = {}

    for nm, bkt, shp, loc in kept:
        key = shp  # Keep the shape alive. Temporary TShape wrapper IDs can be reused.
        if key not in tri_cache:
            BRepMesh_IncrementalMesh(shp, deflection_mm, False, 0.35, False).Perform()
            local_tris: List[Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float]]] = []
            ex = TopExp_Explorer(shp, TopAbs_FACE)
            while ex.More():
                face = TopoDS.Face_s(ex.Current())
                floc = TopLoc_Location()
                mesh = BRep_Tool.Triangulation_s(face, floc)
                if mesh is not None and mesh.NbTriangles() > 0:
                    ftr = floc.Transformation()
                    pts = [
                        (p.X(), p.Y(), p.Z())
                        for p in (mesh.Node(ni).Transformed(ftr) for ni in range(1, mesh.NbNodes() + 1))
                    ]
                    rev = face.Orientation() == TopAbs_REVERSED
                    for ti in range(1, mesh.NbTriangles() + 1):
                        a, b_, c = mesh.Triangle(ti).Get()
                        if rev:
                            b_, c = c, b_
                        local_tris.append((pts[a - 1], pts[b_ - 1], pts[c - 1]))
                ex.Next()
            tri_cache[key] = np.asarray(local_tris, dtype=np.float64) if local_tris else np.zeros((0, 3, 3), dtype=np.float64)
        base_t = tri_cache[key]
        if len(base_t) == 0:
            continue
        tr = loc.Transformation()
        rot = np.array([[tr.Value(r, c) for c in range(1, 4)] for r in range(1, 4)], dtype=np.float64)
        trans = np.array([tr.Value(r, 4) for r in range(1, 4)], dtype=np.float64)
        world_t = (base_t.reshape(-1, 3) @ rot.T + trans).reshape(-1, 3, 3)
        bucket_tris.setdefault(bkt, []).append(world_t)

    # Coordinate normalization from STEP raw mm -> Gazebo body frame (+X forward, +Z up, wheel min Z = 0, centered XY)
    combined_by_bucket: Dict[str, np.ndarray] = {
        b: np.concatenate(arrs, axis=0) for b, arrs in bucket_tris.items() if arrs
    }
    work_dir.mkdir(parents=True, exist_ok=True)
    for bkt, raw_t in combined_by_bucket.items():
        pts = raw_t.reshape(-1, 3)
        if role == "1":
            # Artisans hero: raw is mm, Z-up, turret/wheel-leg along Y. Rotate -90 deg about Z -> +Y_raw -> +X_gz.
            x_gz = pts[:, 1]
            y_gz = -pts[:, 0]
            z_gz = pts[:, 2]
        else:
            # SaltWave and Omni are +Y up, +Z forward. Retain the legacy sentry transform.
            x_gz = pts[:, 2]
            y_gz = pts[:, 0] if role == "omni" else -pts[:, 0]
            z_gz = pts[:, 1]
        combined_by_bucket[bkt] = (np.column_stack([x_gz, y_gz, z_gz]) * 0.001).reshape(-1, 3, 3)

    # Center XY on rubber/chassis & set rubber wheel bottom to exact Z=0.000
    all_pts = np.concatenate([t.reshape(-1, 3) for t in combined_by_bucket.values()], axis=0)
    rub_pts = combined_by_bucket["rubber"].reshape(-1, 3) if "rubber" in combined_by_bucket else all_pts
    cx_m = 0.5 * (float(rub_pts[:, 0].min()) + float(rub_pts[:, 0].max()))
    cy_m = 0.5 * (float(rub_pts[:, 1].min()) + float(rub_pts[:, 1].max()))
    z0_m = float(rub_pts[:, 2].min())
    shift = np.array([-cx_m, -cy_m, -z0_m], dtype=np.float64)

    raw_stats: Dict[str, Any] = {"role": role, "extract_stats": stats, "buckets": {}, "shift_m": shift.tolist()}
    for bkt, t_arr in combined_by_bucket.items():
        shifted = (t_arr.reshape(-1, 3) + shift).reshape(-1, 3, 3)
        out_stl = work_dir / f"raw_{bkt}.stl"
        write_binary_stl_triangles(out_stl, shifted)
        sp = shifted.reshape(-1, 3)
        raw_stats["buckets"][bkt] = {
            "triangles": int(len(shifted)),
            "min": np.round(sp.min(0), 4).tolist(),
            "max": np.round(sp.max(0), 4).tolist(),
        }

    (work_dir / "raw_extract_meta.json").write_text(json.dumps(raw_stats, indent=2), encoding="utf-8")
    print(f"[OCP] Extracted role {role} in {time.monotonic()-t0:.1f}s -> {work_dir}", flush=True)


def load_stl_triangles_any_numpy(path: Path) -> np.ndarray:
    """Pure numpy binary STL reader for cad_venv without Open3D."""
    data = path.read_bytes()
    n = struct.unpack("<I", data[80:84])[0]
    tri_dtype = np.dtype([("normal", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
    arr = np.frombuffer(data, dtype=tri_dtype, count=n, offset=84)
    return arr["v"].astype(np.float64)


# ---------------------------------------------------------------------------
# Role 3 & Role 4 extraction from cached DynamicX SDF/STL visuals
# ---------------------------------------------------------------------------
def _extract_dynamicx_buckets(cache_dir: Path, role: str) -> Dict[str, np.ndarray]:
    """Load DynamicX standard3 or differentiated standard4 into material buckets with wheel Z=0."""
    sdf_name = "standard3.sdf" if role == "3" else "standard4.sdf"
    sdf_path = cache_dir / "visuals" / sdf_name
    if not sdf_path.is_file():
        raise FileNotFoundError(
            f"Missing DynamicX preview SDF {sdf_path}. Run docs/review/prepare_dynamicx_visuals.py first."
        )
    root = ET.parse(sdf_path).getroot()
    stl_cache: Dict[Path, np.ndarray] = {}
    raw_buckets: Dict[str, List[np.ndarray]] = {}

    scale_xy = (1.0, 1.0) if role == "3" else (1.04, 1.08)
    for vis in root.findall(".//visual"):
        vname = vis.get("name", "")
        uri = vis.findtext("geometry/mesh/uri") or ""
        if not uri:
            continue
        fpath = Path(uri.removeprefix("file://"))
        if not fpath.is_file():
            raise FileNotFoundError(f"Missing STL {fpath} referenced in {sdf_path}")
        if fpath not in stl_cache:
            stl_cache[fpath] = load_stl_triangles_any(fpath)
        tris = stl_cache[fpath]
        pose = [float(x) for x in (vis.findtext("pose") or "0 0 0 0 0 0").split()]
        sx, sy, sz = [float(x) for x in (vis.findtext("geometry/mesh/scale") or "1 1 1").split()]
        cr, sr = math.cos(pose[3]), math.sin(pose[3])
        cp, sp = math.cos(pose[4]), math.sin(pose[4])
        cy, syaw = math.cos(pose[5]), math.sin(pose[5])
        rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
        ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
        rz = np.array([[cy, -syaw, 0.0], [syaw, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        R = rz @ ry @ rx
        pts = (tris.reshape(-1, 3) * np.array([sx, sy, sz])) @ R.T + np.array(pose[:3])
        pts[:, 0] *= scale_xy[0]
        pts[:, 1] *= scale_xy[1]
        t_world = pts.reshape(-1, 3, 3)

        if "roller" in vname:
            bkt = "rubber"
        elif "wheel" in vname:
            bkt = "aluminum"
        elif "base" in vname:
            bkt = "carbon"
        elif "camera" in vname or "friction" in vname or "trigger" in vname:
            bkt = "dark"
        else:
            bkt = "shell"
        raw_buckets.setdefault(bkt, []).append(t_world)

    merged: Dict[str, np.ndarray] = {b: np.concatenate(v, axis=0) for b, v in raw_buckets.items() if v}
    all_pts = np.concatenate([t.reshape(-1, 3) for t in merged.values()], axis=0)
    z0 = float(all_pts[:, 2].min())
    for b in list(merged.keys()):
        pts = merged[b].reshape(-1, 3).copy()
        pts[:, 2] -= z0
        merged[b] = pts.reshape(-1, 3, 3)

    return merged


def _post_decimation_additions(role: str) -> Dict[str, np.ndarray]:
    """Low-poly crisp structural additions appended AFTER decimation so they never collapse."""
    if role == "1":
        # Compact 42mm heavy turret module proxy + yaw pedestal anchored to Artisans 2026 deck (z=0.240..0.545m)
        pedestal = box_triangles((-0.075, 0.065, -0.075, 0.075, 0.240, 0.420))
        turret_shroud = box_triangles((-0.14, 0.12, -0.11, 0.11, 0.415, 0.545))
        barrel_box = box_triangles((0.10, 0.34, -0.025, 0.025, 0.465, 0.515))
        return {"dark": np.concatenate([pedestal, turret_shroud, barrel_box], axis=0)}
    if role == "3":
        # Slim recessed bumper rails around base frame for S127 wall protection
        b_rails = [
            box_triangles((-0.285, 0.285, -0.305, -0.285, 0.055, 0.088)),
            box_triangles((-0.285, 0.285, 0.285, 0.305, 0.055, 0.088)),
            box_triangles((0.270, 0.285, -0.305, 0.305, 0.055, 0.088)),
            box_triangles((-0.285, -0.270, -0.305, 0.305, 0.055, 0.088)),
        ]
        return {"dark": np.concatenate(b_rails, axis=0)}
    if role == "4":
        # Distinct external mechanical fairings extending beyond DynamicX guard ring:
        #   - Wide side sponsons/fenders + boxy front/rear bumper plates
        #   - Rear supercapacitor backpack on deck
        #   - Raised wide armored turret cowl + auxiliary top lidar pod (z_max=0.558m) + gimbal neck anchor
        skirts = [
            box_triangles((-0.275, 0.275, -0.335, -0.290, 0.055, 0.135)),
            box_triangles((-0.275, 0.275, 0.290, 0.335, 0.055, 0.135)),
            box_triangles((0.265, 0.305, -0.335, 0.335, 0.055, 0.115)),
            box_triangles((-0.305, -0.265, -0.335, 0.335, 0.055, 0.125)),
        ]
        supercap = box_triangles((-0.255, -0.115, -0.135, 0.135, 0.245, 0.365))
        gimbal_neck = box_triangles((-0.055, 0.045, -0.055, 0.055, 0.240, 0.380))
        turret_cowl = box_triangles((-0.155, 0.105, -0.125, 0.125, 0.375, 0.515))
        top_lidar_pod = box_triangles((-0.080, 0.050, -0.070, 0.070, 0.515, 0.558))
        return {
            "shell": np.concatenate(skirts + [turret_cowl], axis=0),
            "dark": np.concatenate([supercap, gimbal_neck, top_lidar_pod], axis=0),
        }
    if role == "7":
        # Internal opaque structural core proxies strictly inside SaltWave diamond chassis & gimbal envelope
        # (all well inside +-0.278m armor mounts and z>=0.095m above wheels; outer bbox/IoU silhouette unchanged)
        chassis_core = box_triangles((-0.175, 0.175, -0.175, 0.175, 0.095, 0.215))
        gimbal_core = box_triangles((-0.095, 0.105, -0.085, 0.085, 0.420, 0.535))
        cross_x = box_triangles((-0.220, 0.220, -0.100, 0.100, 0.105, 0.195))
        cross_y = box_triangles((-0.100, 0.100, -0.220, 0.220, 0.105, 0.195))
        slip_mast = box_triangles((-0.065, 0.065, -0.065, 0.065, 0.210, 0.440))
        return {
            "carbon": np.concatenate([chassis_core, gimbal_core], axis=0),
            "dark": np.concatenate([cross_x, cross_y, slip_mast], axis=0),
        }
    return {}


# ---------------------------------------------------------------------------
# Final mesh decimation, manifest assembly & compliance metadata
# ---------------------------------------------------------------------------
ROLE_LOD_BUDGET: Dict[str, Tuple[int, int]] = {
    "1": (26000, 9000),
    "3": (22000, 8000),
    "4": (24000, 8500),
    "7": (44000, 14000),
}

ROLE_ROBOT_METADATA: Dict[str, Dict[str, Any]] = {
    "1": {
        "bumper_half_xy": [0.425, 0.405],
        "armor_mount_anchors": [
            {"name": "front", "side": "+X", "cx": 0.392, "cy": 0.0, "cz": 0.175, "yaw": 0.0},
            {"name": "back", "side": "-X", "cx": -0.392, "cy": 0.0, "cz": 0.175, "yaw": math.pi},
            {"name": "left", "side": "+Y", "cx": 0.0, "cy": 0.372, "cz": 0.175, "yaw": math.pi / 2.0},
            {"name": "right", "side": "-Y", "cx": 0.0, "cy": -0.372, "cz": 0.175, "yaw": -math.pi / 2.0},
        ],
        "wheel_contacts_local": [
            ["center", 0.0, 0.0, 0.0],
            ["wheel_fl", 0.255, 0.275, 0.0],
            ["wheel_fr", 0.255, -0.275, 0.0],
            ["wheel_rl", -0.275, 0.275, 0.0],
            ["wheel_rr", -0.275, -0.275, 0.0],
        ],
        "mass_kg": 34.0,
    },
    "3": {
        "bumper_half_xy": [0.285, 0.305],
        "armor_mount_anchors": [
            {"name": "front", "side": "+X", "cx": 0.252, "cy": 0.0, "cz": 0.150, "yaw": 0.0},
            {"name": "back", "side": "-X", "cx": -0.252, "cy": 0.0, "cz": 0.150, "yaw": math.pi},
            {"name": "left", "side": "+Y", "cx": 0.0, "cy": 0.275, "cz": 0.150, "yaw": math.pi / 2.0},
            {"name": "right", "side": "-Y", "cx": 0.0, "cy": -0.275, "cz": 0.150, "yaw": -math.pi / 2.0},
        ],
        "wheel_contacts_local": [
            ["center", 0.0, 0.0, 0.0],
            ["wheel_fl", 0.145, 0.145, 0.0],
            ["wheel_fr", 0.145, -0.145, 0.0],
            ["wheel_rl", -0.145, 0.145, 0.0],
            ["wheel_rr", -0.145, -0.145, 0.0],
        ],
        "mass_kg": 22.0,
    },
    "4": {
        "bumper_half_xy": [0.305, 0.335],
        "armor_mount_anchors": [
            {"name": "front", "side": "+X", "cx": 0.272, "cy": 0.0, "cz": 0.158, "yaw": 0.0},
            {"name": "back", "side": "-X", "cx": -0.272, "cy": 0.0, "cz": 0.158, "yaw": math.pi},
            {"name": "left", "side": "+Y", "cx": 0.0, "cy": 0.302, "cz": 0.158, "yaw": math.pi / 2.0},
            {"name": "right", "side": "-Y", "cx": 0.0, "cy": -0.302, "cz": 0.158, "yaw": -math.pi / 2.0},
        ],
        "wheel_contacts_local": [
            ["center", 0.0, 0.0, 0.0],
            ["wheel_fl", 0.150, 0.156, 0.0],
            ["wheel_fr", 0.150, -0.156, 0.0],
            ["wheel_rl", -0.150, 0.156, 0.0],
            ["wheel_rr", -0.150, -0.156, 0.0],
        ],
        "mass_kg": 24.5,
    },
    "7": {
        "bumper_half_xy": [0.315, 0.315],
        "armor_mount_anchors": [
            {"name": "front", "side": "+X", "cx": 0.278, "cy": 0.0, "cz": 0.145, "yaw": 0.0},
            {"name": "back", "side": "-X", "cx": -0.278, "cy": 0.0, "cz": 0.145, "yaw": math.pi},
            {"name": "left", "side": "+Y", "cx": 0.0, "cy": 0.278, "cz": 0.145, "yaw": math.pi / 2.0},
            {"name": "right", "side": "-Y", "cx": 0.0, "cy": -0.278, "cz": 0.145, "yaw": -math.pi / 2.0},
        ],
        "wheel_contacts_local": [
            ["center", 0.0, 0.0, 0.0],
            ["wheel_f", 0.210, 0.0, 0.0],
            ["wheel_r", -0.210, 0.0, 0.0],
            ["wheel_l", 0.0, 0.210, 0.0],
            ["wheel_r2", 0.0, -0.210, 0.0],
        ],
        "mass_kg": 25.0,
    },
}


def convert_all(
    cache_dir: Path = DEFAULT_CACHE_DIR,
    out_dir: Optional[Path] = None,
    preview_dir: Optional[Path] = None,
    deflection_mm: float = 2.8,
    reuse_work: bool = False,
) -> Dict[str, Any]:
    cache_dir = Path(cache_dir).resolve()
    out_dir = Path(out_dir).resolve() if out_dir is not None else (cache_dir / "converted")
    out_dir.mkdir(parents=True, exist_ok=True)
    cad_python = cache_dir / "cad_venv" / "bin" / "python"
    work_root = out_dir / "_work"
    work_root.mkdir(parents=True, exist_ok=True)

    manifest: Dict[str, Any] = {
        "schema": "uprising.radar.converted_cad_robots.v1",
        "cache_dir": str(cache_dir),
        "out_dir": str(out_dir),
        "roles": {},
    }

    for role in ("1", "3", "4", "7"):
        role_dir = out_dir / f"role_{role}"
        role_dir.mkdir(parents=True, exist_ok=True)
        prov = dict(PROVENANCE[role])
        rmeta = ROLE_ROBOT_METADATA[role]

        if role in ("1", "7"):
            wdir = work_root / f"role_{role}"
            meta_file = wdir / "raw_extract_meta.json"
            if reuse_work and meta_file.is_file():
                print(f"[Convert] Reusing cached OCP extraction for role {role}: {wdir}", flush=True)
            else:
                if not cad_python.is_file():
                    raise FileNotFoundError(
                        f"Missing OCP cad_venv python at {cad_python} for STEP extraction"
                    )
                step_file = cache_dir / prov["source_file"]
                if not step_file.is_file():
                    raise FileNotFoundError(f"Missing STEP source file: {step_file}")
                subprocess.run(
                    [
                        str(cad_python),
                        str(Path(__file__).resolve()),
                        "--ocp-extract-only",
                        "--role",
                        role,
                        "--step-file",
                        str(step_file),
                        "--work-dir",
                        str(wdir),
                        "--deflection-mm",
                        str(deflection_mm),
                    ],
                    check=True,
                )
            raw_buckets = {}
            for p_stl in sorted(wdir.glob("raw_*.stl")):
                bname = p_stl.stem.removeprefix("raw_")
                raw_buckets[bname] = load_stl_triangles_any(p_stl)
        else:
            raw_buckets = _extract_dynamicx_buckets(cache_dir, role)

        # Shift upward if any bucket dips below Z=0.0 (e.g. SaltWave lower bracket -8mm below wheel rubber)
        raw_min_z = min(float(t.reshape(-1, 3)[:, 2].min()) for t in raw_buckets.values() if len(t) > 0)
        z_shift = -raw_min_z if raw_min_z < 0.0 else 0.0
        if z_shift > 0.0:
            for bname in list(raw_buckets.keys()):
                pts_b = raw_buckets[bname].reshape(-1, 3).copy()
                pts_b[:, 2] += z_shift
                raw_buckets[bname] = pts_b.reshape(-1, 3, 3)

        additions = _post_decimation_additions(role)
        orig_parts: List[np.ndarray] = list(raw_buckets.values()) + list(additions.values())
        lod0_budget, lod1_budget = ROLE_LOD_BUDGET[role]
        orig_raw_count = sum(int(len(v)) for v in raw_buckets.values())

        lod0_dict: Dict[str, np.ndarray] = {}
        lod1_dict: Dict[str, np.ndarray] = {}
        orig_counts: Dict[str, int] = {}

        all_bnames = sorted(set(raw_buckets.keys()) | set(additions.keys()))
        for bname in all_bnames:
            r_tris = raw_buckets.get(bname, np.zeros((0, 3, 3), dtype=np.float64))
            add_tris = additions.get(bname, np.zeros((0, 3, 3), dtype=np.float64))
            orig_counts[bname] = int(len(r_tris) + len(add_tris))
            if len(r_tris) > 0:
                frac = max(0.05, float(len(r_tris)) / max(1, orig_raw_count))
                t0_target = max(24, int(round(lod0_budget * frac)))
                t1_target = max(16, int(round(lod1_budget * frac)))
                bw = 1.0 if role == "7" else 0.0
                d0 = decimate_triangles(r_tris, t0_target, boundary_weight=bw)
                d1 = decimate_triangles(r_tris, t1_target, boundary_weight=bw)
            else:
                d0 = np.zeros((0, 3, 3), dtype=np.float64)
                d1 = np.zeros((0, 3, 3), dtype=np.float64)
            if len(add_tris) > 0:
                d0 = np.concatenate([d0, add_tris], axis=0) if len(d0) > 0 else add_tris
                d1 = np.concatenate([d1, add_tris], axis=0) if len(d1) > 0 else add_tris
            lod0_dict[bname] = d0
            lod1_dict[bname] = d1

        # Guarantee zero sub-floor protrusion after vertex clustering/decimation
        dec_min_z = min(
            min(float(t.reshape(-1, 3)[:, 2].min()) for t in d.values() if len(t) > 0)
            for d in (lod0_dict, lod1_dict)
        )
        extra_z = -dec_min_z if dec_min_z < 0.0 else 0.0
        if extra_z > 0.0:
            for d in (lod0_dict, lod1_dict):
                for bname in list(d.keys()):
                    pts_b = d[bname].reshape(-1, 3).copy()
                    pts_b[:, 2] += extra_z
                    d[bname] = pts_b.reshape(-1, 3, 3)

        orig_all = np.concatenate(orig_parts, axis=0)
        if extra_z > 0.0:
            pts_o = orig_all.reshape(-1, 3).copy()
            pts_o[:, 2] += extra_z
            orig_all = pts_o.reshape(-1, 3, 3)
        orig_count = int(len(orig_all))

        lod0_buckets: List[Tuple[str, np.ndarray]] = []
        lod1_buckets: List[Tuple[str, np.ndarray]] = []
        mesh_entries: Dict[str, Any] = {}
        for bname in all_bnames:
            d0 = lod0_dict[bname]
            d1 = lod1_dict[bname]
            p0 = role_dir / f"lod0_{bname}.stl"
            p1 = role_dir / f"lod1_{bname}.stl"
            write_binary_stl_triangles(p0, d0)
            write_binary_stl_triangles(p1, d1)
            lod0_buckets.append((bname, d0))
            lod1_buckets.append((bname, d1))
            mesh_entries[bname] = {
                "lod0_stl": str(p0),
                "lod1_stl": str(p1),
                "orig_triangles": orig_counts[bname],
                "lod0_triangles": int(len(d0)),
                "lod1_triangles": int(len(d1)),
            }

        lod0_all = np.concatenate([t for _, t in lod0_buckets], axis=0)
        lod1_all = np.concatenate([t for _, t in lod1_buckets], axis=0)
        pts0 = lod0_all.reshape(-1, 3)
        bmin = np.round(pts0.min(0), 4).tolist()
        bmax = np.round(pts0.max(0), 4).tolist()

        # Combine bumper half XY with actual armor mount anchors for exact swept radius
        bx_h, by_h = rmeta["bumper_half_xy"]
        eff_min = [round(min(bmin[0], -bx_h), 4), round(min(bmin[1], -by_h), 4), round(min(bmin[2], 0.0), 4)]
        eff_max = [round(max(bmax[0], bx_h), 4), round(max(bmax[1], by_h), 4), round(bmax[2], 4)]
        swept_r = round(math.hypot(max(abs(eff_min[0]), abs(eff_max[0])), max(abs(eff_min[1]), abs(eff_max[1]))), 4)
        req_headroom = round(eff_max[2] + 0.05, 4)

        iou0 = compute_multiview_silhouette_iou(orig_all, lod0_all, extent_m=0.68)
        iou1 = compute_multiview_silhouette_iou(orig_all, lod1_all, extent_m=0.68)

        # Verify S120-S130 compliance of the anchor mounts
        if str(REPO_ROOT / "sim" / "scripts") not in sys.path:
            sys.path.insert(0, str(REPO_ROOT / "sim" / "scripts"))
        import sim_armor_module as sam

        cfg = sam.ArmorModuleConfig()
        mounts = [
            sam.ArmorMountSpec(
                a["name"], a["cx"], a["cy"], a["cz"], a["yaw"], cfg.pitch_rad, 0.0, a["side"]
            )
            for a in rmeta["armor_mount_anchors"]
        ]
        s120_chk = sam.verify_armor_mounts_s120_s130(
            mounts, bumper_half_xy=(bx_h, by_h), config=cfg, role=role
        )
        if not s120_chk["passed"]:
            raise AssertionError(f"Role {role} armor mount S120-S130 check failed: {s120_chk}")

        if preview_dir is not None:
            render_robot_preview_grid(
                lod0_buckets,
                Path(preview_dir) / f"p3_cad_preview_role{role}_lod0.png",
                f"Role {role} LOD0 ({len(lod0_all)} tris)",
            )

        manifest["roles"][role] = {
            "provenance": prov,
            "orig_triangles": orig_count,
            "lod0_triangles": int(len(lod0_all)),
            "lod1_triangles": int(len(lod1_all)),
            "silhouette_iou_lod0": iou0,
            "silhouette_iou_lod1": iou1,
            "mesh_bbox_min_xyz": bmin,
            "mesh_bbox_max_xyz": bmax,
            "bbox_min_xyz": eff_min,
            "bbox_max_xyz": eff_max,
            "bumper_half_xy": rmeta["bumper_half_xy"],
            "wheel_contacts_local": rmeta["wheel_contacts_local"],
            "armor_mount_anchors": rmeta["armor_mount_anchors"],
            "swept_radius_m": swept_r,
            "required_headroom_m": req_headroom,
            "mass_kg": rmeta["mass_kg"],
            "s120_s130_check": {"passed": s120_chk["passed"], "lower_spread_m": s120_chk["s124_lower_edge_spread_m"]},
            "meshes": mesh_entries,
        }
        print(
            f"[Convert] Role {role}: orig={orig_count} -> LOD0={len(lod0_all)} (IoU={iou0['mean']}) "
            f"/ LOD1={len(lod1_all)} (IoU={iou1['mean']}), bbox={eff_min}..{eff_max}",
            flush=True,
        )

    man_path = out_dir / "manifest.json"
    man_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Convert cached RMUC STEP & URDF assets for Gazebo simulation")
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--preview-dir", type=Path, default=None)
    ap.add_argument("--deflection-mm", type=float, default=2.8)
    ap.add_argument("--reuse-work", action="store_true", help="Reuse cached _work/role_{1,7}/raw_*.stl instead of re-running OCP STEP extraction")
    # Internal subprocess mode for cad_venv STEP extraction
    ap.add_argument("--ocp-extract-only", action="store_true")
    ap.add_argument("--role", default="1")
    ap.add_argument("--step-file", type=Path, default=None)
    ap.add_argument("--work-dir", type=Path, default=None)
    args = ap.parse_args(argv)

    if args.ocp_extract_only:
        assert args.step_file is not None and args.work_dir is not None
        _ocp_extract_step(args.role, args.step_file, args.work_dir, deflection_mm=args.deflection_mm)
        return 0

    convert_all(
        cache_dir=args.cache_dir,
        out_dir=args.out_dir,
        preview_dir=args.preview_dir,
        deflection_mm=args.deflection_mm,
        reuse_work=args.reuse_work,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
