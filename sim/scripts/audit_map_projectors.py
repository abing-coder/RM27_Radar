#!/usr/bin/env python3
"""Full-grid & landmark RMUC 2027 map + projector (G0/G1/G2) audit across camera profiles.

Must be run with an environment that provides open3d + cv2 + numpy
(e.g. ~/miniconda3/envs/radar/bin/python). Does not modify docs/review/rm27_map_check.py
or any checked-in calibration files.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "sim" / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "docs" / "review"))

import audit_field_terrain as aft  # noqa: E402
import eval_e2_projection as e2  # noqa: E402
import rm27_map_check  # noqa: E402
import sim_camera_profiles as scp  # noqa: E402


def _eval_points(
    proj: Any,
    pts: np.ndarray,
    layers: np.ndarray,
    uvs: np.ndarray,
    side: str,
    *,
    is_g0: bool = False,
) -> Dict[str, Any]:
    ref_gt = (pts[:, :2] + np.array([14.0, 7.5], dtype=np.float64)) * 100.0
    errs_all: List[float] = []
    errs_by_layer: Dict[int, List[float]] = {0: [], 1: []}
    wrong_layer_g0: Dict[int, int] = {0: 0, 1: 0}
    clamped_g0: Dict[int, int] = {0: 0, 1: 0}
    invalid_by_layer: Dict[int, int] = {0: 0, 1: 0}
    ge160_by_layer: Dict[int, int] = {0: 0, 1: 0}

    t0 = time.perf_counter()
    for idx in range(len(pts)):
        u, v = float(uvs[idx, 0]), float(uvs[idx, 1])
        lv = int(layers[idx])
        res = proj.project(u, v)
        if not res.ok or res.referee_xy_cm is None:
            invalid_by_layer[lv] += 1
            continue
        rx, ry = res.referee_xy_cm
        err = float(math.hypot(rx - float(ref_gt[idx, 0]), ry - float(ref_gt[idx, 1])))
        errs_all.append(err)
        errs_by_layer[lv].append(err)
        if err >= 160.0:
            ge160_by_layer[lv] += 1
        if is_g0:
            if res.clamped:
                clamped_g0[lv] += 1
            pred_lv = 1 if res.surface_type == "elevated" else 0
            if pred_lv != lv:
                wrong_layer_g0[lv] += 1
    dt_ms = (time.perf_counter() - t0) * 1000.0

    def _stats(vals: List[float]) -> Dict[str, Any]:
        if not vals:
            return {"count": 0, "mean_cm": None, "p50_cm": None, "p95_cm": None, "max_cm": None}
        a = np.asarray(vals, dtype=np.float64)
        return {
            "count": int(len(vals)),
            "mean_cm": round(float(a.mean()), 3),
            "p50_cm": round(float(np.percentile(a, 50)), 2),
            "p95_cm": round(float(np.percentile(a, 95)), 2),
            "max_cm": round(float(a.max()), 2),
        }

    return {
        "n_visible": int(len(pts)),
        "query_total_ms": round(dt_ms, 2),
        "per_point_us": round((dt_ms * 1000.0) / max(1, len(pts)), 2),
        "overall": _stats(errs_all),
        "cad_0": {
            **_stats(errs_by_layer[0]),
            "invalid": invalid_by_layer[0],
            "ge_160": ge160_by_layer[0],
            **({"other_layer": wrong_layer_g0[0], "clamped": clamped_g0[0]} if is_g0 else {}),
        },
        "cad_8": {
            **_stats(errs_by_layer[1]),
            "invalid": invalid_by_layer[1],
            "ge_160": ge160_by_layer[1],
            **({"other_layer": wrong_layer_g0[1], "clamped": clamped_g0[1]} if is_g0 else {}),
        },
    }


def _landmark_checks(
    audit: aft.FieldCollisionAudit,
    cam: e2.PinholeCameraModel,
    g0: e2.Homography2LayerProjector,
    g1: e2.LocalTerrainPlanesProjector,
    g2: e2.RayMeshOpen3DProjector,
) -> Dict[str, Any]:
    """Check representative RMUC 2027 landmarks: bases, outposts, highland edges, ramps, borders."""
    landmarks = [
        ("red_base_lane", (-10.8, 0.0)),
        ("blue_base_lane", (10.8, 0.0)),
        ("red_outpost_adj", (-3.8, -4.5)),
        ("blue_outpost_adj", (3.8, 4.5)),
        ("highland_edge_nw", (-2.6, 3.8)),
        ("highland_edge_se", (2.6, -3.8)),
        ("ramp_west_n", (-4.5, 2.2)),
        ("ramp_east_s", (4.5, -2.2)),
        ("border_south_mid", (0.0, -7.2)),
        ("border_north_mid", (0.0, 7.2)),
    ]
    rows: List[Dict[str, Any]] = []
    for name, (wx, wy) in landmarks:
        hits = [h for h in audit.vertical_hits(wx, wy, min_abs_nz=0.7) if h["normal_z"] > 0 and h["z_m"] < 0.6]
        if not hits:
            rows.append({"name": name, "world_xy": [wx, wy], "status": "no_surface"})
            continue
        wz = float(hits[0]["z_m"])
        surf = str(hits[0]["surface"])
        uv = cam.project_world(wx, wy, wz)
        if uv is None:
            rows.append({"name": name, "world_xy": [wx, wy], "wz_m": round(wz, 4), "surface": surf, "status": "outside_fov"})
            continue
        gt_rx, gt_ry = e2.world_xy_to_referee_cm(wx, wy)
        res_map: Dict[str, Any] = {}
        for key, pr in (("G0", g0), ("G1", g1), ("G2", g2)):
            out = pr.project(uv[0], uv[1])
            if not out.ok or out.referee_xy_cm is None:
                res_map[key] = {"ok": False, "reason": out.invalid_reason}
            else:
                err = math.hypot(out.referee_xy_cm[0] - gt_rx, out.referee_xy_cm[1] - gt_ry)
                res_map[key] = {"ok": True, "err_cm": round(err, 2), "surface": out.surface_type}
        rows.append({
            "name": name,
            "world_xy": [wx, wy],
            "wz_m": round(wz, 4),
            "surface": surf,
            "uv": [round(uv[0], 1), round(uv[1], 1)],
            "projectors": res_map,
        })
    return {"landmarks": rows}


def run_audit(profiles: Sequence[str] = ("rm27_s98_hd_offset", "rm27_s98_hd")) -> Dict[str, Any]:
    scene, points, layers = rm27_map_check.field_grid()
    mask_img = cv2.imread(str(rm27_map_check.MAP / "map_mask27.png"))
    audit = aft.FieldCollisionAudit()
    g2_bundle = e2.RayMeshOpen3DProjector.build_scene_from_audit(audit)

    out: Dict[str, Any] = {
        "schema": "uprising.radar.map_projector_audit.v1",
        "grid_points": 42000,
        "crown_points": int(len(points)),
        "g2_mesh_stats": g2_bundle[2],
        "profiles": {},
    }

    for pname in profiles:
        prof = scp.get_camera_profile(pname)
        p_report: Dict[str, Any] = {
            "source_status": prof.source_status,
            "notes": prof.notes,
            "has_pedestal": prof.has_pedestal,
            "sides": {},
        }
        for side_u, side_key in (("B", "blue"), ("R", "red")):
            cam = e2.PinholeCameraModel.from_profile(pname, side_u)
            h_g = scp.compute_homography_for_profile(prof, side_u, z_plane=0.0)
            h_e = scp.compute_homography_for_profile(prof, side_u, z_plane=0.30)
            h_pair = np.stack([h_g, h_e], axis=0)

            direction = points - cam.origin_world
            optical = direction @ cam.R_ow.T
            uvw = optical @ cam.K.T
            uv = uvw[:, :2] / uvw[:, 2:]
            inside = (optical[:, 2] > 0) & ((uv >= 0) & (uv < [cam.width, cam.height])).all(axis=1)
            t = rm27_map_check.cast(scene, cam.origin_world, direction)["t_hit"].numpy()
            visible = inside & (np.abs(t - 1.0) * np.linalg.norm(direction, axis=1) <= 0.01)

            # Check pedestal/railing occlusion on visible arena points when has_pedestal=True
            ped_boxes = scp.pedestal_occlusion_boxes(side_key, prof)
            vis_idxs = np.flatnonzero(visible)
            pedestal_blocked = 0
            if ped_boxes:
                kept = []
                for vi in vis_idxs:
                    pt_w = points[vi]
                    vec = pt_w - cam.origin_world
                    dist = float(np.linalg.norm(vec))
                    d_unit = vec / dist
                    blocked = False
                    for b in ped_boxes:
                        if b["kind"] in ("railing", "pedestal", "perimeter_wall"):
                            if scp.ray_intersects_aabb(cam.origin_world, d_unit, b["bounds"], dist - 1e-3) is not None:
                                blocked = True
                                break
                    if blocked:
                        pedestal_blocked += 1
                    else:
                        kept.append(vi)
                vis_idxs = np.asarray(kept, dtype=np.int64)

            vis_pts = points[vis_idxs]
            vis_layers = layers[vis_idxs]
            vis_uv = uv[vis_idxs]

            g0 = e2.Homography2LayerProjector(side_u, h_pair=h_pair, mask_img=mask_img)
            g1 = e2.LocalTerrainPlanesProjector(cam, audit=audit, mask_img=mask_img)
            g2 = e2.RayMeshOpen3DProjector(cam, g2_bundle)

            p_report["sides"][side_u] = {
                "pose": list(prof.poses[side_key]),
                "inside_image": int(inside.sum()),
                "visible_unoccluded": int(len(vis_pts)),
                "pedestal_blocked_visible_points": int(pedestal_blocked),
                "pedestal_occlusion": scp.pedestal_occlusion_metrics(side_u, prof),
                "G0_homography_2layer": _eval_points(g0, vis_pts, vis_layers, vis_uv, side_u, is_g0=True),
                "G1_local_planes": _eval_points(g1, vis_pts, vis_layers, vis_uv, side_u, is_g0=False),
                "G2_open3d_raycast": _eval_points(g2, vis_pts, vis_layers, vis_uv, side_u, is_g0=False),
                **_landmark_checks(audit, cam, g0, g1, g2),
            }
        out["profiles"][pname] = p_report
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Audit RMUC 2027 map & G0/G1/G2 projectors across camera profiles")
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args()

    report = run_audit()
    txt = json.dumps(report, indent=2, ensure_ascii=False)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(txt + "\n", encoding="utf-8")
    print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
