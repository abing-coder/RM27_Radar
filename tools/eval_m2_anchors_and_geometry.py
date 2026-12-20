"""Controlled offline sensitivity diagnostic of synthetic anchors (A0..A3) and geometry models (G0..G2).

WARNING (R3): The synthetic car box uses foot_y - q*h and foot_y + (1-q)*h, so the anchor winner
flips when q changes (0.85 -> A2, 0.92 -> A0, 1.00 -> A1). Do NOT use this synthetic script to
select production anchors; use real-detection benchmarks (sim/scripts/eval_r3_real_det_geometry.py)
and independent field vehicle-center GT instead.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

from projection_anchor import AnchorConfig, select_projection_anchor


def _make_camera(side: str = "B", w: int = 1600, h: int = 1000, hfov: float = 1.24):
    yaw = math.pi if side == "B" else 0.0
    pos = np.array([14.8 if side == "B" else -14.8, 0.0, 4.3], dtype=np.float64)
    pitch = 0.38
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    r_wc = np.array([[cy * cp, -sy, cy * sp], [sy * cp, cy, sy * sp], [-sp, 0.0, cp]], dtype=np.float64)
    r_opt_cam = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]], dtype=np.float64)
    r_ow = r_opt_cam @ r_wc.T
    t_ow = -r_ow @ pos
    fx = (w / 2.0) / math.tan(hfov / 2.0)
    fy = fx
    K = np.array([[fx, 0.0, w / 2.0], [0.0, fy, h / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return pos, r_ow, t_ow, K


def _project_world(pos, r_ow, t_ow, K, pt_m):
    pc = r_ow @ np.asarray(pt_m, dtype=np.float64) + t_ow
    if pc[2] <= 1e-6:
        return None
    u = K[0, 0] * pc[0] / pc[2] + K[0, 2]
    v = K[1, 1] * pc[1] / pc[2] + K[1, 2]
    return np.array([u, v], dtype=np.float64)


def _ray_world_dir(r_ow, K, px):
    dc = np.array([(px[0] - K[0, 2]) / K[0, 0], (px[1] - K[1, 2]) / K[1, 1], 1.0], dtype=np.float64)
    dw = r_ow.T @ dc
    return dw / np.linalg.norm(dw)


def _world_to_ref_cm(wx: float, wy: float) -> np.ndarray:
    return np.array([(wx + 14.0) * 100.0, (wy + 7.5) * 100.0], dtype=np.float64)


def _stats(errs: list[float], invalid: int, total: int, elapsed_ms: float) -> dict[str, Any]:
    if not errs:
        return {
            "count": 0,
            "invalid": invalid,
            "invalid_rate": (invalid / total) if total else None,
            "mean_cm": None,
            "median_cm": None,
            "p95_cm": None,
            "max_cm": None,
            "ge_160cm": 0,
            "query_us": (elapsed_ms * 1000.0 / total) if total else None,
        }
    arr = np.asarray(errs, dtype=np.float64)
    return {
        "count": int(arr.size),
        "invalid": int(invalid),
        "invalid_rate": float(invalid / total) if total else None,
        "mean_cm": float(np.mean(arr)),
        "median_cm": float(np.median(arr)),
        "p95_cm": float(np.percentile(arr, 95)),
        "max_cm": float(np.max(arr)),
        "ge_160cm": int(np.sum(arr >= 160.0)),
        "query_us": float(elapsed_ms * 1000.0 / total) if total else None,
    }


def _surface_height_m(wx: float, wy: float) -> tuple[float, str]:
    # Synthetic RMUC-2027-like terrain zones: flat ground (0.0), elevated deck (0.30), ramp slope (0.0->0.30).
    if -2.0 <= wx <= 2.0 and -2.5 <= wy <= 2.5:
        return 0.30, "elevated"
    if -4.0 <= wx < -2.0 and -1.5 <= wy <= 1.5:
        return 0.30 * (wx + 4.0) / 2.0, "slope"
    if 2.0 < wx <= 4.0 and -1.5 <= wy <= 1.5:
        return 0.30 * (4.0 - wx) / 2.0, "slope"
    return 0.0, "ground"


def _intersect_g2_surface(pos, dw):
    # Analytical piecewise ray intersection (march + bisection on terrain heightfield).
    ts = np.linspace(1.0, 40.0, 200)
    prev_t = None
    prev_d = None
    for t in ts:
        p = pos + dw * t
        hz, _ = _surface_height_m(float(p[0]), float(p[1]))
        d = float(p[2] - hz)
        if d <= 0.0 and prev_t is not None and prev_d is not None and prev_d > 0.0:
            lo, hi = float(prev_t), float(t)
            for _ in range(18):
                mid = 0.5 * (lo + hi)
                pm = pos + dw * mid
                hm, _ = _surface_height_m(float(pm[0]), float(pm[1]))
                if pm[2] - hm > 0.0:
                    lo = mid
                else:
                    hi = mid
            hit = pos + dw * (0.5 * (lo + hi))
            if -14.0 <= hit[0] <= 14.0 and -7.5 <= hit[1] <= 7.5:
                return _world_to_ref_cm(float(hit[0]), float(hit[1]))
            return None
        prev_t, prev_d = t, d
    return None


def _fit_plane_homography(pos, r_ow, t_ow, K, z_m: float):
    w_pts = [(-10, -5), (10, -5), (10, 5), (-10, 5), (-4, 0), (4, 0), (0, -3), (0, 3)]
    img, ref = [], []
    for wx, wy in w_pts:
        px = _project_world(pos, r_ow, t_ow, K, (wx, wy, z_m))
        if px is not None:
            img.append(px)
            ref.append(_world_to_ref_cm(wx, wy))
    H, _ = cv2.findHomography(np.asarray(img, np.float64), np.asarray(ref, np.float64), method=0)
    return H


def _fit_slope_homography(pos, r_ow, t_ow, K, side_sign: float):
    xs = [side_sign * 2.1, side_sign * 3.0, side_sign * 3.9]
    ys = [-1.2, 0.0, 1.2]
    img, ref = [], []
    for wx in xs:
        for wy in ys:
            hz, _ = _surface_height_m(wx, wy)
            px = _project_world(pos, r_ow, t_ow, K, (wx, wy, hz))
            if px is not None:
                img.append(px)
                ref.append(_world_to_ref_cm(wx, wy))
    H, _ = cv2.findHomography(np.asarray(img, np.float64), np.asarray(ref, np.float64), method=0)
    return H


def _apply_h(H, px):
    v = H @ np.array([px[0], px[1], 1.0], dtype=np.float64)
    if abs(v[2]) < 1e-9:
        return None
    out = v[:2] / v[2]
    if not (0.0 <= out[0] <= 2800.0 and 0.0 <= out[1] <= 1500.0):
        return None
    return out


def run_comparison(*, box_foot_ratio_q: float = 0.92) -> dict[str, Any]:
    if not (0.5 < box_foot_ratio_q <= 1.05):
        raise ValueError(f"box_foot_ratio_q out of range: {box_foot_ratio_q}")
    pos, r_ow, t_ow, K = _make_camera("B")
    H_g = _fit_plane_homography(pos, r_ow, t_ow, K, 0.0)
    H_e = _fit_plane_homography(pos, r_ow, t_ow, K, 0.30)
    H_slope_neg = _fit_slope_homography(pos, r_ow, t_ow, K, -1.0)
    H_slope_pos = _fit_slope_homography(pos, r_ow, t_ow, K, 1.0)

    # Independent holdout control points across ground, elevated, slope, near, far, edge.
    samples = []
    for wx in (-12.5, -9.0, -5.5, -3.5, -2.5, -1.0, 0.0, 1.0, 2.5, 3.5, 6.0, 9.5):
        for wy in (-6.5, -2.0, 0.0, 2.0, 6.5):
            hz, zone = _surface_height_m(wx, wy)
            # Car center footprint projected to image + synthetic chassis/armor box.
            foot = _project_world(pos, r_ow, t_ow, K, (wx, wy, hz))
            top = _project_world(pos, r_ow, t_ow, K, (wx, wy, hz + 0.50))
            armor_c = _project_world(pos, r_ow, t_ow, K, (wx + 0.22, wy, hz + 0.16))
            if foot is None or top is None or armor_c is None:
                continue
            if not (10 <= foot[0] <= 1590 and 10 <= foot[1] <= 990):
                continue
            car_h = max(14.0, abs(foot[1] - top[1]) * 1.08)
            car_w = car_h * 1.15
            car_box = (float(foot[0] - 0.5 * car_w), float(foot[1] - box_foot_ratio_q * car_h),
                       float(foot[0] + 0.5 * car_w), float(foot[1] + (1.0 - box_foot_ratio_q) * car_h))
            ah = max(6.0, car_h * 0.22)
            aw = ah * 1.6
            armor_box = (float(armor_c[0] - 0.5 * aw), float(armor_c[1] - 0.5 * ah),
                         float(armor_c[0] + 0.5 * aw), float(armor_c[1] + 0.5 * ah))
            dist_m = float(np.linalg.norm(np.array([wx, wy, hz]) - pos))
            is_edge = abs(wx) >= 11.0 or abs(wy) >= 6.0
            samples.append({
                "wx": wx, "wy": wy, "hz": hz, "zone": zone,
                "dist_band": "near" if dist_m < 15.0 else "far",
                "is_edge": is_edge,
                "gt_cm": _world_to_ref_cm(wx, wy),
                "foot_px": foot,
                "car_box": car_box,
                "armor_box": armor_box,
            })

    # Geometry comparison (G0/G1/G2) on identical foot pixels.
    geom_out: dict[str, Any] = {}
    for gname in ("G0_dual_homography", "G1_local_slope_planes", "G2_ray_surface"):
        errs_all, errs_by_zone, errs_by_band = [], {}, {}
        invalid = 0
        t0 = time.perf_counter()
        for s in samples:
            px = s["foot_px"]
            pred = None
            if gname == "G0_dual_homography":
                g0 = _apply_h(H_g, px)
                if g0 is not None:
                    gx_m, gy_m = g0[0] / 100.0 - 14.0, g0[1] / 100.0 - 7.5
                    pred = _apply_h(H_e, px) if (-2.0 <= gx_m <= 2.0 and -2.5 <= gy_m <= 2.5) else g0
            elif gname == "G1_local_slope_planes":
                g0 = _apply_h(H_g, px)
                if g0 is not None:
                    gx_m, gy_m = g0[0] / 100.0 - 14.0, g0[1] / 100.0 - 7.5
                    if -2.0 <= gx_m <= 2.0 and -2.5 <= gy_m <= 2.5:
                        pred = _apply_h(H_e, px)
                    elif -4.0 <= gx_m < -2.0 and -1.5 <= gy_m <= 1.5:
                        pred = _apply_h(H_slope_neg, px)
                    elif 2.0 < gx_m <= 4.0 and -1.5 <= gy_m <= 1.5:
                        pred = _apply_h(H_slope_pos, px)
                    else:
                        pred = g0
            else:
                dw = _ray_world_dir(r_ow, K, px)
                pred = _intersect_g2_surface(pos, dw)
            if pred is None:
                invalid += 1
                continue
            e = float(np.linalg.norm(pred - s["gt_cm"]))
            errs_all.append(e)
            errs_by_zone.setdefault(s["zone"], []).append(e)
            errs_by_band.setdefault(s["dist_band"], []).append(e)
            if s["is_edge"]:
                errs_by_band.setdefault("edge", []).append(e)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        geom_out[gname] = {
            "overall": _stats(errs_all, invalid, len(samples), dt_ms),
            "by_zone": {k: _stats(v, 0, len(v), 0.0) for k, v in sorted(errs_by_zone.items())},
            "by_band": {k: _stats(v, 0, len(v), 0.0) for k, v in sorted(errs_by_band.items())},
        }

    # Anchor comparison (A0/A1/A2/A3) with fixed G0 projector and fixed detections.
    anchor_cfgs = {
        "A0_car_bottom_092": AnchorConfig(point_source="car_bottom", car_x_ratio=0.5, car_y_ratio=0.92),
        "A1_car_bottom_100": AnchorConfig(point_source="car_bottom", car_x_ratio=0.5, car_y_ratio=1.00),
        "A2_armor_bottom_150": AnchorConfig(point_source="armor_bottom", armor_x_ratio=0.5, armor_y_ratio=1.50),
        "A3_joint_armor_car": AnchorConfig(point_source="joint_armor_car", car_y_ratio=0.92, armor_y_ratio=1.50),
    }
    anchor_out: dict[str, Any] = {}
    for aname, acfg in anchor_cfgs.items():
        errs_all, fallbacks, invalid = [], 0, 0
        t0 = time.perf_counter()
        for s in samples:
            sel = select_projection_anchor(s["car_box"], s["armor_box"], acfg, 1600, 1000)
            if sel.used_fallback:
                fallbacks += 1
            px = np.asarray(sel.px, dtype=np.float64)
            g0 = _apply_h(H_g, px)
            pred = None
            if g0 is not None:
                gx_m, gy_m = g0[0] / 100.0 - 14.0, g0[1] / 100.0 - 7.5
                pred = _apply_h(H_e, px) if (-2.0 <= gx_m <= 2.0 and -2.5 <= gy_m <= 2.5) else g0
            if pred is None:
                invalid += 1
                continue
            errs_all.append(float(np.linalg.norm(pred - s["gt_cm"])))
        dt_ms = (time.perf_counter() - t0) * 1000.0
        anchor_out[aname] = {
            "metrics": _stats(errs_all, invalid, len(samples), dt_ms),
            "fallbacks": fallbacks,
        }

    return {
        "schema": "rm27.m2_anchor_geometry_comparison.v1",
        "data_source": "synthetic_analytical_control_points",
        "box_foot_ratio_q": float(box_foot_ratio_q),
        "sensitivity_only_warning": "Synthetic box generation directly encodes q; NOT valid for anchor selection.",
        "note": "Real 2027 field calibration and independent live GT are absent; synthetic terrain isolates single factors only.",
        "sample_count": len(samples),
        "anchors_on_G0": anchor_out,
        "geometry_on_ideal_foot_px": geom_out,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True, help="Output JSON path")
    ap.add_argument("--box-foot-ratio-q", type=float, default=0.92, help="Sensitivity sweep ratio q for synthetic box")
    args = ap.parse_args()
    result = run_comparison(box_foot_ratio_q=args.box_foot_ratio_q)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} ({result['sample_count']} samples)")
    for k, v in result["anchors_on_G0"].items():
        m = v["metrics"]
        print(f"  {k}: mean={m['mean_cm']:.2f}cm p95={m['p95_cm']:.2f}cm inv={m['invalid']} fb={v['fallbacks']}")
    for k, v in result["geometry_on_ideal_foot_px"].items():
        m = v["overall"]
        print(f"  {k}: mean={m['mean_cm']:.2f}cm p95={m['p95_cm']:.2f}cm inv={m['invalid']} q={m['query_us']:.1f}us")


if __name__ == "__main__":
    main()
