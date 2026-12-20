"""R3 simulation-only real-detection geometry benchmark (sim/gazebo only).

Evaluates A0 (SHARK 0.92), A1 (1.00), A2 (PnX 1.50), A3 (joint pixel-weighted blend — NOT
calibrated 3D vehicle-center recovery), and fixed-identity G0 (dual homography) vs G1 (local
support planes) vs G2 (ENTERPRIZE-style 3D camera ray vs 81-mesh CAD terrain) on REAL OpenVINO
detections paired with independent same-frame 3D vehicle-center GT (5-tuple join).

Requires open3d + cv2 + numpy (e.g. ~/miniconda3/envs/radar/bin/python).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any, Sequence

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "sim" / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "python"))

import audit_field_terrain as aft  # noqa: E402
import eval_e2_projection as e2  # noqa: E402
from projection_anchor import AnchorConfig, select_projection_anchor  # noqa: E402


def _err_summary(vals: list[float], invalid: int = 0, total: int | None = None) -> dict[str, Any]:
    denom = total if total is not None else (len(vals) + invalid)
    if not vals:
        return {
            "count": 0, "invalid": invalid, "total": denom,
            "mean_cm": None, "median_cm": None, "p95_cm": None, "max_cm": None, "ge_160cm": 0,
        }
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "count": int(arr.size),
        "invalid": int(invalid),
        "total": int(denom),
        "mean_cm": float(np.mean(arr)),
        "median_cm": float(np.median(arr)),
        "p95_cm": float(np.percentile(arr, 95)),
        "max_cm": float(np.max(arr)),
        "ge_160cm": int(np.sum(arr >= 160.0)),
    }


def _load_cam_from_profile_json(prof_path: Path, side: str) -> e2.PinholeCameraModel:
    data = json.loads(prof_path.read_text(encoding="utf-8"))
    side_u = "B" if side.upper().startswith("B") else "R"
    key = "blue" if side_u == "B" else "red"
    w = int(data["width"])
    h = int(data["height"])
    hfov = float(data["hfov"])
    pose = data["poses"][key]
    cam_x, cam_y, cam_z, roll, pitch, yaw = [float(x) for x in pose]
    fx = (w / 2.0) / math.tan(hfov / 2.0)
    K = np.array([[fx, 0.0, w / 2.0], [0.0, fx, h / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    r_wc = aft.rpy_to_matrix(roll, pitch, yaw)
    r_opt_cam = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]], dtype=np.float64)
    r_ow = r_opt_cam @ r_wc.T
    t_ow = -r_ow @ np.array([cam_x, cam_y, cam_z], dtype=np.float64)
    dc = np.array(data.get("dist_coeffs", [0.0] * 5), dtype=np.float64)
    return e2.PinholeCameraModel(side=side_u, width=w, height=h, K=K, R_ow=r_ow, t_ow=t_ow, dist_coeffs=dc)


def _collect_real_samples(run_dir: Path, side: str) -> tuple[list[dict[str, Any]], e2.PinholeCameraModel, Path]:
    diag_path = run_dir / "diag" / "diag_frames.jsonl"
    eval_path = run_dir / "eval.jsonl"
    prof_path = run_dir / "run" / "worlds" / "camera_profile.json"
    side_u = "B" if side.upper().startswith("B") else "R"
    calib_path = run_dir / "run" / "worlds" / (f"arrays_sim_{'blue' if side_u == 'B' else 'red'}.npy")
    cam = _load_cam_from_profile_json(prof_path, side_u)
    eval_idx = e2.index_eval_rows_5tuple(eval_path)

    samples: list[dict[str, Any]] = []
    for line in diag_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        dr = json.loads(line)
        key = e2.frame_join_key_5tuple(dr)
        er = eval_idx.get(key)
        if er is None:
            continue
        robots = er.get("robots") or {}
        for tr in dr.get("tracks") or []:
            if not tr.get("observed"):
                continue
            name = tr.get("final_target") or ""
            rob = robots.get(name)
            if not rob or rob.get("gt_status") != "ok" or rob.get("gt_xy") is None:
                continue
            car_box = tr.get("car_box")
            if not isinstance(car_box, list) or len(car_box) != 4:
                continue
            armors = tr.get("armors") or []
            armor_box = None
            if armors:
                best_a = max(armors, key=lambda a: float(a.get("confidence", 0.0)))
                ab = best_a.get("box")
                if isinstance(ab, list) and len(ab) == 4:
                    armor_box = tuple(float(v) for v in ab)
            gt_x_cm, gt_y_cm = float(rob["gt_xy"][0]), float(rob["gt_xy"][1])
            wx, wy = e2.referee_cm_to_world_xy(gt_x_cm, gt_y_cm)
            dist_m = float(math.hypot(wx - cam.origin_world[0], wy - cam.origin_world[1]))
            ah = (armor_box[3] - armor_box[1]) if armor_box is not None else None
            samples.append({
                "run": run_dir.name,
                "side": side_u,
                "role": name,
                "is_enemy": (name[0] != side_u),
                "gt_xy_cm": (gt_x_cm, gt_y_cm),
                "car_box": tuple(float(v) for v in car_box),
                "armor_box": armor_box,
                "armor_h_px": ah,
                "dist_m": dist_m,
            })
    return samples, cam, calib_path


def _project_point(proj: Any, px: tuple[float, float]) -> tuple[bool, tuple[float, float] | None, str]:
    res = proj.project(float(px[0]), float(px[1]))
    if res.ok and res.referee_xy_cm is not None:
        return True, (float(res.referee_xy_cm[0]), float(res.referee_xy_cm[1])), ""
    return False, None, (res.invalid_reason or "invalid")


def evaluate_runs(run_specs: Sequence[tuple[Path, str]], out_json: Path) -> dict[str, Any]:
    mask_path = REPO_ROOT / "assets" / "maps" / "2027" / "map_mask27.png"
    mask_img = cv2.imread(str(mask_path), cv2.IMREAD_COLOR)
    anchor_cfgs = {
        "A0_car_bottom_092": AnchorConfig(point_source="car_bottom", car_x_ratio=0.5, car_y_ratio=0.92),
        "A1_car_bottom_100": AnchorConfig(point_source="car_bottom", car_x_ratio=0.5, car_y_ratio=1.00),
        "A2_armor_bottom_150": AnchorConfig(point_source="armor_bottom", armor_x_ratio=0.5, armor_y_ratio=1.50),
        "A3_joint_armor_car": AnchorConfig(point_source="joint_armor_car", car_y_ratio=0.92, armor_y_ratio=1.50),
    }

    # Build real CAD terrain meshes once for G1/G2.
    audit = aft.FieldCollisionAudit(aft.OFFICIAL_MODEL_DIR, aft.BLUE_WORLD_PATH)
    scene_bundle = e2.RayMeshOpen3DProjector.build_scene_from_audit(audit)
    per_run_records: list[dict[str, Any]] = []
    all_samples: list[dict[str, Any]] = []

    for run_dir, side in run_specs:
        samples, cam, calib_path = _collect_real_samples(run_dir, side)
        if not samples:
            continue
        h_pair = np.load(calib_path)
        g0 = e2.Homography2LayerProjector(side=cam.side, h_pair=h_pair, mask_img=mask_img)
        g1 = e2.LocalTerrainPlanesProjector(cam=cam, audit=audit, mask_img=mask_img)
        g2 = e2.RayMeshOpen3DProjector(cam=cam, scene_bundle=scene_bundle)
        geom_map = {"G0": g0, "G1": g1, "G2": g2}

        for s in samples:
            rec: dict[str, Any] = {
                "meta": {k: s[k] for k in ("run", "side", "role", "is_enemy", "dist_m", "armor_h_px")},
                "anchors_G0": {},
                "geom_A0": {},
            }
            for aname, acfg in anchor_cfgs.items():
                sel = select_projection_anchor(s["car_box"], s["armor_box"], acfg, cam.width, cam.height)
                ok, xy, rr = _project_point(g0, sel.px)
                err = math.hypot(xy[0] - s["gt_xy_cm"][0], xy[1] - s["gt_xy_cm"][1]) if ok and xy else None
                rec["anchors_G0"][aname] = {"valid": ok, "err_cm": err, "fallback": sel.used_fallback, "fallback_reason": sel.fallback_reason, "reject_reason": rr}
            sel0 = select_projection_anchor(s["car_box"], s["armor_box"], anchor_cfgs["A0_car_bottom_092"], cam.width, cam.height)
            for gname, gp in geom_map.items():
                ok, xy, rr = _project_point(gp, sel0.px)
                err = math.hypot(xy[0] - s["gt_xy_cm"][0], xy[1] - s["gt_xy_cm"][1]) if ok and xy else None
                rec["geom_A0"][gname] = {"valid": ok, "err_cm": err, "reject_reason": rr}
            per_run_records.append(rec)
        all_samples.extend(samples)

    # Summarize all samples, common valid intersection, fallback subsets, and breakdowns.
    def summarize_group(group_key: str, names: list[str]) -> dict[str, Any]:
        all_res: dict[str, Any] = {}
        fb_res: dict[str, Any] = {}
        for nm in names:
            vals = [r[group_key][nm]["err_cm"] for r in per_run_records if r[group_key][nm]["valid"]]
            inv = sum(1 for r in per_run_records if not r[group_key][nm]["valid"])
            all_res[nm] = _err_summary(vals, inv, len(per_run_records))
            if group_key == "anchors_G0":
                fb_vals = [r[group_key][nm]["err_cm"] for r in per_run_records if r[group_key][nm]["valid"] and r[group_key][nm]["fallback"]]
                fb_res[nm] = _err_summary(fb_vals, 0, len(fb_vals))
        common_recs = [r for r in per_run_records if all(r[group_key][nm]["valid"] for nm in names)]
        common_res = {nm: _err_summary([r[group_key][nm]["err_cm"] for r in common_recs], 0, len(common_recs)) for nm in names}
        rejects = {
            nm: {} for nm in names
        }
        for r in per_run_records:
            for nm in names:
                if not r[group_key][nm]["valid"]:
                    rr = r[group_key][nm]["reject_reason"] or "invalid"
                    rejects[nm][rr] = rejects[nm].get(rr, 0) + 1
        return {
            "all_samples": all_res,
            "common_valid_count": len(common_recs),
            "common_valid": common_res,
            "fallback_subsets": fb_res if group_key == "anchors_G0" else {},
            "reject_reasons": rejects,
        }

    # Distance & armor-height breakdown for A0/A2/G0/G2
    by_dist: dict[str, Any] = {}
    for band, cond in (("near_lt15m", lambda m: m["dist_m"] < 15.0), ("far_ge15m", lambda m: m["dist_m"] >= 15.0)):
        sub = [r for r in per_run_records if cond(r["meta"])]
        by_dist[band] = {
            "count": len(sub),
            "A0_G0": _err_summary([r["anchors_G0"]["A0_car_bottom_092"]["err_cm"] for r in sub if r["anchors_G0"]["A0_car_bottom_092"]["valid"]]),
            "A2_G0": _err_summary([r["anchors_G0"]["A2_armor_bottom_150"]["err_cm"] for r in sub if r["anchors_G0"]["A2_armor_bottom_150"]["valid"]]),
            "A0_G2": _err_summary([r["geom_A0"]["G2"]["err_cm"] for r in sub if r["geom_A0"]["G2"]["valid"]]),
        }

    payload = {
        "schema": "rm27.r3_real_det_geometry.v1",
        "data_source": "gazebo_real_openvino_detections_match_v1_sim_only",
        "note": "Real OpenVINO car+armor detections joined by 5-tuple to independent GetEntityState GT. A3 is pixel-weighted blend, NOT calibrated 3D recovery.",
        "total_real_samples": len(per_run_records),
        "anchors_on_G0": summarize_group("anchors_G0", list(anchor_cfgs.keys())),
        "geometry_on_A0": summarize_group("geom_A0", ["G0", "G1", "G2"]),
        "by_distance": by_dist,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", action="append", required=True, help="PATH:B or PATH:R")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    specs = []
    for item in args.run:
        p_str, side = item.rsplit(":", 1)
        specs.append((Path(p_str), side))
    rep = evaluate_runs(specs, Path(args.out))
    print(f"Wrote {args.out} ({rep['total_real_samples']} real detection samples)")
    for grp in ("anchors_on_G0", "geometry_on_A0"):
        print(f"  [{grp}] common_valid={rep[grp]['common_valid_count']}")
        for k, v in rep[grp]["common_valid"].items():
            print(f"    {k}: mean={v['mean_cm']:.2f}cm p95={v['p95_cm']:.2f}cm >=160={v['ge_160cm']} (all inv={rep[grp]['all_samples'][k]['invalid']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
