"""R3/T3 simulation-only real-detection geometry benchmark (sim/gazebo only).

Evaluates A0 (SHARK 0.92), A1 (1.00), A2 (PnX 1.50), A3 (joint pixel-weighted blend — NOT
calibrated 3D vehicle-center recovery), and G0 (dual homography) vs G1 (local support planes)
vs G2 (ENTERPRIZE-style 3D camera ray vs 81-mesh CAD terrain) vs G2_fallback_G0 (falls back
to G0 when G2 rejects steep_wall_or_obstacle or fails to hit) on REAL OpenVINO detections.

Reports TWO strictly separated ledgers:
1. end_to_end_final_target (original R3 ledger, uses final_target -> mixes identity errors)
2. independent_geometry_entity (T3 ledger, matches each observed car_box to GT strictly by
   independent 3D camera projection Hungarian IoU -> zero final_target contamination!)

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
import label_patrol_tracks_independent as lpt  # noqa: E402
import robot_profiles as rp  # noqa: E402
import sim_camera_profiles as scp  # noqa: E402
import visibility_eval as ve  # noqa: E402
from projection_anchor import AnchorConfig, select_projection_anchor  # noqa: E402


def _err_summary(vals: list[float], invalid: int = 0, total: int | None = None, fallbacks: int = 0) -> dict[str, Any]:
    denom = total if total is not None else (len(vals) + invalid)
    if not vals:
        return {
            "count": 0, "invalid": int(invalid), "total": int(denom),
            "reject_rate": round(invalid / denom, 4) if denom else None,
            "fallback_count": int(fallbacks),
            "fallback_rate": round(fallbacks / denom, 4) if denom else None,
            "mean_cm": None, "median_cm": None, "p95_cm": None, "max_cm": None, "ge_160cm": 0,
        }
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "count": int(arr.size),
        "invalid": int(invalid),
        "total": int(denom),
        "reject_rate": round(invalid / denom, 4) if denom else None,
        "fallback_count": int(fallbacks),
        "fallback_rate": round(fallbacks / denom, 4) if denom else None,
        "mean_cm": float(np.mean(arr)),
        "median_cm": float(np.median(arr)),
        "p95_cm": float(np.percentile(arr, 95)),
        "max_cm": float(np.max(arr)),
        "ge_160cm": int(np.sum(arr >= 160.0)),
    }


def _load_cam_from_profile_json(prof_path: Path, side: str) -> tuple[e2.PinholeCameraModel, str]:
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
    pname = str(data.get("name") or "rm27_s98_hd_offset")
    return e2.PinholeCameraModel(side=side_u, width=w, height=h, K=K, R_ow=r_ow, t_ow=t_ow, dist_coeffs=dc), pname


def _terrain_zone(gt_xy_cm: tuple[float, float], mask_img: np.ndarray) -> str:
    """Classify GT point as ground / elevated / wall_or_step_edge from 2027 map mask neighborhood."""
    h, w = mask_img.shape[:2]  # portrait 2800 x 1500
    mx = int(round(gt_xy_cm[1]))  # col in portrait mask
    my = int(round(gt_xy_cm[0]))  # row in portrait mask
    if mx < 0 or mx >= w or my < 0 or my >= h:
        return "outside"
    # Mask RGB: ground is (0,0,0)
    x0, x1 = max(0, mx - 18), min(w, mx + 19)
    y0, y1 = max(0, my - 18), min(h, my + 19)
    patch = mask_img[y0:y1, x0:x1]
    is_elev = np.any(patch > 0, axis=2)
    frac = float(np.mean(is_elev))
    if 0.0 < frac < 1.0:
        return "wall_or_step_edge"
    if frac >= 1.0:
        return "elevated"
    return "ground"


def _best_armor_box(tr: dict[str, Any]) -> tuple[float, float, float, float] | None:
    armors = tr.get("armors") or []
    if not armors:
        return None
    best_a = max(armors, key=lambda a: float(a.get("confidence", 0.0)))
    ab = best_a.get("box")
    if isinstance(ab, list) and len(ab) == 4:
        return tuple(float(v) for v in ab)
    return None


def _collect_samples(run_dir: Path, side: str, mask_img: np.ndarray) -> tuple[list[dict[str, Any]], list[dict[str, Any]], e2.PinholeCameraModel, Path]:
    diag_path = run_dir / "diag" / "diag_frames.jsonl"
    eval_path = run_dir / "eval.jsonl"
    gt_path = run_dir / "eval.gt.jsonl"
    prof_path = run_dir / "run" / "worlds" / "camera_profile.json"
    side_u = "B" if side.upper().startswith("B") else "R"
    calib_path = run_dir / "run" / "worlds" / (f"arrays_sim_{'blue' if side_u == 'B' else 'red'}.npy")
    cam, cam_pname = _load_cam_from_profile_json(prof_path, side_u)
    eval_idx = e2.index_eval_rows_5tuple(eval_path)
    gt_series = lpt.load_gt_series(gt_path) if gt_path.exists() else None
    cam_prof = scp.get_camera_profile(cam_pname) if cam_pname in scp.list_camera_profiles() else None
    ped_boxes = (
        scp.pedestal_occlusion_boxes("blue" if side_u == "B" else "red", cam_prof)
        if cam_prof is not None and cam_prof.has_pedestal else None
    )
    geom_cache: dict[str, rp.RobotGeometrySpec] = {}

    e2e_samples: list[dict[str, Any]] = []
    ind_samples: list[dict[str, Any]] = []

    for line in diag_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        dr = json.loads(line)
        key = e2.frame_join_key_5tuple(dr)
        er = eval_idx.get(key)
        if er is None:
            continue
        robots = er.get("robots") or {}
        tracks = [t for t in (dr.get("tracks") or []) if t.get("observed")]

        # 1) Original end-to-end ledger (final_target)
        for tr in tracks:
            name = tr.get("final_target") or ""
            rob = robots.get(name)
            if not rob or rob.get("gt_status") != "ok" or rob.get("gt_xy") is None:
                continue
            cb = tr.get("car_box")
            if not isinstance(cb, list) or len(cb) != 4:
                continue
            ab = _best_armor_box(tr)
            gxy = (float(rob["gt_xy"][0]), float(rob["gt_xy"][1]))
            wx, wy = e2.referee_cm_to_world_xy(*gxy)
            e2e_samples.append({
                "run": run_dir.name, "side": side_u, "role": name,
                "is_enemy": (name[0] != side_u), "gt_xy_cm": gxy,
                "car_box": tuple(float(v) for v in cb), "armor_box": ab,
                "armor_h_px": (ab[3] - ab[1]) if ab else None,
                "dist_m": float(math.hypot(wx - cam.origin_world[0], wy - cam.origin_world[1])),
                "zone": _terrain_zone(gxy, mask_img),
            })

        # 2) Independent geometry entity ledger (zero final_target usage!)
        if gt_series is not None:
            stamp_ns = int(dr.get("image_stamp_ns", 0))
            frame_gt = lpt.lookup_frame_gt(gt_series, stamp_ns, max_dt_ns=120_000_000)
            proj_boxes: dict[str, tuple[float, float, float, float]] = {}
            for tgt, g in frame_gt.items():
                if g.get("x_cm") is None or g.get("y_cm") is None:
                    continue
                role = rp.role_from_target_or_model(tgt)
                if role not in geom_cache:
                    geom_cache[role] = rp.get_robot_geometry_spec("shared_2026", role)
                pr = lpt.project_gt_robot_bbox(
                    cam, float(g["x_cm"]), float(g["y_cm"]), float(g.get("z_cm", 0.0)),
                    roll=float(g.get("roll", 0.0) or 0.0), pitch=float(g.get("pitch", 0.0) or 0.0),
                    yaw=float(g.get("yaw", 0.0) or 0.0), robot_geom=geom_cache[role], pedestal_boxes=ped_boxes,
                )
                if pr is not None:
                    proj_boxes[tgt] = tuple(float(v) for v in pr["bbox"])
            matched = ve._match_one_to_one(proj_boxes, tracks, min_iou=0.25)
            for tgt, tr in matched.items():
                cb = tr.get("car_box")
                if not isinstance(cb, list) or len(cb) != 4:
                    continue
                g = frame_gt[tgt]
                gxy = (float(g["x_cm"]), float(g["y_cm"]))
                wx, wy = e2.referee_cm_to_world_xy(*gxy)
                ab = _best_armor_box(tr)
                ind_samples.append({
                    "run": run_dir.name, "side": side_u, "role": tgt,
                    "is_enemy": (tgt[0] != side_u), "gt_xy_cm": gxy,
                    "car_box": tuple(float(v) for v in cb), "armor_box": ab,
                    "armor_h_px": (ab[3] - ab[1]) if ab else None,
                    "dist_m": float(math.hypot(wx - cam.origin_world[0], wy - cam.origin_world[1])),
                    "zone": _terrain_zone(gxy, mask_img),
                })

    return e2e_samples, ind_samples, cam, calib_path


def _project_point(proj: Any, px: tuple[float, float]) -> tuple[bool, tuple[float, float] | None, str]:
    res = proj.project(float(px[0]), float(px[1]))
    if res.ok and res.referee_xy_cm is not None:
        return True, (float(res.referee_xy_cm[0]), float(res.referee_xy_cm[1])), ""
    return False, None, (res.invalid_reason or "invalid")


def _eval_ledger(samples: list[dict[str, Any]], anchor_cfgs: dict[str, AnchorConfig],
                 geom_map_by_run: dict[str, tuple[e2.PinholeCameraModel, dict[str, Any]]]) -> dict[str, Any]:
    recs: list[dict[str, Any]] = []
    for s in samples:
        cam, gmap = geom_map_by_run[s["run"]]
        rec: dict[str, Any] = {
            "meta": {k: s[k] for k in ("run", "side", "role", "is_enemy", "dist_m", "armor_h_px", "zone")},
            "anchors_G0": {},
            "geom_A0": {},
        }
        g0 = gmap["G0"]
        for aname, acfg in anchor_cfgs.items():
            sel = select_projection_anchor(s["car_box"], s["armor_box"], acfg, cam.width, cam.height)
            ok, xy, rr = _project_point(g0, sel.px)
            err = math.hypot(xy[0] - s["gt_xy_cm"][0], xy[1] - s["gt_xy_cm"][1]) if ok and xy else None
            rec["anchors_G0"][aname] = {"valid": ok, "err_cm": err, "fallback": sel.used_fallback, "reject_reason": rr}
        sel0 = select_projection_anchor(s["car_box"], s["armor_box"], anchor_cfgs["A0_car_bottom_092"], cam.width, cam.height)
        g0_ok, g0_xy, g0_rr = _project_point(g0, sel0.px)
        for gname in ("G0", "G1", "G2"):
            ok, xy, rr = _project_point(gmap[gname], sel0.px)
            err = math.hypot(xy[0] - s["gt_xy_cm"][0], xy[1] - s["gt_xy_cm"][1]) if ok and xy else None
            rec["geom_A0"][gname] = {"valid": ok, "err_cm": err, "fallback": False, "reject_reason": rr}
        # G2_fallback_G0: fall back to G0 when G2 rejects (steep_wall_or_obstacle, no_hit, etc.)
        g2_r = rec["geom_A0"]["G2"]
        if g2_r["valid"]:
            rec["geom_A0"]["G2_fallback_G0"] = dict(g2_r)
        elif g0_ok and g0_xy is not None:
            rec["geom_A0"]["G2_fallback_G0"] = {
                "valid": True,
                "err_cm": math.hypot(g0_xy[0] - s["gt_xy_cm"][0], g0_xy[1] - s["gt_xy_cm"][1]),
                "fallback": True,
                "reject_reason": g2_r["reject_reason"],
            }
        else:
            rec["geom_A0"]["G2_fallback_G0"] = {"valid": False, "err_cm": None, "fallback": True, "reject_reason": g0_rr}
        recs.append(rec)

    def summarize(group_key: str, names: list[str]) -> dict[str, Any]:
        all_res: dict[str, Any] = {}
        rejects: dict[str, dict[str, int]] = {nm: {} for nm in names}
        for nm in names:
            vals = [r[group_key][nm]["err_cm"] for r in recs if r[group_key][nm]["valid"]]
            inv = sum(1 for r in recs if not r[group_key][nm]["valid"])
            fbs = sum(1 for r in recs if r[group_key][nm].get("fallback"))
            all_res[nm] = _err_summary(vals, inv, len(recs), fbs)
            for r in recs:
                if not r[group_key][nm]["valid"]:
                    rr = r[group_key][nm]["reject_reason"] or "invalid"
                    rejects[nm][rr] = rejects[nm].get(rr, 0) + 1
        common = [r for r in recs if all(r[group_key][nm]["valid"] for nm in names)]
        common_res = {nm: _err_summary([r[group_key][nm]["err_cm"] for r in common], 0, len(common)) for nm in names}
        return {"all_samples": all_res, "common_valid_count": len(common), "common_valid": common_res, "reject_reasons": rejects}

    def split_by(pred_map: dict[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for lbl, fn in pred_map.items():
            sub = [r for r in recs if fn(r["meta"])]
            out[lbl] = {"count": len(sub)}
            for gname in ("G0", "G1", "G2", "G2_fallback_G0"):
                vals = [r["geom_A0"][gname]["err_cm"] for r in sub if r["geom_A0"][gname]["valid"]]
                inv = sum(1 for r in sub if not r["geom_A0"][gname]["valid"])
                fbs = sum(1 for r in sub if r["geom_A0"][gname].get("fallback"))
                out[lbl][f"A0_{gname}"] = _err_summary(vals, inv, len(sub), fbs)
        return out

    return {
        "total_samples": len(recs),
        "anchors_on_G0": summarize("anchors_G0", list(anchor_cfgs.keys())),
        "geometry_on_A0": summarize("geom_A0", ["G0", "G1", "G2", "G2_fallback_G0"]),
        "by_distance": split_by({"near_lt15m": lambda m: m["dist_m"] < 15.0, "far_ge15m": lambda m: m["dist_m"] >= 15.0}),
        "by_zone": split_by({
            "ground": lambda m: m["zone"] == "ground",
            "elevated": lambda m: m["zone"] == "elevated",
            "wall_or_step_edge": lambda m: m["zone"] == "wall_or_step_edge",
        }),
    }


def evaluate_runs(run_specs: Sequence[tuple[Path, str]], out_json: Path) -> dict[str, Any]:
    mask_path = REPO_ROOT / "assets" / "maps" / "2027" / "map_mask27.png"
    mask_img = cv2.imread(str(mask_path), cv2.IMREAD_COLOR)
    anchor_cfgs = {
        "A0_car_bottom_092": AnchorConfig(point_source="car_bottom", car_x_ratio=0.5, car_y_ratio=0.92),
        "A1_car_bottom_100": AnchorConfig(point_source="car_bottom", car_x_ratio=0.5, car_y_ratio=1.00),
        "A2_armor_bottom_150": AnchorConfig(point_source="armor_bottom", armor_x_ratio=0.5, armor_y_ratio=1.50),
        "A3_joint_armor_car": AnchorConfig(point_source="joint_armor_car", car_y_ratio=0.92, armor_y_ratio=1.50),
    }

    audit = aft.FieldCollisionAudit(aft.OFFICIAL_MODEL_DIR, aft.BLUE_WORLD_PATH)
    scene_bundle = e2.RayMeshOpen3DProjector.build_scene_from_audit(audit)

    e2e_all: list[dict[str, Any]] = []
    ind_all: list[dict[str, Any]] = []
    geom_map_by_run: dict[str, tuple[e2.PinholeCameraModel, dict[str, Any]]] = {}

    for run_dir, side in run_specs:
        e2e_s, ind_s, cam, calib_path = _collect_samples(run_dir, side, mask_img)
        h_pair = np.load(calib_path)
        gmap = {
            "G0": e2.Homography2LayerProjector(side=cam.side, h_pair=h_pair, mask_img=mask_img),
            "G1": e2.LocalTerrainPlanesProjector(cam=cam, audit=audit, mask_img=mask_img),
            "G2": e2.RayMeshOpen3DProjector(cam=cam, scene_bundle=scene_bundle),
        }
        geom_map_by_run[run_dir.name] = (cam, gmap)
        e2e_all.extend(e2e_s)
        ind_all.extend(ind_s)

    payload = {
        "schema": "rm27.t3_real_det_geometry_separated.v2",
        "data_source": "gazebo_real_openvino_detections_sim_only",
        "note": "Separates end_to_end_final_target (includes identity errors) from independent_geometry_entity (1-to-1 3D GT IoU match, zero final_target contamination).",
        "end_to_end_final_target": _eval_ledger(e2e_all, anchor_cfgs, geom_map_by_run),
        "independent_geometry_entity": _eval_ledger(ind_all, anchor_cfgs, geom_map_by_run),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", action="append", required=True, help="PATH:B or PATH:R")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    specs = [(Path(item.rsplit(":", 1)[0]), item.rsplit(":", 1)[1]) for item in args.run]
    rep = evaluate_runs(specs, Path(args.out))
    for ledger in ("end_to_end_final_target", "independent_geometry_entity"):
        lv = rep[ledger]
        print(f"=== {ledger} (n={lv['total_samples']}) ===")
        g = lv["geometry_on_A0"]
        print(f"  common_valid={g['common_valid_count']}")
        for k, v in g["common_valid"].items():
            all_v = g["all_samples"][k]
            print(f"    {k:15s}: mean={v['mean_cm']:.2f}cm p95={v['p95_cm']:.2f}cm >=160={v['ge_160cm']} (all inv={all_v['invalid']} fb={all_v['fallback_count']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
