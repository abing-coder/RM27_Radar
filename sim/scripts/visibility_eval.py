#!/usr/bin/env python3
"""T3 detection-independent 3D visibility evaluator (V_car / V_armor) for sim/gazebo.

Computes visibility strictly from (camera model, 3D GT robot poses & dimensions, pedestal
AABBs, inter-robot AABB occlusion, and optional Open3D 81-mesh CAD terrain ray occlusion).
ZERO dependence on detections or tracks: deleting all detections leaves V_car and V_armor
unchanged and drives every recall ratio to 0.0. Every ratio intersects numerator with
denominator (strictly in [0.0, 1.0], or None when denominator is 0).
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "sim" / "scripts"))

import eval_e2_projection as e2  # noqa: E402
import label_patrol_tracks_independent as lpt  # noqa: E402
import robot_profiles as rp  # noqa: E402
import sim_camera_profiles as scp  # noqa: E402

try:
    from scipy.optimize import linear_sum_assignment as _scipy_lsa
except Exception:  # pragma: no cover
    _scipy_lsa = None


def _rate(num: int, den: int) -> Optional[float]:
    return (num / den) if den > 0 else None


def _iou(a: Sequence[float], b: Sequence[float]) -> float:
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    aa = max(0.0, float(a[2]) - float(a[0])) * max(0.0, float(a[3]) - float(a[1]))
    bb = max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
    u = aa + bb - inter
    return (inter / u) if u > 0.0 else 0.0


def _match_one_to_one(gt_boxes: Dict[str, Tuple[float, float, float, float]],
                      tracks: Sequence[Dict[str, Any]],
                      min_iou: float = 0.12) -> Dict[str, Dict[str, Any]]:
    """Strict 1-to-1 Hungarian IoU match from visible GT targets to observed tracks."""
    obs = [t for t in tracks if t.get("observed", True) and isinstance(t.get("car_box"), (list, tuple)) and len(t["car_box"]) == 4]
    if not gt_boxes or not obs:
        return {}
    names = sorted(gt_boxes.keys())
    n, m = len(names), len(obs)
    cost = np.ones((n, m), dtype=np.float64)
    for i, nm in enumerate(names):
        for j, tr in enumerate(obs):
            iou = _iou(gt_boxes[nm], tr["car_box"])
            if iou >= min_iou:
                cost[i, j] = 1.0 - iou
    pairs: List[Tuple[int, int]] = []
    if _scipy_lsa is not None:
        r_idx, c_idx = _scipy_lsa(cost)
        pairs = list(zip(r_idx.tolist(), c_idx.tolist()))
    else:
        # Greedy deterministic fallback when scipy is absent.
        used_r: set[int] = set()
        used_c: set[int] = set()
        flat = sorted(((cost[i, j], i, j) for i in range(n) for j in range(m)))
        for c, i, j in flat:
            if c >= 1.0 - min_iou:
                break
            if i not in used_r and j not in used_c:
                used_r.add(i)
                used_c.add(j)
                pairs.append((i, j))
    matched: Dict[str, Dict[str, Any]] = {}
    for i, j in pairs:
        if cost[i, j] <= 1.0 - min_iou:
            matched[names[i]] = obs[j]
    return matched


def _robot_aabb_world(gt_row: Dict[str, Any], geom: rp.RobotGeometrySpec) -> Tuple[np.ndarray, np.ndarray]:
    wx, wy = e2.referee_cm_to_world_xy(float(gt_row["x_cm"]), float(gt_row["y_cm"]))
    wz = float(gt_row.get("z_cm", 0.0)) / 100.0
    hw = max(0.18, float(geom.bumper_half_xy[0]))
    hl = max(0.18, float(geom.bumper_half_xy[1]))
    r = max(hw, hl) * 0.85  # conservative inner AABB to avoid false self-grazing
    z_lo = wz + float(geom.bbox_min_xyz[2])
    z_hi = wz + max(0.30, float(geom.bbox_max_xyz[2]))
    return np.array([wx - r, wy - r, z_lo], dtype=np.float64), np.array([wx + r, wy + r, z_hi], dtype=np.float64)


def _armor_visible_from_pose(cam: e2.PinholeCameraModel,
                             gt_row: Dict[str, Any],
                             geom: rp.RobotGeometrySpec,
                             *,
                             min_armor_px: float = 4.0,
                             terrain_scene: Any = None,
                             pedestal_boxes: Optional[Sequence[Dict[str, Any]]] = None,
                             armor_occluder_boxes: Optional[Sequence[Dict[str, Any]]] = None,
                             other_aabbs: Optional[Sequence[Tuple[np.ndarray, np.ndarray]]] = None) -> Tuple[bool, float, str]:
    """Check if at least one 3D armor mount points toward camera, spans >= min_armor_px, and is unoccluded."""
    wx, wy = e2.referee_cm_to_world_xy(float(gt_row["x_cm"]), float(gt_row["y_cm"]))
    wz_base = float(gt_row.get("z_cm", 0.0)) / 100.0
    roll = float(gt_row.get("roll", 0.0) or 0.0)
    pitch = float(gt_row.get("pitch", 0.0) or 0.0)
    yaw = float(gt_row.get("yaw", 0.0) or 0.0)
    fx = float(cam.K[0, 0])

    if geom.armor_mounts_local:
        import sim_armor_module as sam
        plate_w = float(sam.ArmorModuleConfig.plate_w)
        rot_robot = lpt._rpy_matrix(roll, pitch, yaw)
        origin_robot = np.array([wx, wy, wz_base], dtype=np.float64)
        best_px = 0.0
        any_vis = False
        for m in geom.armor_mounts_local:
            p_local = np.array([float(m.cx), float(m.cy), float(m.cz)], dtype=np.float64)
            p_w = origin_robot + rot_robot @ p_local
            n_local = lpt._rpy_matrix(float(m.roll), float(m.pitch), float(m.yaw)) @ np.array([1.0, 0.0, 0.0], dtype=np.float64)
            n_w = rot_robot @ n_local
            to_cam = cam.origin_world - p_w
            dist = float(np.linalg.norm(to_cam))
            if dist < 1e-3:
                continue
            cos_inc = float(np.dot(n_w, to_cam / dist))
            if cos_inc <= 0.15:
                continue
            est_px = fx * plate_w * cos_inc / max(dist, 0.5)
            if est_px < min_armor_px:
                continue
            uv = cam.project_world(float(p_w[0]), float(p_w[1]), float(p_w[2]))
            if uv is None or uv[0] < 0.0 or uv[0] > cam.width or uv[1] < 0.0 or uv[1] > cam.height:
                continue
            if _terrain_occludes_ray(terrain_scene, cam.origin_world, p_w):
                continue
            blocked = False
            for pb_list in (pedestal_boxes, armor_occluder_boxes):
                if not pb_list:
                    continue
                for pb in pb_list:
                    bmin = pb.get("min")
                    bmax = pb.get("max")
                    if bmin is not None and bmax is not None and lpt._ray_hits_box(cam.origin_world, p_w, bmin, bmax):
                        blocked = True
                        break
                if blocked:
                    break
            if blocked:
                continue
            if other_aabbs:
                for bmin, bmax in other_aabbs:
                    if lpt._ray_hits_box(cam.origin_world, p_w, bmin, bmax):
                        blocked = True
                        break
                if blocked:
                    continue
            any_vis = True
            if est_px > best_px:
                best_px = est_px
        return any_vis, best_px, "mount_3d_raycast"

    # Fallback when armor_mounts_local is unavailable.
    wz = wz_base + 0.25
    armor_w = 0.135
    to_cam = np.array([cam.origin_world[0] - wx, cam.origin_world[1] - wy, cam.origin_world[2] - wz], dtype=np.float64)
    dist = float(np.linalg.norm(to_cam))
    if dist < 1e-3:
        return False, 0.0, "approx_pose_px"
    dir_cam = to_cam / dist
    best_cos = -1.0
    for ang in (0.0, math.pi * 0.5, math.pi, -math.pi * 0.5):
        nx = math.cos(yaw + ang)
        ny = math.sin(yaw + ang)
        c = nx * dir_cam[0] + ny * dir_cam[1]
        if c > best_cos:
            best_cos = c
    if best_cos <= 0.15:
        return False, 0.0, "approx_pose_px"
    est_px = fx * armor_w * best_cos / max(dist, 0.5)
    return (est_px >= min_armor_px), est_px, "approx_pose_px"


def try_load_terrain_scene() -> Optional[Any]:
    """Optionally load Open3D CAD terrain raycasting scene if open3d is available."""
    try:
        import open3d as o3d  # noqa: F401
        import audit_field_terrain as aft
        audit = aft.FieldCollisionAudit(aft.OFFICIAL_MODEL_DIR, aft.BLUE_WORLD_PATH)
        return e2.RayMeshOpen3DProjector.build_scene_from_audit(audit)
    except Exception:
        return None


def _terrain_occludes_ray(scene_bundle: Any, origin: np.ndarray, target: np.ndarray) -> bool:
    if scene_bundle is None:
        return False
    try:
        import open3d as o3d
        vec = target - origin
        dist = float(np.linalg.norm(vec))
        if dist < 0.25:
            return False
        d = vec / dist
        rc_scene = scene_bundle[0] if isinstance(scene_bundle, tuple) else (
            scene_bundle["scene"] if isinstance(scene_bundle, dict) else scene_bundle
        )
        rays = o3d.core.Tensor([[origin[0], origin[1], origin[2], d[0], d[1], d[2]]], dtype=o3d.core.Dtype.Float32)
        ans = rc_scene.cast_rays(rays)
        t_hit = float(ans["t_hit"].numpy()[0])
        return math.isfinite(t_hit) and (0.20 < t_hit < dist - 0.35)
    except Exception:
        return False


def evaluate_frame_visibility(
    *,
    cam: e2.PinholeCameraModel,
    frame_gt: Dict[str, Dict[str, Any]],
    frame_tracks: Sequence[Dict[str, Any]],
    measured_targets: Dict[str, int],
    eval_robots: Dict[str, Dict[str, Any]],
    robot_profile: str = "shared_2026",
    asset_cache_dir: Optional[Path] = None,
    pedestal_boxes: Optional[Sequence[Dict[str, Any]]] = None,
    armor_occluder_boxes: Optional[Sequence[Dict[str, Any]]] = None,
    terrain_scene: Any = None,
    target_filter: Optional[Sequence[str]] = None,
    min_iou: float = 0.12,
    ambig_iou: float = 0.45,
) -> Dict[str, Any]:
    """Compute detection-independent V_car, V_armor, and bounded recall metrics for one frame."""
    backend = "open3d_cad_mesh+aabb" if terrain_scene is not None else "analytical_pedestal+robot_aabb"
    filter_set = set(target_filter) if target_filter is not None else None
    geom_cache: Dict[str, rp.RobotGeometrySpec] = {}

    aabbs: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for tgt, g in frame_gt.items():
        if g.get("x_cm") is None or g.get("y_cm") is None:
            continue
        role = rp.role_from_target_or_model(tgt)
        if role not in geom_cache:
            geom_cache[role] = rp.get_robot_geometry_spec(robot_profile, role, asset_cache_dir=asset_cache_dir)
        aabbs[tgt] = _robot_aabb_world(g, geom_cache[role])

    raw_boxes: Dict[str, Tuple[float, float, float, float]] = {}
    raw_info: Dict[str, Dict[str, Any]] = {}
    unjudgeable_counts: Counter = Counter()
    unjudgeable_by_target: Dict[str, str] = {}

    for tgt in sorted(frame_gt.keys()):
        if filter_set is not None and tgt not in filter_set:
            continue
        g = frame_gt[tgt]
        if g.get("x_cm") is None or g.get("y_cm") is None or not math.isfinite(float(g["x_cm"])) or not math.isfinite(float(g["y_cm"])):
            unjudgeable_counts["missing_pose_or_depth"] += 1
            unjudgeable_by_target[tgt] = "missing_pose_or_depth"
            continue
        role = rp.role_from_target_or_model(tgt)
        geom = geom_cache[role]
        proj = lpt.project_gt_robot_bbox(
            cam,
            float(g["x_cm"]), float(g["y_cm"]), float(g.get("z_cm", 0.0)),
            roll=float(g.get("roll", 0.0) or 0.0),
            pitch=float(g.get("pitch", 0.0) or 0.0),
            yaw=float(g.get("yaw", 0.0) or 0.0),
            robot_geom=geom,
            pedestal_boxes=pedestal_boxes,
        )
        if proj is None:
            unjudgeable_counts["out_of_fov_or_pedestal"] += 1
            unjudgeable_by_target[tgt] = "out_of_fov_or_pedestal"
            continue
        wx, wy = e2.referee_cm_to_world_xy(float(g["x_cm"]), float(g["y_cm"]))
        wz_mid = float(g.get("z_cm", 0.0)) / 100.0 + 0.5 * (float(geom.bbox_min_xyz[2]) + float(geom.bbox_max_xyz[2]))
        center_w = np.array([wx, wy, wz_mid], dtype=np.float64)

        if _terrain_occludes_ray(terrain_scene, cam.origin_world, center_w):
            unjudgeable_counts["occluded_by_terrain"] += 1
            unjudgeable_by_target[tgt] = "occluded_by_terrain"
            continue
        occ_robot = False
        for other, (bmin, bmax) in aabbs.items():
            if other == tgt:
                continue
            if lpt._ray_hits_box(cam.origin_world, center_w, bmin, bmax):
                occ_robot = True
                break
        if occ_robot:
            unjudgeable_counts["occluded_by_robot"] += 1
            unjudgeable_by_target[tgt] = "occluded_by_robot"
            continue
        raw_boxes[tgt] = tuple(float(v) for v in proj["bbox"])
        raw_info[tgt] = proj

    # Mark heavily overlapping projected GT pairs as unjudgeable overlap_ambiguous (strictly from GT!).
    ambig_set: set[str] = set()
    vnames = sorted(raw_boxes.keys())
    for i in range(len(vnames)):
        for j in range(i + 1, len(vnames)):
            if _iou(raw_boxes[vnames[i]], raw_boxes[vnames[j]]) >= ambig_iou:
                ambig_set.add(vnames[i])
                ambig_set.add(vnames[j])
    for nm in ambig_set:
        unjudgeable_counts["overlap_ambiguous"] += 1
        unjudgeable_by_target[nm] = "overlap_ambiguous"

    visible_car_boxes = {k: v for k, v in raw_boxes.items() if k not in ambig_set}
    visible_armor_targets: set[str] = set()
    armor_modes: set[str] = set()
    for tgt in visible_car_boxes:
        role = rp.role_from_target_or_model(tgt)
        other_aabbs = [box for other, box in aabbs.items() if other != tgt]
        vis_a, _, a_mode = _armor_visible_from_pose(
            cam, frame_gt[tgt], geom_cache[role],
            terrain_scene=terrain_scene,
            pedestal_boxes=pedestal_boxes,
            armor_occluder_boxes=armor_occluder_boxes,
            other_aabbs=other_aabbs,
        )
        armor_modes.add(a_mode)
        if vis_a:
            visible_armor_targets.add(tgt)
    armor_mode = (
        "mount_3d_raycast" if armor_modes == {"mount_3d_raycast"}
        else ("approx_pose_px" if armor_modes == {"approx_pose_px"}
              else ("mixed" if armor_modes else "none"))
    )

    # Strict 1-to-1 Hungarian match from V_car to observed tracks (ZERO effect on V_car / V_armor).
    matched = _match_one_to_one(visible_car_boxes, frame_tracks, min_iou=min_iou)
    vis_car_matched = len(matched)
    vis_correct_id = 0
    vis_gt_denom = 0
    vis_gt_k = 0
    per_target: Dict[str, Dict[str, Any]] = {}
    for tgt in visible_car_boxes:
        tr = matched.get(tgt)
        tid = int(tr["track_id"]) if tr is not None else None
        is_correct = False
        if tr is not None and tid is not None:
            final_lbl = tr.get("final_target") or ""
            is_correct = (final_lbl == tgt) or (measured_targets.get(tgt) == tid)
            if is_correct:
                vis_correct_id += 1
        er = eval_robots.get(tgt) or {}
        gt_denom = (er.get("gt_status") == "ok" and er.get("gt_xy") is not None)
        gt_k = False
        if gt_denom:
            vis_gt_denom += 1
            if tr is not None and tid is not None and er.get("state") == "measured":
                err_lt_80 = er.get("err_lt_80")
                ok_dist = (bool(err_lt_80) if err_lt_80 is not None
                           else (er.get("err_cm") is not None and float(er["err_cm"]) < 80.0))
                if ok_dist and (measured_targets.get(tgt) == tid):
                    gt_k = True
                    vis_gt_k += 1
        per_target[tgt] = {
            "v_car": True,
            "v_armor": (tgt in visible_armor_targets),
            "matched_tid": tid,
            "correct_id": is_correct,
            "gt_denom": gt_denom,
            "gt_k": gt_k,
        }

    v_car = len(visible_car_boxes)
    v_armor = len(visible_armor_targets)
    return {
        "occlusion_backend": backend,
        "armor_visibility_mode": armor_mode,
        "V_car": v_car,
        "V_armor": v_armor,
        "visible_car_matched": vis_car_matched,
        "visible_correct_id": vis_correct_id,
        "visible_gt_denom": vis_gt_denom,
        "visible_gt_k": vis_gt_k,
        "visible_car_match_rate": _rate(vis_car_matched, v_car),
        "visible_correct_id_rate": _rate(vis_correct_id, v_car),
        "visible_gt_k_rate": _rate(vis_gt_k, vis_gt_denom),
        "unjudgeable": dict(unjudgeable_counts),
        "unjudgeable_by_target": unjudgeable_by_target,
        "per_target": per_target,
        "visible_gt_boxes": visible_car_boxes,
    }


def evaluate_sequence_visibility(
    *,
    diag_jsonl: Path,
    gt_jsonl: Path,
    eval_jsonl: Path,
    side: str,
    robot_profile: str = "shared_2026",
    camera_profile: str = "rm27_s98_hd_offset",
    max_dt_ms: float = 120.0,
    terrain_scene: Any = None,
) -> Dict[str, Any]:
    side_u = "B" if side.upper().startswith("B") else "R"
    enemy_p = "R" if side_u == "B" else "B"
    cam_prof = scp.get_camera_profile(camera_profile)
    cam = e2.PinholeCameraModel.from_profile(camera_profile, side_u)
    ped_boxes = scp.pedestal_occlusion_boxes("blue" if side_u == "B" else "red", cam_prof) if cam_prof.has_pedestal else None
    gt_series = lpt.load_gt_series(gt_jsonl)
    max_dt_ns = int(round(max_dt_ms * 1_000_000.0))

    diag_rows = [json.loads(l) for l in diag_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    eval_rows = [json.loads(l) for l in eval_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    eval_idx = {e2.frame_join_key_5tuple(r): r for r in eval_rows}

    totals: Dict[str, Dict[str, Any]] = {}
    for scope in ("all", "enemy", "ally"):
        totals[scope] = {
            "V_car": 0, "V_armor": 0, "visible_car_matched": 0,
            "visible_correct_id": 0, "visible_gt_denom": 0, "visible_gt_k": 0,
            "unjudgeable": Counter(),
        }

    frames_used = 0
    backend = "open3d_cad_mesh+aabb" if terrain_scene is not None else "analytical_pedestal+robot_aabb"
    armor_modes_seen: set[str] = set()
    for dr in diag_rows:
        er = eval_idx.get(e2.frame_join_key_5tuple(dr))
        if er is None:
            continue
        frames_used += 1
        stamp_ns = int(dr.get("image_stamp_ns", 0))
        frame_gt = lpt.lookup_frame_gt(gt_series, stamp_ns, max_dt_ns=max_dt_ns)
        measured_targets = {
            k: int(v["track_id"]) for k, v in (dr.get("targets") or {}).items()
            if v.get("state") == "measured" and v.get("track_id") is not None
        }
        eval_robots = er.get("robots") or {}
        all_names = sorted(eval_robots.keys())
        # Single global 1-to-1 Hungarian match across ALL teams prevents cross-team double matching.
        fr_global = evaluate_frame_visibility(
            cam=cam,
            frame_gt=frame_gt,
            frame_tracks=dr.get("tracks") or [],
            measured_targets=measured_targets,
            eval_robots=eval_robots,
            robot_profile=robot_profile,
            pedestal_boxes=ped_boxes,
            terrain_scene=terrain_scene,
            target_filter=all_names,
        )
        if fr_global.get("armor_visibility_mode") and fr_global["armor_visibility_mode"] != "none":
            armor_modes_seen.add(fr_global["armor_visibility_mode"])
        per_t = fr_global["per_target"]
        unj_t = fr_global["unjudgeable_by_target"]
        for tgt in all_names:
            target_scopes = ["all"]
            if tgt.startswith(enemy_p):
                target_scopes.append("enemy")
            elif tgt.startswith(side_u):
                target_scopes.append("ally")
            pt = per_t.get(tgt)
            if pt is not None:
                for sc in target_scopes:
                    acc = totals[sc]
                    acc["V_car"] += 1
                    if pt["v_armor"]:
                        acc["V_armor"] += 1
                    if pt["matched_tid"] is not None:
                        acc["visible_car_matched"] += 1
                    if pt["correct_id"]:
                        acc["visible_correct_id"] += 1
                    if pt["gt_denom"]:
                        acc["visible_gt_denom"] += 1
                    if pt["gt_k"]:
                        acc["visible_gt_k"] += 1
            elif tgt in unj_t:
                reason = unj_t[tgt]
                for sc in target_scopes:
                    totals[sc]["unjudgeable"][reason] += 1

    armor_mode_overall = (
        next(iter(armor_modes_seen)) if len(armor_modes_seen) == 1
        else ("mixed" if armor_modes_seen else "none")
    )
    out: Dict[str, Any] = {
        "schema": "rm27.t3_true_visibility.v1",
        "occlusion_backend": backend,
        "armor_visibility_mode": armor_mode_overall,
        "frames": frames_used,
        "camera_profile": camera_profile,
        "robot_profile": robot_profile,
        "side": side_u,
    }
    for scope, acc in totals.items():
        out[scope] = {
            "V_car": acc["V_car"],
            "V_armor": acc["V_armor"],
            "visible_car_matched": acc["visible_car_matched"],
            "visible_correct_id": acc["visible_correct_id"],
            "visible_gt_denom": acc["visible_gt_denom"],
            "visible_gt_k": acc["visible_gt_k"],
            "visible_car_match_rate": _rate(acc["visible_car_matched"], acc["V_car"]),
            "visible_correct_id_rate": _rate(acc["visible_correct_id"], acc["V_car"]),
            "visible_gt_k_rate": _rate(acc["visible_gt_k"], acc["visible_gt_denom"]),
            "unjudgeable": dict(acc["unjudgeable"]),
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--diag-jsonl", type=Path, required=True)
    ap.add_argument("--gt-jsonl", type=Path, required=True)
    ap.add_argument("--eval-jsonl", type=Path, required=True)
    ap.add_argument("--side", required=True)
    ap.add_argument("--robot-profile", default="shared_2026")
    ap.add_argument("--camera-profile", default="rm27_s98_hd_offset")
    ap.add_argument("--no-open3d", action="store_true")
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()
    scene = None if args.no_open3d else try_load_terrain_scene()
    res = evaluate_sequence_visibility(
        diag_jsonl=args.diag_jsonl,
        gt_jsonl=args.gt_jsonl,
        eval_jsonl=args.eval_jsonl,
        side=args.side,
        robot_profile=args.robot_profile,
        camera_profile=args.camera_profile,
        terrain_scene=scene,
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"backend": res["occlusion_backend"], "enemy": res["enemy"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
