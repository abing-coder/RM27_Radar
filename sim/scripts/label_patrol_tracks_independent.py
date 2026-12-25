#!/usr/bin/env python3
"""Independent GT-to-image-box track labeler for Stage 3 identity evaluation.

Assigns ``true_label`` / ``occluded`` / ``unjudgeable`` to each tracked ``car_box`` in
``diag_frames.jsonl`` strictly from 3D GT poses (``eval.gt.jsonl``) and calibrated
camera geometry (``PinholeCameraModel``). NEVER reads ``armors``, ``final_target``,
``proposed_label``, ``vis_xy``, or ``err_cm`` from vision/eval logs.
"""
from __future__ import annotations

import argparse
import bisect
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from eval_e2_projection import PinholeCameraModel, referee_cm_to_world_xy  # noqa: E402
import robot_profiles as rp  # noqa: E402
import sim_armor_module as sam  # noqa: E402
import sim_camera_profiles as scp  # noqa: E402
import sim_eval  # noqa: E402

# Standard RM ground robot bounding envelope around Gazebo model origin (meters)
ROBOT_HALF_XY_M = 0.28
ROBOT_MIN_Z_OFF_M = 0.0
ROBOT_MAX_Z_OFF_M = 0.50
ROBOT_CENTER_Z_OFF_M = 0.25


def _rpy_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz @ ry @ rx


def _ray_hits_box(origin: np.ndarray, target: np.ndarray, box_min: Sequence[float], box_max: Sequence[float]) -> bool:
    d = target - origin
    tmin, tmax = 0.0, 1.0
    for ax in range(3):
        if abs(float(d[ax])) < 1e-9:
            if float(origin[ax]) < float(box_min[ax]) or float(origin[ax]) > float(box_max[ax]):
                return False
        else:
            inv = 1.0 / float(d[ax])
            t1 = (float(box_min[ax]) - float(origin[ax])) * inv
            t2 = (float(box_max[ax]) - float(origin[ax])) * inv
            if t1 > t2:
                t1, t2 = t2, t1
            tmin = max(tmin, t1)
            tmax = min(tmax, t2)
            if tmax < tmin:
                return False
    return 0.01 < tmin < 0.99


def _bbox_iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return (inter / union) if union > 0.0 else 0.0


def _point_in_expanded_box(
    u: float,
    v: float,
    box: Tuple[float, float, float, float],
    pad_frac: float = 0.12,
    min_pad_px: float = 8.0,
) -> bool:
    bw = max(1.0, box[2] - box[0])
    bh = max(1.0, box[3] - box[1])
    px = max(min_pad_px, bw * pad_frac)
    py = max(min_pad_px, bh * pad_frac)
    return (box[0] - px) <= u <= (box[2] + px) and (box[1] - py) <= v <= (box[3] + py)


def project_gt_robot_bbox(
    cam: PinholeCameraModel,
    x_cm: float,
    y_cm: float,
    z_cm: float,
    *,
    half_xy_m: float = ROBOT_HALF_XY_M,
    roll: float = 0.0,
    pitch: float = 0.0,
    yaw: float = 0.0,
    robot_geom: Optional[rp.RobotGeometrySpec] = None,
    pedestal_boxes: Optional[Sequence[Dict[str, Any]]] = None,
    armor_width_m: float = sam.ArmorModuleConfig.plate_w,
) -> Optional[Dict[str, Any]]:
    """Project a 3D robot 6-DOF bounding box & visible armor widths into camera pixel coordinates."""
    wx, wy = referee_cm_to_world_xy(x_cm, y_cm)
    wz_base = float(z_cm) / 100.0
    rot_robot = _rpy_matrix(float(roll), float(pitch), float(yaw))
    origin = np.array([wx, wy, wz_base], dtype=np.float64)

    if robot_geom is not None:
        bx0, by0, bz0 = robot_geom.bbox_min_xyz
        bx1, by1, bz1 = robot_geom.bbox_max_xyz
        center_z_off = 0.5 * (bz0 + bz1)
    else:
        bx0, by0, bz0 = -half_xy_m, -half_xy_m, ROBOT_MIN_Z_OFF_M
        bx1, by1, bz1 = half_xy_m, half_xy_m, ROBOT_MAX_Z_OFF_M
        center_z_off = ROBOT_CENTER_Z_OFF_M

    c_w = origin + rot_robot @ np.array([0.0, 0.0, center_z_off], dtype=np.float64)
    center_uv = cam.project_world(float(c_w[0]), float(c_w[1]), float(c_w[2]))
    if center_uv is None:
        return None
    cu, cv = center_uv
    if cu < -20.0 or cu > cam.width + 20.0 or cv < -20.0 or cv > cam.height + 20.0:
        return None

    us: List[float] = []
    vs: List[float] = []
    for lx in (bx0, bx1):
        for ly in (by0, by1):
            for lz in (bz0, bz1):
                pw = origin + rot_robot @ np.array([lx, ly, lz], dtype=np.float64)
                uv = cam.project_world(float(pw[0]), float(pw[1]), float(pw[2]))
                if uv is not None:
                    us.append(uv[0])
                    vs.append(uv[1])
    if len(us) < 4:
        return None

    u1 = max(0.0, min(float(cam.width), min(us)))
    v1 = max(0.0, min(float(cam.height), min(vs)))
    u2 = max(0.0, min(float(cam.width), max(us)))
    v2 = max(0.0, min(float(cam.height), max(vs)))
    if u2 <= u1 + 1.0 or v2 <= v1 + 1.0:
        return None

    cam_pos = (-cam.R_ow.T @ cam.t_ow).astype(np.float64).reshape(3)
    dist_m = float(np.linalg.norm(c_w - cam_pos))

    ped_blocked = False
    if pedestal_boxes:
        for pb in pedestal_boxes:
            if "bounds" in pb:
                x0_b, x1_b, y0_b, y1_b, z0_b, z1_b = pb["bounds"]
                bmin = (float(x0_b), float(y0_b), float(z0_b))
                bmax = (float(x1_b), float(y1_b), float(z1_b))
            else:
                cx_b, cy_b, cz_b = pb["center"]
                sx_b, sy_b, sz_b = pb["size"]
                bmin = (cx_b - 0.5 * sx_b, cy_b - 0.5 * sy_b, cz_b - 0.5 * sz_b)
                bmax = (cx_b + 0.5 * sx_b, cy_b + 0.5 * sy_b, cz_b + 0.5 * sz_b)
            if _ray_hits_box(cam_pos, c_w, bmin, bmax):
                ped_blocked = True
                break

    vis_armor_widths: Dict[str, float] = {}
    if robot_geom is not None:
        for m in robot_geom.armor_mounts_local:
            r_mount = _rpy_matrix(float(m.roll), float(m.pitch), float(m.yaw))
            a_w = origin + rot_robot @ np.array([m.cx, m.cy, m.cz], dtype=np.float64)
            n_w = rot_robot @ r_mount[:, 0]
            to_cam = cam_pos - a_w
            if float(np.dot(n_w, to_cam)) <= 0.0:
                continue
            y_w = rot_robot @ r_mount[:, 1]
            p_l = a_w - 0.5 * armor_width_m * y_w
            p_r = a_w + 0.5 * armor_width_m * y_w
            uv_l = cam.project_world(float(p_l[0]), float(p_l[1]), float(p_l[2]))
            uv_r = cam.project_world(float(p_r[0]), float(p_r[1]), float(p_r[2]))
            if uv_l is not None and uv_r is not None:
                w_px = math.hypot(uv_r[0] - uv_l[0], uv_r[1] - uv_l[1])
                vis_armor_widths[m.name] = round(float(w_px), 3)

    max_armor_px = round(max(vis_armor_widths.values()), 3) if vis_armor_widths else 0.0
    return {
        "bbox": (u1, v1, u2, v2),
        "center_uv": (cu, cv),
        "depth_m": dist_m,
        "gt_xy": (float(x_cm), float(y_cm), float(z_cm)),
        "visible_armor_widths_px": vis_armor_widths,
        "max_armor_width_px": max_armor_px,
        "pedestal_occluded": ped_blocked,
    }


def load_gt_series_partitioned(gt_jsonl: Path) -> Dict[str, Any]:
    """Load GT series partitioned strictly by (run_id, sim_epoch, target).

    Detects exact duplicate rows and timestamp conflicts (same partition + stamp_ns
    with differing XYZ). Conflicting timestamps are tracked and excluded on lookup
    instead of silently picking one sample.
    """
    raw: Dict[Tuple[str, int, str], Dict[int, Dict[str, Any]]] = {}
    conflicts: set[Tuple[str, int, str, int]] = set()
    duplicate_rows = 0
    total_rows = 0
    with gt_jsonl.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            j = json.loads(line)
            tgt = str(j.get("target") or "").strip().upper()
            sn = j.get("stamp_ns")
            if not tgt or sn is None:
                continue
            total_rows += 1
            run_id = str(j.get("run_id") or "")
            epoch = int(j.get("sim_epoch", 1))
            stamp = int(sn)
            pk = (run_id, epoch, tgt)
            bucket = raw.setdefault(pk, {})
            if stamp in bucket:
                prev = bucket[stamp]
                same_xyz = (
                    abs(float(prev.get("x_cm", 0.0)) - float(j.get("x_cm", 0.0))) < 1e-6
                    and abs(float(prev.get("y_cm", 0.0)) - float(j.get("y_cm", 0.0))) < 1e-6
                    and abs(float(prev.get("z_cm", 0.0)) - float(j.get("z_cm", 0.0))) < 1e-6
                )
                if same_xyz:
                    duplicate_rows += 1
                else:
                    conflicts.add((run_id, epoch, tgt, stamp))
            else:
                bucket[stamp] = j

    partitions: Dict[Tuple[str, int, str], Tuple[List[int], List[Dict[str, Any]]]] = {}
    for pk, by_stamp in raw.items():
        stamps = sorted(by_stamp.keys())
        partitions[pk] = (stamps, [by_stamp[s] for s in stamps])
    return {
        "partitions": partitions,
        "conflicts": conflicts,
        "duplicate_rows": duplicate_rows,
        "timestamp_conflicts": len(conflicts),
        "total_rows": total_rows,
    }


def lookup_frame_gt_partitioned(
    part_series: Dict[str, Any],
    stamp_ns: int,
    *,
    run_id: Optional[str] = None,
    sim_epoch: Optional[int] = None,
    max_dt_ns: int = 120_000_000,
) -> Dict[str, Dict[str, Any]]:
    """Lookup nearest GT pose per target inside the matching (run_id, sim_epoch) partition."""
    partitions: Dict[Tuple[str, int, str], Tuple[List[int], List[Dict[str, Any]]]] = part_series["partitions"]
    conflicts: set[Tuple[str, int, str, int]] = part_series["conflicts"]
    matched: Dict[str, Dict[str, Any]] = {}
    for (rid, ep, tgt), (stamps, rows) in partitions.items():
        if run_id is not None and rid != str(run_id):
            continue
        if sim_epoch is not None and ep != int(sim_epoch):
            continue
        if not stamps:
            continue
        pos = bisect.bisect_left(stamps, stamp_ns)
        best_idx = -1
        best_dt = max_dt_ns + 1
        for cand in (pos - 1, pos):
            if 0 <= cand < len(stamps):
                dt = abs(stamps[cand] - stamp_ns)
                if dt < best_dt:
                    best_dt = dt
                    best_idx = cand
        if best_idx >= 0 and best_dt <= max_dt_ns:
            cand_stamp = stamps[best_idx]
            if (rid, ep, tgt, cand_stamp) in conflicts:
                continue
            matched[tgt] = rows[best_idx]
    return matched


def load_gt_series(gt_jsonl: Path) -> Dict[str, Tuple[List[int], List[Dict[str, Any]]]]:
    """Load GT series keyed by target sorted by stamp_ns."""
    raw: Dict[str, List[Tuple[int, Dict[str, Any]]]] = {}
    with gt_jsonl.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            j = json.loads(line)
            tgt = str(j.get("target") or "").strip().upper()
            sn = j.get("stamp_ns")
            if not tgt or sn is None:
                continue
            raw.setdefault(tgt, []).append((int(sn), j))
    out: Dict[str, Tuple[List[int], List[Dict[str, Any]]]] = {}
    for tgt, items in raw.items():
        items.sort(key=lambda item: item[0])
        out[tgt] = ([item[0] for item in items], [item[1] for item in items])
    return out


def lookup_frame_gt(
    gt_series: Dict[str, Tuple[List[int], List[Dict[str, Any]]]],
    stamp_ns: int,
    *,
    max_dt_ns: int = 120_000_000,
) -> Dict[str, Dict[str, Any]]:
    """Lookup nearest GT pose per target within max_dt_ns of image_stamp_ns."""
    matched: Dict[str, Dict[str, Any]] = {}
    for tgt, (stamps, rows) in gt_series.items():
        if not stamps:
            continue
        pos = bisect.bisect_left(stamps, stamp_ns)
        best_idx = -1
        best_dt = max_dt_ns + 1
        for cand in (pos - 1, pos):
            if 0 <= cand < len(stamps):
                dt = abs(stamps[cand] - stamp_ns)
                if dt < best_dt:
                    best_dt = dt
                    best_idx = cand
        if best_idx >= 0 and best_dt <= max_dt_ns:
            matched[tgt] = rows[best_idx]
    return matched


def label_frame_tracks_independent(
    cam: PinholeCameraModel,
    frame_tracks: Sequence[Dict[str, Any]],
    frame_gt: Dict[str, Dict[str, Any]],
    *,
    min_iou: float = 0.12,
    ambig_iou_ratio: float = 0.45,
    ambig_center_dist_px: float = 24.0,
    robot_profile: str = "shared_2026",
    asset_cache_dir: Optional[Path] = None,
    pedestal_boxes: Optional[Sequence[Dict[str, Any]]] = None,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, int]]:
    """Label each observed track in one frame strictly from geometry + GT poses."""
    geom_cache: Dict[str, rp.RobotGeometrySpec] = {}
    projected: Dict[str, Dict[str, Any]] = {}
    for tgt, gt_row in frame_gt.items():
        role = rp.role_from_target_or_model(tgt)
        if role not in geom_cache:
            geom_cache[role] = rp.get_robot_geometry_spec(
                robot_profile, role, asset_cache_dir=asset_cache_dir
            )
        proj = project_gt_robot_bbox(
            cam,
            float(gt_row["x_cm"]),
            float(gt_row["y_cm"]),
            float(gt_row.get("z_cm", 0.0)),
            roll=float(gt_row.get("roll", 0.0) or 0.0),
            pitch=float(gt_row.get("pitch", 0.0) or 0.0),
            yaw=float(gt_row.get("yaw", 0.0) or 0.0),
            robot_geom=geom_cache[role],
            pedestal_boxes=pedestal_boxes,
        )
        if proj is not None:
            projected[tgt] = proj

    labels_out: Dict[str, Dict[str, Any]] = {}
    stats = {
        "total_tracks": 0,
        "observed_tracks": 0,
        "unobserved_lost_tracks": 0,
        "judgeable_roster": 0,
        "reject_spurious": 0,
        "unjudgeable_overlap": 0,
        "unjudgeable_no_gt": 0,
        "visible_gt_targets": len(projected),
    }

    if not frame_gt:
        for tr in frame_tracks:
            tid = str(int(tr["track_id"]))
            stats["total_tracks"] += 1
            if tr.get("observed", True) is False:
                stats["unobserved_lost_tracks"] += 1
                labels_out[tid] = {
                    "true_label": "",
                    "occluded": False,
                    "unjudgeable": True,
                    "reason": "unobserved_lost_track",
                }
                continue
            stats["observed_tracks"] += 1
            stats["unjudgeable_no_gt"] += 1
            labels_out[tid] = {
                "true_label": "",
                "occluded": False,
                "unjudgeable": True,
                "reason": "no_frame_gt",
            }
        return labels_out, stats

    # Pre-compute which projected GT pairs are severely overlapping in image space
    gt_overlap_pairs: Dict[str, List[str]] = {t: [] for t in projected}
    gt_names = sorted(projected.keys())
    for i in range(len(gt_names)):
        for j in range(i + 1, len(gt_names)):
            ta, tb = gt_names[i], gt_names[j]
            pa, pb = projected[ta], projected[tb]
            iou = _bbox_iou(pa["bbox"], pb["bbox"])
            cdist = math.hypot(pa["center_uv"][0] - pb["center_uv"][0], pa["center_uv"][1] - pb["center_uv"][1])
            if iou >= 0.20 or cdist < ambig_center_dist_px:
                gt_overlap_pairs[ta].append(tb)
                gt_overlap_pairs[tb].append(ta)

    for tr in frame_tracks:
        tid = str(int(tr["track_id"]))
        stats["total_tracks"] += 1
        if tr.get("observed", True) is False:
            stats["unobserved_lost_tracks"] += 1
            labels_out[tid] = {
                "true_label": "",
                "occluded": False,
                "unjudgeable": True,
                "reason": "unobserved_lost_track",
            }
            continue
        stats["observed_tracks"] += 1
        raw_box = tr.get("car_box")
        if not raw_box or len(raw_box) != 4:
            stats["unjudgeable_no_gt"] += 1
            labels_out[tid] = {
                "true_label": "",
                "occluded": False,
                "unjudgeable": True,
                "reason": "missing_car_box",
            }
            continue
        box = (float(raw_box[0]), float(raw_box[1]), float(raw_box[2]), float(raw_box[3]))
        bx = 0.5 * (box[0] + box[2])
        by = 0.5 * (box[1] + box[3])
        bdiag = math.hypot(max(1.0, box[2] - box[0]), max(1.0, box[3] - box[1]))

        candidates: List[Tuple[float, float, str, bool]] = []
        centers_inside: List[str] = []
        for tgt, proj in projected.items():
            iou = _bbox_iou(box, proj["bbox"])
            cu, cv = proj["center_uv"]
            cdist = math.hypot(cu - bx, cv - by)
            inside = _point_in_expanded_box(cu, cv, box)
            if inside:
                centers_inside.append(tgt)
            if iou >= min_iou or inside or cdist <= 0.45 * bdiag:
                # Combined score prioritizes IoU then proximity
                score = iou + max(0.0, 1.0 - cdist / max(20.0, bdiag)) * 0.25
                candidates.append((score, iou, tgt, inside))

        if not candidates:
            stats["reject_spurious"] += 1
            labels_out[tid] = {
                "true_label": "reject",
                "occluded": False,
                "unjudgeable": False,
                "reason": "no_matching_projected_gt",
            }
            continue

        candidates.sort(key=lambda item: (-item[0], -item[1], item[2]))
        best_score, best_iou, best_tgt, _ = candidates[0]

        ambiguous = False
        ambig_reason = ""
        if len(centers_inside) >= 2:
            ambiguous = True
            ambig_reason = f"multi_gt_centers_in_box:{','.join(sorted(centers_inside))}"
        elif len(candidates) >= 2:
            _, sec_iou, sec_tgt, _ = candidates[1]
            pa = projected[best_tgt]
            pb = projected[sec_tgt]
            cdist = math.hypot(pa["center_uv"][0] - pb["center_uv"][0], pa["center_uv"][1] - pb["center_uv"][1])
            if sec_iou >= max(min_iou * 0.8, best_iou * ambig_iou_ratio) or cdist < ambig_center_dist_px:
                ambiguous = True
                ambig_reason = f"ambig_pair:{best_tgt}_vs_{sec_tgt}(iou={best_iou:.2f}/{sec_iou:.2f},dist={cdist:.1f}px)"

        if ambiguous:
            stats["unjudgeable_overlap"] += 1
            labels_out[tid] = {
                "true_label": "",
                "occluded": True,
                "unjudgeable": True,
                "reason": ambig_reason,
                "candidates": [c[2] for c in candidates[:3]],
            }
        else:
            stats["judgeable_roster"] += 1
            best_proj = projected[best_tgt]
            labels_out[tid] = {
                "true_label": best_tgt,
                "occluded": bool(gt_overlap_pairs.get(best_tgt) or best_proj.get("pedestal_occluded")),
                "unjudgeable": bool(gt_overlap_pairs.get(best_tgt)),
                "reason": "gt_overlap_margin" if gt_overlap_pairs.get(best_tgt) else "unique_gt_match",
                "iou": round(best_iou, 4),
                "expected_armor_width_px": best_proj.get("max_armor_width_px", 0.0),
                "depth_m": round(float(best_proj.get("depth_m", 0.0)), 3),
            }
            if gt_overlap_pairs.get(best_tgt):
                stats["judgeable_roster"] -= 1
                stats["unjudgeable_overlap"] += 1
                labels_out[tid]["true_label"] = ""

    return labels_out, stats


def _to_cam_side(raw: Optional[str]) -> Optional[str]:
    norm = sim_eval.normalize_side(raw or "")
    if norm == "blue":
        return "B"
    if norm == "red":
        return "R"
    return None


def label_patrol_sequence(
    diag_jsonl: Path,
    gt_jsonl: Path,
    out_jsonl: Path,
    *,
    side: Optional[str] = None,
    summary_json: Optional[Path] = None,
    max_dt_ms: float = 120.0,
    robot_profile: str = "shared_2026",
    camera_profile: str = "rm27_s98_hd_offset",
    asset_cache_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Generate independent per-frame track labels JSONL for a patrol sequence."""
    if not diag_jsonl.is_file():
        raise FileNotFoundError(f"Missing diag_frames.jsonl: {diag_jsonl}")
    if not gt_jsonl.is_file():
        raise FileNotFoundError(f"Missing eval.gt.jsonl: {gt_jsonl}")

    gt_series = load_gt_series(gt_jsonl)
    max_dt_ns = int(round(max_dt_ms * 1_000_000.0))

    inferred_side = _to_cam_side(side)
    cam_prof = scp.get_camera_profile(camera_profile)
    cam: Optional[PinholeCameraModel] = PinholeCameraModel.from_profile(camera_profile, inferred_side) if inferred_side else None
    ped_boxes = (
        scp.pedestal_occlusion_boxes("blue" if inferred_side == "B" else "red", cam_prof)
        if inferred_side and cam_prof.has_pedestal
        else None
    )

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    agg = {
        "frames": 0,
        "side": sim_eval.normalize_side(inferred_side or "") if inferred_side else "",
        "robot_profile": robot_profile,
        "camera_profile": camera_profile,
        "total_tracks": 0,
        "observed_tracks": 0,
        "unobserved_lost_tracks": 0,
        "judgeable_roster": 0,
        "reject_spurious": 0,
        "unjudgeable_overlap": 0,
        "unjudgeable_no_gt": 0,
        "label_counts": {},
    }

    lines_out: List[str] = []
    with diag_jsonl.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            j = json.loads(line)
            if cam is None:
                row_side = _to_cam_side(str(j.get("side") or ""))
                if not row_side:
                    raise ValueError(f"Unable to determine camera side in {diag_jsonl}; pass --side B|R")
                inferred_side = row_side
                cam = PinholeCameraModel.from_profile(camera_profile, row_side)
                ped_boxes = (
                    scp.pedestal_occlusion_boxes("blue" if row_side == "B" else "red", cam_prof)
                    if cam_prof.has_pedestal
                    else None
                )
                agg["side"] = sim_eval.normalize_side(row_side)

            pseq = int(j.get("proc_seq", agg["frames"] + 1))
            stamp_ns = int(j.get("image_stamp_ns", 0))
            raw_tracks = j.get("tracks") or []
            # Strictly filter each track down to geometry-only inputs BEFORE labeling
            sanitized_tracks = [
                {
                    "track_id": tr["track_id"],
                    "car_box": tr.get("car_box"),
                    "observed": tr.get("observed", True),
                }
                for tr in raw_tracks
                if tr.get("track_id") is not None
            ]
            frame_gt = lookup_frame_gt(gt_series, stamp_ns, max_dt_ns=max_dt_ns)
            frame_labels, fstats = label_frame_tracks_independent(
                cam,
                sanitized_tracks,
                frame_gt,
                robot_profile=robot_profile,
                asset_cache_dir=asset_cache_dir,
                pedestal_boxes=ped_boxes,
            )

            agg["frames"] += 1
            for k in (
                "total_tracks",
                "observed_tracks",
                "unobserved_lost_tracks",
                "judgeable_roster",
                "reject_spurious",
                "unjudgeable_overlap",
                "unjudgeable_no_gt",
            ):
                agg[k] += fstats[k]
            for val in frame_labels.values():
                lbl = val["true_label"] or ("unjudgeable" if val["unjudgeable"] else "empty")
                agg["label_counts"][lbl] = agg["label_counts"].get(lbl, 0) + 1

            lines_out.append(json.dumps({"proc_seq": pseq, "tracks": frame_labels}, ensure_ascii=False))

    out_jsonl.write_text("\n".join(lines_out) + ("\n" if lines_out else ""), encoding="utf-8")
    if summary_json is not None:
        summary_json.parent.mkdir(parents=True, exist_ok=True)
        summary_json.write_text(json.dumps(agg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return agg


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Independent GT-to-camera-box track labeler for E1b evaluation")
    parser.add_argument("--diag-jsonl", type=Path, required=True)
    parser.add_argument("--gt-jsonl", type=Path, required=True)
    parser.add_argument("--out-jsonl", type=Path, required=True)
    parser.add_argument("--side", default=None, help="Camera side B or R (auto-inferred from diag if omitted)")
    parser.add_argument("--summary-json", type=Path, default=None)
    parser.add_argument("--max-dt-ms", type=float, default=120.0)
    parser.add_argument("--robot-profile", default="shared_2026", choices=rp.list_robot_profiles())
    parser.add_argument("--camera-profile", default="rm27_s98_hd_offset", choices=scp.list_camera_profiles())
    parser.add_argument("--asset-cache-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    summary = label_patrol_sequence(
        args.diag_jsonl,
        args.gt_jsonl,
        args.out_jsonl,
        side=args.side,
        summary_json=args.summary_json,
        max_dt_ms=args.max_dt_ms,
        robot_profile=args.robot_profile,
        camera_profile=args.camera_profile,
        asset_cache_dir=args.asset_cache_dir,
    )
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
