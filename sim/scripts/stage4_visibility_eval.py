#!/usr/bin/env python3
"""Stage 4 recheck independent visibility GT, 1-to-1 matching, alignment ledger & v2 stratified evaluator.

Addresses P1.1, P1.2, P1.3, and P2.2 of docs/GEMINI_STAGE_4_RECHECK.md:
  * Strict (run_id, sim_epoch, proc_seq, image_stamp_ns) alignment ledger
  * 3D raycast visibility against static CAD field meshes, pedestal/railing boxes,
    other robots' OBBs, self-body OBB, outward armor normals, and FOV bounds
  * Globally optimal 1-to-1 bipartite matching with explicit rejection gates
  * Stratified enemy/ally/role/target/color/distance/armor-width/visibility metrics
    using schema uprising.radar.stage4_ablation.v2 (explicit [num, den], null on 0 den)
  * Fair G0/G1/G2 projector comparison across candidate, final measured & id-correct sets
"""
from __future__ import annotations

import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import eval_e2_projection as e2  # noqa: E402
import label_patrol_tracks_independent as lpt  # noqa: E402
import robot_profiles as rp  # noqa: E402
import sim_armor_module as sam  # noqa: E402
import sim_camera_profiles as scp  # noqa: E402
import sim_eval  # noqa: E402


# ---------------------------------------------------------------------------
# Low-level geometry & ray-OBB / ray-AABB helpers (zero Open3D requirement)
# ---------------------------------------------------------------------------
def _rpy_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz @ ry @ rx


def _ray_aabb_hit_t(
    origin: np.ndarray,
    direction: np.ndarray,
    bmin: Sequence[float],
    bmax: Sequence[float],
    max_t: float,
    min_t: float = 1e-4,
) -> Optional[float]:
    tmin = min_t
    tmax = max_t
    for i in range(3):
        d = float(direction[i])
        o = float(origin[i])
        lo = float(bmin[i])
        hi = float(bmax[i])
        if abs(d) < 1e-12:
            if o < lo or o > hi:
                return None
        else:
            inv = 1.0 / d
            t1 = (lo - o) * inv
            t2 = (hi - o) * inv
            if t1 > t2:
                t1, t2 = t2, t1
            tmin = max(tmin, t1)
            tmax = min(tmax, t2)
            if tmin > tmax:
                return None
    if min_t < tmin < max_t:
        return tmin
    return None


def _ray_obb_hit_t(
    origin: np.ndarray,
    direction: np.ndarray,
    center_origin: np.ndarray,
    rot_wc: np.ndarray,
    bmin: Sequence[float],
    bmax: Sequence[float],
    max_t: float,
    min_t: float = 1e-4,
) -> Optional[float]:
    """Ray vs oriented box defined by local [bmin, bmax] transformed by (rot_wc, center_origin)."""
    o_loc = rot_wc.T @ (origin - center_origin)
    d_loc = rot_wc.T @ direction
    return _ray_aabb_hit_t(o_loc, d_loc, bmin, bmax, max_t, min_t=min_t)


def _bbox_iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix1 = max(float(a[0]), float(b[0]))
    iy1 = max(float(a[1]), float(b[1]))
    ix2 = min(float(a[2]), float(b[2]))
    iy2 = min(float(a[3]), float(b[3]))
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    aa = max(0.0, float(a[2]) - float(a[0])) * max(0.0, float(a[3]) - float(a[1]))
    ab = max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
    u = aa + ab - inter
    return inter / u if u > 0.0 else 0.0


def _safe_pair(num: int, den: int) -> Tuple[int, int]:
    return (int(num), int(den))


def _safe_ratio(num: int, den: int) -> Optional[float]:
    return round(num / den, 6) if den > 0 else None


# ---------------------------------------------------------------------------
# 1. Alignment ledger (P1.1)
# ---------------------------------------------------------------------------
def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    out: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for ln in fh:
            if ln.strip():
                out.append(json.loads(ln))
    return out


def align_run_logs(
    diag_path: Path,
    eval_path: Path,
    gt_path: Path,
    drops_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Align diag_frames.jsonl, eval.jsonl & eval.gt.jsonl strictly by (run_id, sim_epoch, proc_seq)."""
    diags = _load_jsonl(diag_path)
    evals = _load_jsonl(eval_path)
    drops = _load_jsonl(drops_path) if (drops_path is not None and drops_path.is_file()) else []
    part_gt = lpt.load_gt_series_partitioned(gt_path)

    diag_by_key: Dict[Tuple[str, int, int], Dict[str, Any]] = {}
    dup_diag = 0
    for r in diags:
        k = (str(r.get("run_id") or ""), int(r.get("sim_epoch", 1)), int(r.get("proc_seq", -1)))
        if k in diag_by_key:
            dup_diag += 1
        diag_by_key[k] = r

    eval_by_key: Dict[Tuple[str, int, int], Dict[str, Any]] = {}
    dup_eval = 0
    for r in evals:
        k = (str(r.get("run_id") or ""), int(r.get("sim_epoch", 1)), int(r.get("proc_seq", -1)))
        if k in eval_by_key:
            dup_eval += 1
        eval_by_key[k] = r

    diag_keys = set(diag_by_key.keys())
    eval_keys = set(eval_by_key.keys())
    matched_keys = sorted(diag_keys & eval_keys)
    diag_only = sorted(diag_keys - eval_keys)
    eval_only = sorted(eval_keys - diag_keys)

    stamp_mismatches: List[Dict[str, Any]] = []
    stamp_mismatch_eval_rows: List[Dict[str, Any]] = []
    aligned_rows: List[Tuple[Tuple[str, int, int], Dict[str, Any], Dict[str, Any]]] = []
    dt_diag_ms: List[float] = []
    dt_eval_ms: List[float] = []

    for k in matched_keys:
        dr = diag_by_key[k]
        er = eval_by_key[k]
        ds = int(dr.get("image_stamp_ns", -1))
        es = int(er.get("image_stamp_ns", ds))
        if ds != es:
            stamp_mismatches.append({"key": list(k), "diag_stamp_ns": ds, "eval_stamp_ns": es})
            stamp_mismatch_eval_rows.append(er)
        else:
            aligned_rows.append((k, dr, er))
        for rob in (er.get("robots") or {}).values():
            if rob.get("dt_prev_ms") is not None:
                dt_eval_ms.append(float(rob["dt_prev_ms"]))

    # Estimate nearest-120ms diag lookup delta inside each matching (run_id, sim_epoch) partition
    import bisect
    for k, dr, _ in aligned_rows:
        rid, ep, _ = k
        st_ns = int(dr.get("image_stamp_ns", 0))
        for (prid, pep, _tgt), (stamps, _) in part_gt["partitions"].items():
            if prid != rid or pep != ep or not stamps:
                continue
            pos = bisect.bisect_left(stamps, st_ns)
            best_dt = min(
                (abs(stamps[c] - st_ns) for c in (pos - 1, pos) if 0 <= c < len(stamps)),
                default=None,
            )
            if best_dt is not None and best_dt <= 120_000_000:
                dt_diag_ms.append(best_dt / 1e6)

    def _p95(vals: List[float]) -> Optional[float]:
        return round(float(np.percentile(np.asarray(vals, dtype=np.float64), 95)), 3) if vals else None

    all_eval_rows_for_sources = [er for _, _, er in aligned_rows] + [eval_by_key[k] for k in eval_only] + stamp_mismatch_eval_rows
    gt_sources_counter = Counter(
        str(rob.get("gt_selected_method") or rob.get("gt_source") or rob.get("gt_match_method") or "none")
        for er in all_eval_rows_for_sources
        for rob in (er.get("robots") or {}).values()
        if rob.get("gt_status") == "ok"
    )

    ledger = {
        "diag_frames": len(diags),
        "eval_frames": len(evals),
        "matched_frames": len(aligned_rows),
        "diag_only_count": len(diag_only),
        "diag_only_keys": [list(x) for x in diag_only[:20]],
        "eval_only_count": len(eval_only),
        "eval_only_keys": [list(x) for x in eval_only[:20]],
        "duplicate_diag_keys": dup_diag,
        "duplicate_eval_keys": dup_eval,
        "gt_duplicate_rows": part_gt["duplicate_rows"],
        "gt_timestamp_conflicts": part_gt["timestamp_conflicts"],
        "stamp_mismatches": len(stamp_mismatches),
        "stamp_mismatch_examples": stamp_mismatches[:10],
        "drops_count": len(drops),
        "drop_reasons": dict(Counter(str(d.get("reason") or "unknown") for d in drops)),
        "gt_sources_eval": dict(gt_sources_counter),
        "diag_nearest_120ms_dt_p50_ms": round(float(np.median(dt_diag_ms)), 3) if dt_diag_ms else None,
        "diag_nearest_120ms_dt_p95_ms": _p95(dt_diag_ms),
        "eval_bracket_dt_p50_ms": round(float(np.median(dt_eval_ms)), 3) if dt_eval_ms else None,
        "eval_bracket_dt_p95_ms": _p95(dt_eval_ms),
    }
    return {
        "ledger": ledger,
        "aligned_rows": aligned_rows,
        "eval_only_rows": [eval_by_key[k] for k in eval_only],
        "stamp_mismatch_eval_rows": stamp_mismatch_eval_rows,
        "part_gt": part_gt,
    }


# ---------------------------------------------------------------------------
# 2. 3D Raycast Visibility Engine (P1.2)
# ---------------------------------------------------------------------------
class VisibilityScene:
    """Checks 3D camera-to-robot visibility against field mesh, pedestal boxes & robot OBBs."""

    def __init__(
        self,
        cam: e2.PinholeCameraModel,
        *,
        pedestal_boxes: Optional[Sequence[Dict[str, Any]]] = None,
        field_scene: Optional[Any] = None,  # open3d RaycastingScene or None
        static_obstacle_aabbs: Optional[Sequence[Tuple[float, float, float, float, float, float]]] = None,
        has_complete_field_geometry: bool = False,
        armor_width_m: float = sam.ArmorModuleConfig.plate_w,
        armor_height_m: float = sam.ArmorModuleConfig.plate_h,
    ) -> None:
        self.cam = cam
        self.cam_pos = (-cam.R_ow.T @ cam.t_ow).astype(np.float64).reshape(3)
        self.pedestal_boxes = list(pedestal_boxes or [])
        self.field_scene = field_scene
        self.static_obstacle_aabbs = list(static_obstacle_aabbs or [])
        self.has_complete_field_geometry = bool(has_complete_field_geometry or field_scene is not None or static_obstacle_aabbs)
        self.armor_width_m = float(armor_width_m)
        self.armor_height_m = float(armor_height_m)

    def _ray_static_blockers(self, target_pts: np.ndarray) -> List[Optional[str]]:
        """Batch-check camera -> target_pts rays against pedestal boxes & static field."""
        n = len(target_pts)
        blockers: List[Optional[str]] = [None] * n
        vecs = target_pts - self.cam_pos[None, :]
        dists = np.linalg.norm(vecs, axis=1)
        dirs = vecs / np.maximum(dists[:, None], 1e-12)

        # 1. Static field Open3D BVH raycast (batched for speed)
        if self.field_scene is not None and n > 0:
            import open3d as o3d
            rays = np.hstack([np.broadcast_to(self.cam_pos, (n, 3)), dirs]).astype(np.float32)
            ans = self.field_scene.cast_rays(o3d.core.Tensor(rays))
            t_hit = ans["t_hit"].numpy()
            for i in range(n):
                th = float(t_hit[i])
                if math.isfinite(th) and 1e-3 < th < float(dists[i]) - 0.03:
                    blockers[i] = "field"

        # 2. Pure-numpy test AABBs (when used in unit tests without Open3D)
        if self.static_obstacle_aabbs:
            for i in range(n):
                if blockers[i] is not None:
                    continue
                d_lim = float(dists[i]) - 0.02
                for bx in self.static_obstacle_aabbs:
                    bmin = (bx[0], bx[2], bx[4])
                    bmax = (bx[1], bx[3], bx[5])
                    if _ray_aabb_hit_t(self.cam_pos, dirs[i], bmin, bmax, d_lim) is not None:
                        blockers[i] = "field"
                        break

        # 3. Pedestal / railing / perimeter wall boxes
        if self.pedestal_boxes:
            for i in range(n):
                if blockers[i] is not None:
                    continue
                d_lim = float(dists[i]) - 0.02
                for pb in self.pedestal_boxes:
                    if "bounds" in pb:
                        x0, x1, y0, y1, z0, z1 = pb["bounds"]
                        bmin, bmax = (x0, y0, z0), (x1, y1, z1)
                    else:
                        cx, cy, cz = pb["center"]
                        sx, sy, sz = pb["size"]
                        bmin = (cx - 0.5 * sx, cy - 0.5 * sy, cz - 0.5 * sz)
                        bmax = (cx + 0.5 * sx, cy + 0.5 * sy, cz + 0.5 * sz)
                    if _ray_aabb_hit_t(self.cam_pos, dirs[i], bmin, bmax, d_lim) is not None:
                        blockers[i] = "pedestal"
                        break
        return blockers

    def _in_fov(self, pt_w: np.ndarray) -> Optional[Tuple[float, float]]:
        uv = self.cam.project_world(float(pt_w[0]), float(pt_w[1]), float(pt_w[2]))
        if uv is None:
            return None
        u, v = uv
        if 0.0 <= u < self.cam.width and 0.0 <= v < self.cam.height:
            return (u, v)
        return None

    def evaluate_frame_visibility(
        self,
        frame_gt: Dict[str, Dict[str, Any]],
        geom_by_role: Dict[str, rp.RobotGeometrySpec],
    ) -> Dict[str, Dict[str, Any]]:
        """Compute per-target 3D body & armor visibility accounting for field, pedestal & all other robots."""
        robots: Dict[str, Dict[str, Any]] = {}
        for tgt, g in frame_gt.items():
            wx, wy = e2.referee_cm_to_world_xy(float(g["x_cm"]), float(g["y_cm"]))
            wz = float(g.get("z_cm", 0.0)) / 100.0
            rot = _rpy_matrix(float(g.get("roll", 0.0) or 0.0), float(g.get("pitch", 0.0) or 0.0), float(g.get("yaw", 0.0) or 0.0))
            geom = geom_by_role[rp.role_from_target_or_model(tgt)]
            origin = np.array([wx, wy, wz], dtype=np.float64)
            robots[tgt] = {
                "origin": origin,
                "rot": rot,
                "geom": geom,
                "gt_row": g,
            }

        # Collect all rays to batch-query Open3D BVH once per frame
        out: Dict[str, Dict[str, Any]] = {}
        ray_pts: List[np.ndarray] = []
        ray_meta: List[Tuple[str, str, str, int]] = []  # (tgt, "body"|"armor", armor_name, idx)

        for tgt, info in sorted(robots.items()):
            origin, rot, geom = info["origin"], info["rot"], info["geom"]
            x0, y0, z0 = geom.bbox_min_xyz
            x1, y1, z1 = geom.bbox_max_xyz
            cx_m, cy_m, cz_m = 0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1)
            # Inset corners slightly (15%) to probe true chassis/turret volume
            ix0, ix1 = cx_m + 0.85 * (x0 - cx_m), cx_m + 0.85 * (x1 - cx_m)
            iy0, iy1 = cy_m + 0.85 * (y0 - cy_m), cy_m + 0.85 * (y1 - cy_m)
            iz0, iz1 = max(0.03, z0 + 0.03), z1 - 0.02

            # Full 8-corner bbox projection for matching
            us, vs = [], []
            for lx in (x0, x1):
                for ly in (y0, y1):
                    for lz in (z0, z1):
                        pw = origin + rot @ np.array([lx, ly, lz], dtype=np.float64)
                        uv = self.cam.project_world(float(pw[0]), float(pw[1]), float(pw[2]))
                        if uv is not None:
                            us.append(uv[0])
                            vs.append(uv[1])
            bbox = None
            if len(us) >= 4:
                u1 = max(0.0, min(float(self.cam.width), min(us)))
                v1 = max(0.0, min(float(self.cam.height), min(vs)))
                u2 = max(0.0, min(float(self.cam.width), max(us)))
                v2 = max(0.0, min(float(self.cam.height), max(vs)))
                if u2 > u1 + 1.0 and v2 > v1 + 1.0:
                    bbox = (u1, v1, u2, v2)

            c_w = origin + rot @ np.array([cx_m, cy_m, cz_m], dtype=np.float64)
            center_uv = self.cam.project_world(float(c_w[0]), float(c_w[1]), float(c_w[2]))
            depth_m = float(np.linalg.norm(c_w - self.cam_pos))

            body_pts = [c_w]
            for lx in (ix0, ix1):
                for ly in (iy0, iy1):
                    for lz in (iz0, iz1):
                        body_pts.append(origin + rot @ np.array([lx, ly, lz], dtype=np.float64))

            body_in_fov = 0
            for bi, bp in enumerate(body_pts):
                if self._in_fov(bp) is not None:
                    body_in_fov += 1
                    ray_pts.append(bp)
                    ray_meta.append((tgt, "body", "", bi))

            armor_info: Dict[str, Dict[str, Any]] = {}
            for m in geom.armor_mounts_local:
                rm = _rpy_matrix(float(m.roll), float(m.pitch), float(m.yaw))
                a_w = origin + rot @ np.array([m.cx, m.cy, m.cz], dtype=np.float64)
                n_w = rot @ rm[:, 0]
                to_cam = self.cam_pos - a_w
                dot_cam = float(np.dot(n_w, to_cam))
                y_w = rot @ rm[:, 1]
                z_w = rot @ rm[:, 2]
                # Outward-facing check
                facing = dot_cam > 0.0
                p_l = a_w - 0.5 * self.armor_width_m * y_w
                p_r = a_w + 0.5 * self.armor_width_m * y_w
                uv_l = self.cam.project_world(float(p_l[0]), float(p_l[1]), float(p_l[2]))
                uv_r = self.cam.project_world(float(p_r[0]), float(p_r[1]), float(p_r[2]))
                w_px = math.hypot(uv_r[0] - uv_l[0], uv_r[1] - uv_l[1]) if (uv_l and uv_r) else 0.0
                samples = []
                in_fov_corners = []
                if facing:
                    bias = 0.03 * n_w
                    offsets = [
                        (0.0, 0.0),
                        (-0.5 * self.armor_width_m, -0.5 * self.armor_height_m),
                        (0.5 * self.armor_width_m, -0.5 * self.armor_height_m),
                        (0.5 * self.armor_width_m, 0.5 * self.armor_height_m),
                        (-0.5 * self.armor_width_m, 0.5 * self.armor_height_m),
                    ]
                    for oi, (dy, dz) in enumerate(offsets):
                        sp = a_w + bias + dy * y_w + dz * z_w
                        uv_s = self._in_fov(sp)
                        if uv_s is not None:
                            in_fov_corners.append(uv_s)
                            samples.append(sp)
                            ray_pts.append(sp)
                            ray_meta.append((tgt, "armor", m.name, oi))
                armor_info[m.name] = {
                    "facing": facing,
                    "dot_cam": round(dot_cam / max(float(np.linalg.norm(to_cam)), 1e-6), 4),
                    "width_px": round(float(w_px), 3),
                    "center_uv": self.cam.project_world(float(a_w[0]), float(a_w[1]), float(a_w[2])),
                    "corners_uv": in_fov_corners,
                    "in_fov_samples": len(samples),
                    "clear_samples": 0,
                    "blockers": [],
                }

            out[tgt] = {
                "bbox": bbox,
                "center_uv": center_uv,
                "depth_m": round(depth_m, 3),
                "body_total_samples": len(body_pts),
                "body_in_fov_samples": body_in_fov,
                "body_clear_samples": 0,
                "body_blockers": [],
                "armors": armor_info,
            }

        if ray_pts:
            pts_arr = np.asarray(ray_pts, dtype=np.float64)
            static_blockers = self._ray_static_blockers(pts_arr)
            # Also check inter-robot OBB occlusion and self-body OBB occlusion for armors
            for idx, (tgt, kind, aname, _) in enumerate(ray_meta):
                blocker = static_blockers[idx]
                pt = pts_arr[idx]
                vec = pt - self.cam_pos
                dist = float(np.linalg.norm(vec))
                d = vec / max(dist, 1e-12)
                if blocker is None:
                    # Other robots
                    for otgt, oinfo in robots.items():
                        if otgt == tgt:
                            continue
                        og = oinfo["geom"]
                        if _ray_obb_hit_t(self.cam_pos, d, oinfo["origin"], oinfo["rot"], og.bbox_min_xyz, og.bbox_max_xyz, dist - 0.02) is not None:
                            blocker = "robot"
                            break
                if blocker is None and kind == "armor":
                    # Self-body OBB occlusion (e.g. armor tucked behind turret/bumper)
                    si = robots[tgt]
                    sg = si["geom"]
                    # Slightly shrink self-body along XY so flush bumper-mounted armor doesn't false-hit
                    bmin_s = (sg.bbox_min_xyz[0] * 0.85, sg.bbox_min_xyz[1] * 0.85, sg.bbox_min_xyz[2] + 0.02)
                    bmax_s = (sg.bbox_max_xyz[0] * 0.85, sg.bbox_max_xyz[1] * 0.85, sg.bbox_max_xyz[2] - 0.01)
                    if _ray_obb_hit_t(self.cam_pos, d, si["origin"], si["rot"], bmin_s, bmax_s, dist - 0.04) is not None:
                        blocker = "self"

                if kind == "body":
                    if blocker is None:
                        out[tgt]["body_clear_samples"] += 1
                    else:
                        out[tgt]["body_blockers"].append(blocker)
                else:
                    if blocker is None:
                        out[tgt]["armors"][aname]["clear_samples"] += 1
                    else:
                        out[tgt]["armors"][aname]["blockers"].append(blocker)

        # Summarize per-target ratios and visibility class
        for tgt, rec in out.items():
            b_tot = max(1, rec["body_total_samples"])
            b_fov = rec["body_in_fov_samples"]
            b_clr = rec["body_clear_samples"]
            rec["body_in_fov_ratio"] = round(b_fov / b_tot, 4)
            rec["body_visible_ratio"] = round(b_clr / b_tot, 4)

            max_a_ratio = 0.0
            max_vis_w_px = 0.0
            vis_armor_names: List[str] = []
            facing_any = False
            for aname, ai in rec["armors"].items():
                if ai["facing"]:
                    facing_any = True
                ratio = ai["clear_samples"] / 5.0 if ai["facing"] else 0.0
                ai["visible_ratio"] = round(ratio, 4)
                if ratio > max_a_ratio:
                    max_a_ratio = ratio
                if ratio >= 0.40:
                    vis_armor_names.append(aname)
                    if ai["width_px"] > max_vis_w_px:
                        max_vis_w_px = ai["width_px"]
            rec["armor_visible_ratio"] = round(max_a_ratio, 4)
            rec["visible_armors"] = vis_armor_names
            rec["max_visible_armor_width_px"] = round(max_vis_w_px, 3)
            rec["armor_facing_any"] = facing_any
            rec["max_armor_width_px"] = round(max((a["width_px"] for a in rec["armors"].values() if a["facing"]), default=0.0), 3)

            if b_fov == 0 or rec["bbox"] is None:
                vcls = "out_of_fov"
            elif not self.has_complete_field_geometry:
                vcls = "unknown"
            elif b_clr / b_tot >= 0.50:
                vcls = "visible"
            elif b_clr > 0:
                vcls = "partial"
            else:
                cnt = Counter(rec["body_blockers"])
                top = cnt.most_common(1)[0][0] if cnt else "field"
                vcls = f"occluded_{top}"
            rec["visibility_class"] = vcls
            rec["body_is_visible"] = vcls in ("visible", "partial")
            rec["armor_is_visible"] = bool(vis_armor_names) and self.has_complete_field_geometry
        return out


# ---------------------------------------------------------------------------
# 3. Globally optimal 1-to-1 bipartite matching with rejection gates (P1.2)
# ---------------------------------------------------------------------------
def _hungarian_min_cost(cost: np.ndarray) -> List[Tuple[int, int]]:
    """Pure-numpy Hungarian algorithm for rectangular cost matrix (M x N)."""
    m, n = cost.shape
    if m == 0 or n == 0:
        return []
    transposed = False
    c = cost.copy().astype(np.float64)
    if m > n:
        c = c.T
        m, n = c.shape
        transposed = True
    u = np.zeros(m + 1, dtype=np.float64)
    v = np.zeros(n + 1, dtype=np.float64)
    p = np.zeros(n + 1, dtype=np.int64)
    way = np.zeros(n + 1, dtype=np.int64)
    for i in range(1, m + 1):
        p[0] = i
        j0 = 0
        minv = np.full(n + 1, np.inf, dtype=np.float64)
        used = np.zeros(n + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = np.inf
            j1 = 0
            for j in range(1, n + 1):
                if not used[j]:
                    cur = c[i0 - 1, j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    pairs: List[Tuple[int, int]] = []
    for j in range(1, n + 1):
        if p[j] > 0:
            r, col = int(p[j] - 1), int(j - 1)
            pairs.append((col, r) if transposed else (r, col))
    return pairs


def match_car_boxes_one_to_one(
    det_boxes: Sequence[Sequence[float]],
    gt_vis: Dict[str, Dict[str, Any]],
    *,
    min_iou: float = 0.12,
    pad_frac: float = 0.12,
) -> Dict[str, Any]:
    """One-to-one Hungarian matching between car detections and visible GT targets with rejection gates."""
    eligible_targets = [
        t for t, v in sorted(gt_vis.items())
        if v.get("bbox") is not None and v.get("visibility_class") in ("visible", "partial", "unknown")
    ]
    n_det = len(det_boxes)
    n_gt = len(eligible_targets)
    if n_det == 0 or n_gt == 0:
        return {"gt_to_det": {}, "det_to_gt": {}, "unmatched_dets": list(range(n_det))}

    # Square padded matrix with BIG penalty = reject
    REJECT_COST = 1e6
    sz = max(n_det, n_gt)
    cost = np.full((n_det, n_gt), REJECT_COST, dtype=np.float64)
    for di, db in enumerate(det_boxes):
        dbox = (float(db[0]), float(db[1]), float(db[2]), float(db[3]))
        dx = 0.5 * (dbox[0] + dbox[2])
        dy = 0.5 * (dbox[1] + dbox[3])
        ddiag = math.hypot(max(1.0, dbox[2] - dbox[0]), max(1.0, dbox[3] - dbox[1]))
        for gi, tgt in enumerate(eligible_targets):
            gb = gt_vis[tgt]["bbox"]
            iou = _bbox_iou(dbox, gb)
            cuv = gt_vis[tgt].get("center_uv")
            inside = False
            cdist = 1e9
            if cuv is not None:
                cu, cv = float(cuv[0]), float(cuv[1])
                cdist = math.hypot(cu - dx, cv - dy)
                inside = lpt._point_in_expanded_box(cu, cv, dbox, pad_frac=pad_frac)
            if iou >= min_iou or (inside and cdist <= 0.55 * ddiag):
                # Lower cost = higher IoU + closer center
                score = iou + max(0.0, 1.0 - cdist / max(20.0, ddiag)) * 0.25
                cost[di, gi] = 10.0 - score

    # Pad with dummy columns so any detection can be left unmatched rather than forced onto reject edge
    aug = np.full((n_det, n_gt + n_det), 50.0, dtype=np.float64)
    aug[:, :n_gt] = cost
    raw_pairs = _hungarian_min_cost(aug)
    gt_to_det: Dict[str, Tuple[int, float]] = {}
    det_to_gt: Dict[int, Tuple[str, float]] = {}
    for di, gi in raw_pairs:
        if gi < n_gt and cost[di, gi] < REJECT_COST * 0.5:
            tgt = eligible_targets[gi]
            iou = round(_bbox_iou(det_boxes[di], gt_vis[tgt]["bbox"]), 4)
            gt_to_det[tgt] = (di, iou)
            det_to_gt[di] = (tgt, iou)
    unmatched = [i for i in range(n_det) if i not in det_to_gt]
    return {"gt_to_det": gt_to_det, "det_to_gt": det_to_gt, "unmatched_dets": unmatched}


def _armor_plate_bbox_from_corners(corners_uv: Sequence[Sequence[float]]) -> Optional[Tuple[float, float, float, float]]:
    if not corners_uv:
        return None
    us = [float(p[0]) for p in corners_uv]
    vs = [float(p[1]) for p in corners_uv]
    u1, u2 = min(us), max(us)
    v1, v2 = min(vs), max(vs)
    if u2 <= u1 or v2 <= v1:
        return None
    return (u1, v1, u2, v2)


def _point_in_box(u: float, v: float, box: Sequence[float], pad_px: float = 2.0) -> bool:
    return (float(box[0]) - pad_px) <= u <= (float(box[2]) + pad_px) and (float(box[1]) - pad_px) <= v <= (float(box[3]) + pad_px)


def _visible_plate_bboxes(vi: Dict[str, Any]) -> List[Tuple[str, Tuple[float, float, float, float]]]:
    vis_plates: List[Tuple[str, Tuple[float, float, float, float]]] = []
    for aname, ai in sorted((vi.get("armors") or {}).items()):
        if ai.get("facing") and float(ai.get("visible_ratio", 0.0)) > 0.0 and float(ai.get("width_px", 0.0)) > 0.0:
            bb = _armor_plate_bbox_from_corners(ai.get("corners_uv") or [])
            if bb is not None:
                vis_plates.append((aname, bb))
    return vis_plates


def match_armor_boxes_one_to_one(
    det_armors: Sequence[Dict[str, Any]],
    vis_map: Dict[str, Dict[str, Any]],
    true_tgt: str,
    *,
    iou_thresholds: Sequence[float] = (0.05, 0.15, 0.30),
    primary_iou: float = 0.15,
) -> Dict[str, Any]:
    """Match detected armor boxes on a track 1-to-1 against visible facing GT armor plates of true_tgt."""
    vi = vis_map.get(true_tgt) or {}
    vis_plates = _visible_plate_bboxes(vi)

    # Neighbor armor plates for cross-car contamination counting
    neighbor_plates: List[Tuple[str, Tuple[float, float, float, float]]] = []
    for otgt, ovi in sorted(vis_map.items()):
        if otgt == true_tgt:
            continue
        for ai in (ovi.get("armors") or {}).values():
            if ai.get("facing") and float(ai.get("visible_ratio", 0.0)) > 0.0:
                bb = _armor_plate_bbox_from_corners(ai.get("corners_uv") or [])
                if bb is not None:
                    neighbor_plates.append((otgt, bb))

    det_boxes = [tuple(float(x) for x in am["box"]) for am in det_armors if am.get("box") and len(am["box"]) == 4]

    def _run_thr(thr: float) -> Tuple[int, set[int]]:
        if not det_boxes or not vis_plates:
            return 0, set()
        nd, np_ = len(det_boxes), len(vis_plates)
        cost = np.full((nd, np_ + nd), 10.0, dtype=np.float64)
        for di, db in enumerate(det_boxes):
            dcx, dcy = 0.5 * (db[0] + db[2]), 0.5 * (db[1] + db[3])
            for pi, (_, pb) in enumerate(vis_plates):
                iou = _bbox_iou(db, pb)
                pcx, pcy = 0.5 * (pb[0] + pb[2]), 0.5 * (pb[1] + pb[3])
                center_ok = _point_in_box(dcx, dcy, pb, pad_px=2.0) and _point_in_box(pcx, pcy, db, pad_px=2.0)
                if iou >= thr or (thr <= 0.15 and center_ok):
                    cost[di, pi] = 1.0 - iou
        assigned = _hungarian_min_cost(cost)
        matched_di: set[int] = set()
        hits = 0
        for r, c in assigned:
            if c < np_ and cost[r, c] < 5.0:
                hits += 1
                matched_di.add(r)
        return hits, matched_di

    by_thr: Dict[str, int] = {}
    primary_hits = 0
    primary_matched_di: set[int] = set()
    for thr in iou_thresholds:
        h, mdi = _run_thr(float(thr))
        by_thr[f"{thr:.2f}"] = h
        if abs(float(thr) - float(primary_iou)) < 1e-6:
            primary_hits = h
            primary_matched_di = mdi

    neighbor_hits = 0
    off_plate_fps = 0
    for di, db in enumerate(det_boxes):
        if di in primary_matched_di:
            continue
        hit_nb = False
        for _, nb in neighbor_plates:
            if _bbox_iou(db, nb) >= 0.05:
                hit_nb = True
                break
        if hit_nb:
            neighbor_hits += 1
        else:
            off_plate_fps += 1

    return {
        "visible_plate_count": len(vis_plates),
        "det_armor_count": len(det_boxes),
        "matched_plates_primary": primary_hits,
        "matched_plates_by_iou": by_thr,
        "neighbor_armor_in_roi": neighbor_hits,
        "off_plate_fps": off_plate_fps,
        "multi_box_same_car": max(0, len(det_boxes) - 1) if (len(det_boxes) > 1 and primary_hits > 0 and neighbor_hits == 0) else 0,
    }


# ---------------------------------------------------------------------------
# 4. Stratified v3 slice accumulator (S5.0 denominator-subset invariant)
# ---------------------------------------------------------------------------
def _checked_ratio(num: int, den: int, label: str = "") -> Dict[str, Any]:
    if not (0 <= num <= den):
        raise ValueError(f"Denominator-subset invariant violated for {label}: num={num} > den={den}")
    return {"num": num, "den": den, "rate": _safe_ratio(num, den)}


class _SliceAgg:
    def __init__(self) -> None:
        self.N = 0
        self.G = 0
        self.diag_present_slots = 0
        self.G_with_diag = 0
        self.missing_diag = 0
        self.visible_body_gt = 0
        self.visible_body_strict_gt = 0
        self.visible_armor_gt = 0
        self.visible_armor_strict_gt = 0
        self.car_hits = 0
        self.car_hits_all_diag = 0
        self.car_hits_strict_gt = 0
        self.car_hits_visible_body = 0
        self.armor_queried = 0
        self.armor_nonempty = 0
        self.visible_armor_car_hits = 0
        self.visible_armor_plates_visible = 0
        self.queried_visible_armor_plates = 0
        self.visible_armor_plates_matched = 0
        self.visible_armor_plates_matched_by_iou: Dict[str, int] = {"0.05": 0, "0.15": 0, "0.30": 0}
        self.neighbor_armor_in_roi = 0
        self.off_plate_fps = 0
        self.multi_box_same_car = 0
        self.unqueried_visible_armor = 0
        self.off_frame = 0
        self.occluded = 0
        self.unknown_vis = 0
        self.low_px_lt16 = 0
        self.id_judgeable = 0
        self.id_correct = 0
        self.M = 0
        self.P = 0
        self.err_lt80 = 0
        self.err_80_160 = 0
        self.err_ge160 = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "N": self.N,
            "G": self.G,
            "diag_present_slots": self.diag_present_slots,
            "G_with_diag": self.G_with_diag,
            "missing_diag": self.missing_diag,
            "visible_body_gt": self.visible_body_gt,
            "visible_body_strict_gt": self.visible_body_strict_gt,
            "visible_armor_gt": self.visible_armor_gt,
            "visible_armor_strict_gt": self.visible_armor_strict_gt,
            "car_hits": self.car_hits_strict_gt,
            "car_hits_all_diag": self.car_hits_all_diag,
            "car_hits_visible_body": self.car_hits_visible_body,
            "armor_queried": self.armor_queried,
            "armor_nonempty": self.armor_nonempty,
            "visible_armor_car_hits": self.visible_armor_car_hits,
            "visible_armor_plates_visible": self.visible_armor_plates_visible,
            "queried_visible_armor_plates": self.queried_visible_armor_plates,
            "visible_armor_plates_matched": self.visible_armor_plates_matched,
            "visible_armor_plates_matched_by_iou": dict(self.visible_armor_plates_matched_by_iou),
            "neighbor_armor_in_roi": self.neighbor_armor_in_roi,
            "off_plate_fps": self.off_plate_fps,
            "multi_box_same_car": self.multi_box_same_car,
            "unqueried_visible_armor": self.unqueried_visible_armor,
            "off_frame": self.off_frame,
            "occluded": self.occluded,
            "unknown_vis": self.unknown_vis,
            "low_px_lt16": self.low_px_lt16,
            "id_judgeable": self.id_judgeable,
            "id_correct": self.id_correct,
            "M": self.M,
            "P": self.P,
            "err_lt80": self.err_lt80,
            "err_80_160": self.err_80_160,
            "err_ge160": self.err_ge160,
            "car_recall_visible": _checked_ratio(self.car_hits_visible_body, self.visible_body_gt, "car_recall_visible"),
            "car_recall_all_gt": _checked_ratio(self.car_hits_strict_gt, self.G, "car_recall_all_gt"),
            "car_recall_strict_gt_diag": _checked_ratio(self.car_hits_strict_gt, self.G_with_diag, "car_recall_strict_gt_diag"),
            "query_nonempty_rate": _checked_ratio(self.armor_nonempty, self.armor_queried, "query_nonempty_rate"),
            "visible_armor_car_hit_rate": _checked_ratio(self.visible_armor_car_hits, self.visible_armor_gt, "visible_armor_car_hit_rate"),
            "visible_armor_plate_hit_rate": _checked_ratio(self.visible_armor_plates_matched, self.visible_armor_plates_visible, "visible_armor_plate_hit_rate"),
            "queried_visible_armor_plate_hit_rate": _checked_ratio(self.visible_armor_plates_matched, self.queried_visible_armor_plates, "queried_visible_armor_plate_hit_rate"),
            # Legacy v2 key retained as alias of strict 1-to-1 car-frame visible armor hit rate (NEVER nonempty/visible!)
            "visible_armor_recall": _checked_ratio(self.visible_armor_car_hits, self.visible_armor_gt, "visible_armor_recall"),
            "id_acc": _checked_ratio(self.id_correct, self.id_judgeable, "id_acc"),
            "coverage": _checked_ratio(self.P, self.G, "coverage"),
            "pair_rate": _checked_ratio(self.P, self.M, "pair_rate"),
            "lt80_over_G": _checked_ratio(self.err_lt80, self.G, "lt80_over_G"),
            "lt80_over_N": _checked_ratio(self.err_lt80, self.N, "lt80_over_N"),
        }


def _width_bucket(wpx: float) -> str:
    if wpx <= 0.0:
        return "0px_hidden"
    if wpx < 16.0:
        return "<16px"
    if wpx < 24.0:
        return "16-23px"
    return ">=24px"


def _dist_bucket(d_m: float) -> str:
    return "near_<14m" if d_m < 14.0 else "far_>=14m"


def _vis_bucket(vcls: str) -> str:
    if vcls == "visible":
        return "visible"
    if vcls == "partial":
        return "partial"
    if vcls.startswith("occluded"):
        return "occluded"
    return vcls


def _summarize_err_list(vals: List[float]) -> Dict[str, Any]:
    if not vals:
        return {"count": 0, "mean_cm": None, "p50_cm": None, "p95_cm": None, "ge_160_count": 0}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "count": int(len(arr)),
        "mean_cm": round(float(arr.mean()), 3),
        "p50_cm": round(float(np.percentile(arr, 50)), 3),
        "p95_cm": round(float(np.percentile(arr, 95)), 3),
        "ge_160_count": int((arr >= 160.0).sum()),
    }


# ---------------------------------------------------------------------------
# 5. Fair G0/G1/G2 projector comparison (P2.2)
# ---------------------------------------------------------------------------
def _surface_bucket(z_m: float, slope_deg: float) -> str:
    if slope_deg > 5.0:
        return "ramp"
    return "elevated_cad8" if z_m >= 0.12 else "ground_cad0"


def evaluate_projectors_fair(
    samples: Sequence[Dict[str, Any]],
    side: str,
    camera_profile: str,
    cal_npy_path: Path,
    field_audit: Any,
    g2_bundle: Optional[Any],
    mask_img: np.ndarray,
) -> Dict[str, Any]:
    """Compare G0/G1/G2 strictly on identical valid finite non-placeholder pixels across 3 sets & 3 surfaces."""
    if not cal_npy_path.is_file():
        raise FileNotFoundError(f"Missing calibration matrix {cal_npy_path}; refusing fallback to legacy calibration")
    h_arr = np.load(str(cal_npy_path))
    cam = e2.PinholeCameraModel.from_profile(camera_profile, side)
    g0 = e2.Homography2LayerProjector(side, h_pair=h_arr, mask_img=mask_img)
    g1 = e2.LocalTerrainPlanesProjector(cam, audit=field_audit, mask_img=mask_img)
    g2 = e2.RayMeshOpen3DProjector(cam, g2_bundle) if g2_bundle is not None else None
    projs = [("G0", g0)] + ([("G1", g1)] if field_audit is not None else []) + ([("G2", g2)] if g2 is not None else [])

    def _eval_subset(sub: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        indiv: Dict[str, List[float]] = {k: [] for k, _ in projs}
        fails: Dict[str, Counter[str]] = {k: Counter() for k, _ in projs}
        common: Dict[str, List[float]] = {k: [] for k, _ in projs}
        by_surf: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: {k: [] for k, _ in projs})
        dropped_rows: List[Dict[str, Any]] = []
        per_robot_delta: Dict[str, List[float]] = defaultdict(list)

        for s in sub:
            u, v = float(s["u"]), float(s["v"])
            if not (math.isfinite(u) and math.isfinite(v)) or (abs(u) < 1e-6 and abs(v) < 1e-6):
                continue
            gt_xy = (float(s["gt_x_cm"]), float(s["gt_y_cm"]))
            surf = str(s.get("surface") or "ground_cad0")
            res_map = {}
            for pname, pr in projs:
                r = pr.project(u, v)
                if r.ok and r.referee_xy_cm is not None and all(math.isfinite(c) for c in r.referee_xy_cm):
                    err = math.hypot(r.referee_xy_cm[0] - gt_xy[0], r.referee_xy_cm[1] - gt_xy[1])
                    indiv[pname].append(err)
                    res_map[pname] = err
                else:
                    fails[pname][str(r.invalid_reason or "invalid")] += 1
                    res_map[pname] = None
            if len(res_map) == len(projs) and all(val is not None for val in res_map.values()):
                for pname, _ in projs:
                    common[pname].append(res_map[pname])
                    by_surf[surf][pname].append(res_map[pname])
                if "G0" in res_map and "G2" in res_map:
                    per_robot_delta[s["target"]].append(res_map["G2"] - res_map["G0"])
            else:
                dropped_rows.append({
                    "proc_seq": s.get("proc_seq"),
                    "target": s.get("target"),
                    "px": [round(u, 2), round(v, 2)],
                    "reasons": {pn: ("ok" if res_map[pn] is not None else "failed") for pn, _ in projs},
                })
        return {
            "input_count": len(sub),
            "common_valid_count": len(common["G0"]) if "G0" in common else 0,
            "individual": {k: _summarize_err_list(v) for k, v in indiv.items()},
            "common": {k: _summarize_err_list(v) for k, v in common.items()},
            "failure_reasons": {k: dict(v) for k, v in fails.items()},
            "by_surface_common": {
                sf: {k: _summarize_err_list(vals) for k, vals in d.items()}
                for sf, d in sorted(by_surf.items())
            },
            "ramp_samples_present": len(by_surf.get("ramp", {}).get("G0", [])) > 0,
            "per_robot_mean_delta_g2_minus_g0_cm": {
                t: round(float(np.mean(vs)), 3) for t, vs in sorted(per_robot_delta.items())
            },
            "dropped_sample_count": len(dropped_rows),
            "dropped_examples": dropped_rows[:12],
        }

    return {
        "candidate_px": _eval_subset(samples),
        "final_measured": _eval_subset([s for s in samples if s.get("final_state") == "measured"]),
        "id_correct_measured": _eval_subset([s for s in samples if s.get("final_state") == "measured" and s.get("id_correct")]),
    }


# ---------------------------------------------------------------------------
# 6. Full run evaluation (v2 schema)
# ---------------------------------------------------------------------------
def evaluate_run_v2(
    run_dir: Path,
    *,
    side: str,
    robot_profile: str,
    camera_profile: str,
    field_audit: Optional[Any] = None,
    field_scene: Optional[Any] = None,
    g2_bundle: Optional[Any] = None,
    require_isolated_cal: bool = False,
    has_complete_field_geometry: Optional[bool] = None,
) -> Dict[str, Any]:
    diag_path = run_dir / "diag" / "diag_frames.jsonl"
    eval_path = run_dir / "eval.jsonl"
    gt_path = run_dir / "eval.gt.jsonl"
    drops_path = run_dir / "eval.drops.jsonl"
    if not eval_path.is_file() or not gt_path.is_file():
        raise FileNotFoundError(f"Missing eval/gt JSONL in {run_dir}")

    side_u = "B" if str(side).strip().lower() in ("b", "blue") else "R"
    side_key = "blue" if side_u == "B" else "red"
    enemy_prefix = "R" if side_u == "B" else "B"
    ally_prefix = "B" if side_u == "B" else "R"

    cam_prof = scp.get_camera_profile(camera_profile)
    cam = e2.PinholeCameraModel.from_profile(camera_profile, side_u)
    ped_boxes = scp.pedestal_occlusion_boxes(side_key, cam_prof) if cam_prof.has_pedestal else []
    geom_by_role = {r: rp.get_robot_geometry_spec(robot_profile, r) for r in ("1", "3", "4", "7")}
    is_large_armor = robot_profile in ("basic", "angle15_large")
    vis_scene = VisibilityScene(
        cam,
        pedestal_boxes=ped_boxes,
        field_scene=field_scene,
        has_complete_field_geometry=(field_scene is not None if has_complete_field_geometry is None else bool(has_complete_field_geometry)),
        armor_width_m=0.195 if is_large_armor else 0.14,
        armor_height_m=0.155 if is_large_armor else 0.125,
    )

    aligned = align_run_logs(diag_path, eval_path, gt_path, drops_path)
    part_gt = aligned["part_gt"]

    # Slices
    overall = _SliceAgg()
    enemy = _SliceAgg()
    ally = _SliceAgg()
    by_role: Dict[str, _SliceAgg] = defaultdict(_SliceAgg)
    by_target: Dict[str, _SliceAgg] = defaultdict(_SliceAgg)
    by_color: Dict[str, _SliceAgg] = defaultdict(_SliceAgg)
    by_dist: Dict[str, _SliceAgg] = defaultdict(_SliceAgg)
    by_width: Dict[str, _SliceAgg] = defaultdict(_SliceAgg)
    by_vis: Dict[str, _SliceAgg] = defaultdict(_SliceAgg)

    g_samples: List[Dict[str, Any]] = []
    raw_confusion: Counter[str] = Counter()
    final_confusion: Counter[str] = Counter()
    last_good_ns: Dict[Tuple[int, str], int] = {}
    max_gap_s: Dict[str, float] = defaultdict(float)
    first_eval_ns: Dict[Tuple[int, str], int] = {}
    last_eval_ns: Dict[Tuple[int, str], int] = {}
    e2e_errs: List[float] = []
    enemy_errs: List[float] = []

    def _add_slices(tgt: str, d_b: str, w_b: str, v_b: str) -> List[_SliceAgg]:
        role = rp.role_from_target_or_model(tgt)
        col = tgt[0]
        return [
            overall,
            enemy if col == enemy_prefix else ally,
            by_role[role],
            by_target[tgt],
            by_color[col],
            by_dist[d_b],
            by_width[w_b],
            by_vis[v_b],
        ]

    # Retain ALL eval rows in E2E ledger: aligned, eval_only, and stamp-mismatched (dr=None for latter two)
    eval_rows_for_e2e = [(k, dr, er) for k, dr, er in aligned["aligned_rows"]]
    eval_only_rows = [
        ((str(er.get("run_id") or ""), int(er.get("sim_epoch", 1)), int(er.get("proc_seq", -1))), None, er)
        for er in aligned["eval_only_rows"]
    ]
    mismatch_rows = [
        ((str(er.get("run_id") or ""), int(er.get("sim_epoch", 1)), int(er.get("proc_seq", -1))), None, er)
        for er in aligned["stamp_mismatch_eval_rows"]
    ]

    for (rid, ep, pseq), dr, er in sorted(eval_rows_for_e2e + eval_only_rows + mismatch_rows, key=lambda x: (x[0][0], x[0][1], x[0][2])):
        st_ns = int(er.get("image_stamp_ns", 0))
        robots_eval = er.get("robots") or {}
        # Partitioned 120ms GT lookup strictly for visibility geometry (independent of vision/tracker)
        frame_gt = lpt.lookup_frame_gt_partitioned(part_gt, st_ns, run_id=rid, sim_epoch=ep, max_dt_ns=120_000_000)
        vis_map = vis_scene.evaluate_frame_visibility(frame_gt, geom_by_role) if frame_gt else {}

        car_match = {"gt_to_det": {}, "det_to_gt": {}}
        track_match = {"gt_to_det": {}, "det_to_gt": {}}
        tracks_by_idx: List[Dict[str, Any]] = []
        track_idx_by_gt: Dict[str, int] = {}
        if dr is not None:
            raw_cars = [c["box"] for c in (dr.get("raw_car_detections") or []) if c.get("box")]
            car_match = match_car_boxes_one_to_one(raw_cars, vis_map)
            tracks_by_idx = [t for t in (dr.get("tracks") or []) if t.get("observed", True) is not False and t.get("car_box")]
            track_match = match_car_boxes_one_to_one([t["car_box"] for t in tracks_by_idx], vis_map)
            for gt_t, (ti_m, _iou_m) in track_match["gt_to_det"].items():
                track_idx_by_gt[gt_t] = ti_m

        for tgt, rev in robots_eval.items():
            vi = vis_map.get(tgt)
            d_b = _dist_bucket(vi["depth_m"]) if vi else "unknown"
            w_px = vi["max_visible_armor_width_px"] if (vi and vi["max_visible_armor_width_px"] > 0) else (vi["max_armor_width_px"] if vi else 0.0)
            w_b = _width_bucket(w_px)
            v_b = _vis_bucket(vi["visibility_class"]) if vi else "unknown"
            sls = _add_slices(tgt, d_b, w_b, v_b)
            for s in sls:
                s.N += 1

            has_diag = dr is not None
            gt_ok = rev.get("gt_status") == "ok"
            if has_diag:
                for s in sls:
                    s.diag_present_slots += 1
            else:
                for s in sls:
                    s.missing_diag += 1

            if gt_ok:
                for s in sls:
                    s.G += 1
                    if has_diag:
                        s.G_with_diag += 1
                ek = (ep, tgt)
                if ek not in first_eval_ns:
                    first_eval_ns[ek] = st_ns
                last_eval_ns[ek] = st_ns

            # Visibility diagnostics (only on slots with diag so numerator & denominator stay nested!)
            if vi:
                vcls = vi["visibility_class"]
                if vcls == "out_of_fov":
                    for s in sls:
                        s.off_frame += 1
                elif vcls.startswith("occluded"):
                    for s in sls:
                        s.occluded += 1
                elif vcls == "unknown":
                    for s in sls:
                        s.unknown_vis += 1
                if 0.0 < w_px < 16.0:
                    for s in sls:
                        s.low_px_lt16 += 1

            if has_diag:
                body_vis = bool(vi and vi["body_is_visible"])
                armor_vis = bool(vi and vi["armor_is_visible"])
                if body_vis:
                    for s in sls:
                        s.visible_body_gt += 1
                        if gt_ok:
                            s.visible_body_strict_gt += 1
                if armor_vis:
                    n_vis_plates = len(_visible_plate_bboxes(vi)) if vi else 0
                    for s in sls:
                        s.visible_armor_gt += 1
                        s.visible_armor_plates_visible += n_vis_plates
                        if gt_ok:
                            s.visible_armor_strict_gt += 1
                    if tgt not in track_idx_by_gt or not tracks_by_idx[track_idx_by_gt[tgt]].get("armor_queried"):
                        for s in sls:
                            s.unqueried_visible_armor += 1

                if tgt in car_match["gt_to_det"]:
                    for s in sls:
                        s.car_hits_all_diag += 1
                        if gt_ok:
                            s.car_hits_strict_gt += 1
                        if body_vis:
                            s.car_hits_visible_body += 1

            is_measured = rev.get("state") == "measured"
            if is_measured:
                for s in sls:
                    s.M += 1
                if gt_ok and rev.get("err_cm") is not None:
                    err = float(rev["err_cm"])
                    e2e_errs.append(err)
                    if tgt.startswith(enemy_prefix):
                        enemy_errs.append(err)
                    for s in sls:
                        s.P += 1
                        if err < 80.0:
                            s.err_lt80 += 1
                        elif err < 160.0:
                            s.err_80_160 += 1
                        else:
                            s.err_ge160 += 1
                    if err < 80.0:
                        ek = (ep, tgt)
                        if ek in last_good_ns:
                            max_gap_s[tgt] = max(max_gap_s[tgt], (st_ns - last_good_ns[ek]) / 1e9)
                        else:
                            max_gap_s[tgt] = max(max_gap_s[tgt], (st_ns - first_eval_ns.get(ek, st_ns)) / 1e9)
                        last_good_ns[ek] = st_ns

        # Track-level armor queries, 1-to-1 visible armor plate matching, identity accuracy & candidate pixels
        if dr is not None:
            for ti, tr in enumerate(tracks_by_idx):
                if ti not in track_match["det_to_gt"]:
                    continue
                true_tgt, _ = track_match["det_to_gt"][ti]
                vi = vis_map.get(true_tgt)
                if vi is None:
                    continue
                d_b = _dist_bucket(vi["depth_m"])
                w_b = _width_bucket(vi["max_visible_armor_width_px"] if vi["max_visible_armor_width_px"] > 0 else vi["max_armor_width_px"])
                v_b = _vis_bucket(vi["visibility_class"])
                sls = _add_slices(true_tgt, d_b, w_b, v_b)

                arms = tr.get("armors") or []
                if tr.get("armor_queried"):
                    am_match = match_armor_boxes_one_to_one(arms, vis_map, true_tgt)
                    for s in sls:
                        s.armor_queried += 1
                        if arms:
                            s.armor_nonempty += 1
                        s.neighbor_armor_in_roi += am_match["neighbor_armor_in_roi"]
                        s.off_plate_fps += am_match["off_plate_fps"]
                        s.multi_box_same_car += am_match["multi_box_same_car"]
                        if vi["armor_is_visible"]:
                            s.queried_visible_armor_plates += am_match["visible_plate_count"]
                            s.visible_armor_plates_matched += am_match["matched_plates_primary"]
                            for tk, tv in am_match["matched_plates_by_iou"].items():
                                s.visible_armor_plates_matched_by_iou[tk] = s.visible_armor_plates_matched_by_iou.get(tk, 0) + tv
                            if am_match["matched_plates_primary"] > 0:
                                s.visible_armor_car_hits += 1
                    for am in arms:
                        raw_confusion[f"{true_tgt}->{am.get('raw_class_name', '')}"] += 1

                ft = str(tr.get("final_target") or "")
                fst = str(tr.get("final_state") or "")
                id_ok = (fst == "measured" and ft == true_tgt)
                if fst == "measured" and ft and vi["visibility_class"] in ("visible", "partial", "unknown"):
                    for s in sls:
                        s.id_judgeable += 1
                        if id_ok:
                            s.id_correct += 1
                    final_confusion[f"{true_tgt}->{ft}"] += 1

                px = tr.get("proj_input_px")
                has_proj = tr.get("has_projection", True)
                if has_proj and px and len(px) == 2 and true_tgt in frame_gt:
                    gt_r = frame_gt[true_tgt]
                    z_m = float(gt_r.get("z_cm", 0.0)) / 100.0
                    slope_deg = math.degrees(math.acos(max(-1.0, min(1.0, math.cos(float(gt_r.get("roll", 0.0) or 0.0)) * math.cos(float(gt_r.get("pitch", 0.0) or 0.0))))))
                    g_samples.append({
                        "proc_seq": pseq,
                        "target": true_tgt,
                        "u": float(px[0]),
                        "v": float(px[1]),
                        "gt_x_cm": float(gt_r["x_cm"]),
                        "gt_y_cm": float(gt_r["y_cm"]),
                        "surface": _surface_bucket(z_m, slope_deg),
                        "final_state": fst,
                        "id_correct": id_ok,
                    })

    # Finalize tail gaps for targets that went quiet before end of run
    for (ep, tgt), end_ns in last_eval_ns.items():
        if (ep, tgt) in last_good_ns:
            max_gap_s[tgt] = max(max_gap_s[tgt], (end_ns - last_good_ns[(ep, tgt)]) / 1e9)
        else:
            max_gap_s[tgt] = max(max_gap_s[tgt], (end_ns - first_eval_ns.get((ep, tgt), end_ns)) / 1e9)

    # Resolve calibration path strictly (never fall back silently for non-default camera)
    iso_cal = run_dir / "run" / "worlds" / f"arrays_sim_{side_key}.npy"
    cal_path: Optional[Path] = None
    if iso_cal.is_file():
        cal_path = iso_cal
    elif g_samples or require_isolated_cal:
        if camera_profile == "legacy_4p3m" and not require_isolated_cal:
            cal_path = REPO_ROOT / "sim" / "calibration" / f"arrays_sim_{side_key}.npy"
        else:
            raise FileNotFoundError(
                f"Non-default camera_profile={camera_profile!r} requires isolated calibration at {iso_cal}; refusing legacy fallback"
            )

    mask_img = None
    proj_eval: Dict[str, Any] = {}
    if g_samples and cal_path is not None:
        import cv2
        mask_img = cv2.imread(str(REPO_ROOT / "assets/maps/2027/map_mask27.png"))
        if mask_img is not None:
            proj_eval = evaluate_projectors_fair(g_samples, side_u, camera_profile, cal_path, field_audit, g2_bundle, mask_img)

    slices_out = {
        "overall": overall.to_dict(),
        "enemy": enemy.to_dict(),
        "ally": ally.to_dict(),
        "by_role": {k: v.to_dict() for k, v in sorted(by_role.items())},
        "by_target": {k: v.to_dict() for k, v in sorted(by_target.items())},
        "by_color": {k: v.to_dict() for k, v in sorted(by_color.items())},
        "by_distance": {k: v.to_dict() for k, v in sorted(by_dist.items())},
        "by_armor_width": {k: v.to_dict() for k, v in sorted(by_width.items())},
        "by_visibility": {k: v.to_dict() for k, v in sorted(by_vis.items())},
    }
    return {
        "schema": "uprising.radar.stage4_ablation.v3",
        "schema_compat": "v2_superset",
        "is_sim_only": True,
        "side": side_u,
        "robot_profile": robot_profile,
        "camera_profile": camera_profile,
        "calibration_path": str(cal_path) if cal_path is not None else None,
        "alignment": aligned["ledger"],
        "overall_err": _summarize_err_list(e2e_errs),
        "enemy_err": _summarize_err_list(enemy_errs),
        "strict_visual_eval": {
            "gt_source": "eval.jsonl strict gt_status=='ok' (exact/discrete_stationary_hold)",
            "overall": slices_out["overall"],
            "enemy": slices_out["enemy"],
            "ally": slices_out["ally"],
            "by_target": slices_out["by_target"],
        },
        "geometry_nearest_120ms": {
            "gt_source": "partitioned eval.gt.jsonl nearest within 120ms (geometry visibility only)",
            "diag_nearest_120ms_dt_p50_ms": aligned["ledger"]["diag_nearest_120ms_dt_p50_ms"],
            "diag_nearest_120ms_dt_p95_ms": aligned["ledger"]["diag_nearest_120ms_dt_p95_ms"],
            "gt_duplicate_rows": aligned["ledger"]["gt_duplicate_rows"],
            "gt_timestamp_conflicts": aligned["ledger"]["gt_timestamp_conflicts"],
            "projectors_fair": proj_eval,
        },
        "slices": slices_out,
        "max_no_report_gap_s_per_target": {k: round(v, 3) for k, v in sorted(max_gap_s.items())},
        "raw_confusion_top": raw_confusion.most_common(15),
        "final_confusion_top": final_confusion.most_common(15),
        "projectors_fair": proj_eval,
    }


def render_visibility_overlay(
    image_bgr: np.ndarray,
    vis_map: Dict[str, Dict[str, Any]],
    det_boxes: Sequence[Sequence[float]],
    match_res: Dict[str, Any],
    title: str = "",
) -> np.ndarray:
    """Draw projected GT boxes, armor corners, visibility ratios & 1-to-1 matched detections."""
    import cv2

    canvas = image_bgr.copy()
    color_map = {
        "visible": (60, 220, 60),
        "partial": (0, 200, 255),
        "out_of_fov": (140, 140, 140),
        "unknown": (220, 220, 0),
    }
    for tgt, vi in sorted(vis_map.items()):
        vcls = vi["visibility_class"]
        col = color_map.get(vcls, (40, 40, 240))
        if vi["bbox"] is not None:
            x1, y1, x2, y2 = [int(round(x)) for x in vi["bbox"]]
            cv2.rectangle(canvas, (x1, y1), (x2, y2), col, 2)
            tag = f"{tgt} {vcls[:3]} b={vi['body_visible_ratio']:.2f} a={vi['armor_visible_ratio']:.2f} w={vi['max_visible_armor_width_px']:.1f}"
            cv2.putText(canvas, tag, (max(4, x1), max(16, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.44, col, 1, cv2.LINE_AA)
        for ai in vi["armors"].values():
            if not ai["facing"]:
                continue
            acol = (0, 255, 0) if ai["visible_ratio"] >= 0.40 else (0, 0, 255)
            for cu, cv_ in ai["corners_uv"]:
                cv2.circle(canvas, (int(round(cu)), int(round(cv_))), 2, acol, -1)

    for di, db in enumerate(det_boxes):
        x1, y1, x2, y2 = [int(round(x)) for x in db]
        matched = match_res.get("det_to_gt", {}).get(di)
        dcol = (255, 220, 0) if matched else (255, 80, 255)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), dcol, 1)
        if matched:
            cv2.putText(canvas, f"DET->{matched[0]}({matched[1]:.2f})", (x1, min(canvas.shape[0] - 4, y2 + 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.40, dcol, 1, cv2.LINE_AA)

    if title:
        cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 32), (18, 20, 26), -1)
        cv2.putText(canvas, title, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (240, 245, 250), 1, cv2.LINE_AA)
    return canvas
