#!/usr/bin/env python3
"""Stage 5 S5.1: 9-stage miss funnel, Blue R4 audit, offline identity replay export,
controlled Red<->Blue color-swap + near<->far swap Gazebo freeze suite, and pure offline
OpenVINO upper-bound experiments.

Strictly offline/read-only analysis: never feeds GT into online detection, tracking, or identity.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import audit_field_terrain as aft  # noqa: E402
import eval_e2_projection as e2  # noqa: E402
import generate_sim_assets as gsa  # noqa: E402
import label_patrol_tracks_independent as lpt  # noqa: E402
import robot_profiles as rp  # noqa: E402
import sim_camera_profiles as scp  # noqa: E402
import stage4_visibility_eval as sve  # noqa: E402


def _stop_process_group(proc: subprocess.Popen[Any]) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        proc.wait(timeout=8.0)
    except Exception:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            pass


def _safe_ratio(num: int, den: int) -> Optional[float]:
    return round(float(num) / float(den), 6) if den > 0 else None


def _box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    aa = max(0.0, float(a[2]) - float(a[0])) * max(0.0, float(a[3]) - float(a[1]))
    bb = max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
    u = aa + bb - inter
    return inter / u if u > 0.0 else 0.0


def _make_vis_scene(side: str, camera_profile: str, field_scene: Any, *, has_complete_field_geometry: Optional[bool] = None) -> Tuple[sve.VisibilityScene, Dict[str, Any]]:
    side_u = "B" if str(side).strip().lower() in ("b", "blue") else "R"
    side_key = "blue" if side_u == "B" else "red"
    cam_prof = scp.get_camera_profile(camera_profile)
    cam = e2.PinholeCameraModel.from_profile(camera_profile, side_u)
    ped_boxes = scp.pedestal_occlusion_boxes(side_key, cam_prof) if cam_prof.has_pedestal else []
    vis_scene = sve.VisibilityScene(
        cam,
        pedestal_boxes=ped_boxes,
        field_scene=field_scene,
        has_complete_field_geometry=(field_scene is not None if has_complete_field_geometry is None else bool(has_complete_field_geometry)),
        armor_width_m=0.14,
        armor_height_m=0.125,
    )
    geom_by_role = {r: rp.get_robot_geometry_spec("shared_2026", r) for r in ("1", "3", "4", "7")}
    return vis_scene, geom_by_role


def _empty_funnel() -> Dict[str, int]:
    return {
        "s1_visible_body_gt": 0,
        "s2_raw_car_det_ge_low": 0,
        "s3_high_conf_eligible": 0,
        "s4_any_obs_track": 0,
        "s4_confirmed_obs_track": 0,
        "s5_armor_queried": 0,
        "s6_executed_transform": 0,
        "s7_own_plate_matched": 0,
        "s8_id_confirmed_any": 0,
        "s8_id_correct": 0,
        "s8_id_wrong": 0,
        "s9_measured_any": 0,
        "s9_measured_lt80": 0,
        "s9_measured_80_160": 0,
        "s9_measured_ge160": 0,
        # Drop/cause breakdowns
        "drop_no_raw_car": 0,
        "drop_low_conf_no_track": 0,
        "drop_tentative_not_confirmed": 0,
        "drop_refresh_skip": 0,
        "drop_pool_truncated": 0,
        "drop_armor_empty": 0,
        "drop_only_neighbor_or_offplate": 0,
        "neighbor_armor_in_roi": 0,
        "off_plate_fps": 0,
        "armor_visible_slots": 0,
        "frames_checked": 0,
        "roi_req_eq_exec_ok": 0,
        "roi_req_gt_exec": 0,
        "track_queried_eq_frame_exec": 0,
        "track_queried_mismatch_frame_exec": 0,
    }


def _add_funnel(dst: Dict[str, int], src: Dict[str, int]) -> None:
    for k, v in src.items():
        dst[k] = dst.get(k, 0) + int(v)


def _finalize_funnel(f: Dict[str, int]) -> Dict[str, Any]:
    s1 = f["s1_visible_body_gt"]
    return {
        **f,
        "rates_vs_s1": {
            "s2_raw_car": _safe_ratio(f["s2_raw_car_det_ge_low"], s1),
            "s3_high_conf": _safe_ratio(f["s3_high_conf_eligible"], s1),
            "s4_confirmed_obs": _safe_ratio(f["s4_confirmed_obs_track"], s1),
            "s5_armor_queried": _safe_ratio(f["s5_armor_queried"], s1),
            "s6_executed_tf": _safe_ratio(f["s6_executed_transform"], s1),
            "s7_own_plate": _safe_ratio(f["s7_own_plate_matched"], s1),
            "s8_id_correct": _safe_ratio(f["s8_id_correct"], s1),
            "s9_measured_lt80": _safe_ratio(f["s9_measured_lt80"], s1),
        },
        "step_retention": {
            "s2_given_s1": _safe_ratio(f["s2_raw_car_det_ge_low"], s1),
            "s3_given_s2": _safe_ratio(f["s3_high_conf_eligible"], f["s2_raw_car_det_ge_low"]),
            "s4c_given_s3": _safe_ratio(f["s4_confirmed_obs_track"], f["s3_high_conf_eligible"]),
            "s5_given_s4c": _safe_ratio(f["s5_armor_queried"], f["s4_confirmed_obs_track"]),
            "s6_given_s5": _safe_ratio(f["s6_executed_transform"], f["s5_armor_queried"]),
            "s7_given_s6": _safe_ratio(f["s7_own_plate_matched"], f["s6_executed_transform"]),
            "s8c_given_s7": _safe_ratio(f["s8_id_correct"], f["s7_own_plate_matched"]),
            "s9_lt80_given_s8c": _safe_ratio(f["s9_measured_lt80"], f["s8_id_correct"]),
        },
    }


def analyze_run_funnel(
    run_dir: Path,
    *,
    side: str,
    camera_profile: str,
    field_scene: Any,
    high_conf: float = 0.18,
    low_conf: float = 0.08,
    replay_rows_out: Optional[List[Dict[str, Any]]] = None,
    run_id_override: Optional[str] = None,
    has_complete_field_geometry: Optional[bool] = None,
) -> Dict[str, Any]:
    side_u = "B" if str(side).strip().lower() in ("b", "blue") else "R"
    enemy_prefix = "R" if side_u == "B" else "B"
    vis_scene, geom_by_role = _make_vis_scene(side_u, camera_profile, field_scene, has_complete_field_geometry=has_complete_field_geometry)

    aligned = sve.align_run_logs(
        run_dir / "diag" / "diag_frames.jsonl",
        run_dir / "eval.jsonl",
        run_dir / "eval.gt.jsonl",
        run_dir / "eval.drops.jsonl",
    )
    part_gt = aligned["part_gt"]

    enemy_f = _empty_funnel()
    ally_f = _empty_funnel()
    by_target: Dict[str, Dict[str, int]] = defaultdict(_empty_funnel)
    committed_color_mem: Dict[int, str] = {}
    run_label = run_id_override or run_dir.name
    parity_i0 = {"live_measured": 0, "live_enemy_measured": 0}

    for (rid, ep, pseq), dr, er in sorted(aligned["aligned_rows"], key=lambda x: (x[0][0], x[0][1], x[0][2])):
        st_ns = int(er.get("image_stamp_ns", 0))
        robots_eval = er.get("robots") or {}
        frame_gt = lpt.lookup_frame_gt_partitioned(part_gt, st_ns, run_id=rid, sim_epoch=ep, max_dt_ns=120_000_000)
        vis_map = vis_scene.evaluate_frame_visibility(frame_gt, geom_by_role) if frame_gt else {}

        raw_cars_all = [c for c in (dr.get("raw_car_detections") or []) if c.get("box")]
        raw_low = [c for c in raw_cars_all if float(c.get("confidence", 0.0)) >= low_conf]
        raw_high = [c for c in raw_cars_all if float(c.get("confidence", 0.0)) >= high_conf]
        obs_tracks = [t for t in (dr.get("tracks") or []) if t.get("observed", True) is not False and t.get("car_box")]
        all_tracks = list(dr.get("tracks") or [])

        m_low = sve.match_car_boxes_one_to_one([c["box"] for c in raw_low], vis_map)
        m_high = sve.match_car_boxes_one_to_one([c["box"] for c in raw_high], vis_map)
        m_trk = sve.match_car_boxes_one_to_one([t["car_box"] for t in obs_tracks], vis_map)

        q_req = int(dr.get("roi_queries_requested", 0))
        q_exec = int(dr.get("roi_queries_executed", 0))
        trk_queried_cnt = sum(1 for t in all_tracks if t.get("armor_queried"))
        if q_req == q_exec:
            enemy_f["roi_req_eq_exec_ok"] += 1
        else:
            enemy_f["roi_req_gt_exec"] += 1
        if trk_queried_cnt == q_exec:
            enemy_f["track_queried_eq_frame_exec"] += 1
        else:
            enemy_f["track_queried_mismatch_frame_exec"] += 1
        enemy_f["frames_checked"] += 1

        # Build track lookup by target and export offline identity replay row
        trk_by_tgt: Dict[str, Dict[str, Any]] = {}
        replay_tracks: List[Dict[str, Any]] = []
        for ti, tr in enumerate(obs_tracks):
            true_tgt = m_trk["det_to_gt"][ti][0] if ti in m_trk["det_to_gt"] else ""
            if true_tgt:
                trk_by_tgt[true_tgt] = tr

        if replay_rows_out is not None:
            for tr in all_tracks:
                tid = int(tr.get("track_id", -1))
                true_tgt = ""
                if tr.get("observed", True) is not False and tr.get("car_box"):
                    for idx_o, tr_o in enumerate(obs_tracks):
                        if int(tr_o.get("track_id", -2)) == tid and idx_o in m_trk["det_to_gt"]:
                            true_tgt = m_trk["det_to_gt"][idx_o][0]
                            break
                evs = []
                for am in (tr.get("armors") or []):
                    lbl = str(am.get("resolved_label") or "")
                    c_comm = bool(am.get("color_committed", False))
                    lc = str(am.get("light_color") or "")
                    if c_comm and lbl and lbl[0] in ("R", "B"):
                        committed_color_mem[tid] = lbl[0]
                    if am.get("in_roster", True) and lbl:
                        evs.append({
                            "label": lbl,
                            "confidence": float(am.get("confidence", 0.0)),
                            "color_committed": c_comm,
                            "light_color": lc,
                        })
                if str(tr.get("final_state") or "") == "measured":
                    parity_i0["live_measured"] += 1
                    if str(tr.get("final_target") or "").startswith(enemy_prefix):
                        parity_i0["live_enemy_measured"] += 1
                replay_tracks.append({
                    "track_id": tid,
                    "confirmed": (str(tr.get("state") or "") == "confirmed"),
                    "observed": bool(tr.get("observed", True)),
                    "armor_queried": bool(tr.get("armor_queried", False)),
                    "true_tgt": true_tgt,
                    "world_xy_cm": tr.get("raw_clipped_referee_xy") if tr.get("has_projection") else None,
                    "committed_color": committed_color_mem.get(tid, ""),
                    "evidences": evs,
                })
            replay_rows_out.append({
                "run_id": run_label,
                "side": side_u,
                "proc_seq": pseq,
                "image_stamp_ns": st_ns,
                "timestamp_s": round(st_ns / 1e9, 6),
                "decay": 0.85,
                "min_confidence": 0.55,
                "min_margin": 0.12,
                "confirm_hits": 2,
                "switch_hits": 5,
                "tracks": replay_tracks,
                "enemy_gt_targets": sorted(t for t in frame_gt if t.startswith(enemy_prefix)),
            })

        for tgt, rev in sorted(robots_eval.items()):
            vi = vis_map.get(tgt)
            if not vi or not vi.get("body_is_visible"):
                continue
            bucket = enemy_f if tgt.startswith(enemy_prefix) else ally_f
            tb = by_target[tgt]
            for d in (bucket, tb):
                d["s1_visible_body_gt"] += 1
                if vi.get("armor_is_visible"):
                    d["armor_visible_slots"] += 1

            has_low = tgt in m_low["gt_to_det"]
            has_high = tgt in m_high["gt_to_det"]
            tr = trk_by_tgt.get(tgt)
            is_conf_obs = bool(tr is not None and str(tr.get("state") or "") == "confirmed")
            is_queried = bool(is_conf_obs and tr.get("armor_queried"))
            ridx = tr.get("roi_request_idx") if tr is not None else None
            is_exec = bool(is_queried and ridx is not None and 0 <= int(ridx) < q_exec)
            skip_r = str(tr.get("armor_skip_reason") or "") if tr is not None else ""

            if not has_low:
                for d in (bucket, tb):
                    d["drop_no_raw_car"] += 1
                continue
            for d in (bucket, tb):
                d["s2_raw_car_det_ge_low"] += 1

            if has_high:
                for d in (bucket, tb):
                    d["s3_high_conf_eligible"] += 1
            elif tr is None:
                for d in (bucket, tb):
                    d["drop_low_conf_no_track"] += 1
                continue

            if tr is not None:
                for d in (bucket, tb):
                    d["s4_any_obs_track"] += 1
            if is_conf_obs:
                for d in (bucket, tb):
                    d["s4_confirmed_obs_track"] += 1
            else:
                for d in (bucket, tb):
                    d["drop_tentative_not_confirmed"] += 1
                continue

            if is_queried:
                for d in (bucket, tb):
                    d["s5_armor_queried"] += 1
            else:
                for d in (bucket, tb):
                    if skip_r == "refresh_skip":
                        d["drop_refresh_skip"] += 1
                    elif skip_r == "pool_truncated":
                        d["drop_pool_truncated"] += 1
                continue

            if is_exec:
                for d in (bucket, tb):
                    d["s6_executed_transform"] += 1
            else:
                for d in (bucket, tb):
                    d["drop_pool_truncated"] += 1
                continue

            arms = tr.get("armors") or []
            am = sve.match_armor_boxes_one_to_one(arms, vis_map, tgt)
            for d in (bucket, tb):
                d["neighbor_armor_in_roi"] += am["neighbor_armor_in_roi"]
                d["off_plate_fps"] += am["off_plate_fps"]
            if am["matched_plates_primary"] > 0:
                for d in (bucket, tb):
                    d["s7_own_plate_matched"] += 1
            elif not arms:
                for d in (bucket, tb):
                    d["drop_armor_empty"] += 1
            else:
                for d in (bucket, tb):
                    d["drop_only_neighbor_or_offplate"] += 1

            ft = str(tr.get("final_target") or "")
            fst = str(tr.get("final_state") or "")
            if fst == "measured" and ft:
                for d in (bucket, tb):
                    d["s8_id_confirmed_any"] += 1
                    if ft == tgt:
                        d["s8_id_correct"] += 1
                    else:
                        d["s8_id_wrong"] += 1
                if ft == tgt:
                    # Also check measured error in eval row for this target
                    err = rev.get("err_cm")
                    for d in (bucket, tb):
                        d["s9_measured_any"] += 1
                        if rev.get("gt_status") == "ok" and err is not None:
                            ev_f = float(err)
                            if ev_f < 80.0:
                                d["s9_measured_lt80"] += 1
                            elif ev_f < 160.0:
                                d["s9_measured_80_160"] += 1
                            else:
                                d["s9_measured_ge160"] += 1

    return {
        "run_id": run_label,
        "side": side_u,
        "aligned_frames": len(aligned["aligned_rows"]),
        "parity_i0_live": parity_i0,
        "enemy": _finalize_funnel(enemy_f),
        "ally": _finalize_funnel(ally_f),
        "by_target": {t: _finalize_funnel(v) for t, v in sorted(by_target.items())},
        "_raw_enemy": enemy_f,
        "_raw_ally": ally_f,
        "_raw_by_target": dict(by_target),
    }


def audit_blue_freeze_r4(run_dir: Path, field_scene: Any, *, camera_profile: str = "rm27_s98") -> Dict[str, Any]:
    vis_scene, geom_by_role = _make_vis_scene("B", camera_profile, field_scene)
    aligned = sve.align_run_logs(
        run_dir / "diag" / "diag_frames.jsonl",
        run_dir / "eval.jsonl",
        run_dir / "eval.gt.jsonl",
        run_dir / "eval.drops.jsonl",
    )
    part_gt = aligned["part_gt"]
    per_frame: List[Dict[str, Any]] = []
    r4_confs: List[float] = []
    r1_r4_ious: List[float] = []
    r4_above_high = 0
    r4_below_high = 0
    r4_missed = 0

    for (rid, ep, pseq), dr, er in sorted(aligned["aligned_rows"], key=lambda x: (x[0][0], x[0][1], x[0][2])):
        st_ns = int(er.get("image_stamp_ns", 0))
        frame_gt = lpt.lookup_frame_gt_partitioned(part_gt, st_ns, run_id=rid, sim_epoch=ep, max_dt_ns=120_000_000)
        vis_map = vis_scene.evaluate_frame_visibility(frame_gt, geom_by_role) if frame_gt else {}
        r1_v = vis_map.get("R1") or {}
        r4_v = vis_map.get("R4") or {}
        r1_bb = r1_v.get("bbox")
        r4_bb = r4_v.get("bbox")
        gt_iou = _box_iou(r1_bb, r4_bb) if (r1_bb and r4_bb) else None
        raws = [c for c in (dr.get("raw_car_detections") or []) if c.get("box")]
        r4_candidates = []
        r1_best = None
        for c in raws:
            cb = c["box"]
            cf = float(c.get("confidence", 0.0))
            iou_r4 = _box_iou(cb, r4_bb) if r4_bb else 0.0
            iou_r1 = _box_iou(cb, r1_bb) if r1_bb else 0.0
            if iou_r1 > 0.05 and (r1_best is None or iou_r1 > r1_best["iou_r1"]):
                r1_best = {"conf": round(cf, 4), "box": [round(x, 1) for x in cb], "iou_r1": round(iou_r1, 4), "iou_r4": round(iou_r4, 4)}
            if iou_r4 > 0.05:
                r4_candidates.append({"conf": round(cf, 4), "box": [round(x, 1) for x in cb], "iou_r4": round(iou_r4, 4), "iou_r1": round(iou_r1, 4)})
        r4_candidates.sort(key=lambda x: x["iou_r4"], reverse=True)
        # Separate dets whose best overlap is R4 vs R1
        r4_own = [x for x in r4_candidates if x["iou_r4"] >= x["iou_r1"]]
        if r4_own:
            top_c = r4_own[0]["conf"]
            r4_confs.append(top_c)
            if top_c >= 0.18:
                r4_above_high += 1
            else:
                r4_below_high += 1
        else:
            r4_missed += 1
        if r1_best and r4_own:
            r1_r4_ious.append(_box_iou(r1_best["box"], r4_own[0]["box"]))
        per_frame.append({
            "proc_seq": pseq,
            "r4_depth_m": r4_v.get("depth_m"),
            "r4_vis_class": r4_v.get("visibility_class"),
            "r4_gt_bbox": [round(x, 1) for x in r4_bb] if r4_bb else None,
            "r4_armor_w_px": r4_v.get("max_visible_armor_width_px"),
            "r1_r4_gt_bbox_iou": round(gt_iou, 4) if gt_iou is not None else None,
            "r1_best_det": r1_best,
            "r4_overlapping_dets": r4_candidates,
            "r4_own_best_conf": r4_own[0]["conf"] if r4_own else None,
        })

    return {
        "run_dir": str(run_dir),
        "frames": len(per_frame),
        "r4_own_above_high_018": r4_above_high,
        "r4_own_between_low_high": r4_below_high,
        "r4_own_missed": r4_missed,
        "r4_own_conf_min": min(r4_confs) if r4_confs else None,
        "r4_own_conf_max": max(r4_confs) if r4_confs else None,
        "r4_own_conf_mean": round(float(np.mean(r4_confs)), 4) if r4_confs else None,
        "r1_r4_det_iou_mean": round(float(np.mean(r1_r4_ious)), 4) if r1_r4_ious else None,
        "r1_r4_det_iou_max": max(r1_r4_ious) if r1_r4_ious else None,
        "sample_frames": per_frame[:6],
    }


def cmd_p3_analysis(args: argparse.Namespace) -> None:
    p3_dir = Path(args.p3_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = json.loads((p3_dir / "ablation_report.json").read_text(encoding="utf-8"))
    field_audit = aft.FieldCollisionAudit(aft.OFFICIAL_MODEL_DIR)
    g2_bundle = e2.RayMeshOpen3DProjector.build_scene_from_audit(field_audit)
    field_scene = g2_bundle[0]

    pooled_en = _empty_funnel()
    pooled_al = _empty_funnel()
    pooled_bt: Dict[str, Dict[str, int]] = defaultdict(_empty_funnel)
    runs_out = []
    replay_rows: List[Dict[str, Any]] = []

    meta_cfg_by_id = {v["variant_id"]: v["config"] for v in meta.get("variants", [])}
    run_dirs = sorted(p for p in p3_dir.iterdir() if p.is_dir() and (p / "eval.jsonl").is_file() and (p / "diag" / "diag_frames.jsonl").is_file())
    for rdir in run_dirs:
        vid = rdir.name
        cfg = meta_cfg_by_id.get(vid, {})
        side = str(cfg.get("side") or ("B" if "blue" in vid.lower() else "R"))
        cam_prof = str(cfg.get("camera_profile") or "rm27_s98")
        r = analyze_run_funnel(
            rdir,
            side=side,
            camera_profile=cam_prof,
            field_scene=field_scene,
            replay_rows_out=replay_rows,
            run_id_override=vid,
        )
        _add_funnel(pooled_en, r.pop("_raw_enemy"))
        _add_funnel(pooled_al, r.pop("_raw_ally"))
        for tgt, td in r.pop("_raw_by_target").items():
            _add_funnel(pooled_bt[tgt], td)
        runs_out.append(r)

    funnel_doc = {
        "schema": "uprising.radar.s51_miss_funnel.v1",
        "source_dir": str(p3_dir),
        "run_count": len(runs_out),
        "pooled_enemy": _finalize_funnel(pooled_en),
        "pooled_ally": _finalize_funnel(pooled_al),
        "pooled_by_target": {t: _finalize_funnel(d) for t, d in sorted(pooled_bt.items())},
        "runs": runs_out,
    }
    (out_dir / "s51_miss_funnel.json").write_text(json.dumps(funnel_doc, indent=2, ensure_ascii=False))

    r4_audit = audit_blue_freeze_r4(p3_dir / "V6_blue_freeze_rep1", field_scene, camera_profile="rm27_s98")
    (out_dir / "s51_blue_r4_audit.json").write_text(json.dumps(r4_audit, indent=2, ensure_ascii=False))

    replay_jsonl = out_dir / "s51_identity_replay_input.jsonl"
    with replay_jsonl.open("w", encoding="utf-8") as fh:
        for row in replay_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"[S5.1] Pooled enemy funnel: S1={pooled_en['s1_visible_body_gt']} -> S2={pooled_en['s2_raw_car_det_ge_low']} "
          f"-> S3={pooled_en['s3_high_conf_eligible']} -> S4c={pooled_en['s4_confirmed_obs_track']} "
          f"-> S5={pooled_en['s5_armor_queried']} -> S6={pooled_en['s6_executed_transform']} "
          f"-> S7={pooled_en['s7_own_plate_matched']} -> S8c={pooled_en['s8_id_correct']} "
          f"-> S9<80={pooled_en['s9_measured_lt80']}")
    print(f"[S5.1] Drops: no_car={pooled_en['drop_no_raw_car']} low_conf={pooled_en['drop_low_conf_no_track']} "
          f"tentative={pooled_en['drop_tentative_not_confirmed']} refresh_skip={pooled_en['drop_refresh_skip']} "
          f"pool_trunc={pooled_en['drop_pool_truncated']} armor_empty={pooled_en['drop_armor_empty']} "
          f"nb_or_offplate={pooled_en['drop_only_neighbor_or_offplate']}")
    print(f"[S5.1] Blue R4 audit: above_018={r4_audit['r4_own_above_high_018']} low_only={r4_audit['r4_own_between_low_high']} "
          f"missed={r4_audit['r4_own_missed']} conf_mean={r4_audit['r4_own_conf_mean']} "
          f"r1_r4_det_iou_mean={r4_audit['r1_r4_det_iou_mean']}")
    print(f"[S5.1] Wrote replay input: {replay_jsonl} ({len(replay_rows)} frames)")


def _make_swapped_world(
    base_world: Path,
    out_world: Path,
    *,
    swap_colors: bool,
    swap_near_far_roles: bool,
) -> Path:
    """Create a temporary world copy with color-swapped and/or pose-swapped robot spawns.

    Only modifies <include><uri> / <pose> inside the temporary scratch world (never repo files).
    """
    import xml.etree.ElementTree as ET

    text = base_world.read_text(encoding="utf-8")
    root = ET.fromstring(text)
    world = root.find("world")
    assert world is not None

    # Map included robot models by canonical role key (e.g. "R1".."B7").
    # Supports both real Gazebo worlds (<uri>model://rm_robot_r1</uri>, no <name>)
    # and explicit <name>R1</name> fixtures.
    includes: Dict[str, Tuple[Any, Any, Any]] = {}
    for inc in list(world.findall("include")):
        nm_el = inc.find("name")
        uri_el = inc.find("uri")
        pose_el = inc.find("pose")
        if uri_el is None or pose_el is None:
            continue
        key = ""
        if nm_el is not None and nm_el.text:
            cand = nm_el.text.strip().upper()
            if len(cand) == 2 and cand[0] in ("R", "B") and cand[1] in ("1", "3", "4", "7"):
                key = cand
        if not key and uri_el.text:
            ut = uri_el.text.strip().rstrip("/")
            base = ut.rsplit("/", 1)[-1].lower()
            if base.startswith("rm_robot_") and len(base) == len("rm_robot_r1"):
                cand = base[-2:].upper()
                if cand[0] in ("R", "B") and cand[1] in ("1", "3", "4", "7"):
                    key = cand
        if key:
            includes[key] = (inc, uri_el, pose_el)

    swapped_count = 0
    if swap_near_far_roles:
        # Swap poses between same-color (1 <-> 7) and (3 <-> 4) to isolate near/far geometry vs digit/model
        for col in ("R", "B"):
            for a, b in ((f"{col}1", f"{col}7"), (f"{col}3", f"{col}4")):
                if a in includes and b in includes:
                    pa = includes[a][2].text
                    pb = includes[b][2].text
                    includes[a][2].text = pb
                    includes[b][2].text = pa
                    swapped_count += 1

    if swap_colors:
        # Swap poses between R{r} and B{r} so model names/URIs match their GT labels cleanly
        # while the opposite color occupies each exact physical pose!
        for r in ("1", "3", "4", "7"):
            rn, bn = f"R{r}", f"B{r}"
            if rn in includes and bn in includes:
                pr = includes[rn][2].text
                pb = includes[bn][2].text
                includes[rn][2].text = pb
                includes[bn][2].text = pr
                swapped_count += 1

    if (swap_colors or swap_near_far_roles) and swapped_count == 0:
        raise RuntimeError(f"No robot <include> tags matched for swap in {base_world} (found={sorted(includes.keys())})")

    out_world.parent.mkdir(parents=True, exist_ok=True)
    out_world.write_text(ET.tostring(root, encoding="unicode"), encoding="utf-8")
    return out_world


def cmd_color_swap(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    field_audit = aft.FieldCollisionAudit(aft.OFFICIAL_MODEL_DIR)
    g2_bundle = e2.RayMeshOpen3DProjector.build_scene_from_audit(field_audit)
    field_scene = g2_bundle[0]

    # Four controlled freeze runs (domains 185..188, ports 19185..19188)
    cases = [
        ("CS_blue_normal", "B", False, False, 185, 19185),
        ("CS_blue_color_swap", "B", True, False, 186, 19186),
        ("CS_blue_pose_swap_1_7_3_4", "B", False, True, 187, 19187),
        ("CS_red_color_swap", "R", True, False, 188, 19188),
    ]
    summary = {"schema": "uprising.radar.s51_color_swap.v1", "is_sim_only": True, "cases": []}

    for cid, side, sw_col, sw_pose, dom_id, gz_port in cases:
        vdir = out_dir / cid
        rdir = vdir / "run"
        if vdir.exists():
            shutil.rmtree(vdir)
        (rdir / "worlds").mkdir(parents=True, exist_ok=True)
        (rdir / "models").mkdir(parents=True, exist_ok=True)
        gsa.write_worlds(
            scene_name="match_2027",
            output_dir=rdir / "worlds",
            camera_profile="rm27_s98_hd_offset",
            lighting_profile="realistic",
            robot_profile="shared_2026",
            models_out_dir=rdir / "models",
        )
        side_key = "blue" if side == "B" else "red"
        wfile = rdir / "worlds" / f"rmuc2027_radar_{side_key}.world"
        if sw_col or sw_pose:
            wfile = _make_swapped_world(
                wfile,
                rdir / "worlds" / f"rmuc2027_radar_{side_key}_swapped.world",
                swap_colors=sw_col,
                swap_near_far_roles=sw_pose,
            )

        eval_jsonl = vdir / "eval.jsonl"
        diag_dir = vdir / "diag"
        env = os.environ.copy()
        env["GAZEBO_MODEL_PATH"] = f"{rdir / 'models'}:{REPO_ROOT / 'sim' / 'gazebo' / 'models'}:{env.get('GAZEBO_MODEL_PATH', '')}"
        log_path = vdir / "sim_radar.log"
        cmd = [
            "bash", str(REPO_ROOT / "scripts" / "sim_radar.sh"),
            "--side", side,
            "--freeze",
            "--headless",
            "--scene", "match_2027",
            "--robot-profile", "shared_2026",
            "--camera-profile", "rm27_s98_hd_offset",
            "--lighting-profile", "realistic",
            "--world-file", str(wfile),
            "--run-dir", str(rdir),
            "--keep-run-dir",
            "--run-id", f"cs-{cid}",
            "--ros-domain-id", str(dom_id),
            "--gazebo-port", str(gz_port),
            "--eval-jsonl", str(eval_jsonl),
            "--sim-diag-dir", str(diag_dir),
            "--sim-diag-save-crops",
        ]
        print(f"[ColorSwap] Starting {cid} (side={side} swap_colors={sw_col} swap_poses={sw_pose} dom={dom_id})...", flush=True)
        with log_path.open("w", encoding="utf-8") as lfh:
            proc = subprocess.Popen(cmd, cwd=str(REPO_ROOT), env=env, stdout=lfh, stderr=subprocess.STDOUT, start_new_session=True)
            t0 = time.monotonic()
            try:
                while time.monotonic() - t0 < 110.0:
                    if proc.poll() is not None:
                        break
                    if eval_jsonl.is_file():
                        nlines = sum(1 for ln in eval_jsonl.open("r", encoding="utf-8") if ln.strip())
                        if nlines >= 24:
                            break
                    time.sleep(0.5)
            finally:
                _stop_process_group(proc)
                time.sleep(1.5)

        ev = sve.evaluate_run_v2(
            vdir,
            side=side,
            robot_profile="shared_2026",
            camera_profile="rm27_s98_hd_offset",
            field_audit=field_audit,
            field_scene=field_scene,
            g2_bundle=g2_bundle,
            require_isolated_cal=True,
        )
        # Analyze per-target car/armor/lightbar colors on diag frames
        target_diag = defaultdict(lambda: {"car_hits": 0, "armor_q": 0, "armor_ne": 0, "raw_cls": Counter(), "light_col": Counter(), "final_cls": Counter()})
        vis_scene, geom_by_role = _make_vis_scene(side, "rm27_s98", field_scene)
        aligned = sve.align_run_logs(diag_dir / "diag_frames.jsonl", eval_jsonl, vdir / "eval.gt.jsonl", vdir / "eval.drops.jsonl")
        for (rid, ep, pseq), dr, er in aligned["aligned_rows"]:
            fgt = lpt.lookup_frame_gt_partitioned(aligned["part_gt"], int(er.get("image_stamp_ns", 0)), run_id=rid, sim_epoch=ep, max_dt_ns=120_000_000)
            vmap = vis_scene.evaluate_frame_visibility(fgt, geom_by_role) if fgt else {}
            tracks = [t for t in (dr.get("tracks") or []) if t.get("observed", True) is not False and t.get("car_box")]
            tm = sve.match_car_boxes_one_to_one([t["car_box"] for t in tracks], vmap)
            for ti, tr in enumerate(tracks):
                if ti not in tm["det_to_gt"]:
                    continue
                tgt = tm["det_to_gt"][ti][0]
                td = target_diag[tgt]
                td["car_hits"] += 1
                if tr.get("armor_queried"):
                    td["armor_q"] += 1
                    arms = tr.get("armors") or []
                    if arms:
                        td["armor_ne"] += 1
                    for am in arms:
                        td["raw_cls"][str(am.get("raw_class_name") or "")] += 1
                        td["light_col"][str(am.get("light_color") or "empty")] += 1
                if str(tr.get("final_state") or "") == "measured":
                    td["final_cls"][str(tr.get("final_target") or "")] += 1

        en = ev["slices"]["enemy"]
        al = ev["slices"]["ally"]
        rec = {
            "case_id": cid,
            "side": side,
            "swap_colors": sw_col,
            "swap_near_far_roles": sw_pose,
            "eval_frames": ev["alignment"]["eval_frames"],
            "enemy_P_G": [en["P"], en["G"]],
            "enemy_lt80_G": [en["err_lt80"], en["G"]],
            "ally_P_G": [al["P"], al["G"]],
            "raw_confusion_top": ev["raw_confusion_top"],
            "final_confusion_top": ev["final_confusion_top"],
            "per_target_diag": {
                t: {
                    "car_hits": d["car_hits"],
                    "armor_q": d["armor_q"],
                    "armor_ne": d["armor_ne"],
                    "raw_cls": dict(d["raw_cls"]),
                    "light_col": dict(d["light_col"]),
                    "final_cls": dict(d["final_cls"]),
                }
                for t, d in sorted(target_diag.items())
            },
        }
        summary["cases"].append(rec)
        print(f"[ColorSwap] Done {cid}: frames={rec['eval_frames']} en_P/G={rec['enemy_P_G']} ally_P/G={rec['ally_P_G']}", flush=True)

    (out_dir / "s51_color_swap_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))


def _ov_letterbox(img: np.ndarray, dst_w: int, dst_h: int) -> Tuple[np.ndarray, float, int, int]:
    h, w = img.shape[:2]
    scale = min(dst_w / float(w), dst_h / float(h))
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((dst_h, dst_w, 3), 114, dtype=np.uint8)
    px = (dst_w - nw) // 2
    py = (dst_h - nh) // 2
    canvas[py:py + nh, px:px + nw] = resized
    return canvas, scale, px, py


def _ov_yolo_decode(out_arr: np.ndarray, scale: float, pad_x: int, pad_y: int, orig_w: int, orig_h: int,
                    conf_thr: float, iou_thr: float, class_names: Sequence[str], *, class_filter: Optional[str] = None) -> List[Dict[str, Any]]:
    arr = out_arr[0]
    if arr.shape[1] != 5 + len(class_names) and arr.shape[0] == 5 + len(class_names):
        arr = arr.T
    obj = arr[:, 4]
    obj_mask = obj > conf_thr
    if not np.any(obj_mask):
        return []
    sub = arr[obj_mask]
    obj_s = obj[obj_mask]
    cls_mat = sub[:, 5:]
    cids = np.argmax(cls_mat, axis=1)
    scs = obj_s * cls_mat[np.arange(len(sub)), cids]
    keep_mask = scs > conf_thr
    if not np.any(keep_mask):
        return []
    sub = sub[keep_mask]
    cids = cids[keep_mask]
    scs = scs[keep_mask]
    cx, cy, bw, bh = sub[:, 0], sub[:, 1], sub[:, 2], sub[:, 3]
    x1 = np.clip((cx - 0.5 * bw - pad_x) / scale, 0.0, float(orig_w))
    y1 = np.clip((cy - 0.5 * bh - pad_y) / scale, 0.0, float(orig_h))
    x2 = np.clip((cx + 0.5 * bw - pad_x) / scale, 0.0, float(orig_w))
    y2 = np.clip((cy + 0.5 * bh - pad_y) / scale, 0.0, float(orig_h))
    valid = (x2 > x1) & (y2 > y1)
    if not np.any(valid):
        return []
    x1, y1, x2, y2, cids, scs = x1[valid], y1[valid], x2[valid], y2[valid], cids[valid], scs[valid]
    out: List[Dict[str, Any]] = []
    # Class-wise NMS matching YOLOv5 non_max_suppression(..., agnostic=False)
    for cid in sorted(set(int(c) for c in cids)):
        cname = class_names[cid] if 0 <= cid < len(class_names) else str(cid)
        if class_filter is not None and cname != class_filter:
            continue
        idxs = np.where(cids == cid)[0]
        boxes = [[float(x1[i]), float(y1[i]), float(x2[i] - x1[i]), float(y2[i] - y1[i])] for i in idxs]
        scores = [float(scs[i]) for i in idxs]
        keep = cv2.dnn.NMSBoxes(boxes, scores, conf_thr, iou_thr)
        if len(keep) > 0:
            for k in np.array(keep).reshape(-1):
                ki = int(k)
                bx, by, bw_, bh_ = boxes[ki]
                out.append({
                    "box": [bx, by, bx + bw_, by + bh_],
                    "confidence": scores[ki],
                    "class_id": cid,
                    "class_name": cname,
                })
    out.sort(key=lambda d: d["confidence"], reverse=True)
    return out


def _nms_dets(dets: List[Dict[str, Any]], iou_thr: float = 0.50) -> List[Dict[str, Any]]:
    if not dets:
        return []
    boxes = [[d["box"][0], d["box"][1], d["box"][2] - d["box"][0], d["box"][3] - d["box"][1]] for d in dets]
    scores = [float(d["confidence"]) for d in dets]
    keep = cv2.dnn.NMSBoxes(boxes, scores, 0.0, iou_thr)
    if len(keep) == 0:
        return []
    return [dets[int(k)] for k in np.array(keep).reshape(-1)]


def cmd_offline_upper_bound(args: argparse.Namespace) -> None:
    """Pure offline OpenVINO upper-bound test on saved raw P3 frames (never wired online)."""
    import openvino as ov

    p3_dir = Path(args.p3_dir)
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    car_meta = yaml.safe_load((REPO_ROOT / "configs" / "car.yaml").read_text(encoding="utf-8"))
    arm_meta = yaml.safe_load((REPO_ROOT / "configs" / "armor.yaml").read_text(encoding="utf-8"))
    car_names = list(car_meta["names"].values()) if isinstance(car_meta["names"], dict) else list(car_meta["names"])
    arm_names = list(arm_meta["names"].values()) if isinstance(arm_meta["names"], dict) else list(arm_meta["names"])

    core = ov.Core()
    car_xml = next((REPO_ROOT / "models" / "car_openvino_model").glob("*.xml"))
    arm_xml = next((REPO_ROOT / "models" / "armor_batch_openvino_model").glob("*.xml"))
    car_compiled = core.compile_model(str(car_xml), "CPU")
    arm_model = core.read_model(str(arm_xml))
    arm_model.reshape({0: [1, 3, 320, 320]})
    arm_compiled = core.compile_model(arm_model, "CPU")
    car_req = car_compiled.create_infer_request()
    arm_req = arm_compiled.create_infer_request()

    def run_car(img: np.ndarray, conf: float = 0.08) -> List[Dict[str, Any]]:
        lb, sc, px, py = _ov_letterbox(img, 640, 640)
        blob = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        out = car_req.infer({0: blob})[car_compiled.output(0)]
        return _ov_yolo_decode(out, sc, px, py, img.shape[1], img.shape[0], conf, 0.50, car_names, class_filter="car")

    def run_armor_roi(frame: np.ndarray, box: Sequence[float], margin_ratio: float, conf: float = 0.22) -> List[Dict[str, Any]]:
        h, w = frame.shape[:2]
        bw, bh = float(box[2]) - float(box[0]), float(box[3]) - float(box[1])
        mx, my = bw * margin_ratio, bh * margin_ratio
        cx1 = max(0, int(math.floor(float(box[0]) - mx)))
        cy1 = max(0, int(math.floor(float(box[1]) - my)))
        cx2 = min(w, int(math.ceil(float(box[2]) + mx)))
        cy2 = min(h, int(math.ceil(float(box[3]) + my)))
        if cx2 <= cx1 or cy2 <= cy1:
            return []
        crop = frame[cy1:cy2, cx1:cx2]
        lb, sc, px, py = _ov_letterbox(crop, 320, 320)
        blob = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        out = arm_req.infer({0: blob})[arm_compiled.output(0)]
        dets = _ov_yolo_decode(out, sc, px, py, cx2 - cx1, cy2 - cy1, conf, 0.20, arm_names)
        for d in dets:
            d["box"] = [d["box"][0] + cx1, d["box"][1] + cy1, d["box"][2] + cx1, d["box"][3] + cy1]
        return dets

    field_audit = aft.FieldCollisionAudit(aft.OFFICIAL_MODEL_DIR)
    g2_bundle = e2.RayMeshOpen3DProjector.build_scene_from_audit(field_audit)
    field_scene = g2_bundle[0]

    # Sample frames evenly across freeze & patrol runs (both Blue & Red)
    runs_cfg = [
        ("V6_blue_freeze_rep1", "B", [4, 10]),
        ("V6_red_freeze_rep1", "R", [4, 10]),
        ("V6_blue_patrol_rep1", "B", [10, 30, 50, 70]),
        ("V6_red_patrol_rep1", "R", [10, 30, 50, 70]),
    ]
    car_stats = {
        "full_frame_low008": {"vis_en": 0, "hit": 0, "r4_hit": 0, "b3_hit": 0, "r4_vis": 0, "b3_vis": 0},
        "full_frame_high018": {"vis_en": 0, "hit": 0, "r4_hit": 0, "b3_hit": 0, "r4_vis": 0, "b3_vis": 0},
        "tiled_upper_low008": {"vis_en": 0, "hit": 0, "r4_hit": 0, "b3_hit": 0, "r4_vis": 0, "b3_vis": 0},
        "tiled_upper_high018": {"vis_en": 0, "hit": 0, "r4_hit": 0, "b3_hit": 0, "r4_vis": 0, "b3_vis": 0},
    }
    armor_stats = {
        "car_roi_m010": {"vis_en": 0, "own_hit": 0, "cls_ok": 0, "any_det": 0},
        "car_roi_m025": {"vis_en": 0, "own_hit": 0, "cls_ok": 0, "any_det": 0},
        "car_roi_m040": {"vis_en": 0, "own_hit": 0, "cls_ok": 0, "any_det": 0},
        "gt_crop_m010": {"vis_en": 0, "own_hit": 0, "cls_ok": 0, "any_det": 0},
        "gt_crop_m025": {"vis_en": 0, "own_hit": 0, "cls_ok": 0, "any_det": 0},
    }
    frame_count = 0

    for rid, side, pseqs in runs_cfg:
        rdir = p3_dir / rid
        if not rdir.is_dir():
            continue
        vis_scene, geom_by_role = _make_vis_scene(side, "rm27_s98", field_scene)
        enemy_prefix = "R" if side == "B" else "B"
        aligned = sve.align_run_logs(rdir / "diag" / "diag_frames.jsonl", rdir / "eval.jsonl", rdir / "eval.gt.jsonl", rdir / "eval.drops.jsonl")
        for (_, ep, pseq), dr, er in aligned["aligned_rows"]:
            if pseq not in pseqs:
                continue
            img_rel = str(dr.get("image_file") or "")
            img_p = rdir / "diag" / img_rel
            if not img_p.is_file():
                continue
            frame = cv2.imread(str(img_p))
            if frame is None:
                continue
            frame_count += 1
            h, w = frame.shape[:2]
            fgt = lpt.lookup_frame_gt_partitioned(aligned["part_gt"], int(er.get("image_stamp_ns", 0)), run_id=str(er.get("run_id") or ""), sim_epoch=ep, max_dt_ns=120_000_000)
            vmap = vis_scene.evaluate_frame_visibility(fgt, geom_by_role) if fgt else {}

            # 1) Full-frame vs upper-half 2x1 overlapping far-zone tiles
            full_dets = run_car(frame, conf=0.08)
            tile_dets = list(full_dets)
            y_end = int(h * 0.65)
            tw = int(w * 0.58)
            for tx1 in (0, w - tw):
                tile = frame[0:y_end, tx1:tx1 + tw]
                td = run_car(tile, conf=0.08)
                for d in td:
                    d["box"] = [d["box"][0] + tx1, d["box"][1], d["box"][2] + tx1, d["box"][3]]
                    tile_dets.append(d)
            tile_dets = _nms_dets(tile_dets, iou_thr=0.50)

            for key, src, thr in (
                ("full_frame_low008", full_dets, 0.08),
                ("full_frame_high018", full_dets, 0.18),
                ("tiled_upper_low008", tile_dets, 0.08),
                ("tiled_upper_high018", tile_dets, 0.18),
            ):
                filt = [d["box"] for d in src if d["confidence"] >= thr]
                mt = sve.match_car_boxes_one_to_one(filt, vmap)
                st = car_stats[key]
                for tgt, vi in vmap.items():
                    if not tgt.startswith(enemy_prefix) or not vi.get("body_is_visible"):
                        continue
                    st["vis_en"] += 1
                    hit = tgt in mt["gt_to_det"]
                    if hit:
                        st["hit"] += 1
                    if tgt == "R4":
                        st["r4_vis"] += 1
                        st["r4_hit"] += int(hit)
                    if tgt == "B3":
                        st["b3_vis"] += 1
                        st["b3_hit"] += int(hit)

            # 2) Armor ROI upper-bound: actual car box (0.10/0.25/0.40) vs GT box (0.10/0.25)
            mt_car = sve.match_car_boxes_one_to_one([d["box"] for d in full_dets], vmap)
            for tgt, vi in vmap.items():
                if not tgt.startswith(enemy_prefix) or not vi.get("armor_is_visible"):
                    continue
                if tgt in mt_car["gt_to_det"]:
                    det_bb = full_dets[mt_car["gt_to_det"][tgt][0]]["box"]
                    for akey, mr in (("car_roi_m010", 0.10), ("car_roi_m025", 0.25), ("car_roi_m040", 0.40)):
                        ad = run_armor_roi(frame, det_bb, mr, conf=0.22)
                        am = sve.match_armor_boxes_one_to_one([{"box": x["box"]} for x in ad], vmap, tgt)
                        ast = armor_stats[akey]
                        ast["vis_en"] += 1
                        if ad:
                            ast["any_det"] += 1
                        if am["matched_plates_primary"] > 0:
                            ast["own_hit"] += 1
                        if any(x["class_name"] == tgt for x in ad):
                            ast["cls_ok"] += 1
                else:
                    for akey in ("car_roi_m010", "car_roi_m025", "car_roi_m040"):
                        armor_stats[akey]["vis_en"] += 1
                gt_bb = vi.get("bbox")
                if gt_bb:
                    for akey, mr in (("gt_crop_m010", 0.10), ("gt_crop_m025", 0.25)):
                        ad = run_armor_roi(frame, gt_bb, mr, conf=0.22)
                        am = sve.match_armor_boxes_one_to_one([{"box": x["box"]} for x in ad], vmap, tgt)
                        ast = armor_stats[akey]
                        ast["vis_en"] += 1
                        if ad:
                            ast["any_det"] += 1
                        if am["matched_plates_primary"] > 0:
                            ast["own_hit"] += 1
                        if any(x["class_name"] == tgt for x in ad):
                            ast["cls_ok"] += 1

    res = {
        "schema": "uprising.radar.s51_offline_upper_bound.v1",
        "is_offline_only": True,
        "frames_sampled": frame_count,
        "car_detector_upper_bound": {
            k: {
                **v,
                "hit_rate": _safe_ratio(v["hit"], v["vis_en"]),
                "r4_rate": _safe_ratio(v["r4_hit"], v["r4_vis"]),
                "b3_rate": _safe_ratio(v["b3_hit"], v["b3_vis"]),
            }
            for k, v in car_stats.items()
        },
        "armor_roi_upper_bound": {
            k: {
                **v,
                "any_det_rate": _safe_ratio(v["any_det"], v["vis_en"]),
                "own_plate_hit_rate": _safe_ratio(v["own_hit"], v["vis_en"]),
                "exact_cls_rate": _safe_ratio(v["cls_ok"], v["vis_en"]),
            }
            for k, v in armor_stats.items()
        },
    }
    out_path.write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(f"[UpperBound] Sampled {frame_count} frames -> {out_path}")
    for k, v in res["car_detector_upper_bound"].items():
        print(f"  car {k}: {v['hit']}/{v['vis_en']} ({v['hit_rate']}) r4={v['r4_hit']}/{v['r4_vis']} b3={v['b3_hit']}/{v['b3_vis']}")
    for k, v in res["armor_roi_upper_bound"].items():
        print(f"  armor {k}: own={v['own_hit']}/{v['vis_en']} ({v['own_plate_hit_rate']}) cls_ok={v['cls_ok']}/{v['vis_en']} ({v['exact_cls_rate']})")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Stage 5 S5.1 funnel & forensics")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("p3-analysis")
    p1.add_argument("--p3-dir", required=True)
    p1.add_argument("--out-dir", required=True)

    p2 = sub.add_parser("color-swap")
    p2.add_argument("--out-dir", required=True)

    p3 = sub.add_parser("offline-upper-bound")
    p3.add_argument("--p3-dir", required=True)
    p3.add_argument("--out-json", required=True)

    args = ap.parse_args(argv)
    if args.cmd == "p3-analysis":
        cmd_p3_analysis(args)
    elif args.cmd == "color-swap":
        cmd_color_swap(args)
    elif args.cmd == "offline-upper-bound":
        cmd_offline_upper_bound(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
