#!/usr/bin/env python3
"""Collect diverse multi-run isolated Gazebo digit dataset with independent GT labels & dedup manifest.

Runs 8 disjoint Gazebo patrols (train / val / blind_test) using isolated
``ROS_DOMAIN_ID`` and ``GAZEBO_MASTER_URI`` ports, enables ``--sim-diag-save-crops``
for lossless PNG crops, labels observed tracks strictly from 3D GT geometry
(``label_patrol_tracks_independent.py``), extracts negative background ``reject``
patches away from all GT robot projections, preserves visible empty-armor entries,
and emits ``manifest.csv`` + ``quality_gate.json`` via ``export_crops_and_manifest.py``.

All collected data is strictly labeled ``source_domain="sim_gazebo"`` and NEVER
claims real-competition generalization.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SIM_SCRIPTS = REPO_ROOT / "sim" / "scripts"
TOOLS_DV = REPO_ROOT / "tools" / "digit_verifier"
for p in (str(SIM_SCRIPTS), str(TOOLS_DV)):
    if p not in sys.path:
        sys.path.insert(0, p)

from eval_e2_projection import PinholeCameraModel  # noqa: E402
import export_crops_and_manifest as ecm  # noqa: E402
from label_patrol_tracks_independent import (  # noqa: E402
    label_patrol_sequence,
    load_gt_series,
    lookup_frame_gt,
    project_gt_robot_bbox,
)
import sim_scenes  # noqa: E402

SIM_RADAR_SH = REPO_ROOT / "scripts" / "sim_radar.sh"


@dataclass(frozen=True)
class CollectionRunSpec:
    run_id: str
    split: str  # "train", "val", "blind_test"
    side: str   # "B" or "R"
    ros_domain_id: int
    gazebo_port: int
    wp_shift: int
    reverse_loop: bool
    speed_scale: float


def default_collection_plan() -> List[CollectionRunSpec]:
    return [
        CollectionRunSpec("ds_blue_train_1", "train", "B", 51, 11391, 0, False, 1.00),
        CollectionRunSpec("ds_red_train_1", "train", "R", 52, 11392, 0, False, 1.00),
        CollectionRunSpec("ds_blue_train_2", "train", "B", 53, 11393, 2, True, 1.25),
        CollectionRunSpec("ds_red_train_2", "train", "R", 54, 11394, 2, True, 1.25),
        CollectionRunSpec("ds_blue_val", "val", "B", 55, 11395, 1, False, 1.15),
        CollectionRunSpec("ds_red_val", "val", "R", 56, 11396, 1, False, 1.15),
        CollectionRunSpec("ds_blue_test", "blind_test", "B", 57, 11397, 3, True, 1.10),
        CollectionRunSpec("ds_red_test", "blind_test", "R", 58, 11398, 3, True, 1.10),
    ]


def build_varied_scene_json(spec: CollectionRunSpec, out_path: Path) -> None:
    """Create CAD-valid waypoint-shifted / reversed scene JSON on match_2027."""
    base = sim_scenes.get_scene("match_2027")
    robots: Dict[str, Any] = {}
    for mname, rspec in base.items():
        wps = list(rspec.waypoints)
        holds = list(rspec.hold_seconds)
        legs = list(rspec.leg_seconds)
        if spec.reverse_loop:
            wps = list(reversed(wps))
            holds = list(reversed(holds))
            legs = list(reversed(legs))
        if len(wps) > 1:
            k = spec.wp_shift % len(wps)
            wps = wps[k:] + wps[:k]
            holds = holds[k:] + holds[:k]
            legs = legs[k:] + legs[:k]
        robots[mname] = {
            "code": rspec.code,
            "target": rspec.target,
            "team": rspec.team,
            "number": rspec.number,
            "support_zone": rspec.support_zone,
            "speed_mps": round(rspec.speed_mps * spec.speed_scale, 3),
            "spawn_pose": list(wps[0]),
            "waypoints": [list(w) for w in wps],
            "hold_seconds": holds,
            "leg_seconds": legs,
            "notes": f"{rspec.notes} [dataset shift={spec.wp_shift}, rev={spec.reverse_loop}, spd={spec.speed_scale}]",
        }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps({"schema": "uprising.radar.sim_scene.v1", "scene": "match_2027", "robots": robots}, indent=2) + "\n",
        encoding="utf-8",
    )


def _count_lines(p: Path) -> int:
    if not p.is_file():
        return 0
    with p.open("r", encoding="utf-8") as fh:
        return sum(1 for ln in fh if ln.strip())


def run_gazebo_collection(
    spec: CollectionRunSpec,
    dataset_root: Path,
    *,
    min_frames: int = 80,
    max_wall_s: float = 34.0,
) -> Path:
    """Launch isolated Gazebo patrol with lossless crop saving and clean teardown."""
    rdir = dataset_root / "runs" / spec.run_id
    rdir.mkdir(parents=True, exist_ok=True)
    scene_json = rdir / "scene.json"
    eval_jsonl = rdir / "eval.jsonl"
    diag_dir = rdir / "diag"
    sim_run_dir = rdir / "sim_run"
    console_log = rdir / "console.log"

    for stale in (
        eval_jsonl,
        eval_jsonl.with_name("eval.gt.jsonl"),
        eval_jsonl.with_name("eval.drops.jsonl"),
        diag_dir / "diag_frames.jsonl",
    ):
        if stale.exists():
            stale.unlink()
    diag_dir.mkdir(parents=True, exist_ok=True)
    build_varied_scene_json(spec, scene_json)

    cmd = [
        str(SIM_RADAR_SH),
        "--side",
        spec.side,
        "--headless",
        "--gt-rate",
        "40.0",
        "--scene",
        "match_2027",
        "--scene-file",
        str(scene_json),
        "--ros-domain-id",
        str(spec.ros_domain_id),
        "--gazebo-port",
        str(spec.gazebo_port),
        "--run-id",
        spec.run_id,
        "--run-dir",
        str(sim_run_dir),
        "--eval-jsonl",
        str(eval_jsonl),
        "--sim-diag-dir",
        str(diag_dir),
        "--sim-diag-save-crops",
    ]
    diag_jsonl = diag_dir / "diag_frames.jsonl"
    t0 = time.monotonic()
    with console_log.open("w", encoding="utf-8") as log_fh:
        proc = subprocess.Popen(
            cmd,
            cwd=str(REPO_ROOT),
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            while True:
                now = time.monotonic()
                n_diag = _count_lines(diag_jsonl)
                n_eval = _count_lines(eval_jsonl)
                if n_diag >= min_frames and n_eval >= min_frames:
                    break
                if proc.poll() is not None:
                    break
                if (now - t0) >= max_wall_s:
                    break
                time.sleep(0.5)
        finally:
            if proc.poll() is None:
                for sig, wait_s in ((signal.SIGINT, 12), (signal.SIGTERM, 5), (signal.SIGKILL, 5)):
                    if proc.poll() is not None:
                        break
                    try:
                        os.killpg(os.getpgid(proc.pid), sig)
                    except ProcessLookupError:
                        break
                    try:
                        proc.wait(timeout=wait_s)
                    except subprocess.TimeoutExpired:
                        continue
    return rdir


def _boxes_clear_with_margin(
    cand: Tuple[int, int, int, int],
    forbidden: Sequence[Tuple[float, float, float, float]],
    margin: int = 24,
) -> bool:
    cx1, cy1, cx2, cy2 = cand
    for fx1, fy1, fx2, fy2 in forbidden:
        if not (cx2 <= fx1 - margin or cx1 >= fx2 + margin or cy2 <= fy1 - margin or cy1 >= fy2 + margin):
            return False
    return True


def extract_run_records(
    spec: CollectionRunSpec,
    rdir: Path,
    *,
    max_neg_per_run: int = 120,
    seed_offset: int = 0,
) -> List[Dict[str, Any]]:
    """Build verified positive/empty-armor records and negative reject crops for one run."""
    diag_dir = rdir / "diag"
    diag_jsonl = diag_dir / "diag_frames.jsonl"
    gt_jsonl = rdir / "eval.gt.jsonl"
    labels_jsonl = rdir / "labels.jsonl"
    labels_summary = rdir / "labels_summary.json"
    if not diag_jsonl.is_file() or not gt_jsonl.is_file():
        raise FileNotFoundError(f"Missing diag/gt for run {spec.run_id}: {diag_jsonl}, {gt_jsonl}")

    label_patrol_sequence(diag_jsonl, gt_jsonl, labels_jsonl, side=spec.side, summary_json=labels_summary)
    labels_by_seq: Dict[int, Dict[str, Any]] = {}
    for ln in labels_jsonl.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            j = json.loads(ln)
            labels_by_seq[int(j["proc_seq"])] = j.get("tracks") or {}

    gt_series = load_gt_series(gt_jsonl)
    cam = PinholeCameraModel.from_gazebo_side(spec.side)

    records: List[Dict[str, Any]] = []
    neg_dir = rdir / "neg_crops"
    neg_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(1000 + spec.ros_domain_id + seed_offset)
    neg_count = 0

    diag_lines = [json.loads(l) for l in diag_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    neg_stride = max(1, len(diag_lines) // 30)

    for frame_idx_i, dj in enumerate(diag_lines):
        pseq = int(dj.get("proc_seq", 0))
        stamp_ns = int(dj.get("image_stamp_ns", 0))
        tlabs = labels_by_seq.get(pseq, {})
        fgt = lookup_frame_gt(gt_series, stamp_ns, max_dt_ns=120_000_000)

        for tr in dj.get("tracks") or []:
            if not tr.get("observed", True):
                continue
            tid = int(tr.get("track_id", -1))
            lab = tlabs.get(str(tid), {})
            if lab.get("unjudgeable"):
                continue
            true_tgt = str(lab.get("true_label") or "")
            if true_tgt == "reject":
                continue
            if len(true_tgt) != 2 or true_tgt[1] not in ("1", "3", "4", "7"):
                continue
            true_digit = true_tgt[1]

            roi_rel = str(tr.get("roi_crop_file") or "")
            roi_abs = str(diag_dir / roi_rel) if roi_rel and (diag_dir / roi_rel).is_file() else ""
            armors = tr.get("armors") or []

            if not armors:
                records.append(
                    {
                        "run_id": spec.run_id,
                        "split": spec.split,
                        "scenario": "match_2027",
                        "camera_side": spec.side,
                        "capture_mode": "patrol",
                        "source_domain": "sim_gazebo",
                        "frame_idx": pseq,
                        "track_id": tid,
                        "has_armor_candidate": False,
                        "armor_crop_path": "",
                        "roi_crop_path": roi_abs,
                        "raw_class": "",
                        "raw_conf": 0.0,
                        "light_color": "",
                        "top1_class": "",
                        "top1_score": 0.0,
                        "top2_class": "",
                        "top2_score": 0.0,
                        "true_digit": true_digit,
                        "true_target": true_tgt,
                        "suggested_true_label": true_tgt,
                        "label_status": "verified_empty_armor_box",
                        "label_source": "independent_gt_box",
                        "review_status": "verified",
                        "license_info": "internal_sim",
                    }
                )
                continue

            for aidx, arm in enumerate(armors):
                acrop_rel = str(arm.get("armor_crop_file") or "")
                acrop_abs = str(diag_dir / acrop_rel) if acrop_rel and (diag_dir / acrop_rel).is_file() else ""
                if not acrop_abs:
                    continue
                topk = arm.get("top_k") or []
                records.append(
                    {
                        "run_id": spec.run_id,
                        "split": spec.split,
                        "scenario": "match_2027",
                        "camera_side": spec.side,
                        "capture_mode": "patrol",
                        "source_domain": "sim_gazebo",
                        "frame_idx": pseq,
                        "track_id": tid,
                        "has_armor_candidate": True,
                        "armor_crop_path": acrop_abs,
                        "roi_crop_path": roi_abs,
                        "raw_class": str(arm.get("raw_class_name") or ""),
                        "raw_conf": round(float(arm.get("confidence", 0.0)), 6),
                        "light_color": str(arm.get("light_color") or ""),
                        "top1_class": str(topk[0].get("class_name", "")) if len(topk) >= 1 else "",
                        "top1_score": float(topk[0].get("score", 0.0)) if len(topk) >= 1 else 0.0,
                        "top2_class": str(topk[1].get("class_name", "")) if len(topk) >= 2 else "",
                        "top2_score": float(topk[1].get("score", 0.0)) if len(topk) >= 2 else 0.0,
                        "true_digit": true_digit,
                        "true_target": true_tgt,
                        "suggested_true_label": true_tgt,
                        "label_status": "verified_independent_gt_box",
                        "label_source": "independent_gt_box",
                        "review_status": "verified",
                        "license_info": "internal_sim",
                    }
                )

        # Extract negative "reject" patches strictly away from all GT robot projections & car boxes
        if frame_idx_i % neg_stride == 0 and neg_count < max_neg_per_run and dj.get("image_file"):
            img_p = diag_dir / str(dj["image_file"])
            if not img_p.is_file():
                continue
            frame_bgr = cv2.imread(str(img_p))
            if frame_bgr is None:
                continue
            ih, iw = frame_bgr.shape[:2]
            forbidden: List[Tuple[float, float, float, float]] = []
            for gt in fgt.values():
                proj = project_gt_robot_bbox(cam, float(gt["x_cm"]), float(gt["y_cm"]), float(gt.get("z_cm", 0.0)))
                if proj is not None:
                    forbidden.append(proj["bbox"])
            for tr in dj.get("tracks") or []:
                if tr.get("car_box") and len(tr["car_box"]) == 4:
                    forbidden.append(tuple(float(v) for v in tr["car_box"]))

            # Sample varied structured regions (horizon/barriers/elevated/towers/floor)
            attempts = 0
            per_frame_neg = 0
            while attempts < 40 and per_frame_neg < 4 and neg_count < max_neg_per_run:
                attempts += 1
                pw = rng.randint(16, 44)
                ph = rng.randint(12, 34)
                x1 = rng.randint(30, max(31, iw - pw - 30))
                y1 = rng.randint(180, max(181, ih - ph - 20))
                cand = (x1, y1, x1 + pw, y1 + ph)
                if not _boxes_clear_with_margin(cand, forbidden, margin=26):
                    continue
                patch = frame_bgr[cand[1] : cand[3], cand[0] : cand[2]]
                if patch.size == 0 or float(np.std(patch)) < 6.0:
                    continue
                neg_path = neg_dir / f"neg_f{pseq:06d}_{per_frame_neg}.png"
                cv2.imwrite(str(neg_path), patch)
                records.append(
                    {
                        "run_id": spec.run_id,
                        "split": spec.split,
                        "scenario": "match_2027",
                        "camera_side": spec.side,
                        "capture_mode": "patrol_bg_patch",
                        "source_domain": "sim_gazebo",
                        "frame_idx": pseq,
                        "track_id": -1,
                        "has_armor_candidate": True,
                        "armor_crop_path": str(neg_path),
                        "roi_crop_path": "",
                        "raw_class": "",
                        "raw_conf": 0.0,
                        "light_color": "",
                        "top1_class": "",
                        "top1_score": 0.0,
                        "top2_class": "",
                        "top2_score": 0.0,
                        "true_digit": "reject",
                        "true_target": "reject",
                        "suggested_true_label": "reject",
                        "label_status": "verified_negative_bg",
                        "label_source": "independent_gt_clear_bg",
                        "review_status": "verified",
                        "license_info": "internal_sim",
                    }
                )
                neg_count += 1
                per_frame_neg += 1

    return records


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Collect multi-run isolated RM27 sim digit dataset")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--min-frames", type=int, default=80)
    parser.add_argument("--max-wall-s", type=float, default=34.0)
    parser.add_argument("--skip-gazebo", action="store_true", help="Only rebuild manifest from existing runs in --out-dir")
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    plan = default_collection_plan()
    all_records: List[Dict[str, Any]] = []

    for idx, spec in enumerate(plan, start=1):
        rdir = args.out_dir / "runs" / spec.run_id
        if not args.skip_gazebo:
            print(
                f"[Collect {idx}/{len(plan)}] {spec.run_id} (split={spec.split}, side={spec.side}, domain={spec.ros_domain_id}, port={spec.gazebo_port})...",
                flush=True,
            )
            rdir = run_gazebo_collection(spec, args.out_dir, min_frames=args.min_frames, max_wall_s=args.max_wall_s)
        recs = extract_run_records(spec, rdir)
        pos_cnt = sum(1 for r in recs if r["has_armor_candidate"] and r["true_digit"] != "reject")
        empty_cnt = sum(1 for r in recs if not r["has_armor_candidate"])
        neg_cnt = sum(1 for r in recs if r["true_digit"] == "reject")
        print(
            f"  -> {spec.run_id}: extracted pos_armor={pos_cnt}, empty_armor_box={empty_cnt}, reject={neg_cnt}",
            flush=True,
        )
        all_records.extend(recs)

    summary = ecm.build_dedup_dataset_manifest(
        all_records,
        out_csv=args.out_dir / "manifest.csv",
        out_summary=args.out_dir / "manifest_summary.json",
        out_quality_gate=args.out_dir / "quality_gate.json",
    )
    gate = {k: v for k, v in summary.items() if k != "rows"}
    print("\n=== Dataset Quality Gate ===")
    print(json.dumps(gate, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
