#!/usr/bin/env python3
"""Pre-threshold (conf >= 0.01) & pre-NMS OpenVINO visual gap diagnostics for RMUC 2027.

Inspects raw car-detector (640x640) and armor-detector (320x320) tensor responses
around independently GT-projected robot boxes to distinguish:
  * true_missing_car_response (no pre-NMS car-model box >= 0.01 on GT target)
  * subthreshold_car_det (0.01 <= conf < tracker_low_conf 0.08 or < high_conf 0.18)
  * car_wrong_class (e.g. 'watcher'/'armor'/'ignore' instead of 'car')
  * car_present_no_armor_response (armor-model pre-NMS max < 0.01)
  * subthreshold_armor_det (0.01 <= conf < armor_conf_threshold 0.22)
  * armor_class_confusion (e.g. B7->B1, R7->R1, R3->R5 at pre-threshold / post-threshold)
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
SIM_SCRIPTS = REPO_ROOT / "sim" / "scripts"
if str(SIM_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SIM_SCRIPTS))

from eval_e2_projection import PinholeCameraModel  # noqa: E402
from label_patrol_tracks_independent import load_gt_series, lookup_frame_gt, project_gt_robot_bbox  # noqa: E402
import sim_eval  # noqa: E402


def _resolve_xml(model_dir_or_xml: Path) -> Path:
    if model_dir_or_xml.is_file() and model_dir_or_xml.suffix == ".xml":
        return model_dir_or_xml
    if model_dir_or_xml.is_dir():
        xmls = sorted(model_dir_or_xml.glob("*.xml"))
        if xmls:
            return xmls[0]
    raise FileNotFoundError(f"OpenVINO XML not found at {model_dir_or_xml}")


def _load_names(xml_path: Path, fallback_yaml: Path) -> List[str]:
    for cand in (xml_path.with_suffix(".yaml"), fallback_yaml):
        if cand.is_file():
            doc = yaml.safe_load(cand.read_text(encoding="utf-8")) or {}
            names = doc.get("names")
            if isinstance(names, list):
                return [str(x) for x in names]
            if isinstance(names, dict):
                return [str(v) for _, v in sorted((int(k), v) for k, v in names.items())]
    return []


def letterbox_bgr(src: np.ndarray, target_w: int, target_h: int) -> Tuple[np.ndarray, float, int, int]:
    h, w = src.shape[:2]
    r = min(float(target_w) / float(max(1, w)), float(target_h) / float(max(1, h)))
    new_w = min(target_w, max(1, int(round(w * r))))
    new_h = min(target_h, max(1, int(round(h * r))))
    dw = target_w - new_w
    dh = target_h - new_h
    left = dw // 2
    top = dh // 2
    canvas = np.full((target_h, target_w, 3), 114, dtype=np.uint8)
    resized = cv2.resize(src, (new_w, new_h), interpolation=cv2.INTER_LINEAR) if (w != new_w or h != new_h) else src
    canvas[top : top + new_h, left : left + new_w] = resized
    return canvas, float(r), left, top


def nchw_rgb_f32_from_letterbox(canvas_bgr: np.ndarray) -> np.ndarray:
    rgb = cv2.cvtColor(canvas_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return np.ascontiguousarray(np.transpose(rgb, (2, 0, 1))[None, ...], dtype=np.float32)


def decode_yolov5_pre_and_post_nms(
    out_tensor: np.ndarray,
    class_names: Sequence[str],
    scale: float,
    pad_w: int,
    pad_h: int,
    orig_w: int,
    orig_h: int,
    *,
    low_conf: float = 0.01,
    nms_iou: float = 0.45,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Decode [1, N, 5+C] tensor into raw pre-NMS candidates (>= low_conf) and per-class NMS kept."""
    arr = np.asarray(out_tensor, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[0]
    rows, cols = arr.shape
    num_cls = cols - 5
    if num_cls <= 0:
        return [], []

    obj = arr[:, 4]
    mask = obj > low_conf
    cand_arr = arr[mask]
    if cand_arr.shape[0] == 0:
        return [], []

    cls_probs = cand_arr[:, 5 : 5 + num_cls]
    scores_mat = cand_arr[:, 4:5] * cls_probs
    best_cls = np.argmax(scores_mat, axis=1)
    best_scores = scores_mat[np.arange(cand_arr.shape[0]), best_cls]
    keep_low = best_scores > low_conf
    cand_arr = cand_arr[keep_low]
    scores_mat = scores_mat[keep_low]
    best_cls = best_cls[keep_low]
    best_scores = best_scores[keep_low]

    raw_cands: List[Dict[str, Any]] = []
    per_cls_boxes: Dict[int, List[List[float]]] = {}
    per_cls_scores: Dict[int, List[float]] = {}
    per_cls_meta: Dict[int, List[Dict[str, Any]]] = {}

    for idx in range(cand_arr.shape[0]):
        row = cand_arr[idx]
        cx, cy, w, h = float(row[0]), float(row[1]), float(row[2]), float(row[3])
        x1 = max(0.0, min(float(orig_w), ((cx - 0.5 * w) - pad_w) / scale))
        y1 = max(0.0, min(float(orig_h), ((cy - 0.5 * h) - pad_h) / scale))
        x2 = max(0.0, min(float(orig_w), ((cx + 0.5 * w) - pad_w) / scale))
        y2 = max(0.0, min(float(orig_h), ((cy + 0.5 * h) - pad_h) / scale))
        if x2 <= x1 or y2 <= y1:
            continue
        cid = int(best_cls[idx])
        sc = float(best_scores[idx])
        sc_row = scores_mat[idx]
        top_idx = np.argsort(-sc_row)[:3]
        top_k = [
            {
                "class_id": int(ci),
                "class_name": class_names[ci] if ci < len(class_names) else f"class{ci}",
                "score": round(float(sc_row[ci]), 5),
            }
            for ci in top_idx
        ]
        item = {
            "class_id": cid,
            "class_name": class_names[cid] if cid < len(class_names) else f"class{cid}",
            "conf": round(sc, 5),
            "box": [x1, y1, x2, y2],
            "top_k": top_k,
        }
        raw_cands.append(item)
        per_cls_boxes.setdefault(cid, []).append([x1, y1, x2 - x1, y2 - y1])
        per_cls_scores.setdefault(cid, []).append(sc)
        per_cls_meta.setdefault(cid, []).append(item)

    nms_kept: List[Dict[str, Any]] = []
    for cid, boxes in per_cls_boxes.items():
        idxs = cv2.dnn.NMSBoxes(boxes, per_cls_scores[cid], low_conf, nms_iou)
        for j in np.asarray(idxs).reshape(-1).tolist():
            nms_kept.append(per_cls_meta[cid][int(j)])
    nms_kept.sort(key=lambda d: -d["conf"])
    return raw_cands, nms_kept


def _bbox_iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    ua = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ub = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    u = ua + ub - inter
    return inter / u if u > 0.0 else 0.0


def _expand_crop_box(box: Sequence[float], w: int, h: int, margin: float = 0.10) -> Tuple[int, int, int, int]:
    bw = max(1.0, box[2] - box[0])
    bh = max(1.0, box[3] - box[1])
    x1 = max(0, int(math.floor(box[0] - bw * margin)))
    y1 = max(0, int(math.floor(box[1] - bh * margin)))
    x2 = min(w, int(math.ceil(box[2] + bw * margin)))
    y2 = min(h, int(math.ceil(box[3] + bh * margin)))
    if x2 <= x1 or y2 <= y1:
        return (0, 0, min(w, 1), min(h, 1))
    return (x1, y1, x2, y2)


class GapInspector:
    def __init__(self, device: str = "CPU") -> None:
        import openvino as ov

        self.core = ov.Core()
        car_xml = _resolve_xml(REPO_ROOT / "models" / "car_openvino_model")
        armor_xml = _resolve_xml(REPO_ROOT / "models" / "armor_batch_openvino_model")
        self.car_names = _load_names(car_xml, REPO_ROOT / "configs" / "car.yaml")
        self.armor_names = _load_names(armor_xml, REPO_ROOT / "configs" / "armor.yaml")

        car_model = self.core.read_model(str(car_xml))
        self.car_compiled = self.core.compile_model(car_model, device)
        armor_model = self.core.read_model(str(armor_xml))
        armor_model.reshape([1, 3, 320, 320])
        self.armor_compiled = self.core.compile_model(armor_model, device)

    def infer_car_raw(self, frame_bgr: np.ndarray, low_conf: float = 0.01) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        h, w = frame_bgr.shape[:2]
        can, sc, pw, ph = letterbox_bgr(frame_bgr, 640, 640)
        blob = nchw_rgb_f32_from_letterbox(can)
        out = next(iter(self.car_compiled({0: blob}).values()))
        return decode_yolov5_pre_and_post_nms(out, self.car_names, sc, pw, ph, w, h, low_conf=low_conf)

    def infer_armor_raw(self, roi_bgr: np.ndarray, low_conf: float = 0.01) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        h, w = roi_bgr.shape[:2]
        can, sc, pw, ph = letterbox_bgr(roi_bgr, 320, 320)
        blob = nchw_rgb_f32_from_letterbox(can)
        out = next(iter(self.armor_compiled({0: blob}).values()))
        return decode_yolov5_pre_and_post_nms(out, self.armor_names, sc, pw, ph, w, h, low_conf=low_conf)


def _match_gt_car_candidates(
    gt_bbox: Tuple[float, float, float, float],
    cands: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    gx = 0.5 * (gt_bbox[0] + gt_bbox[2])
    gy = 0.5 * (gt_bbox[1] + gt_bbox[3])
    matched = []
    for c in cands:
        bx1, by1, bx2, by2 = c["box"]
        cx = 0.5 * (bx1 + bx2)
        cy = 0.5 * (by1 + by2)
        iou = _bbox_iou(gt_bbox, c["box"])
        if iou >= 0.10 or math.hypot(cx - gx, cy - gy) <= 35.0:
            matched.append((iou, c))
    matched.sort(key=lambda item: (-item[1]["conf"], -item[0]))
    return [item[1] for item in matched]


def triage_run_target(
    inspector: GapInspector,
    run_name: str,
    diag_dir: Path,
    eval_jsonl: Path,
    gt_jsonl: Path,
    side: str,
    focus_targets: Sequence[str],
    *,
    max_frames: int = 30,
    car_high_th: float = 0.18,
    car_low_th: float = 0.08,
    armor_th: float = 0.22,
) -> Dict[str, Any]:
    diag_jsonl = diag_dir / "diag_frames.jsonl"
    if not diag_jsonl.is_file() or not gt_jsonl.is_file():
        raise FileNotFoundError(f"Missing diag/gt in {run_name}: {diag_jsonl}, {gt_jsonl}")

    cam = PinholeCameraModel.from_gazebo_side(side)
    gt_series = load_gt_series(gt_jsonl)
    rows = [json.loads(l) for l in diag_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    if not rows:
        return {"run_name": run_name, "frames_checked": 0}
    step = max(1, len(rows) // max_frames)
    sampled = rows[::step][:max_frames]

    per_target: Dict[str, Any] = {}
    for tgt in focus_targets:
        per_target[tgt] = {
            "frames_with_visible_gt": 0,
            "car_categories": Counter(),
            "car_pre_nms_confs": [],
            "car_matched_classes": Counter(),
            "armor_categories": Counter(),
            "armor_raw_top_classes": Counter(),
            "armor_raw_gt_class_scores": [],
            "armor_raw_confused_scores": [],
            "roi_box_sizes": [],
            "samples": [],
        }

    for row in sampled:
        img_name = row.get("image_file")
        if not img_name:
            continue
        img_path = diag_dir / img_name
        if not img_path.is_file():
            continue
        frame_bgr = cv2.imread(str(img_path))
        if frame_bgr is None:
            continue
        h, w = frame_bgr.shape[:2]
        fgt = lookup_frame_gt(gt_series, int(row.get("image_stamp_ns", 0)), max_dt_ns=120_000_000)

        car_pre, car_nms = inspector.infer_car_raw(frame_bgr, low_conf=0.01)
        raw_tracks = row.get("tracks") or []

        for tgt in focus_targets:
            if tgt not in fgt:
                continue
            gt = fgt[tgt]
            proj = project_gt_robot_bbox(cam, float(gt["x_cm"]), float(gt["y_cm"]), float(gt.get("z_cm", 0.0)))
            if proj is None:
                continue
            gt_box = proj["bbox"]
            st = per_target[tgt]
            st["frames_with_visible_gt"] += 1

            # Check pre-NMS car candidates on GT box (including ALL car-model classes!)
            m_pre = _match_gt_car_candidates(gt_box, car_pre)
            m_nms_car = [c for c in _match_gt_car_candidates(gt_box, car_nms) if c["class_name"] == "car"]

            best_car_any = m_pre[0] if m_pre else None
            best_car_cls_only = next((c for c in m_pre if c["class_name"] == "car"), None)

            if best_car_any is None:
                st["car_categories"]["zero_response_lt_0.01"] += 1
            else:
                st["car_matched_classes"][best_car_any["class_name"]] += 1
                if best_car_cls_only is None:
                    st["car_categories"][f"wrong_car_class:{best_car_any['class_name']}"] += 1
                else:
                    c_conf = float(best_car_cls_only["conf"])
                    st["car_pre_nms_confs"].append(c_conf)
                    if c_conf < car_low_th:
                        st["car_categories"]["subthreshold_lt_low_0.08"] += 1
                    elif c_conf < car_high_th:
                        st["car_categories"]["between_low_and_high_0.08_0.18"] += 1
                    else:
                        st["car_categories"]["detected_ge_high_0.18"] += 1

            # Prefer exact lossless PNG ROI crop from online C++ run when available
            roi_bgr = None
            roi_source = "frame_jpg_crop"
            x1, y1, x2, y2 = _expand_crop_box(m_nms_car[0]["box"] if m_nms_car else gt_box, w, h, margin=0.10)
            best_diag_tr = None
            best_tr_iou = 0.0
            for tr in raw_tracks:
                if not tr.get("observed", True) or not tr.get("car_box"):
                    continue
                tiou = _bbox_iou(gt_box, tr["car_box"])
                if tiou > best_tr_iou:
                    best_tr_iou = tiou
                    best_diag_tr = tr
            if best_diag_tr is not None and best_tr_iou >= 0.15 and best_diag_tr.get("roi_crop_file"):
                rcp = diag_dir / str(best_diag_tr["roi_crop_file"])
                if rcp.is_file():
                    loaded_roi = cv2.imread(str(rcp))
                    if loaded_roi is not None and loaded_roi.size > 0:
                        roi_bgr = loaded_roi
                        roi_source = "lossless_png_roi"
                        rcbox = best_diag_tr.get("roi_crop_box")
                        if isinstance(rcbox, list) and len(rcbox) == 4:
                            x1, y1, x2, y2 = [int(round(v)) for v in rcbox]
            if roi_bgr is None:
                roi_bgr = frame_bgr[y1:y2, x1:x2]

            st["roi_box_sizes"].append([x2 - x1, y2 - y1])
            arm_pre, arm_nms = inspector.infer_armor_raw(roi_bgr, low_conf=0.01)

            if not arm_nms:
                st["armor_categories"]["zero_armor_response_lt_0.01"] += 1
            else:
                top_a = arm_nms[0]
                acls = top_a["class_name"]
                aconf = float(top_a["conf"])
                st["armor_raw_top_classes"][acls] += 1
                if acls == tgt:
                    st["armor_raw_gt_class_scores"].append(aconf)
                    if aconf >= armor_th:
                        st["armor_categories"]["correct_ge_thresh_0.22"] += 1
                    else:
                        st["armor_categories"]["correct_subthreshold_0.01_0.22"] += 1
                else:
                    st["armor_raw_confused_scores"].append(aconf)
                    if aconf >= armor_th:
                        st["armor_categories"][f"confused_ge_thresh:{acls}"] += 1
                    else:
                        st["armor_categories"][f"confused_subthresh:{acls}"] += 1

            if len(st["samples"]) < 4:
                st["samples"].append(
                    {
                        "proc_seq": row.get("proc_seq"),
                        "image": img_name,
                        "roi_source": roi_source,
                        "gt_box": [round(x, 1) for x in gt_box],
                        "roi_crop": [x1, y1, x2, y2],
                        "best_car_pre": best_car_any,
                        "armor_nms_top3": arm_nms[:3],
                    }
                )

    out_targets: Dict[str, Any] = {}
    for tgt, st in per_target.items():
        cconfs = st["car_pre_nms_confs"]
        gconfs = st["armor_raw_gt_class_scores"]
        fconfs = st["armor_raw_confused_scores"]
        out_targets[tgt] = {
            "frames_with_visible_gt": st["frames_with_visible_gt"],
            "car_categories": dict(st["car_categories"]),
            "car_matched_classes": dict(st["car_matched_classes"]),
            "car_pre_nms_conf_stats": {
                "count": len(cconfs),
                "min": round(min(cconfs), 4) if cconfs else None,
                "mean": round(sum(cconfs) / len(cconfs), 4) if cconfs else None,
                "max": round(max(cconfs), 4) if cconfs else None,
            },
            "armor_categories": dict(st["armor_categories"]),
            "armor_raw_top_classes": dict(st["armor_raw_top_classes"]),
            "armor_true_class_conf": {
                "count": len(gconfs),
                "mean": round(sum(gconfs) / len(gconfs), 4) if gconfs else None,
                "max": round(max(gconfs), 4) if gconfs else None,
            },
            "armor_confused_conf": {
                "count": len(fconfs),
                "mean": round(sum(fconfs) / len(fconfs), 4) if fconfs else None,
                "max": round(max(fconfs), 4) if fconfs else None,
            },
            "mean_roi_wh": (
                [
                    round(sum(b[0] for b in st["roi_box_sizes"]) / len(st["roi_box_sizes"]), 1),
                    round(sum(b[1] for b in st["roi_box_sizes"]) / len(st["roi_box_sizes"]), 1),
                ]
                if st["roi_box_sizes"]
                else None
            ),
            "samples": st["samples"],
        }
    return {"run_name": run_name, "side": side, "frames_sampled": len(sampled), "targets": out_targets}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Pre-NMS conf>=0.01 visual model gap triage")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--e1a-root", type=Path, default=None)
    parser.add_argument("--patrol-run", action="append", default=[], help="NAME:SIDE:DIAG_DIR:EVAL_JSONL:GT_JSONL")
    parser.add_argument("--max-frames", type=int, default=30)
    args = parser.parse_args(argv)

    inspector = GapInspector("CPU")
    runs: List[Dict[str, Any]] = []

    if args.e1a_root is not None:
        if not args.e1a_root.is_dir():
            raise FileNotFoundError(f"--e1a-root missing: {args.e1a_root}")
        iso_specs = [
            ("blue_B3_only", "B", ["B3"]),
            ("blue_B1_only", "B", ["B1"]),
            ("blue_B7_only", "B", ["B7"]),
            ("red_R7_only", "R", ["R7"]),
            ("red_R3_only", "R", ["R3"]),
        ]
        for scen, side, tgts in iso_specs:
            sd = args.e1a_root / scen
            if (sd / "diag" / "diag_frames.jsonl").is_file():
                runs.append(
                    triage_run_target(
                        inspector,
                        scen,
                        sd / "diag",
                        sd / "eval.jsonl",
                        sd / "eval.gt.jsonl",
                        side,
                        tgts,
                        max_frames=min(15, args.max_frames),
                    )
                )

    for pspec in args.patrol_run:
        parts = pspec.split(":")
        if len(parts) != 5:
            raise ValueError(f"Expected NAME:SIDE:DIAG_DIR:EVAL_JSONL:GT_JSONL, got {pspec!r}")
        rname, rside, ddir_s, ep_s, gp_s = parts
        runs.append(
            triage_run_target(
                inspector,
                rname,
                Path(ddir_s),
                Path(ep_s),
                Path(gp_s),
                rside,
                ["B1", "B3", "B4", "B7", "R1", "R3", "R4", "R7"],
                max_frames=args.max_frames,
            )
        )

    if not runs:
        raise FileNotFoundError("No valid runs found to triage")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.out_dir / "visual_gap_triage.json"
    out_md = args.out_dir / "visual_gap_triage.md"
    out_json.write_text(json.dumps({"schema": "uprising.radar.visual_gap_triage.v1", "runs": runs}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    lines = ["# Visual Model Pre-Threshold (conf>=0.01) & Pre-NMS Gap Triage", ""]
    for run in runs:
        lines.append(f"## {run['run_name']} (side={run['side']}, sampled={run['frames_sampled']})")
        for tgt, st in run["targets"].items():
            lines.append(
                f"- **{tgt}** (vis_gt={st['frames_with_visible_gt']}, mean_roi={st['mean_roi_wh']}): "
                f"car={st['car_categories']} car_cls={st['car_matched_classes']} car_conf={st['car_pre_nms_conf_stats']} | "
                f"armor={st['armor_categories']} armor_top={st['armor_raw_top_classes']} "
                f"true_conf={st['armor_true_class_conf']} confused_conf={st['armor_confused_conf']}"
            )
        lines.append("")
    md_text = "\n".join(lines)
    out_md.write_text(md_text, encoding="utf-8")
    print(md_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
