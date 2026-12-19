"""Paired CPU replay of stage 5 diagnostic JPEGs. No temporal tracking or online GT."""
import argparse
import csv
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import openvino as ov
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "sim/scripts"))
import stage5_funnel_and_forensics as s5
import stage4_visibility_eval as vis


def detector(core, folder, name, size, threshold, nms):
    base = ROOT / "models" / folder
    labels = yaml.safe_load((base / f"{name}.yaml").read_text())["names"]
    model = core.read_model(str(base / f"{name}.xml"))
    model.reshape({0: [1, 3, size, size]})
    compiled = core.compile_model(model, "CPU")
    request = compiled.create_infer_request()

    def detect(image, x=0, y=0):
        lb, scale, px, py = s5._ov_letterbox(image, size, size)
        blob = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None].astype(np.float32) / 255
        output = request.infer({0: blob})[compiled.output(0)]
        dets = s5._ov_yolo_decode(output, scale, px, py, image.shape[1], image.shape[0],
                                  threshold, nms, labels)
        for d in dets:
            a, b, c, e = d["box"]
            d["box"] = [a + x, b + y, c + x, e + y]
        return dets

    return detect


def variants(frame, detect):
    h, w = frame.shape[:2]
    full = [d for d in detect(frame)[:14] if d["class_name"] == "car"]
    yield "full", full
    all_boxes = full.copy()
    tw = int(w * 0.58)
    for left in (0, w - tw):
        tile = frame[:int(0.65 * h), left:left + tw]
        all_boxes.extend(d for d in detect(tile, left)[:14] if d["class_name"] == "car")
    yield "full_2tiles", s5._nms_dets(all_boxes)[:14]


def armor_boxes(frame, box, detect, cache):
    a, b, c, d = box
    dx, dy = (c - a) * 0.10, (d - b) * 0.10
    x, y = max(0, math.floor(a - dx)), max(0, math.floor(b - dy))
    x2, y2 = min(frame.shape[1], math.ceil(c + dx)), min(frame.shape[0], math.ceil(d + dy))
    key = x, y, x2, y2
    if key not in cache:
        cache[key] = detect(frame[y:y2, x:x2], x, y)[:2]
    return cache[key]


def sample(folder):
    log = vis.align_run_logs(folder / "diag/diag_frames.jsonl", folder / "eval.jsonl",
                             folder / "eval.gt.jsonl", folder / "eval.drops.jsonl")
    rows = log["aligned_rows"]
    stamps = np.array([er["image_stamp_ns"] for _, _, er in rows])
    if stamps[-1] - stamps[0] < 60e9 or np.any(np.diff(stamps) <= 0):
        raise ValueError(folder)
    indices = [int(np.argmin(abs(stamps - stamps[0] - sec * 10**9))) for sec in range(1, 60, 2)]
    if len(set(indices)) != 30:
        raise ValueError("Repeated sample frame")
    for i in indices:
        (rid, ep, seq), dr, er = rows[i]
        gt = s5.lpt.lookup_frame_gt_partitioned(log["part_gt"], er["image_stamp_ns"],
                                                 run_id=rid, sim_epoch=ep, max_dt_ns=120_000_000)
        frame = cv2.imread(str(folder / "diag" / dr["image_file"]))
        if len(gt) != 8 or frame is None:
            raise ValueError((folder, seq, len(gt)))
        yield seq, gt, frame, dr["raw_car_detections"]


def run(root):
    core = ov.Core()
    car = detector(core, "car_openvino_model", "car", 640, 0.08, 0.5)
    armor = detector(core, "armor_batch_openvino_model", "armor_batch", 320, 0.22, 0.2)
    field = s5.e2.RayMeshOpen3DProjector.build_scene_from_audit(s5.aft.FieldCollisionAudit())[0]
    for color, enemy in (("blue", "R"), ("red", "B")):
        scene, geom = s5._make_vis_scene(color, "rm27_s98", field)
        for rep in (1, 2, 3):
            folder = root / f"V6_{color}_patrol_rep{rep}"
            print(folder.name, file=sys.stderr)
            for seq, gt, frame, original in sample(folder):
                vm = scene.evaluate_frame_visibility(gt, geom)
                eligible = {k: v for k, v in vm.items() if v["body_is_visible"]}
                cache = {}
                for mode, cars in [("logged", original), *variants(frame, car)]:
                    # Identify all ROI crops before using GT to score them.
                    arms = [armor_boxes(frame, d["box"], armor, cache) for d in cars]
                    for threshold in (0.08, 0.18):
                        idx = [i for i, d in enumerate(cars) if d["confidence"] >= threshold]
                        match = vis.match_car_boxes_one_to_one([cars[i]["box"] for i in idx], eligible)
                        row = dict(side=color, rep=rep, seq=seq, mode=mode, threshold=threshold,
                                   boxes=len(idx), unmatched=len(match["unmatched_dets"]),
                                   visible=0, hit=0, iou30=0, armor_visible=0, own=0, correct=0)
                        for target, vi in eligible.items():
                            if not target.startswith(enemy):
                                continue
                            row["visible"] += 1
                            row["armor_visible"] += int(vi["armor_is_visible"])
                            if target not in match["gt_to_det"]:
                                continue
                            j, iou = match["gt_to_det"][target]
                            row["hit"] += 1
                            row["iou30"] += int(iou >= 0.30)
                            if not vi["armor_is_visible"]:
                                continue
                            hits = [d for d in arms[idx[j]] if
                                    vis.match_armor_boxes_one_to_one([d], vm, target)["matched_plates_primary"]]
                            row["own"] += int(bool(hits))
                            row["correct"] += int(any(d["class_name"] == target for d in hits))
                        yield row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("s52_base_i0", type=Path)
    writer = None
    for record in run(parser.parse_args().s52_base_i0):
        if writer is None:
            writer = csv.DictWriter(sys.stdout, fieldnames=list(record), lineterminator="\n")
            writer.writeheader()
        writer.writerow(record)
