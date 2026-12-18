"""Read-only cross-check for the local Stage E evidence and a replay isolation probe."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "sim/scripts"))
from rule_replay_2027 import replay_stage_b_jsonl


def records(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def check_runs(root):
    by_run = {}
    for path in sorted((root / "stage_e_regression_logs").glob("*/eval.jsonl")):
        counts = Counter()
        for row in records(path):
            counts["frames"] += 1
            if row.get("infer_ms") is None:
                counts["missing_infer_ms"] += 1
            for role, slot in row["robots"].items():
                if slot["state"] == "measured" and slot["gt_status"] == "ok":
                    error = math.dist(slot["gt_xy"], slot["vis_xy"])
                    if abs(error - slot["err_cm"]) > 0.00051:
                        raise ValueError(f"{path} frame {row['proc_seq']} {role}: inconsistent error")
                    counts["pairs"] += 1
                    if error >= 160:
                        counts["ge160_" + role] += 1
        by_run[path.parent.name] = counts
    if not by_run:
        raise FileNotFoundError("No stage_e_regression_logs/*/eval.jsonl files")
    return by_run


def check_crops(root):
    path = root / "stage_e3_logs/e1a_crop_manifest.csv"
    with path.open(encoding="utf-8", newline="") as stream:
        crops = list(csv.DictReader(stream))
    result = {"rows": len(crops), "status": Counter(r["label_status"] for r in crops)}
    for key in ("crop_path", "roi_crop_path"):
        digests = set()
        for row in crops:
            if not row[key]:
                continue
            path = Path(row[key])
            if "stage_e1a_logs" in path.parts:
                path = root.joinpath(*path.parts[path.parts.index("stage_e1a_logs"):])
            digests.add(hashlib.sha256(path.read_bytes()).digest())
        result["unique_" + key] = len(digests)
    return result


def check_e2(root):
    base = root / "stage_e1a_logs"

    def frame_key(row):
        return tuple(row[k] for k in ("sim_epoch", "proc_seq", "rx_seq", "image_stamp_ns"))

    def index(path):
        result = {}
        for row in records(path):
            key = frame_key(row)
            if key in result:
                raise ValueError(f"{path}: duplicate frame {key}")
            result[key] = row
        return result

    frames = index(base / "8car_red_patrol_40hz.jsonl")
    diag = index(base / "red_patrol_40hz_diag/diag_frames.jsonl")
    if frames.keys() != diag.keys():
        raise ValueError("Unmatched red patrol frame keys")
    counts = Counter()
    for key, row in diag.items():
        for track in row["tracks"]:
            role = track.get("final_target")
            if role not in ("R1", "R4") or track.get("final_state") != "measured":
                continue
            slot = frames[key]["robots"][role]
            if slot.get("gt_xy") is None or slot.get("err_cm") is None:
                counts["missing_gt_or_error"] += 1
            elif slot["err_cm"] >= 160:
                counts["excluded_ge160"] += 1
            elif not all(len(track.get(k) or []) == 2 for k in ("proj_input_px", "box_bottom_foot_px")):
                counts["missing_pixels"] += 1
            else:
                counts["included"] += 1
    return counts


def probe_segments():
    """Independent blue and red runs, each ending on its first P >= 100 event."""
    def make_run(side):
        return [
            dict(schema="uprising.radar.sim_eval_record.v2", run_id=side, side=side,
                 sim_epoch=1, image_stamp_ns=1_000_000_000 + i * 200_000_000,
                 proc_seq=i + 1, rx_seq=i + 1, infer_ms=0,
                 robots={"R1": dict(gt_status="ok", gt_xy=[100, 200], gt_selected_method="exact",
                                    state="measured", vis_xy=[100, 200], err_cm=0)})
            for i in range(14)
        ]

    blue, red = make_run("blue"), make_run("red")
    results = {}
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "test.jsonl"
        for label, rows in (("blue", blue), ("red", red), ("joint", blue + red)):
            path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            book = replay_stage_b_jsonl(path, tx_rate_hz=5, availability_mode="ideal_zero_latency")["rule_replay"]
            if book.get("is_mixed_segments"):
                results[label] = dict(
                    side=book["side"],
                    aggregated_progress_valid=book["aggregated_progress_valid"],
                    segments=[
                        dict(
                            side=seg["side"],
                            final_P=seg["per_target"]["R1"]["P"],
                            union_s=seg["opponent_union_vulnerable_s"],
                        )
                        for seg in book["segments"]
                    ],
                )
            else:
                results[label] = dict(
                    side=book["side"],
                    final_P=book["per_target"]["R1"]["P"],
                    union_s=book["opponent_union_vulnerable_s"],
                )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path, help="Parent directory of the stage_e*_logs folders")
    args = parser.parse_args()
    report = {"segment_probe": probe_segments()}
    if args.scratch:
        report["runs"] = check_runs(args.scratch)
        report["crops"] = check_crops(args.scratch)
        report["red_patrol_e2"] = check_e2(args.scratch)
    print(json.dumps(report, indent=2))
