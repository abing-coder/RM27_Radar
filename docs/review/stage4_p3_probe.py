"""Inspect raw Stage 4 P3 artifacts without ROS, editing logs or rerunning Gazebo."""
import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "sim/scripts"))
from sim_scenes import get_scene


def lines(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def jumps(path, speeds):
    prev = {}
    for row in lines(path):
        name = row["target"]
        key = row["run_id"], row["sim_epoch"], name
        t = row["stamp_ns"] * 1e-9
        xy = row["x_cm"] / 100, row["y_cm"] / 100
        if key in prev:
            last_t, last_xy = prev[key]
            dist = math.dist(last_xy, xy)
            if 0 < t - last_t < 0.2 and dist > 1:
                print(f"  {name} {last_t:.3f}..{t:.3f}s delta={dist:.3f}m "
                      f"sampled={dist / (t - last_t):.3f}m/s configured={speeds[name]}m/s")
        prev[key] = t, xy


def replay(root):
    speeds = {s.target: s.speed_mps for s in get_scene("rules_2027_8car").values()}
    totals = Counter()
    for color in ("blue", "red"):
        for mode in ("freeze", "patrol"):
            for rep in (1, 2, 3):
                folder = root / f"V6_{color}_{mode}_rep{rep}"
                metrics = json.loads((folder / "summary.json").read_text())["v2_metrics"]
                rows = list(lines(folder / "eval.jsonl"))
                stamps = [r["image_stamp_ns"] for r in rows]
                span = (stamps[-1] - stamps[0]) / 1e9
                methods = Counter()
                for r in rows:
                    for target, rob in r["robots"].items():
                        if rob["gt_status"] != "ok":
                            continue
                        methods[rob.get("gt_selected_method")] += 1
                        if target[0] == color[0].upper():
                            continue
                        totals[color, mode, "G"] += 1
                        if rob["state"] == "measured":
                            totals[color, mode, "P"] += 1
                            if math.dist(rob["vis_xy"], rob["gt_xy"]) < 80:
                                totals[color, mode, "good"] += 1
                print(folder.name, f"span={span:.3f}s eval={(len(stamps)-1)/span:.3f}Hz",
                      dict(methods), "ledger", metrics["alignment"]["gt_sources_eval"])
                for k, item in metrics["slices"]["by_target"].items():
                    ratio = item["car_recall_all_gt"]
                    if ratio["num"] > ratio["den"]:
                        print("  invalid car_recall_all_gt", k, ratio)
                jumps(folder / "eval.gt.jsonl", speeds)
            print(color, mode, "enemy G/P/<80", [totals[color, mode, k] for k in ("G", "P", "good")])

    for color in ("red", "blue"):
        path = root / f"V6_{color}_freeze_rep1/diag/diag_frames.jsonl"
        r = next(x for x in lines(path) if x["proc_seq"] == 4)
        print(color, "frame 4 raw car scores", [round(x["confidence"], 4) for x in r["raw_car_detections"]])
        for track in r["tracks"]:
            scores = {k: x for k, x in track["raw_scores"].items() if x > 0}
            rounded = {k: round(x, 4) for k, x in scores.items()}
            normalized = {k: round(x / sum(scores.values()), 4) for k, x in scores.items()}
            print("  track", track["track_id"], rounded, normalized,
                  track["proposed_label"], track["final_target"], track["identity_reject_reason"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("p3_v6_runs", type=Path)
    replay(parser.parse_args().p3_v6_runs)
