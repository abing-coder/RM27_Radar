"""Paired C++ replay on a losslessly encoded, independently labeled capture."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
import yaml

import neural_config
import robot_profiles
from train_neural import LABELS, project

ROOT = Path(__file__).resolve().parents[2]


def encode(folder, movie, rows):
    subprocess.run(["ffmpeg", "-loglevel", "error", "-framerate", "10", "-i", str(folder / "%04d.png"),
                    "-c:v", "ffv1", "-pix_fmt", "bgr0", str(movie)], check=True)
    cap = cv2.VideoCapture(str(movie))
    for row in rows:
        ok, image = cap.read()
        if not ok or hashlib.sha256(image.tobytes()).hexdigest() != row["sha256"]:
            raise ValueError("Video round-trip changed pixels")
    if cap.read()[0]:
        raise ValueError("Unexpected frames after labeled sequence")
    cap.release()


def overlap(box, truth):
    x, y, w, h = truth
    a, b, c, d = box
    inter = max(0, min(x+w/2, c)-max(x-w/2, a))*max(0, min(y+h/2, d)-max(y-h/2, b))
    return inter / max(1e-6, w*h + (c-a)*(d-b) - inter)


def score(frames, rows, geom):
    """No temporal ID score on shuffled frames. Count top-1 on the same car and same plate."""
    if len(frames) != len(rows):
        raise ValueError("Missing diagnostic frames")
    stats = {key: Counter() for key in LABELS}
    for seq, (frame, row) in enumerate(zip(frames, rows), 1):
        if frame["proc_seq"] != seq or frame.get("detector") == "sim_dotmatrix":
            raise ValueError("Expected consecutive neural inference frames")
        objects = list(project(row, geom))
        for _, _, label in objects:
            stats[LABELS[label]]["expected"] += 1
        tracks = [t for t in frame["tracks"] if t["observed"]]
        if not tracks:
            continue
        iou = np.array([[overlap(t["car_box"], box) for box, _, _ in objects] for t in tracks])
        for i, j in zip(*linear_sum_assignment(-np.where(iou >= .30, 1 + iou, 0))):
            if iou[i, j] < .30:
                continue
            _, plate, label = objects[j]
            name = LABELS[label]
            count = stats[name]
            count["car"] += 1
            armors = tracks[i]["armors"]
            if armors and overlap(armors[0]["box"], plate) >= .30:
                count["plate"] += 1
                guess = armors[0]["raw_class_name"]
                count["correct" if guess == name else f"as_{guess}"] += 1
    return {k: dict(v) for k, v in stats.items() if v}


def compare(folder, models, out, binary):
    out.mkdir(parents=True, exist_ok=False)
    rows = [json.loads(line) for line in (folder / "labels.jsonl").read_text().splitlines()]
    movie = out / "held_out.mkv"
    encode(folder, movie, rows)
    geom = robot_profiles.get_robot_geometry_spec("shared_2026", "1")
    report = {}
    for mode in ["original", "car_only", "pair", "team_pair"]:
        cfg = yaml.safe_load((folder / "run/sim.yaml").read_text())
        cfg["global"].update(camera_mode="test", test=dict(video_path=str(movie), loop=False))
        # Every capture is a new arrangement. Do not reuse a prior plate classification.
        cfg["algorithm"]["armor_roi"]["refresh_interval"] = 1
        if mode != "original":
            old = cfg["paths"]["models"]["armor_batch"], cfg["algorithm"]["armor_roi"]["size"]
            neural_config.select_models(cfg, models)
            cfg["algorithm"]["vehicle_tracker"]["associate_plate_team"] = mode == "team_pair"
            if mode == "car_only":
                cfg["paths"]["models"]["armor_batch"], cfg["algorithm"]["armor_roi"]["size"] = old
        path = out / f"{mode}.yaml"
        path.write_text(yaml.safe_dump(cfg))
        with (out / f"{mode}.log").open("w") as log:
            subprocess.run([str(binary), "--config", str(path), "--headless", "--frames", str(len(rows)),
                            "--sim-diag-dir", str(out / mode)], stdout=log, stderr=subprocess.STDOUT,
                           cwd=ROOT, check=True, timeout=180)
        diag = out / mode / "diag_frames.jsonl"
        report[mode] = score(list(map(json.loads, diag.read_text().splitlines())), rows, geom)
        print(mode, report[mode], flush=True)
    (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("models", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--binary", type=Path, default=ROOT / "cpp/build/radar_vision_cpp")
    args = ap.parse_args()
    compare(args.folder.resolve(), args.models.resolve(), args.out.resolve(), args.binary.resolve())
