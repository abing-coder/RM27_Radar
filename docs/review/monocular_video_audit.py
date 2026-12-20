"""Prepare an offline Ultra clip or compare two full C++ diagnostic streams.

This is a baseline measurement, not a localization accuracy test. No devices,
ROS, subprocesses or competition configuration are opened for comparison.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]
DATA = Path("raw/ultra2025_radar_data")
VIDEO = DATA / "ultra2025_match.mp4"
VIDEO_HASH = "ada5a15e31df26761d33f4fcb424ffe254315ddb70722442a019e7d00a751341"
ROLES = {s + n for s in "BR" for n in "1347"}


def prepare(directory):
    import yaml
    cfg = yaml.safe_load(subprocess.check_output(
        ["git", "show", "79b4ebf:configs/demo.yaml"], cwd=ROOT))
    if hashlib.sha256((ROOT / VIDEO).read_bytes()).hexdigest() != VIDEO_HASH:
        raise ValueError("unexpected Ultra video")
    base = DATA / "calibration"
    images = {key: str(base / name) for key, name in (
        ("blue", "map_blue.jpg"), ("mask", "map_mask.ultra2025.png"), ("backup", "map.jpg"))}
    for f in [*images.values(), base / "blue.npy"]:
        if not (ROOT / f).is_file():
            raise FileNotFoundError(f)
    cfg["runtime"].update(profile="demo", warmup_frames=0)
    cfg["referee"]["transport"] = "disabled"
    cfg["global"].update(camera_mode="test", use_serial=False, state="B", map_season="ultra2025")
    cfg["paths"].update(map_images=images, map_presets={"ultra2025": images},
                        calibration={"blue": str(base / "blue.npy"), "season": "ultra2025"})
    cfg["inference"]["openvino_cache_dir"] = str(directory.resolve() / "cache")
    directory.mkdir(parents=True, exist_ok=True)
    for start in (0, 1500):
        cfg["global"]["test"].update(video_path=str(VIDEO), start_frame=start, loop=False)
        with (directory / f"ultra{start}.yaml").open("x") as f:
            yaml.safe_dump(cfg, f)


def read_clip(path):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if len(rows) != 150:
        raise ValueError(f"{path}: expected 150 rows, got {len(rows)}")
    for i, row in enumerate(rows, 1):
        if row["frame_idx"] != i or row["source"] != f"test_video:{VIDEO}":
            raise ValueError(f"{path}: unexpected frame or input at {i}")
        if set(row["targets"]) != ROLES:
            raise ValueError(f"{path}: unexpected target keys at {i}")
    return rows


def summary(rows):
    states = Counter(t["state"] for r in rows for t in r["targets"].values())
    return dict(cars=sum(r["cars"] for r in rows), armors=sum(r["armors"] for r in rows),
                armor_frames=sum(r["armors"] > 0 for r in rows), states=dict(states),
                span_s=(rows[-1]["capture_time_ns"] - rows[0]["capture_time_ns"]) / 1e9)


def compare(left, right):
    a, b = read_clip(left), read_clip(right)
    result = dict(left=summary(a), right=summary(b))
    result["frame_diffs"] = {k: sum(x[k] != y[k] for x, y in zip(a, b))
                             for k in ("cars", "armors", "active_tracks", "visible_tracks")}
    pairs = [(x["targets"][n], y["targets"][n]) for x, y in zip(a, b) for n in ROLES]
    result["slot_diffs"] = {k: sum(x[k] != y[k] for x, y in pairs)
                            for k in ("state", "track_id", "valid")}
    common = [(x, y) for x, y in pairs if x["state"] == y["state"] == "measured"]
    result["common_measured"] = len(common)
    for field in ("raw_position_cm", "filtered_position_cm"):
        ds = []
        for x, y in common:
            for target in (x, y):
                point = target[field]
                if not isinstance(point, list) or len(point) != 2 or not all(map(math.isfinite, point)):
                    raise ValueError(f"invalid {field}")
            ds.append(math.dist(x[field], y[field]))
        result[field] = {"over_0.01_cm": sum(d > .01 for d in ds), "max_delta_cm": max(ds, default=None)}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", type=Path)
    mode.add_argument("--compare", type=Path, nargs=2)
    args = parser.parse_args()
    if args.prepare:
        prepare(args.prepare)
    else:
        print(json.dumps(compare(*args.compare), indent=2))
