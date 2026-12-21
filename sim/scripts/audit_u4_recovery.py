"""Offline U4 fixed-track control and clock sensitivity audit. No ROS or simulator needed."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics
import subprocess
import tempfile

import yaml
from eval_t2_identity_ablation import DEFAULT_FACTORS, fold_summaries, load_jsonl, score_run
from rule_replay_2027 import replay_stage_b_jsonl

FACTORS = {"off": "B0_baseline", "challenge": "M_challenger_only",
           "cA": "COMBO_challenger_revoke_lowonly"}
MODES = ("measured_sim_clock", "ideal_zero_latency", "wall_infer_approx")


def frame_key(row):
    return tuple(row[k] for k in ("run_id", "sim_epoch", "proc_seq", "image_stamp_ns"))


def timing(directory, rows):
    ages = []
    wall = []
    for row in rows:
        age = row["avail_sim_stamp_ns"] - row["image_stamp_ns"]
        elapsed = row["proc_done_mono_s"] - row["rx_mono_s"]
        if age < 0 or elapsed < 0 or row["avail_sim_epoch"] != row["sim_epoch"]:
            raise ValueError("invalid availability or clock epoch")
        ages.append(age / 1e6)
        wall.append(elapsed * 1000)
    out = dict(median_capture_to_available_sim_ms=statistics.median(ages),
               median_receive_to_done_wall_ms=round(statistics.median(wall), 3),
               already_stale_frames=sum(a > 500 for a in ages), frames=len(ages))
    for mode in MODES:
        report = replay_stage_b_jsonl(directory / "eval.jsonl",
                                      gt_jsonl_path=directory / "eval.gt.jsonl",
                                      max_frame_age_s=.5, tx_rate_hz=4.8,
                                      availability_mode=mode, seed=42)["rule_replay"]
        out[mode] = {k: report[k] for k in ("scheduled_ticks", "tx_attempts", "stale_ticks",
                                           "opponent_union_vulnerable_s", "double_vulnerability_unlocks")}
    return out


def score(directory, exe, group):
    diag = directory / "diag/diag_frames.jsonl"
    frames = load_jsonl(diag)
    gt = load_jsonl(directory / "eval.jsonl")
    cfg = yaml.safe_load((directory / "run/sim.yaml").read_text())
    side = cfg["global"]["state"]
    if cfg["projection"]["point_source"] != "shared_fused" or group.split("_")[1] != side:
        raise ValueError(f"wrong projection or team in {directory.name}")
    if not frames or len(frames) != len(gt):
        raise ValueError("missing diagnostic or GT rows")
    for f, g in zip(frames, gt):
        if (frame_key(f) != frame_key(g) or f["rx_seq"] != g["rx_seq"] or
                f["side"] != g["side"] or g["side"][0].upper() != side):
            raise ValueError(f"unaligned inputs at {frame_key(f)}")
    results = {}
    reference = None
    with tempfile.TemporaryDirectory() as tmp:
        opts = Path(tmp) / "opts.json"
        for name, factor in FACTORS.items():
            opts.write_text(json.dumps(dict(DEFAULT_FACTORS)[factor]))
            data = subprocess.check_output([exe.resolve(), diag, opts])
            replay = [json.loads(line) for line in data.splitlines()]
            if list(map(frame_key, replay)) != list(map(frame_key, frames)):
                raise ValueError("unaligned replay")
            for row, frame in zip(replay, frames):
                if group.endswith("_" + ("bl" if name == "off" else name)):
                    actual = {k: t["track_id"] for k, t in frame["targets"].items()
                              if t["state"] == "measured"}
                    if actual != row["measured"]:
                        raise ValueError(f"cannot reproduce recorded assignment at {frame_key(row)}")
            results[name], errors = score_run(frames, gt, replay, "R" if side == "B" else "B", reference)
            if name == "off":
                reference = errors
    return results, gt


def audit(root, exe):
    groups = defaultdict(lambda: defaultdict(list))
    clocks = {}
    seen = set()
    for entry in json.loads((root / "u4_manifest.json").read_text()):
        group = entry["group"]
        name = Path(entry["dir"]).name
        if not name.startswith("u4_") or not group.endswith(("_cA", "_bl")):
            continue  # U4 native runs only, no altered car association via cB
        if name in seen:
            raise ValueError(f"duplicate run {name}")
        seen.add(name)
        directory = root / "u4_runs" / name
        scores, gt = score(directory, exe, group)
        for key, metrics in scores.items():
            groups[group][key].append(metrics)
        if group.startswith("ho_") and name.endswith("_1"):
            clocks[name] = timing(directory, gt)
    if len(seen) != 26 or len(clocks) != 4:
        raise ValueError("incomplete U4 archive")
    return {"recordings": sorted(seen), "timing": clocks, "fixed_tracks": {
        k: {key: fold_summaries(metrics) for key, metrics in variants.items()}
        for k, variants in groups.items()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="identity_u0_u5 archive directory")
    parser.add_argument("exe", type=Path, help="compiled tools/replay_identity_ablation.cpp")
    args = parser.parse_args()
    print(json.dumps(audit(args.root, args.exe), indent=2, sort_keys=True, allow_nan=False))
