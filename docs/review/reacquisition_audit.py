"""Compare fixed-track identity replays against Gazebo GT, strictly offline."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import subprocess
import tempfile


def index(records):
    frames = {}
    for row in records:
        key = tuple(row[k] for k in ("run_id", "sim_epoch", "proc_seq", "image_stamp_ns"))
        if key in frames:
            raise ValueError(f"duplicate key {key}")
        frames[key] = row
    if not frames:
        raise ValueError("empty trace")
    return frames


def read(path):
    with path.open() as src:
        return index(map(json.loads, src))


def audit(evals, diag, outputs, live, reference):
    if any(rows.keys() != evals.keys() for rows in [diag, *outputs.values()]):
        raise ValueError("frame key mismatch")
    totals = {name: Counter() for name in outputs}
    for key, frame in evals.items():
        if frame["side"] not in ("red", "blue"):
            raise ValueError("unknown side")
        own = frame["side"][0].upper()
        pairs = [(t["final_target"], t["track_id"]) for t in diag[key]["tracks"]
                 if t["observed"] and t["final_target"] and t["final_state"] == "measured"]
        if len(dict(pairs)) != len(pairs) or dict(pairs) != outputs[live][key]["measured"]:
            raise ValueError(f"live assignment mismatch {key}")
        for name, rows in outputs.items():
            row = rows[key]
            if row["unknown_conf_matches"] or row["measured"].keys() != row["track_xy"].keys():
                raise ValueError(f"incomplete replay {name} {key}")
        for label, target in frame["robots"].items():
            if target["gt_status"] != "ok":
                continue
            errors = {}
            for name, rows in outputs.items():
                xy = rows[key]["track_xy"].get(label)
                if xy is not None:
                    err = math.dist(xy, target["gt_xy"])
                    if len(xy) != 2 or not math.isfinite(err):
                        raise ValueError(f"invalid xy {key}")
                    errors[name] = err
            prev = errors.get(reference, math.inf) < 80
            for name, stats in totals.items():
                err = errors.get(name, math.inf)
                if label.startswith(own):
                    stats["ally_K"] += err < 80
                    continue
                stats["G"] += 1
                stats["P"] += name in errors
                stats["K"] += err < 80
                stats["ge160"] += name in errors and err >= 160
                stats["lost_K"] += prev and err >= 80
                stats["gained_K"] += not prev and err < 80
    if not totals[reference]["G"]:
        raise ValueError("no valid enemy GT")
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path, help="compiled tools/replay_identity_ablation.cpp")
    parser.add_argument("runs", nargs="+", help="live_mode=directory with eval.jsonl and diag/diag_frames.jsonl")
    parser.add_argument("--reference", default="ca_h1")
    parser.add_argument("--extra", type=Path, help="optional additional flat replay options JSON")
    args = parser.parse_args()
    flags = dict(per_label_freshness=True, release_stale_on_challenger=True,
                 revoke_unverified_reacq=True, reset_filter_on_track_switch=True)
    modes = {"default": {}, "ca_h1": dict(flags, suspicious_reacq_lost_seconds=0.0),
             "positive_gap": dict(flags, suspicious_reacq_lost_seconds=0.8)}
    if args.extra:
        modes["extra"] = json.loads(args.extra.read_text())
    total = {name: Counter() for name in modes}
    seen = set()
    with tempfile.TemporaryDirectory() as tmp:
        for entry in args.runs:
            live, folder = entry.split("=", 1)
            path = Path(folder)
            diag_path = path / "diag" / "diag_frames.jsonl"
            diag = read(diag_path)
            evals = read(path / "eval.jsonl")
            if seen.intersection(diag):
                raise ValueError(f"repeated input {folder}")
            seen.update(diag)
            outputs = {}
            for name, options in modes.items():
                cfg = Path(tmp) / "options.json"
                cfg.write_text(json.dumps(dict(options, mode="identity_only")))
                result = subprocess.run([args.replay.resolve(), diag_path, cfg], check=True,
                                        stdout=subprocess.PIPE, text=True)
                outputs[name] = index(map(json.loads, result.stdout.splitlines()))
            stats = audit(evals, diag, outputs, live, args.reference)
            for name, values in stats.items():
                total[name].update(values)
            print(json.dumps(dict(run=entry, frames=len(diag), stats=stats)))
    print(json.dumps(dict(reference=args.reference, frames=len(seen), total=total)))


if __name__ == "__main__":
    main()
