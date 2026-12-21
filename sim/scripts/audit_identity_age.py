"""Offline-only R4 fused patrol scorer. Never supply labels or GT to the tracker."""
import argparse
import hashlib
import json
import math
import subprocess
from pathlib import Path

import yaml


ROSTER = {side + n for side in "BR" for n in "1347"}


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def key(row):
    return tuple(row[k] for k in ("run_id", "sim_epoch", "proc_seq", "image_stamp_ns"))


def replay(exe, path, age, frames):
    result = subprocess.check_output([str(exe.resolve()), str(path), str(age)])
    rows = [json.loads(line) for line in result.splitlines()]
    if not frames or list(map(key, frames)) != list(map(key, rows)):
        raise ValueError("empty or unaligned replay")
    out = [row["measured"] for row in rows]
    if age == 0:
        for frame, ids in zip(frames, out):
            ref = {k: v["track_id"] for k, v in frame["targets"].items() if v["state"] == "measured"}
            if ids != ref:
                raise ValueError(f"baseline mismatch at {key(frame)}: {ids} != {ref}")
    return out, hashlib.sha256(result).hexdigest()


def score(frames, gt, predictions, prefix):
    errors = {}
    total = good_gt = measured = 0
    for frame, truth, ids in zip(frames, gt, predictions):
        tracks = {t["track_id"]: t for t in frame["tracks"]}
        for name, slot in truth["robots"].items():
            if not name.startswith(prefix):
                continue
            total += 1
            measured += name in ids
            if slot["gt_status"] != "ok" or slot["gt_xy"] is None:
                continue
            good_gt += 1
            if name not in ids:
                continue
            xy = tracks[ids[name]]["raw_proj_referee_xy"]
            # R4 fused publishes positive cm rounded to the nearest integer.
            xy = [math.floor(v + .5) for v in xy]
            dist = math.dist(xy, slot["gt_xy"])
            if not math.isfinite(dist):
                raise ValueError("non-finite error")
            errors[frame["proc_seq"], name] = dist
    return dict(N=total, G=good_gt, M=measured, P=len(errors),
                K=sum(e < 80 for e in errors.values()),
                ge160=sum(e >= 160 for e in errors.values()),
                mean_cm=round(sum(errors.values()) / len(errors), 3) if errors else None), errors


def audit(exe, directory, ages):
    cfg = yaml.safe_load((directory / "run/sim.yaml").read_text())
    if (cfg["projection"]["point_source"] != "shared_fused" or
            cfg["algorithm"]["identity"] != dict(decay=.85, min_confidence=.55, min_margin=.12,
                                                 confirm_hits=2, switch_hits=5)):
        raise ValueError("expected R4 shared_fused base identity settings")
    diag = directory / "diag/diag_frames.jsonl"
    frames = lines(diag)
    gt = lines(directory / "eval.jsonl")
    if list(map(key, frames)) != list(map(key, gt)) or not gt:
        raise ValueError("unaligned R4 input")
    prefix = {"blue": "R", "red": "B"}[gt[0]["side"]]
    if cfg["global"]["state"] != gt[0]["side"][0].upper():
        raise ValueError("config side mismatch")
    for a, b in zip(frames, gt):
        if a["point_source"] != "shared_fused" or set(b["robots"]) != ROSTER or not set(a["targets"]).issubset(ROSTER):
            raise ValueError("unexpected projection or roster")
        if a["side"] != b["side"] or b["side"] != gt[0]["side"] or a["rx_seq"] != b["rx_seq"]:
            raise ValueError("wrong side or sequence")
    out = {}
    reference = {}
    for age in [0, *ages]:
        pred, digest = replay(exe, diag, age, frames)
        row = {"assignments_sha256": digest}
        for group, name in (("enemy", prefix), ("ally", cfg["global"]["state"]), ("hero", prefix + "1")):
            summary, errors = score(frames, gt, pred, name)
            if age == 0:
                expected = {(f["proc_seq"], k): v["err_cm"] for f in gt for k, v in f["robots"].items()
                            if k.startswith(name) and v["state"] == "measured" and v["err_cm"] is not None}
                if expected.keys() != errors.keys() or any(
                        not math.isfinite(v) or abs(errors[k] - v) > .001 for k, v in expected.items()):
                    raise ValueError(f"baseline score mismatch for {group}")
                reference[group] = errors
            old = reference[group]
            bad = {k for k, v in old.items() if v >= 160}
            summary.update(bad_to_mid=sum(80 <= errors.get(k, math.inf) < 160 for k in bad),
                           bad_still_bad=sum(k in errors and errors[k] >= 160 for k in bad),
                           bad_to_good=sum(errors.get(k, math.inf) < 80 for k in bad),
                           bad_to_absent=len(bad - errors.keys()),
                           lost_good=sum(v < 80 and errors.get(k, math.inf) >= 80 for k, v in old.items()))
            row[group] = summary
        out[str(age)] = row
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("exe", type=Path)
    ap.add_argument("runs", type=Path, nargs="+")
    ap.add_argument("--ages", nargs="+", type=float, default=[.5, 1.5, 3.0])
    args = ap.parse_args()
    if any(not math.isfinite(t) or t <= 0 for t in args.ages):
        ap.error("candidate timeouts must be finite and positive")
    if len(set(p.name for p in args.runs)) != len(args.runs):
        ap.error("duplicate run name")
    print(json.dumps({p.name: audit(args.exe, p, args.ages) for p in args.runs}, indent=2))
