"""Read-only audit of S5.2 per-model command gaps and optional 108 replay rows."""
import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "sim/scripts"))
from rule_replay_2027 import replay_stage_b_jsonl


def read(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def audit(folder):
    # Single run per folder, partition by epoch and model before making pairs.
    last = {}
    delays = defaultdict(list)
    example = None
    for cmd in read(folder / "timing_trace.jsonl"):
        if cmd["kind"] != "cmd_issue" or cmd["clock_ns"] is None:
            continue
        key = cmd["epoch"], cmd["model"]
        prev = last.get(key)
        last[key] = cmd
        if not prev or cmd["clock_ns"] - prev["clock_ns"] <= 200_000_000:
            continue
        start, end = prev["clock_ns"], cmd["clock_ns"]
        delays[key].append((start, end))
        if example is None or end - start > example[0]:
            example = (end - start, key[1], start, end,
                       round((cmd["mono_s"] - prev["mono_s"]) * 1000, 3))
    totals, affected = [0, 0, 0], [0, 0, 0]
    for row in read(folder / "eval.jsonl"):
        stamp = row["image_stamp_ns"]
        for target, rob in row["robots"].items():
            if target[0] == row["side"][0].upper() or rob["gt_status"] != "ok":
                continue
            key = row["sim_epoch"], "rm_robot_" + target.lower()
            near = any(a - 250_000_000 <= stamp <= b + 250_000_000 for a, b in delays.get(key, []))
            paired = rob["state"] == "measured"
            good = paired and math.dist(rob["gt_xy"], rob["vis_xy"]) < 80
            for i, value in enumerate((True, paired, good)):
                totals[i] += value
                affected[i] += near and value
    if example is None:
        example = (0, "", 0, 0, 0)
    dt, model, start, end, wall = example
    return dict(suite=folder.parent.name, run=folder.name, gaps=sum(map(len, delays.values())),
                max_gap_ms=dt / 1e6, example_model=model, t0=start / 1e9, t1=end / 1e9,
                issue_wall_ms=wall, G=totals[0], P=totals[1], good=totals[2],
                near_G=affected[0], near_P=affected[1], near_good=affected[2])


def verify_replays(root, suite, tag):
    with (root / f"s52_{tag}_replay54.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    index = {(r["run"], int(r["delay_ms"]), int(r["loss_pct"])): r for r in rows}
    if len(rows) != 54 or len(index) != 54:
        raise ValueError("Expected 54 unique rows")
    fields = ("tx_sent", "tx_delivered", "tx_dropped", "rx_gt_known_samples", "rx_gt_unknown_samples",
              "opponent_union_vulnerable_s_lower", "opponent_union_vulnerable_s_upper",
              "double_vulnerability_unlocks")
    ledgers = {}
    stale = []
    for color, rep, delay, loss in product(("blue", "red"), range(1, 4), (0, 130, 200), (0, 1, 3)):
        name = f"V6_{color}_patrol_rep{rep}"
        folder = root / suite / name
        old = index[name, delay, loss]
        res = replay_stage_b_jsonl(folder / "eval.jsonl", gt_jsonl_path=folder / "eval.gt.jsonl",
                                   link_delay_ms=delay, packet_loss_rate=loss / 100, seed=42, tx_rate_hz=4.8)
        book = res["vision_localization"]
        if ledgers.setdefault(name, book) != book:
            raise ValueError(f"Ledger drift in {name}")
        replay = res["rule_replay"]
        for k in fields:
            if float(old[k]) != replay[k]:
                raise ValueError((name, delay, loss, k))
        stale.append(replay["stale_skipped_ticks"])
    print(suite, "54 rows verified, stale_skipped_ticks range", min(stale), max(stale), file=sys.stderr)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage5_logs", type=Path)
    parser.add_argument("--replays", action="store_true")
    args = parser.parse_args()
    writer = None
    for suite, tag in (("s52_base_i0", "base"), ("s52_cand_c3", "cand")):
        for color, rep in product(("blue", "red"), range(1, 4)):
            row = audit(args.stage5_logs / suite / f"V6_{color}_patrol_rep{rep}")
            if writer is None:
                writer = csv.DictWriter(sys.stdout, fieldnames=list(row), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
        if args.replays:
            verify_replays(args.stage5_logs, suite, tag)
