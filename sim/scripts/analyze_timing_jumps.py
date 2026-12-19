#!/usr/bin/env python3
"""Audit GT readback jumps using true configured speeds & optional timing trace.

Reports full vs jump-excluded enemy/overall localization sensitivity WITHOUT
altering timestamps or suppressing raw logs.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from sim_scenes import get_scene  # noqa: E402


def _iter_jsonl(path: Path):
    if not path.is_file():
        return
    with path.open("r", encoding="utf-8") as fh:
        for ln in fh:
            if ln.strip():
                yield json.loads(ln)


def analyze_run_timing(
    run_dir: Path,
    *,
    scene_name: str = "rules_2027_8car",
    side: Optional[str] = None,
    dt_max_s: float = 0.20,
    dist_min_m: float = 1.0,
) -> Dict[str, Any]:
    gt_path = run_dir / "eval.gt.jsonl"
    eval_path = run_dir / "eval.jsonl"
    trace_path = run_dir / "timing_trace.jsonl"
    speeds = {s.target: float(s.speed_mps) for s in get_scene(scene_name).values()}

    if side is None:
        side = "B" if "blue" in run_dir.name.lower() else "R"
    side_u = side.upper()[0]

    # 1. Detect discrete GT readback jumps partitioned by (run_id, sim_epoch, target)
    prev: Dict[Tuple[str, int, str], Tuple[float, Tuple[float, float], int]] = {}
    events: List[Dict[str, Any]] = []
    affected_windows: List[Tuple[int, str, int, int]] = []
    for row in _iter_jsonl(gt_path):
        tgt = str(row["target"])
        ep = int(row.get("sim_epoch", 1))
        rid = str(row.get("run_id") or "")
        st_ns = int(row["stamp_ns"])
        t_s = st_ns * 1e-9
        xy = (float(row["x_cm"]) / 100.0, float(row["y_cm"]) / 100.0)
        key = (rid, ep, tgt)
        if key in prev:
            lt, lxy, lst_ns = prev[key]
            dt = t_s - lt
            dist = math.dist(lxy, xy)
            if 0.0 < dt < dt_max_s and dist > dist_min_m:
                cfg_v = speeds.get(tgt, 0.0)
                ev: Dict[str, Any] = {
                    "run_id": rid,
                    "sim_epoch": ep,
                    "target": tgt,
                    "t0_s": round(lt, 4),
                    "t1_s": round(t_s, 4),
                    "dt_ms": round(dt * 1000.0, 2),
                    "delta_m": round(dist, 4),
                    "sampled_speed_mps": round(dist / dt, 3),
                    "configured_speed_mps": cfg_v,
                    "ratio_vs_configured": round((dist / dt) / cfg_v, 3) if cfg_v > 0 else None,
                    "evidence_status": "undetermined_no_timing_trace",
                }
                events.append(ev)
                affected_windows.append((ep, tgt, lst_ns - 250_000_000, st_ns + 250_000_000))
        prev[key] = (t_s, xy, st_ns)

    # 2. Enrich events with timing_trace.jsonl when present (cmd dt * speed vs arc_s)
    trace_summary: Dict[str, Any] = {"present": trace_path.is_file(), "clock_bursts_gt_200ms": []}
    if trace_path.is_file():
        cmds_by_model: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        prev_clk: Optional[Dict[str, Any]] = None
        for rec in _iter_jsonl(trace_path):
            kind = rec.get("kind")
            if kind == "cmd_issue":
                cmds_by_model[str(rec.get("model") or "")].append(rec)
            elif kind == "clock":
                if prev_clk is not None and rec.get("epoch") == prev_clk.get("epoch"):
                    d_sim = (int(rec["stamp_ns"]) - int(prev_clk["stamp_ns"])) * 1e-9
                    d_wall = float(rec["mono_s"]) - float(prev_clk["mono_s"])
                    if d_sim >= 0.20:
                        trace_summary["clock_bursts_gt_200ms"].append({
                            "t0_s": round(int(prev_clk["stamp_ns"]) * 1e-9, 3),
                            "t1_s": round(int(rec["stamp_ns"]) * 1e-9, 3),
                            "d_sim_ms": round(d_sim * 1000.0, 2),
                            "d_wall_ms": round(d_wall * 1000.0, 2),
                        })
                prev_clk = rec
        for ev in events:
            mname = f"rm_robot_{ev['target'].lower()}"
            clist = [c for c in cmds_by_model.get(mname, []) if c.get("clock_ns") is not None]
            t0_ns = int(round(ev["t0_s"] * 1e9))
            t1_ns = int(round(ev["t1_s"] * 1e9))
            near_cmds = [c for c in clist if (t0_ns - 800_000_000) <= int(c["clock_ns"]) <= (t1_ns + 400_000_000)]
            if len(near_cmds) >= 2:
                max_arc_step = 0.0
                max_cmd_sim_dt = 0.0
                for a, b in zip(near_cmds, near_cmds[1:]):
                    d_arc = float(b["arc_s"]) - float(a["arc_s"])
                    d_cns = (int(b["clock_ns"]) - int(a["clock_ns"])) * 1e-9
                    if d_arc > max_arc_step:
                        max_arc_step = d_arc
                    if d_cns > max_cmd_sim_dt:
                        max_cmd_sim_dt = d_cns
                ev["cmd_max_sim_dt_ms"] = round(max_cmd_sim_dt * 1000.0, 2)
                ev["cmd_max_arc_step_m"] = round(max_arc_step, 4)
                expected_arc = max_cmd_sim_dt * ev["configured_speed_mps"]
                ev["cmd_expected_arc_m"] = round(expected_arc, 4)
                ev["evidence_status"] = (
                    "clock_burst_or_write_delay_consistent"
                    if max_arc_step >= 0.8 * ev["delta_m"]
                    else "undetermined_mismatch"
                )
            else:
                ev["evidence_status"] = "undetermined_sparse_cmd_trace"

    # 3. Full vs jump-excluded sensitivity on eval.jsonl
    full = {"G": 0, "P": 0, "lt80": 0, "en_G": 0, "en_P": 0, "en_lt80": 0}
    excl = {"G": 0, "P": 0, "lt80": 0, "en_G": 0, "en_P": 0, "en_lt80": 0}
    tagged_frames = 0
    for row in _iter_jsonl(eval_path):
        ep = int(row.get("sim_epoch", 1))
        st_ns = int(row.get("image_stamp_ns", 0))
        frame_hit = False
        for tgt, rob in (row.get("robots") or {}).items():
            if rob.get("gt_status") != "ok":
                continue
            is_en = (tgt[0] != side_u)
            is_p = (rob.get("state") == "measured")
            is_good = is_p and (rob.get("err_cm") is not None) and float(rob["err_cm"]) < 80.0
            full["G"] += 1
            if is_p:
                full["P"] += 1
            if is_good:
                full["lt80"] += 1
            if is_en:
                full["en_G"] += 1
                if is_p:
                    full["en_P"] += 1
                if is_good:
                    full["en_lt80"] += 1
            in_win = any(ep == wep and tgt == wtgt and w0 <= st_ns <= w1 for wep, wtgt, w0, w1 in affected_windows)
            if in_win:
                frame_hit = True
            else:
                excl["G"] += 1
                if is_p:
                    excl["P"] += 1
                if is_good:
                    excl["lt80"] += 1
                if is_en:
                    excl["en_G"] += 1
                    if is_p:
                        excl["en_P"] += 1
                    if is_good:
                        excl["en_lt80"] += 1
        if frame_hit:
            tagged_frames += 1

    return {
        "run_dir": str(run_dir.name),
        "side": side_u,
        "configured_speeds_mps": speeds,
        "jump_event_count": len(events),
        "events": events,
        "tagged_eval_frames": tagged_frames,
        "sensitivity_full": full,
        "sensitivity_excluding_jump_windows": excl,
        "timing_trace": trace_summary,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("runs_dir", type=Path, help="Directory containing V6_* run subfolders")
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args(argv)

    results = {}
    for child in sorted(args.runs_dir.iterdir()):
        if child.is_dir() and (child / "eval.gt.jsonl").is_file():
            res = analyze_run_timing(child)
            results[child.name] = res
            print(
                f"{child.name:28s} jumps={res['jump_event_count']} tagged_frames={res['tagged_eval_frames']} "
                f"en_full={res['sensitivity_full']['en_lt80']}/{res['sensitivity_full']['en_G']} "
                f"en_excl={res['sensitivity_excluding_jump_windows']['en_lt80']}/{res['sensitivity_excluding_jump_windows']['en_G']}"
            )
            for ev in res["events"]:
                print(
                    f"  {ev['target']} {ev['t0_s']}..{ev['t1_s']}s d={ev['delta_m']}m "
                    f"sampled={ev['sampled_speed_mps']}m/s cfg={ev['configured_speed_mps']}m/s "
                    f"status={ev['evidence_status']}"
                )
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
