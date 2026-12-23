#!/usr/bin/env python3
"""Per-hop simulation latency and rule-replay timeliness analyzer (H2, sim/gazebo only).

Separates simulation-clock timestamps from wall-clock durations (never subtracts across domains)
and evaluates rule_replay_2027 strictly with measured_sim_clock as the primary result.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import statistics
import sys
from typing import Any, Dict, List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "sim" / "scripts"))

import rule_replay_2027 as rr  # noqa: E402


def _pct(vals: Sequence[float], q: float) -> Optional[float]:
    if not vals:
        return None
    s = sorted(vals)
    idx = (len(s) - 1) * q
    lo = int(math.floor(idx))
    hi = min(lo + 1, len(s) - 1)
    f = idx - lo
    return s[lo] * (1.0 - f) + s[hi] * f


def _stats(vals: Sequence[float]) -> Dict[str, Optional[float]]:
    if not vals:
        return {"n": 0, "med": None, "p95": None, "max": None}
    return {
        "n": len(vals),
        "med": round(statistics.median(vals), 2),
        "p95": round(_pct(vals, 0.95) or 0.0, 2),
        "max": round(max(vals), 2),
    }


def analyze_timing_run(run_dir: Path, *, max_frame_age_s: float = 0.5, tx_rate_hz: float = 4.8) -> Dict[str, Any]:
    eval_path = run_dir / "eval.jsonl"
    gt_path = run_dir / "eval.gt.jsonl"
    rows = [json.loads(l) for l in eval_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if not rows:
        raise ValueError(f"Empty eval.jsonl in {run_dir}")

    img_to_avail_sim: List[float] = []
    img_to_rx_sim: List[float] = []
    rx_to_start_sim: List[float] = []
    start_to_avail_sim: List[float] = []
    d_img_sim: List[float] = []

    rx_to_start_wall: List[float] = []
    decode_wall: List[float] = []
    infer_wall: List[float] = []
    diag_write_wall: List[float] = []
    rx_to_done_wall: List[float] = []
    done_to_eval_rx_wall: List[float] = []
    clock_hz_vals: List[float] = []
    dropped_rx_seq = 0
    prev_rx_seq: Optional[int] = None
    prev_img_ns: Optional[int] = None
    gt_unknown_slots = 0
    total_slots = 0

    for r in rows:
        ep = r.get("sim_epoch")
        avail_ep = r.get("avail_sim_epoch")
        img_ns = r.get("image_stamp_ns")
        rx_sim_ns = r.get("rx_sim_stamp_ns")
        ps_sim_ns = r.get("proc_start_sim_stamp_ns")
        av_sim_ns = r.get("avail_sim_stamp_ns")

        if isinstance(img_ns, int) and isinstance(av_sim_ns, int) and ep == avail_ep:
            if av_sim_ns >= img_ns:
                img_to_avail_sim.append((av_sim_ns - img_ns) / 1e6)
            if isinstance(rx_sim_ns, int) and rx_sim_ns >= img_ns:
                img_to_rx_sim.append((rx_sim_ns - img_ns) / 1e6)
            if isinstance(rx_sim_ns, int) and isinstance(ps_sim_ns, int) and ps_sim_ns >= rx_sim_ns:
                rx_to_start_sim.append((ps_sim_ns - rx_sim_ns) / 1e6)
            if isinstance(ps_sim_ns, int) and av_sim_ns >= ps_sim_ns:
                start_to_avail_sim.append((av_sim_ns - ps_sim_ns) / 1e6)
        if isinstance(img_ns, int):
            if prev_img_ns is not None and img_ns > prev_img_ns:
                d_img_sim.append((img_ns - prev_img_ns) / 1e6)
            prev_img_ns = img_ns

        rx_m = r.get("rx_mono_s")
        ps_m = r.get("proc_start_mono_s")
        pd_m = r.get("proc_done_mono_s")
        ev_m = r.get("eval_rx_mono_s") or r.get("received_mono_s")
        if rx_m is not None and ps_m is not None and ps_m >= rx_m:
            rx_to_start_wall.append((ps_m - rx_m) * 1000.0)
        if rx_m is not None and pd_m is not None and pd_m >= rx_m:
            rx_to_done_wall.append((pd_m - rx_m) * 1000.0)
        if pd_m is not None and ev_m is not None and ev_m >= pd_m:
            done_to_eval_rx_wall.append((ev_m - pd_m) * 1000.0)
        if r.get("decode_wall_ms") is not None:
            decode_wall.append(float(r["decode_wall_ms"]))
        if r.get("infer_ms") is not None:
            infer_wall.append(float(r["infer_ms"]))
        if r.get("diag_write_wall_ms") is not None:
            diag_write_wall.append(float(r["diag_write_wall_ms"]))
        if r.get("clock_hz_est") is not None and float(r["clock_hz_est"]) > 0.0:
            clock_hz_vals.append(float(r["clock_hz_est"]))

        rx_seq = r.get("rx_seq")
        if isinstance(rx_seq, int):
            if prev_rx_seq is not None and rx_seq > prev_rx_seq + 1:
                dropped_rx_seq += (rx_seq - prev_rx_seq - 1)
            prev_rx_seq = rx_seq

        for slot in (r.get("robots") or {}).values():
            total_slots += 1
            if slot.get("gt_status") != "ok":
                gt_unknown_slots += 1

    stale_frames = sum(1 for a in img_to_avail_sim if a > max_frame_age_s * 1000.0)
    out: Dict[str, Any] = {
        "name": run_dir.name,
        "frames": len(rows),
        "dropped_rx_seq": dropped_rx_seq,
        "already_stale_frames": stale_frames,
        "already_stale_rate": round(stale_frames / len(img_to_avail_sim), 4) if img_to_avail_sim else None,
        "gt_unknown_rate": round(gt_unknown_slots / total_slots, 4) if total_slots else None,
        "clock_hz_est": _stats(clock_hz_vals),
        "sim_clock_ms": {
            "d_img_sim": _stats(d_img_sim),
            "img_to_rx_sim": _stats(img_to_rx_sim),
            "rx_to_proc_start_sim": _stats(rx_to_start_sim),
            "proc_start_to_avail_sim": _stats(start_to_avail_sim),
            "img_to_avail_sim": _stats(img_to_avail_sim),
        },
        "wall_clock_ms": {
            "rx_to_proc_start_wall": _stats(rx_to_start_wall),
            "decode_wall": _stats(decode_wall),
            "infer_wall": _stats(infer_wall),
            "diag_write_wall": _stats(diag_write_wall),
            "rx_to_done_wall": _stats(rx_to_done_wall),
            "done_to_eval_rx_wall": _stats(done_to_eval_rx_wall),
        },
    }
    if gt_path.exists():
        primary = rr.replay_stage_b_jsonl(
            eval_path,
            gt_jsonl_path=gt_path,
            max_frame_age_s=max_frame_age_s,
            tx_rate_hz=tx_rate_hz,
            availability_mode="measured_sim_clock",
            seed=42,
        )["rule_replay"]
        out["rule_replay_measured_sim_clock"] = {
            k: primary[k]
            for k in (
                "scheduled_ticks",
                "tx_attempts",
                "tx_delivered",
                "tx_dropped",
                "stale_ticks",
                "opponent_union_vulnerable_s",
                "double_vulnerability_unlocks",
                "double_vulnerability_duration_available_s",
            )
        }
        ticks = primary["scheduled_ticks"]
        out["tx_attempt_rate"] = round(primary["tx_attempts"] / ticks, 4) if ticks else None
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run_dirs", nargs="+", type=Path)
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--max-frame-age-s", type=float, default=0.5)
    ap.add_argument("--tx-rate-hz", type=float, default=4.8)
    args = ap.parse_args()
    reports = [analyze_timing_run(d, max_frame_age_s=args.max_frame_age_s, tx_rate_hz=args.tx_rate_hz) for d in args.run_dirs]
    payload = {"schema": "rm27.h2_sim_timing.v1", "runs": reports}
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for rep in reports:
        sc = rep["sim_clock_ms"]
        wc = rep["wall_clock_ms"]
        rp = rep.get("rule_replay_measured_sim_clock") or {}
        print(
            f"{rep['name']:22s} | n={rep['frames']:3d} stale={rep['already_stale_frames']:3d} ({rep['already_stale_rate']}) "
            f"drop_seq={rep['dropped_rx_seq']:2d} clkHz={rep['clock_hz_est']['med']} | "
            f"SIM med(p95) img->avail={sc['img_to_avail_sim']['med']}({sc['img_to_avail_sim']['p95']}) "
            f"img->rx={sc['img_to_rx_sim']['med']} rx->ps={sc['rx_to_proc_start_sim']['med']} ps->av={sc['proc_start_to_avail_sim']['med']} d_img={sc['d_img_sim']['med']} | "
            f"WALL med dec={wc['decode_wall']['med']} inf={wc['infer_wall']['med']} diag={wc['diag_write_wall']['med']} rx->dn={wc['rx_to_done_wall']['med']} | "
            f"TX={rp.get('tx_attempts')}/{rp.get('scheduled_ticks')} vuln={rp.get('opponent_union_vulnerable_s')} dbl={rp.get('double_vulnerability_unlocks')}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
