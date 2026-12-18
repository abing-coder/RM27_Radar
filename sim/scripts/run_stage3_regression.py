#!/usr/bin/env python3
"""Stage 3 isolated 4x3 + candidate_c2 Gazebo regression & 3x3 rule-replay matrix runner."""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rule_replay_2027  # noqa: E402
import sim_eval  # noqa: E402


REPO_ROOT = Path(__file__).resolve().parents[2]
SIM_RADAR_SH = REPO_ROOT / "scripts" / "sim_radar.sh"
DEFAULT_OUTPUT_DIR = Path("runs/stage3_regression")


@dataclass(frozen=True)
class RegressionJob:
    name: str
    group: str
    scene: str
    side: str
    freeze: bool
    gt_rate: float
    rep: int
    ros_domain_id: int
    gazebo_port: int
    min_eval_frames: int
    active_hold_s: float
    max_wall_s: float


def build_regression_jobs(
    *,
    base_domain_id: int = 151,
    base_gazebo_port: int = 17551,
) -> List[RegressionJob]:
    """Build 12 independent rules_2027_8car jobs (4x3) + 2 candidate_c2 jobs."""
    jobs: List[RegressionJob] = []
    idx = 0
    matrix = [
        ("blue_freeze_20hz", "rules_2027_8car", "B", True, 20.0, 35, 7.0, 42.0),
        ("red_freeze_20hz", "rules_2027_8car", "R", True, 20.0, 35, 7.0, 42.0),
        ("blue_patrol_40hz", "rules_2027_8car", "B", False, 40.0, 55, 14.0, 52.0),
        ("red_patrol_40hz", "rules_2027_8car", "R", False, 40.0, 55, 14.0, 52.0),
    ]
    for grp, scene, side, freeze, gt_rate, min_fr, hold_s, max_s in matrix:
        for rep in (1, 2, 3):
            jobs.append(
                RegressionJob(
                    name=f"{grp}_rep{rep}",
                    group=grp,
                    scene=scene,
                    side=side,
                    freeze=freeze,
                    gt_rate=gt_rate,
                    rep=rep,
                    ros_domain_id=base_domain_id + idx,
                    gazebo_port=base_gazebo_port + idx,
                    min_eval_frames=min_fr,
                    active_hold_s=hold_s,
                    max_wall_s=max_s,
                )
            )
            idx += 1

    # Retain candidate_c2 6-car regression
    for grp, side, freeze, gt_rate, min_fr, hold_s, max_s in (
        ("c2_blue_patrol_40hz", "B", False, 40.0, 45, 12.0, 48.0),
        ("c2_red_freeze_20hz", "R", True, 20.0, 35, 7.0, 42.0),
    ):
        jobs.append(
            RegressionJob(
                name=grp,
                group=grp,
                scene="candidate_c2",
                side=side,
                freeze=freeze,
                gt_rate=gt_rate,
                rep=1,
                ros_domain_id=base_domain_id + idx,
                gazebo_port=base_gazebo_port + idx,
                min_eval_frames=min_fr,
                active_hold_s=hold_s,
                max_wall_s=max_s,
            )
        )
        idx += 1
    return jobs


def _count_lines(path: Path) -> int:
    if not path.exists():
        return 0
    cnt = 0
    with path.open("r", encoding="utf-8") as fh:
        for ln in fh:
            if ln.strip():
                cnt += 1
    return cnt


def run_job(job: RegressionJob, out_dir: Path) -> Dict[str, Any]:
    jdir = out_dir / job.name
    jdir.mkdir(parents=True, exist_ok=True)
    eval_path = jdir / "eval.jsonl"
    gt_path = jdir / "eval.gt.jsonl"
    drop_path = jdir / "eval.drops.jsonl"
    run_dir = jdir / "run"
    console_log = jdir / "sim_radar.log"

    for p in (eval_path, gt_path, drop_path):
        if p.exists():
            p.unlink()

    cmd = [
        str(SIM_RADAR_SH),
        "--side",
        job.side,
        "--headless",
        "--gt-rate",
        f"{job.gt_rate:.1f}",
        "--scene",
        job.scene,
        "--ros-domain-id",
        str(job.ros_domain_id),
        "--gazebo-port",
        str(job.gazebo_port),
        "--run-id",
        f"s3reg-{job.name}",
        "--run-dir",
        str(run_dir),
        "--eval-jsonl",
        str(eval_path),
    ]
    if job.freeze:
        cmd.append("--freeze")

    t0 = time.monotonic()
    first_eval_t: Optional[float] = None
    with console_log.open("w", encoding="utf-8") as fh:
        proc = subprocess.Popen(
            cmd,
            cwd=str(REPO_ROOT),
            stdout=fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            while True:
                now = time.monotonic()
                n_eval = _count_lines(eval_path)
                if n_eval > 0 and first_eval_t is None:
                    first_eval_t = now
                if (
                    n_eval >= job.min_eval_frames
                    and first_eval_t is not None
                    and (now - first_eval_t) >= job.active_hold_s
                ):
                    break
                if proc.poll() is not None:
                    break
                if (now - t0) >= job.max_wall_s:
                    break
                time.sleep(0.5)
        finally:
            if proc.poll() is None:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGINT)
                except ProcessLookupError:
                    pass
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        try:
                            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        proc.wait(timeout=5)

    return summarize_job_files(job, eval_path, gt_path, drop_path)


def summarize_job_files(
    job: RegressionJob,
    eval_path: Path,
    gt_path: Path,
    drop_path: Path,
) -> Dict[str, Any]:
    if not eval_path.is_file() or not gt_path.is_file():
        raise RuntimeError(f"Missing eval/gt JSONL for {job.name}: {eval_path} / {gt_path}")
    summary = sim_eval.recompute_jsonl_summary(eval_path)
    ge_160_count = 0
    for ln in eval_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        rec = json.loads(ln)
        for rob in (rec.get("robots") or {}).values():
            if rob.get("state") == "measured" and rob.get("err_cm") is not None and float(rob["err_cm"]) >= 160.0:
                ge_160_count += 1
    return {
        "name": job.name,
        "group": job.group,
        "scene": job.scene,
        "side": job.side,
        "freeze": job.freeze,
        "gt_rate": job.gt_rate,
        "rep": job.rep,
        "eval_jsonl": str(eval_path),
        "gt_jsonl": str(gt_path),
        "gt_lines": _count_lines(gt_path),
        "drop_lines": _count_lines(drop_path) if drop_path.is_file() else 0,
        "frames": summary["frames"],
        "target_count": summary["target_count"],
        "N": summary["N"],
        "G": summary["G"],
        "M": summary["M"],
        "P_pairs": summary["P_pairs"],
        "unpaired_measured": summary["unpaired_measured"],
        "coverage": summary["coverage"],
        "pair_rate": summary["pair_rate"],
        "paired_slot_rate": summary["paired_slot_rate"],
        "mean_err_cm": round(summary["mean_cm"], 3) if summary.get("mean_cm") is not None else None,
        "p50_err_cm": round(summary["median_cm"], 3) if summary.get("median_cm") is not None else None,
        "p95_err_cm": round(summary["p95_cm"], 3) if summary.get("p95_cm") is not None else None,
        "ge_160_count": ge_160_count,
        "unexpected_valid_total": summary["out_of_roster"]["unexpected_valid_total"],
    }


def run_link_matrix(
    eval_path: Path,
    label: str,
    *,
    availability_mode: str = "measured_sim_clock",
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for delay_ms in (0.0, 130.0, 200.0):
        for loss in (0.0, 0.01, 0.03):
            seeds = [42] if loss == 0.0 else [42, 7, 101]
            for seed in seeds:
                rep = rule_replay_2027.replay_stage_b_jsonl(
                    eval_path,
                    link_delay_ms=delay_ms,
                    packet_loss_rate=loss,
                    seed=seed,
                    availability_mode=availability_mode,
                )
                rr = rep["rule_replay"]
                lk = rr["link"]
                rows.append(
                    {
                        "label": label,
                        "availability_mode": availability_mode,
                        "availability_source": lk["availability_source"],
                        "delay_ms": delay_ms,
                        "loss_rate": loss,
                        "seed": seed,
                        "duration_s": round(rr["duration_s"], 3),
                        "opp_union_vuln_s": round(rr["opponent_union_vulnerable_s"], 3),
                        "opp_union_lower_s": round(rr["opponent_union_vulnerable_s_lower"], 3),
                        "opp_union_upper_s": round(rr["opponent_union_vulnerable_s_upper"], 3),
                        "double_vuln_unlocks": rr["double_vulnerability_unlocks"],
                        "rx_gt_known": lk["rx_gt_known_samples"],
                        "rx_gt_unknown": lk["rx_gt_unknown_samples"],
                        "rx_gt_unknown_rate": round(lk["rx_gt_unknown_rate"], 4)
                        if lk["rx_gt_unknown_rate"] is not None
                        else None,
                        "scheduled_ticks": lk["scheduled_ticks"],
                        "no_avail_ticks": lk["no_avail_ticks"],
                        "stale_skipped_ticks": lk["stale_skipped_ticks"],
                        "tx_sent": lk["tx_sent"],
                        "tx_attempts": lk["tx_sent"],
                        "tx_delivered": lk["tx_delivered"],
                        "tx_dropped": lk["tx_dropped"],
                        "empirical_loss_rate": round(lk["empirical_loss_rate"], 4)
                        if lk["empirical_loss_rate"] is not None
                        else None,
                        "vision_frames": rep["vision_localization"]["frames"],
                        "vision_P_pairs": rep["vision_localization"]["P_pairs"],
                    }
                )
    return rows


def format_regression_markdown(
    runs: Sequence[Dict[str, Any]],
    matrix_rows: Sequence[Dict[str, Any]],
) -> str:
    lines = [
        "# Stage 3 Regression Summary (4x3 8-Car + candidate_c2 + 3x3 Link Matrix)",
        "",
        "## Simulation Runs (Isolated Gazebo + .gt.jsonl)",
        "| Run | Scene | Side | GT Hz | Frames | GT Lines | N | G | M | P_pairs | Coverage | Mean Err (cm) | P50 (cm) | P95 (cm) | >=160cm | Unexp IDs |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in runs:
        cov = f"{r['coverage']:.4f}" if r["coverage"] is not None else "null"
        lines.append(
            f"| {r['name']} | {r['scene']} | {r['side']} | {r['gt_rate']:.0f} | {r['frames']} | {r['gt_lines']} | "
            f"{r['N']} | {r['G']} | {r['M']} | {r['P_pairs']} | {cov} | {r['mean_err_cm']} | {r['p50_err_cm']} | "
            f"{r['p95_err_cm']} | {r['ge_160_count']} | {r['unexpected_valid_total']} |"
        )
    lines.append("")
    lines.append("## 3x3 Link Matrix (on .gt.jsonl-backed Patrol Runs)")
    lines.append("| Patrol | Avail Source | Delay (ms) | Loss | Seed | Union Vuln (s) | Lower/Upper (s) | Double Unlocks | RX Known / Unknown | Unknown Rate | TX Delivered/Sent (Sched/Stale) |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---|---:|---|")
    for m in matrix_rows:
        unk_r = f"{m['rx_gt_unknown_rate']:.4f}" if m["rx_gt_unknown_rate"] is not None else "null"
        lines.append(
            f"| {m['label']} | {m['availability_source']} | {m['delay_ms']:.0f} | {m['loss_rate']:.2f} | {m['seed']} | "
            f"{m['opp_union_vuln_s']} | {m['opp_union_lower_s']}/{m['opp_union_upper_s']} | {m['double_vuln_unlocks']} | "
            f"{m['rx_gt_known']}/{m['rx_gt_unknown']} | {unk_r} | "
            f"{m['tx_delivered']}/{m['tx_sent']} ({m['scheduled_ticks']}/{m['stale_skipped_ticks']}) |"
        )
    return "\n".join(lines) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run Stage 3 isolated 4x3 + c2 Gazebo regression suite")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    jobs = build_regression_jobs()
    results_by_name: Dict[str, Dict[str, Any]] = {}

    if args.workers <= 1:
        for idx, job in enumerate(jobs, start=1):
            print(f"[S3Reg {idx}/{len(jobs)}] Running {job.name}...", flush=True)
            res = run_job(job, args.out_dir)
            results_by_name[job.name] = res
            print(
                f"  -> frames={res['frames']} gt_lines={res['gt_lines']} P_pairs={res['P_pairs']} mean_cm={res['mean_err_cm']} p95={res['p95_err_cm']} >=160={res['ge_160_count']}",
                flush=True,
            )
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = {pool.submit(run_job, job, args.out_dir): job for job in jobs}
            done_cnt = 0
            for fut in as_completed(futs):
                job = futs[fut]
                done_cnt += 1
                res = fut.result()
                results_by_name[job.name] = res
                print(
                    f"[S3Reg {done_cnt}/{len(jobs)}] Finished {job.name}: frames={res['frames']} gt_lines={res['gt_lines']} P_pairs={res['P_pairs']} mean_cm={res['mean_err_cm']}",
                    flush=True,
                )

    ordered_runs = [results_by_name[j.name] for j in jobs]
    matrix_rows: List[Dict[str, Any]] = []
    for rep_name in ("blue_patrol_40hz_rep1", "red_patrol_40hz_rep1"):
        eval_p = Path(results_by_name[rep_name]["eval_jsonl"])
        matrix_rows.extend(run_link_matrix(eval_p, rep_name))

    payload = {
        "schema": "uprising.radar.stage3_regression.v1",
        "runs": ordered_runs,
        "link_matrix_3x3": matrix_rows,
    }
    json_path = args.out_dir / "stage3_regression_summary.json"
    md_path = args.out_dir / "stage3_regression_summary.md"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_path.write_text(format_regression_markdown(ordered_runs, matrix_rows), encoding="utf-8")
    print(f"[S3Reg] Wrote {json_path} and {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
