"""Generate Markdown and JSON summary reports for RM27 V1.0 sessions.

Never reports 0.0 cm / 0.00 cm localization error when ground truth is absent.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import subprocess
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def _percentile(vals: list[float], p: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(math.ceil((p / 100.0) * len(s))) - 1))
    return float(s[idx])


def _mean(vals: list[float]) -> float | None:
    if not vals:
        return None
    return float(sum(vals) / len(vals))


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except Exception:
            continue
    return rows


def generate_session_report(session_dir: str | Path) -> dict[str, Any]:
    sdir = Path(session_dir)
    manifest_path = sdir / "session_manifest.json"
    manifest: dict[str, Any] = {}
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    rows = _load_jsonl(sdir / "frames.jsonl")
    tl_rows = _load_jsonl(sdir / "timeline.jsonl")

    has_gt = bool(manifest.get("has_ground_truth", False))
    gt_errors: list[float] = []
    car_ms: list[float] = []
    armor_ms: list[float] = []
    post_ms: list[float] = []
    total_ms: list[float] = []
    generations: set[int] = set()
    state_counts: Counter[str] = Counter()
    per_role: dict[str, Counter[str]] = {}
    oor_total = 0

    for r in rows:
        if r.get("stream_generation") is not None:
            generations.add(int(r["stream_generation"]))
        for k, dst in (("car_ms", car_ms), ("armor_ms", armor_ms), ("post_ms", post_ms), ("total_ms", total_ms)):
            v = r.get(k)
            if isinstance(v, (int, float)) and math.isfinite(float(v)):
                dst.append(float(v))
        oor_total += int(r.get("out_of_roster_armors") or 0)
        targets = r.get("targets") or {}
        if isinstance(targets, dict):
            for role, tdata in targets.items():
                if not isinstance(tdata, dict):
                    continue
                st = str(tdata.get("state") or "missing")
                state_counts[st] += 1
                per_role.setdefault(role, Counter())[st] += 1
                ge = tdata.get("gt_error_cm")
                if has_gt and isinstance(ge, (int, float)) and math.isfinite(float(ge)):
                    gt_errors.append(float(ge))

    if not gt_errors:
        has_gt = False

    duration_s: float | None = None
    if len(rows) >= 2:
        t0 = rows[0].get("capture_time_ns")
        t1 = rows[-1].get("capture_time_ns")
        if isinstance(t0, (int, float)) and isinstance(t1, (int, float)) and t1 >= t0:
            duration_s = float(t1 - t0) * 1e-9

    overlapped = sum(1 for t in tl_rows if t.get("overlapped_with_prev") is True)
    inflight_peak = max((int(t.get("inflight_at_car_start") or 0) for t in tl_rows), default=0)

    summary: dict[str, Any] = {
        "schema": "rm27.session_summary.v1",
        "session_dir": str(sdir),
        "session_id": manifest.get("session_id", sdir.name),
        "git_sha": manifest.get("git_sha", "unknown"),
        "camera_mode": manifest.get("camera_mode", "unknown"),
        "schedule_mode": manifest.get("schedule_mode", "unknown"),
        "resolved_car_device": manifest.get("resolved_car_device", "unknown"),
        "resolved_armor_device": manifest.get("resolved_armor_device", "unknown"),
        "same_device_contention": manifest.get("same_device_contention"),
        "publish_disabled": manifest.get("publish_disabled"),
        "frames_processed": len(rows),
        "duration_s": round(duration_s, 3) if duration_s is not None else None,
        "stream_generations": sorted(generations),
        "car_ms_mean": _mean(car_ms),
        "armor_ms_mean": _mean(armor_ms),
        "post_ms_mean": _mean(post_ms),
        "total_ms_mean": _mean(total_ms),
        "total_ms_p95": _percentile(total_ms, 95),
        "mean_fps": (1000.0 / _mean(total_ms)) if (_mean(total_ms) and _mean(total_ms) > 0) else None,
        "measured_slots": int(state_counts["measured"]),
        "occlusion_hold_slots": int(state_counts["occlusion_hold"]),
        "blind_prediction_slots": int(state_counts["blind_prediction"]),
        "missing_slots": int(state_counts["missing"]),
        "out_of_roster_armors": int(oor_total),
        "timeline_frames": len(tl_rows),
        "overlapped_frames": int(overlapped),
        "inflight_peak": int(inflight_peak),
        "drops": int(manifest.get("drops") or 0),
        "warnings": list(manifest.get("warnings") or []),
        "has_ground_truth": has_gt,
        "mean_error_cm": _mean(gt_errors) if has_gt else None,
        "p95_error_cm": _percentile(gt_errors, 95) if has_gt else None,
        "per_role": {r: dict(c) for r, c in sorted(per_role.items())},
    }

    def _fmt_ms(v: float | None) -> str:
        return f"{v:.2f} ms" if v is not None else "未记录"

    if has_gt and summary["mean_error_cm"] is not None:
        gt_line = (
            f"- 定位误差均值: {summary['mean_error_cm']:.2f} cm | "
            f"P95: {summary['p95_error_cm']:.2f} cm (样本数 {len(gt_errors)})"
        )
    else:
        gt_line = "- 定位误差: 未提供（无真值，不输出定位误差）"

    fps_str = f"{summary['mean_fps']:.2f} FPS" if summary["mean_fps"] is not None else "未记录"
    md_lines = [
        f"# 会话报告：{summary['session_id']}",
        "",
        "## 基本信息",
        f"- 分支提交: `{summary['git_sha']}`",
        f"- 相机模式: `{summary['camera_mode']}` | 调度模式: `{summary['schedule_mode']}`",
        f"- 推理设备: Car=`{summary['resolved_car_device']}` / Armor=`{summary['resolved_armor_device']}` (同设备竞争: `{summary['same_device_contention']}`)",
        f"- 禁止外发: `{summary['publish_disabled']}`",
        f"- 帧数: `{summary['frames_processed']}` | 时长: `{summary['duration_s'] if summary['duration_s'] is not None else '未记录'}` s | 流代次: `{summary['stream_generations']}`",
        f"- 丢帧: `{summary['drops']}` | 告警: `{summary['warnings']}`",
        "",
        "## 性能与并发",
        f"- 车辆检测均值: {_fmt_ms(summary['car_ms_mean'])}",
        f"- 装甲检测均值: {_fmt_ms(summary['armor_ms_mean'])}",
        f"- 后处理均值: {_fmt_ms(summary['post_ms_mean'])}",
        f"- 单帧总耗时均值 / P95: {_fmt_ms(summary['total_ms_mean'])} / {_fmt_ms(summary['total_ms_p95'])}",
        f"- 估算稳态帧率: {fps_str}",
        f"- 流水线重叠帧数: `{summary['overlapped_frames']}` / `{summary['timeline_frames']}` | 在途峰值: `{summary['inflight_peak']}`",
        "",
        "## 输出与真值统计",
        f"- measured 槽位: `{summary['measured_slots']}`",
        f"- occlusion_hold 槽位: `{summary['occlusion_hold_slots']}`",
        f"- blind_prediction 槽位: `{summary['blind_prediction_slots']}`",
        f"- missing 槽位: `{summary['missing_slots']}`",
        f"- 场景外装甲过滤总数 (OOR): `{summary['out_of_roster_armors']}`",
        gt_line,
        "",
        "## 分角色统计",
        "| 角色 | measured | occlusion_hold | blind_prediction | missing |",
        "|---|---:|---:|---:|---:|",
    ]
    for role, cnts in sorted(per_role.items()):
        md_lines.append(
            f"| {role} | {cnts['measured']} | {cnts['occlusion_hold']} | "
            f"{cnts['blind_prediction']} | {cnts['missing']} |"
        )
    if not per_role:
        md_lines.append("| (无目标记录) | 0 | 0 | 0 | 0 |")

    sdir.mkdir(parents=True, exist_ok=True)
    (sdir / "session_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (sdir / "session_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return summary


def compare_sessions(dir_a: str | Path, dir_b: str | Path, *, require_measured: bool = False) -> dict[str, Any]:
    fa = Path(dir_a) / "frames.jsonl"
    fb = Path(dir_b) / "frames.jsonl"
    cmp_script = ROOT / "tools" / "compare_replay_outputs.py"
    cmd = [sys.executable, str(cmp_script), str(fa), str(fb), "--json"]
    if require_measured:
        cmd.append("--require-measured")
    proc = subprocess.run(cmd, capture_output=True, text=True)
    try:
        payload = json.loads(proc.stdout)
    except Exception:
        payload = {"ok": proc.returncode == 0, "raw_stdout": proc.stdout, "raw_stderr": proc.stderr}
    payload["exit_code"] = proc.returncode
    return payload


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("session_dir", nargs="?", help="Session directory containing frames.jsonl")
    ap.add_argument("--compare", nargs=2, metavar=("DIR_A", "DIR_B"), help="Compare two session dirs")
    ap.add_argument("--require-measured", action="store_true", help="Require non-empty measured targets during compare")
    ap.add_argument("--json", action="store_true", help="Print JSON summary")
    args = ap.parse_args(argv)

    if args.compare:
        res = compare_sessions(args.compare[0], args.compare[1], require_measured=args.require_measured)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0 if res.get("exit_code", 1) == 0 else 1

    if not args.session_dir:
        ap.error("Provide session_dir or --compare DIR_A DIR_B")
    summary = generate_session_report(args.session_dir)
    if args.json:
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    else:
        print(f"Wrote {Path(args.session_dir) / 'session_report.md'} and session_summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
