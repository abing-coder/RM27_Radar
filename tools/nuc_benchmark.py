"""One-command offline OpenVINO / NUC 225H benchmark matrix tool.

Runs controlled sweeps on the offline video template without modifying any controlled YAML.
Unavailable GPU/NPU devices are strictly tested with --strict-device and reported as unavailable.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

import launch_policy


CASES = [
    ("cpu_cpu_serial_p16", "CPU", "CPU", "serial", 16, False, False),
    ("cpu_cpu_pipeline_p16", "CPU", "CPU", "pipeline", 16, False, False),
    ("cpu_cpu_pipeline_p4", "CPU", "CPU", "pipeline", 4, False, False),
    ("cpu_cpu_pipeline_p1", "CPU", "CPU", "pipeline", 1, False, False),
    ("cpu_cpu_pipeline_p16_rec", "CPU", "CPU", "pipeline", 16, True, False),
    ("gpu_cpu_serial_strict", "GPU", "CPU", "serial", 16, False, True),
    ("gpu_cpu_pipeline_strict", "GPU", "CPU", "pipeline", 16, False, True),
    ("gpu_npu_serial_strict", "GPU", "NPU", "serial", 16, False, True),
    ("gpu_npu_pipeline_strict", "GPU", "NPU", "pipeline", 16, False, True),
    ("gpu_gpu_strict", "GPU", "GPU", "pipeline", 8, False, True),
    ("npu_gpu_strict", "NPU", "GPU", "pipeline", 8, False, True),
    ("cpu_npu_strict", "CPU", "NPU", "pipeline", 8, False, True),
]


def choose_best(rows):
    eligible = [r for r in rows if r["status"] == "ok" and r.get("validated")
                and r.get("parity_ok") and not r["record_overlay"]
                and r.get("wall_fps") and r.get("e2e_wall_ms_p95") is not None]
    return min(eligible, key=lambda r: (r["e2e_wall_ms_p95"], -r["wall_fps"]), default=None)


def _verified_device(manifest, model, expected):
    report = manifest.get(model + "_compile_report", {})
    execution = str(report.get("execution_devices") or "").strip()
    return (report.get("compiled_ok") and manifest.get("resolved_" + model + "_device") == expected
            and execution.split(".")[0] == expected and "," not in execution)


def _compare(reference, diag):
    cp = subprocess.run([sys.executable, str(ROOT / "tools" / "compare_replay_outputs.py"),
                         str(reference), str(diag), "--require-measured", "--json"],
                        cwd=ROOT, capture_output=True, text=True)
    if not cp.stdout.strip():
        return {"checked": False, "ok": False, "error": cp.stderr[-300:]}
    report = json.loads(cp.stdout)
    report.update(checked=True, exit_code=cp.returncode)
    report["ok"] = cp.returncode == 0 and report.get("ok") is True
    return report


def _run_probe(cpp_bin: Path, cfg_path: Path) -> dict[str, Any]:
    proc = subprocess.run(
        [str(cpp_bin), "--probe-devices", "--config", str(cfg_path)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if proc.returncode != 0:
        return {"error": proc.stderr.strip(), "available_devices": []}
    return json.loads(proc.stdout)


def _summarize_frames(frames_path: Path, tl_path: Path) -> dict[str, Any]:
    car_ms: list[float] = []
    armor_ms: list[float] = []
    post_ms: list[float] = []
    total_ms: list[float] = []
    if frames_path.is_file():
        for line in frames_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("frame_idx", 0) <= 1:
                continue  # steady state
            car_ms.append(float(r.get("car_ms") or 0.0))
            armor_ms.append(float(r.get("armor_ms") or 0.0))
            post_ms.append(float(r.get("post_ms") or 0.0))
            total_ms.append(float(r.get("total_ms") or 0.0))
    ages = []
    seen = set()
    valid = True
    overlapped = 0
    inflight_peak = 0
    if tl_path.is_file():
        for line in tl_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            t = json.loads(line)
            seq = (t["stream_generation"], t["seq"])
            stamps = [float(t[k]) for k in ("capture_mono_ms", "car_start_mono_ms", "car_end_mono_ms",
                                           "stateful_start_mono_ms", "stateful_end_mono_ms", "publish_mono_ms")]
            valid &= (seq not in seen and all(math.isfinite(v) for v in stamps)
                      and stamps == sorted(stamps)
                      and abs(stamps[-1] - stamps[0] - t["e2e_wall_ms"]) < 0.01)
            if seen:
                ages.append(stamps[-1] - stamps[0])
            seen.add(seq)
            if t.get("overlapped_with_prev"):
                overlapped += 1
            inflight_peak = max(inflight_peak, int(t.get("inflight_at_car_start") or 0))
    def avg(xs: list[float]) -> float | None:
        return round(sum(xs) / len(xs), 3) if xs else None
    def p95(xs: list[float]) -> float | None:
        if not xs:
            return None
        s = sorted(xs)
        return round(s[math.ceil(0.95 * len(s)) - 1], 3)
    return {
        "steady_frames": len(total_ms),
        "timeline_frames": len(seen),
        "timeline_valid": valid and bool(ages),
        "e2e_wall_ms_p95": p95(ages) if valid else None,
        "car_ms_avg": avg(car_ms),
        "armor_ms_avg": avg(armor_ms),
        "post_ms_avg": avg(post_ms),
        "total_ms_avg": avg(total_ms),
        "total_ms_p95": p95(total_ms),
        "overlapped_frames": overlapped,
        "inflight_peak": inflight_peak,
    }


def run_benchmark(
    *,
    out_dir: Path,
    frames: int = 40,
    start_frame: int = 1500,
    base_config: Path | None = None,
    cpp_bin: Path | None = None,
    video: Path | None = None,
) -> dict[str, Any]:
    if frames < 2 or start_frame < 0:
        raise ValueError("Need at least two frames and a non-negative start frame")
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    recommendation = out_dir / "recommended_overlay.yaml"
    recommendation.unlink(missing_ok=True)
    binary = cpp_bin or launch_policy.find_cpp_binary(ROOT)
    if binary is None:
        raise RuntimeError("Compiled radar_vision_cpp not found; run bash scripts/build_v1.sh first")
    cfg_src = base_config or launch_policy.default_offline_config_path(ROOT)
    base_cfg = yaml.safe_load(cfg_src.read_text(encoding="utf-8"))
    video_path = str((base_cfg.get("global") or {}).get("test", {}).get("video_path") or "")
    if video is not None:
        video_path = str(video.resolve())
    if not video_path:
        fallback_vid = ROOT / "raw" / "ultra2025_radar_data" / "ultra2025_match.mp4"
        if fallback_vid.is_file():
            video_path = "raw/ultra2025_radar_data/ultra2025_match.mp4"

    if not video_path or not (ROOT / video_path).is_file():
        raise FileNotFoundError("Benchmark requires a video. Set global.test.video_path via --config.")
    base_cfg.setdefault("global", {}).update(
        camera_mode="test", use_serial=False,
        test={"video_path": video_path, "start_frame": start_frame, "loop": False})
    base_cfg.setdefault("runtime", {})["profile"] = "demo"
    base_cfg.setdefault("referee", {})["transport"] = "disabled"
    base_cfg.setdefault("inference", {})["openvino_cache_dir"] = str(out_dir / "ov_cache")
    eff_cfg = launch_policy.write_effective_config(
        launch_policy.video_profile(base_cfg, ROOT), out_dir / "effective_bench.yaml", project_root=ROOT)

    probe = _run_probe(binary, eff_cfg)
    avail = {dev.split(".")[0] for dev in probe.get("available_devices") or []}

    results: list[dict[str, Any]] = []
    serial_diag: Path | None = None
    parity = {"checked": False}

    for name, car_d, armor_d, sched, pool, rec, strict in CASES:
        sdir = out_dir / "cases" / name
        sdir.mkdir(parents=True, exist_ok=True)
        row: dict[str, Any] = {
            "case": name,
            "car_device": car_d,
            "armor_device": armor_d,
            "schedule": sched,
            "pool_size": pool,
            "record_overlay": rec,
            "strict_device": strict,
            "status": "pending",
            "wall_s": None,
            "wall_fps": None,
        }
        if strict and (car_d not in avail or armor_d not in avail):
            missing = [d for d in (car_d, armor_d) if d not in avail]
            row["status"] = "unavailable"
            row["note"] = f"device_unavailable:{','.join(sorted(set(missing)))}"
            results.append(row)
            continue

        tl_path = sdir / "timeline.jsonl"
        diag_path = sdir / "diag.jsonl"
        cmd = [
            str(binary),
            "--config", str(eff_cfg),
            "--headless",
            "--frames", str(frames),
            "--start-frame", str(start_frame),
            "--schedule", sched,
            "--car-device", car_d,
            "--armor-device", armor_d,
            "--armor-pool-size", str(pool),
            "--offline-deterministic",
            "--session-dir", str(sdir),
            "--diag-jsonl", str(diag_path),
            "--timeline-jsonl", str(tl_path),
        ]
        if strict:
            cmd.append("--strict-device")
        if rec:
            cmd.append("--record-overlay")

        t0 = time.monotonic()
        try:
            proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=180)
        except subprocess.TimeoutExpired:
            row.update(status="failed", note="timeout")
            results.append(row)
            continue
        wall = time.monotonic() - t0
        row["wall_s"] = round(wall, 3)
        row["exit_code"] = proc.returncode
        if proc.returncode != 0:
            row["status"] = "unavailable" if ("device_unavailable" in proc.stderr) else "failed"
            row["note"] = (proc.stderr or proc.stdout).strip().splitlines()[-1][:200] if (proc.stderr or proc.stdout).strip() else ""
            results.append(row)
            continue

        try:
            manifest = json.loads((sdir / "session_manifest.json").read_text(encoding="utf-8"))
            row.update(_summarize_frames(sdir / "frames.jsonl", tl_path))
            row["validated"] = bool(
                row["timeline_valid"] and row["timeline_frames"] == frames
                and row["steady_frames"] == frames - 1 and manifest.get("frames_processed") == frames
                and manifest.get("drops") == 0 and manifest.get("async_stats", {}).get("runtime_errors") == 0
                and manifest.get("schedule_mode") == sched
                and _verified_device(manifest, "car", car_d) and _verified_device(manifest, "armor", armor_d))
            if name == "cpu_cpu_serial_p16" and row["validated"]:
                serial_diag = diag_path
            report = _compare(serial_diag, diag_path) if serial_diag else {"checked": False}
            if name == "cpu_cpu_pipeline_p16":
                parity = report
            row["parity_ok"] = (report.get("ok") is True and report.get("frames_a") == frames
                                and report.get("frames_b") == frames)
            row["status"] = "ok" if row["validated"] and row["parity_ok"] else "rejected"
            if row["status"] != "ok":
                row["note"] = "invalid_session" if not row["validated"] else report.get("status", "missing_reference")
            row["wall_fps"] = round(frames / wall, 2) if wall > 0 else None
        except (OSError, ValueError, KeyError, TypeError) as error:
            row.update(status="failed", note=str(error)[:200])
        results.append(row)

    best = choose_best(results)
    overlay = {
        "inference": {
            "schedule_mode": best["schedule"] if best else "serial",
            "car_openvino_device": best["car_device"] if best else "CPU",
            "armor_openvino_device": best["armor_device"] if best else "CPU",
            "armor_pool_size": best["pool_size"] if best else 16,
        }
    }
    if best:
        recommendation.write_text(yaml.safe_dump(overlay, sort_keys=False), encoding="utf-8")

    payload = {
        "schema": "rm27.nuc_benchmark.v1",
        "frames": frames,
        "start_frame": start_frame,
        "probe": probe,
        "parity_serial_vs_pipeline": parity,
        "recommended": best["case"] if best else None,
        "results": results,
    }
    (out_dir / "benchmark.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    csv_fields = [
        "case", "status", "car_device", "armor_device", "schedule", "pool_size",
        "record_overlay", "wall_s", "wall_fps", "steady_frames", "car_ms_avg",
        "armor_ms_avg", "post_ms_avg", "total_ms_avg", "total_ms_p95",
        "overlapped_frames", "inflight_peak", "e2e_wall_ms_p95", "validated", "parity_ok", "note",
    ]
    with open(out_dir / "benchmark.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=csv_fields, extrasaction="ignore")
        w.writeheader()
        for r in results:
            w.writerow(r)

    md = [
        "# OpenVINO / NUC 225H 基准测试报告",
        "",
        f"- OpenVINO 版本为 `{probe.get('ov_version', 'unknown')}`",
        f"- 枚举到的设备为 `{probe.get('available_devices', [])}`",
        f"- 本轮测试片段为 `start_frame={start_frame}`, `frames={frames}`",
        f"- CPU 串行与流水线一致性检查结果为 `{parity.get('ok')}` (checked=`{parity.get('checked')}`)",
        f"- 通过检查后按帧龄 P95 优先推荐 `{payload['recommended']}`",
        "",
        "| Case | Status | Devices | Schedule | Pool | Rec | Wall FPS | Total avg/P95 ms | Age P95 ms | Overlap | Inflight peak | Note |",
        "|---|---|---|---|---:|---|---:|---|---:|---:|---:|---|",
    ]
    for r in results:
        tp = f"{r.get('total_ms_avg')} / {r.get('total_ms_p95')}" if r.get("status") == "ok" else "-"
        md.append(
            f"| {r['case']} | {r['status']} | {r['car_device']}+{r['armor_device']} | "
            f"{r['schedule']} | {r['pool_size']} | {r['record_overlay']} | "
            f"{r.get('wall_fps', '-')} | {tp} | {r.get('e2e_wall_ms_p95', '-')} | {r.get('overlapped_frames', '-')} | "
            f"{r.get('inflight_peak', '-')} | {r.get('note', '')} |"
        )
    (out_dir / "benchmark_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return payload


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", default=".runtime/nuc_benchmark", help="Output directory")
    ap.add_argument("--frames", type=int, default=40, help="Frames per benchmark case")
    ap.add_argument("--start-frame", type=int, default=1500, help="Start frame index")
    ap.add_argument("--video", type=Path, help="Offline input containing measured targets")
    ap.add_argument("--config", default=None, help="Optional base YAML config")
    args = ap.parse_args(argv)
    payload = run_benchmark(
        out_dir=Path(args.out_dir),
        frames=args.frames,
        video=args.video,
        start_frame=args.start_frame,
        base_config=Path(args.config) if args.config else None,
    )
    print(f"Benchmark done: recommended={payload['recommended']} parity={payload['parity_serial_vs_pipeline'].get('ok')}")
    return 0 if payload["recommended"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
