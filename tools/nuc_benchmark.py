"""One-command offline OpenVINO / NUC 225H benchmark matrix tool.

Runs controlled sweeps on the offline video template without modifying any controlled YAML.
Unavailable GPU/NPU devices are strictly tested with --strict-device and reported as unavailable.
"""
from __future__ import annotations

import argparse
import csv
import json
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
    overlapped = 0
    inflight_peak = 0
    if tl_path.is_file():
        for line in tl_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            t = json.loads(line)
            if t.get("overlapped_with_prev"):
                overlapped += 1
            inflight_peak = max(inflight_peak, int(t.get("inflight_at_car_start") or 0))
    def avg(xs: list[float]) -> float | None:
        return round(sum(xs) / len(xs), 3) if xs else None
    def p95(xs: list[float]) -> float | None:
        if not xs:
            return None
        s = sorted(xs)
        return round(s[min(len(s) - 1, int(0.95 * len(s)))], 3)
    return {
        "steady_frames": len(total_ms),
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
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    binary = cpp_bin or launch_policy.find_cpp_binary(ROOT)
    if binary is None:
        raise RuntimeError("Compiled radar_vision_cpp not found; run bash scripts/build_v1.sh first")
    cfg_src = base_config or launch_policy.default_offline_config_path(ROOT)
    base_cfg = yaml.safe_load(cfg_src.read_text(encoding="utf-8"))
    video_path = str((base_cfg.get("global") or {}).get("test", {}).get("video_path") or "")
    if not video_path or not (ROOT / video_path).is_file():
        fallback_vid = ROOT / "raw" / "ultra2025_radar_data" / "ultra2025_match.mp4"
        if fallback_vid.is_file():
            video_path = "raw/ultra2025_radar_data/ultra2025_match.mp4"

    eff_cfg = launch_policy.write_effective_config(
        base_cfg,
        out_dir / "effective_bench.yaml",
        overrides={
            "global": {
                "camera_mode": "test",
                "test": {"video_path": video_path, "start_frame": start_frame, "loop": False},
            },
            "referee": {"transport": "disabled"},
            "inference": {"openvino_cache_dir": str(out_dir / "ov_cache")},
        },
        project_root=ROOT,
    )

    probe = _run_probe(binary, eff_cfg)
    avail = set(probe.get("available_devices") or [])

    cases = [
        ("cpu_cpu_serial_p16", "CPU", "CPU", "serial", 16, False, False),
        ("cpu_cpu_pipeline_p16", "CPU", "CPU", "pipeline", 16, False, False),
        ("cpu_cpu_pipeline_p4", "CPU", "CPU", "pipeline", 4, False, False),
        ("cpu_cpu_pipeline_p1", "CPU", "CPU", "pipeline", 1, False, False),
        ("cpu_cpu_pipeline_p16_rec", "CPU", "CPU", "pipeline", 16, True, False),
        ("gpu_gpu_strict", "GPU", "GPU", "pipeline", 8, False, True),
        ("npu_gpu_strict", "NPU", "GPU", "pipeline", 8, False, True),
        ("cpu_npu_strict", "CPU", "NPU", "pipeline", 8, False, True),
    ]

    results: list[dict[str, Any]] = []
    serial_diag: Path | None = None
    pipeline_diag: Path | None = None

    for name, car_d, armor_d, sched, pool, rec, strict in cases:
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
        proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=180)
        wall = time.monotonic() - t0
        row["wall_s"] = round(wall, 3)
        row["exit_code"] = proc.returncode
        if proc.returncode != 0:
            row["status"] = "unavailable" if ("device_unavailable" in proc.stderr) else "failed"
            row["note"] = (proc.stderr or proc.stdout).strip().splitlines()[-1][:200] if (proc.stderr or proc.stdout).strip() else ""
            results.append(row)
            continue

        metrics = _summarize_frames(sdir / "frames.jsonl", tl_path)
        row.update(metrics)
        row["status"] = "ok"
        row["wall_fps"] = round(frames / wall, 2) if wall > 0 else None
        results.append(row)
        if name == "cpu_cpu_serial_p16":
            serial_diag = diag_path
        elif name == "cpu_cpu_pipeline_p16":
            pipeline_diag = diag_path

    parity: dict[str, Any] = {"checked": False}
    if serial_diag and pipeline_diag and serial_diag.is_file() and pipeline_diag.is_file():
        cmp_cmd = [
            sys.executable,
            str(ROOT / "tools" / "compare_replay_outputs.py"),
            str(serial_diag),
            str(pipeline_diag),
            "--require-measured",
            "--json",
        ]
        cp = subprocess.run(cmp_cmd, cwd=str(ROOT), capture_output=True, text=True)
        try:
            parity = json.loads(cp.stdout)
        except Exception:
            parity = {"ok": cp.returncode == 0, "stdout": cp.stdout, "stderr": cp.stderr}
        parity["checked"] = True
        parity["exit_code"] = cp.returncode

    ok_rows = [r for r in results if r["status"] == "ok" and r.get("wall_fps") is not None]
    best = max(ok_rows, key=lambda r: float(r["wall_fps"]), default=None)
    overlay = {
        "inference": {
            "schedule_mode": best["schedule"] if best else "serial",
            "car_openvino_device": best["car_device"] if best else "CPU",
            "armor_openvino_device": best["armor_device"] if best else "CPU",
            "armor_pool_size": best["pool_size"] if best else 16,
        }
    }
    (out_dir / "recommended_overlay.yaml").write_text(
        yaml.safe_dump(overlay, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )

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
        "overlapped_frames", "inflight_peak", "note",
    ]
    with open(out_dir / "benchmark.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=csv_fields, extrasaction="ignore")
        w.writeheader()
        for r in results:
            w.writerow(r)

    md = [
        "# OpenVINO / NUC 225H 基准测试报告",
        "",
        f"- OpenVINO 版本: `{probe.get('ov_version', 'unknown')}`",
        f"- 枚举设备: `{probe.get('available_devices', [])}`",
        f"- 测试片段: `start_frame={start_frame}`, `frames={frames}`",
        f"- `serial` vs `pipeline` 一致性: `{parity.get('ok')}` (checked=`{parity.get('checked')}`)",
        f"- 推荐组合: `{payload['recommended']}`",
        "",
        "| Case | Status | Devices | Schedule | Pool | Rec | Wall FPS | Total avg/P95 ms | Overlap | Inflight peak | Note |",
        "|---|---|---|---|---:|---|---:|---|---:|---:|---|",
    ]
    for r in results:
        tp = f"{r.get('total_ms_avg')} / {r.get('total_ms_p95')}" if r.get("status") == "ok" else "-"
        md.append(
            f"| {r['case']} | {r['status']} | {r['car_device']}+{r['armor_device']} | "
            f"{r['schedule']} | {r['pool_size']} | {r['record_overlay']} | "
            f"{r.get('wall_fps', '-')} | {tp} | {r.get('overlapped_frames', '-')} | "
            f"{r.get('inflight_peak', '-')} | {r.get('note', '')} |"
        )
    (out_dir / "benchmark_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return payload


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", default=".runtime/nuc_benchmark", help="Output directory")
    ap.add_argument("--frames", type=int, default=40, help="Frames per benchmark case")
    ap.add_argument("--start-frame", type=int, default=1500, help="Start frame index")
    ap.add_argument("--config", default=None, help="Optional base YAML config")
    args = ap.parse_args(argv)
    payload = run_benchmark(
        out_dir=Path(args.out_dir),
        frames=args.frames,
        start_frame=args.start_frame,
        base_config=Path(args.config) if args.config else None,
    )
    print(f"Benchmark done: recommended={payload['recommended']} parity={payload['parity_serial_vs_pipeline'].get('ok')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
