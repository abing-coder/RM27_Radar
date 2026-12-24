"""Pure-Python & optional subprocess tests for OpenVINO scheduling selection.

Designed fail-first against the pre-refactor tools/nuc_benchmark.py:
- Captures the exact gaps where single-run min-P95 selection could accept
  unpaired, regressed, clamped, NaN, duplicated, or non-steady-state candidates.
- Also asserts existing guards (verified_device, record_overlay, NO_MEASURED_SAMPLES,
  PARITY_FAIL) continue to reject bad candidates.
- Synthetic GPU/NPU reports appear ONLY in unit tests; they are never used as
  real hardware benchmarks.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import compare_replay_outputs as cmp_replay  # noqa: E402
import nuc_benchmark as bench  # noqa: E402


def _make_row(
    case: str = "cpu_cpu_serial_p16",
    *,
    car_device: str = "CPU",
    armor_device: str = "CPU",
    schedule: str = "serial",
    pool_size: int = 16,
    strict_device: bool = False,
    record_overlay: bool = False,
    record_raw: bool = False,
    status: str = "ok",
    validated: bool = True,
    parity_ok: bool = True,
    wall_fps: float = 10.0,
    steady_fps: float = 10.0,
    p50: float = 40.0,
    p95: float = 50.0,
    p99: float = 55.0,
    requested_pool_size: int | None = None,
    effective_pool_size: int | None = None,
    pool_clamped: bool = False,
    device_fallback: bool = False,
    measured_slots: int = 10,
) -> dict[str, Any]:
    req_pool = pool_size if requested_pool_size is None else requested_pool_size
    eff_pool = req_pool if effective_pool_size is None else effective_pool_size
    return {
        "case": case,
        "car_device": car_device,
        "armor_device": armor_device,
        "schedule": schedule,
        "pool_size": pool_size,
        "requested_pool_size": req_pool,
        "effective_pool_size": eff_pool,
        "pool_clamped": pool_clamped,
        "device_fallback": device_fallback,
        "strict_device": strict_device,
        "record_overlay": record_overlay,
        "record_raw": record_raw,
        "status": status,
        "validated": validated,
        "parity_ok": parity_ok,
        "wall_fps": wall_fps,
        "steady_fps": steady_fps,
        "e2e_wall_ms_p50": p50,
        "e2e_wall_ms_p95": p95,
        "e2e_wall_ms_p99": p99,
        "measured_slots": measured_slots,
    }


def _write_timeline(path: Path, entries: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(e) + "\n" for e in entries), encoding="utf-8")


def _write_frames(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _valid_timeline_entries(
    count: int,
    *,
    period_ms: float = 100.0,
    age_ms: float = 50.0,
    gen: int = 1,
) -> list[dict[str, Any]]:
    out = []
    for i in range(1, count + 1):
        cap = 1000.0 + i * period_ms
        car_s = cap + 1.0
        car_e = car_s + 20.0
        st_s = car_e + 1.0
        st_e = st_s + 25.0
        pub = cap + age_ms
        assert pub >= st_e
        out.append({
            "stream_generation": gen,
            "seq": i,
            "source_frame_idx": 1500 + i - 1,
            "capture_mono_ms": cap,
            "car_start_mono_ms": car_s,
            "car_end_mono_ms": car_e,
            "stateful_start_mono_ms": st_s,
            "stateful_end_mono_ms": st_e,
            "publish_mono_ms": pub,
            "e2e_wall_ms": pub - cap,
            "inflight_at_car_start": 1,
            "overlapped_with_prev": False,
        })
    return out


def _valid_frame_rows(
    count: int,
    *,
    clock_domain: str = "offline_replay",
    measured_xy: tuple[float, float] = (1200.0, 600.0),
) -> list[dict[str, Any]]:
    rows = []
    for i in range(1, count + 1):
        rows.append({
            "frame_idx": i,
            "source_frame_idx": 1500 + i - 1,
            "start_frame": 1500,
            "clock_domain": clock_domain,
            "car_ms": 20.0,
            "armor_ms": 20.0,
            "post_ms": 5.0,
            "total_ms": 45.0,
            "targets": {
                "R1": {
                    "state": "measured",
                    "valid": True,
                    "track_id": 1,
                    "position_cm": [measured_xy[0], measured_xy[1]],
                }
            },
        })
    return rows


# ---------------------------------------------------------------------------
# 1. Existing guards (verify they pass before and after refactor)
# ---------------------------------------------------------------------------

def test_existing_guard_verified_device_rejects_fallback_to_cpu():
    manifest_ok = {
        "resolved_car_device": "GPU",
        "car_compile_report": {"compiled_ok": True, "execution_devices": "GPU.0"},
    }
    manifest_fb = {
        "resolved_car_device": "CPU",
        "car_compile_report": {"compiled_ok": True, "execution_devices": "CPU"},
    }
    manifest_mixed = {
        "resolved_car_device": "GPU",
        "car_compile_report": {"compiled_ok": True, "execution_devices": "GPU,CPU"},
    }
    assert bench._verified_device(manifest_ok, "car", "GPU") is True
    assert not bench._verified_device(manifest_fb, "car", "GPU")
    assert not bench._verified_device(manifest_mixed, "car", "GPU")


def test_existing_guard_compare_rejects_no_measured_and_parity_fail(tmp_path: Path):
    ref_p = tmp_path / "ref.jsonl"
    hold_p = tmp_path / "hold.jsonl"
    diff_p = tmp_path / "diff.jsonl"
    _write_frames(ref_p, _valid_frame_rows(3, measured_xy=(1200.0, 600.0)))
    hold_rows = _valid_frame_rows(3)
    for r in hold_rows:
        r["targets"]["R1"]["state"] = "occlusion_hold"
    _write_frames(hold_p, hold_rows)
    _write_frames(diff_p, _valid_frame_rows(3, measured_xy=(1205.0, 600.0)))

    rep_hold = bench._compare(hold_p, hold_p)
    assert rep_hold["ok"] is False
    assert rep_hold["status"] == "NO_MEASURED_SAMPLES"

    rep_diff = bench._compare(ref_p, diff_p)
    assert rep_diff["ok"] is False
    assert rep_diff["status"] == "PARITY_FAIL"


def test_existing_guard_record_overlay_excluded():
    ser = _make_row("cpu_cpu_serial_p16", schedule="serial", p95=50.0, wall_fps=10.0)
    rec = _make_row("cpu_cpu_rec", schedule="serial", p95=10.0, wall_fps=20.0, record_overlay=True)
    assert bench.choose_best([rec, ser]) is ser
    assert bench.choose_best([rec]) is None


# ---------------------------------------------------------------------------
# 2. Fail-first tests against old tools/nuc_benchmark.py choose_best & summary
# ---------------------------------------------------------------------------

def test_reject_pipeline_1pct_faster_with_halved_throughput():
    ser = _make_row("cpu_cpu_serial_p16", schedule="serial", p95=50.0, wall_fps=10.0, steady_fps=10.0)
    pip = _make_row("cpu_cpu_pipeline_p16", schedule="pipeline", p95=49.5, wall_fps=5.0, steady_fps=5.0)
    chosen = bench.choose_best([ser, pip])
    assert chosen is ser, "pipeline with 1% lower P95 and 50% throughput drop must NOT beat serial"


def test_reject_unpaired_pipeline_missing_same_device_serial():
    cpu_ser = _make_row("cpu_cpu_serial_p16", car_device="CPU", armor_device="CPU", schedule="serial", p95=80.0)
    gpu_pip = _make_row("gpu_npu_pipeline_strict", car_device="GPU", armor_device="NPU",
                        schedule="pipeline", strict_device=True, p95=30.0, wall_fps=20.0, steady_fps=20.0)
    # Without a matching GPU+NPU serial baseline, pipeline cannot be chosen.
    assert bench.choose_best([cpu_ser, gpu_pip]) is cpu_ser
    assert bench.choose_best([gpu_pip]) is None


def test_reject_clamped_pool_and_device_fallback_and_record_raw():
    ser = _make_row("cpu_cpu_serial_p16", schedule="serial", p95=60.0)
    clamped = _make_row("clamped", schedule="serial", pool_size=16, requested_pool_size=16,
                        effective_pool_size=4, pool_clamped=True, p95=20.0)
    fb = _make_row("fb", car_device="GPU", armor_device="CPU", schedule="serial",
                   device_fallback=True, p95=20.0)
    rec_raw = _make_row("rec_raw", schedule="serial", record_raw=True, p95=20.0)
    assert bench.choose_best([clamped, fb, rec_raw, ser]) is ser
    assert bench.choose_best([clamped, fb, rec_raw]) is None


def test_reject_nan_inf_and_nonpositive_metrics():
    ser = _make_row("cpu_cpu_serial_p16", schedule="serial", p95=50.0, wall_fps=10.0, steady_fps=10.0)
    for bad_fields in (
        {"p95": float("nan")},
        {"p95": float("inf")},
        {"p95": 0.0},
        {"p95": -10.0},
        {"p99": float("nan")},
        {"wall_fps": float("nan")},
        {"steady_fps": float("inf")},
        {"steady_fps": 0.0},
    ):
        bad = _make_row("bad", schedule="serial", **bad_fields)
        assert bench.choose_best([bad, ser]) is ser, f"should reject bad={bad_fields}"
        assert bench.choose_best([bad]) is None, f"should return None for bad={bad_fields}"


def test_reject_tie_or_subthreshold_pipeline_keeps_serial():
    ser = _make_row("cpu_cpu_serial_p16", schedule="serial", p95=50.0, wall_fps=10.0, steady_fps=10.0)
    tie = _make_row("cpu_cpu_pipeline_p16", schedule="pipeline", p95=50.0, wall_fps=12.0, steady_fps=12.0)
    small = _make_row("cpu_cpu_pipeline_p16", schedule="pipeline", p95=47.5, wall_fps=12.0, steady_fps=12.0)  # 5%
    assert bench.choose_best([ser, tie]) is ser
    assert bench.choose_best([ser, small]) is ser


def test_cases_have_serial_counterparts_for_every_pipeline():
    layouts = {(car, armor, sched, pool, rec, strict)
               for _, car, armor, sched, pool, rec, strict in bench.CASES}
    for name, car, armor, sched, pool, rec, strict in bench.CASES:
        if sched == "pipeline" and not rec:
            assert (car, armor, "serial", pool, rec, strict) in layouts, (
                f"pipeline case {name} missing matched serial counterpart"
            )


def test_summarize_frames_detects_out_of_order_dup_missing_and_sim_clock(tmp_path: Path):
    # (a) Out-of-order seq: (1, 1), (1, 3), (1, 2)
    f_ok = tmp_path / "frames.jsonl"
    tl_ooo = tmp_path / "tl_ooo.jsonl"
    _write_frames(f_ok, _valid_frame_rows(3))
    entries = _valid_timeline_entries(3)
    entries[1], entries[2] = entries[2], entries[1]
    _write_timeline(tl_ooo, entries)
    s_ooo = bench._summarize_frames(f_ok, tl_ooo, warmup_frames=1, expected_total_frames=3)
    assert s_ooo["timeline_valid"] is False

    # (b) Duplicate seq
    tl_dup = tmp_path / "tl_dup.jsonl"
    entries_dup = _valid_timeline_entries(3)
    entries_dup[2]["seq"] = entries_dup[1]["seq"]
    _write_timeline(tl_dup, entries_dup)
    s_dup = bench._summarize_frames(f_ok, tl_dup, warmup_frames=1, expected_total_frames=3)
    assert s_dup["timeline_valid"] is False

    # (c) Missing timeline event (2 instead of 3)
    tl_miss = tmp_path / "tl_miss.jsonl"
    _write_timeline(tl_miss, _valid_timeline_entries(2))
    s_miss = bench._summarize_frames(f_ok, tl_miss, warmup_frames=1, expected_total_frames=3)
    assert s_miss["timeline_valid"] is False

    # (d) Mixed sim_ros_clock in offline benchmark frames
    f_sim = tmp_path / "frames_sim.jsonl"
    tl_ok = tmp_path / "tl_ok.jsonl"
    _write_frames(f_sim, _valid_frame_rows(3, clock_domain="sim_ros_clock"))
    _write_timeline(tl_ok, _valid_timeline_entries(3))
    s_sim = bench._summarize_frames(f_sim, tl_ok, warmup_frames=1, expected_total_frames=3)
    assert s_sim["clock_domain_ok"] is False

    # (e) Clean valid summary separates steady FPS and P50/P95/P99
    s_ok = bench._summarize_frames(f_ok, tl_ok, warmup_frames=1, expected_total_frames=3)
    assert s_ok["timeline_valid"] is True
    assert s_ok["clock_domain_ok"] is True
    assert s_ok["e2e_wall_ms_p50"] == 50.0
    assert s_ok["e2e_wall_ms_p95"] == 50.0
    assert s_ok["e2e_wall_ms_p99"] == 50.0
    assert s_ok["steady_fps"] == pytest.approx(10.0, rel=1e-3)
    assert s_ok["measured_slots"] == 3


# ---------------------------------------------------------------------------
# 3. Paired evaluation, thresholds, boundaries, two-stage separation & stale files
# ---------------------------------------------------------------------------

def _pair(
    rep: int,
    layout: str,
    s_p95: float,
    s_p99: float,
    s_fps: float,
    p_p95: float,
    p_p99: float,
    p_fps: float,
    *,
    valid: bool = True,
    parity_ok: bool = True,
    pool_size: int = 16,
    order: str | None = None,
) -> dict[str, Any]:
    car_d, armor_d = layout.split("+")
    ord_str = order or ("AB" if rep % 2 == 0 else "BA")
    return {
        "repeat": rep,
        "order": ord_str,
        "serial": _make_row(
            f"r{rep}_{car_d}_{armor_d}_serial",
            car_device=car_d, armor_device=armor_d, schedule="serial",
            pool_size=pool_size, p95=s_p95, p99=s_p99, steady_fps=s_fps, wall_fps=s_fps,
            validated=valid, parity_ok=parity_ok, status="ok" if (valid and parity_ok) else "rejected",
        ),
        "pipeline": _make_row(
            f"r{rep}_{car_d}_{armor_d}_pipeline",
            car_device=car_d, armor_device=armor_d, schedule="pipeline",
            pool_size=pool_size, p95=p_p95, p99=p_p99, steady_fps=p_fps, wall_fps=p_fps,
            validated=valid, parity_ok=parity_ok, status="ok" if (valid and parity_ok) else "rejected",
        ),
    }


def test_paired_vetoes_when_mean_faster_but_one_repeat_regresses_over_10pct():
    pairs = [
        _pair(0, "CPU+CPU", 100.0, 110.0, 10.0, 60.0, 70.0, 11.0),
        _pair(1, "CPU+CPU", 100.0, 110.0, 10.0, 65.0, 75.0, 11.0),
        _pair(2, "CPU+CPU", 100.0, 110.0, 10.0, 115.0, 125.0, 11.0),  # +15% P95 & +13.6% P99 regress
    ]
    res = bench.evaluate_paired_selection(
        {"CPU+CPU": pairs}, baseline_layout="CPU+CPU", thresholds=bench.SelectionThresholds()
    )
    assert res["selected_schedule"] == "serial"
    assert res["selected_layout"] == "CPU+CPU"
    assert any("regress" in r for r in res["rejection_reasons"]["CPU+CPU_pipeline"])


def test_paired_vetoes_on_single_repeat_p99_regression_even_when_p95_wins():
    pairs = [
        _pair(0, "CPU+CPU", 100.0, 100.0, 10.0, 80.0, 85.0, 10.5),
        _pair(1, "CPU+CPU", 100.0, 100.0, 10.0, 80.0, 85.0, 10.5),
        _pair(2, "CPU+CPU", 100.0, 100.0, 10.0, 80.0, 112.0, 10.5),  # P99 +12% regress
    ]
    res = bench.evaluate_paired_selection(
        {"CPU+CPU": pairs}, baseline_layout="CPU+CPU", thresholds=bench.SelectionThresholds()
    )
    assert res["selected_schedule"] == "serial"


def test_paired_qualified_winner_and_exact_boundaries():
    th = bench.SelectionThresholds(
        min_repeats=3, min_measure_frames=150,
        min_p95_improve_pct=10.0, max_fps_drop_pct=5.0, max_single_repeat_regress_pct=10.0,
    )
    # Exact pass boundary: P95 improves 10.0%, FPS drops 5.0%, P99 regresses 10.0%.
    win = [
        _pair(0, "CPU+CPU", 100.0, 100.0, 10.0, 90.0, 110.0, 9.5),
        _pair(1, "CPU+CPU", 100.0, 100.0, 10.0, 90.0, 100.0, 9.5),
        _pair(2, "CPU+CPU", 100.0, 100.0, 10.0, 90.0, 100.0, 9.5),
    ]
    r_win = bench.evaluate_paired_selection({"CPU+CPU": win}, baseline_layout="CPU+CPU", thresholds=th)
    assert r_win["selected_schedule"] == "pipeline"
    assert r_win["auto_apply"] is False

    # Just below P95 improvement (9.99%) -> serial
    p95_fail = [
        _pair(0, "CPU+CPU", 100.0, 100.0, 10.0, 90.01, 100.0, 10.0),
        _pair(1, "CPU+CPU", 100.0, 100.0, 10.0, 90.01, 100.0, 10.0),
        _pair(2, "CPU+CPU", 100.0, 100.0, 10.0, 90.01, 100.0, 10.0),
    ]
    assert bench.evaluate_paired_selection({"CPU+CPU": p95_fail}, thresholds=th)["selected_schedule"] == "serial"

    # Just over FPS drop (5.01%) -> serial
    fps_fail = [
        _pair(0, "CPU+CPU", 100.0, 100.0, 10.0, 80.0, 90.0, 9.499),
        _pair(1, "CPU+CPU", 100.0, 100.0, 10.0, 80.0, 90.0, 9.499),
        _pair(2, "CPU+CPU", 100.0, 100.0, 10.0, 80.0, 90.0, 9.499),
    ]
    assert bench.evaluate_paired_selection({"CPU+CPU": fps_fail}, thresholds=th)["selected_schedule"] == "serial"

    # Just over single-repeat P99 regress (10.01%) -> serial
    reg_fail = [
        _pair(0, "CPU+CPU", 100.0, 100.0, 10.0, 80.0, 110.01, 10.0),
        _pair(1, "CPU+CPU", 100.0, 100.0, 10.0, 80.0, 90.0, 10.0),
        _pair(2, "CPU+CPU", 100.0, 100.0, 10.0, 80.0, 90.0, 10.0),
    ]
    assert bench.evaluate_paired_selection({"CPU+CPU": reg_fail}, thresholds=th)["selected_schedule"] == "serial"


def test_paired_near_zero_denominator_insufficient_repeats_and_invalid_thresholds():
    # Zero / near-zero denominator must be rejected safely (no ZeroDivisionError).
    zero_pairs = [
        _pair(0, "CPU+CPU", 0.0, 100.0, 10.0, 0.0, 80.0, 10.0),
        _pair(1, "CPU+CPU", 1e-12, 100.0, 10.0, 0.0, 80.0, 10.0),
        _pair(2, "CPU+CPU", 100.0, 100.0, 0.0, 80.0, 80.0, 10.0),
    ]
    res = bench.evaluate_paired_selection({"CPU+CPU": zero_pairs})
    assert res["selected_schedule"] == "serial"
    assert res["status"] == "no_valid_baseline"

    # Insufficient repeats (< 3)
    two_pairs = [
        _pair(0, "CPU+CPU", 100.0, 110.0, 10.0, 70.0, 80.0, 12.0),
        _pair(1, "CPU+CPU", 100.0, 110.0, 10.0, 70.0, 80.0, 12.0),
    ]
    res2 = bench.evaluate_paired_selection({"CPU+CPU": two_pairs})
    assert res2["selected_schedule"] == "serial"
    assert res2["status"] == "insufficient_samples"

    # Invalid threshold configs
    for kw in (
        {"min_p95_improve_pct": -1.0},
        {"min_p95_improve_pct": float("nan")},
        {"min_p95_improve_pct": 100.0},
        {"max_fps_drop_pct": -0.1},
        {"max_fps_drop_pct": 100.0},
        {"max_single_repeat_regress_pct": float("inf")},
        {"min_repeats": 0},
        {"min_measure_frames": 0},
    ):
        with pytest.raises(ValueError):
            bench.SelectionThresholds(**kw).validate()


def test_paired_two_stage_layout_vs_schedule_and_unverified_deploy_baseline():
    # Synthetic GPU+NPU report strictly for unit testing two-stage decision logic.
    cpu_pairs = [
        _pair(r, "CPU+CPU", 100.0, 110.0, 10.0, 120.0, 130.0, 9.0) for r in range(3)
    ]
    # GPU+NPU serial beats CPU+CPU serial decisively, while GPU+NPU pipeline does NOT beat GPU+NPU serial.
    gn_pairs = [
        _pair(r, "GPU+NPU", 40.0, 45.0, 22.0, 39.0, 46.0, 21.0) for r in range(3)
    ]
    res = bench.evaluate_paired_selection(
        {"CPU+CPU": cpu_pairs, "GPU+NPU": gn_pairs},
        baseline_layout="CPU+CPU",
        deploy_layout="GPU+NPU",
    )
    assert res["selected_layout"] == "GPU+NPU"
    assert res["selected_schedule"] == "serial"
    assert res["deployment_baseline_verified"] is True
    assert res["auto_apply"] is False

    # When deployment baseline (GPU+NPU) is absent/unverified, report only without overwriting.
    res_unv = bench.evaluate_paired_selection(
        {"CPU+CPU": cpu_pairs},
        baseline_layout="CPU+CPU",
        deploy_layout="GPU+NPU",
    )
    assert res_unv["deployment_baseline_verified"] is False
    assert res_unv["recommend_overwrite_deploy"] is False


def test_alternating_ab_ba_order_schedule():
    assert bench.repeat_execution_order(0) == ("serial", "pipeline")
    assert bench.repeat_execution_order(1) == ("pipeline", "serial")
    assert bench.repeat_execution_order(2) == ("serial", "pipeline")


def test_recommendation_loader_rejects_screen_only_and_stale_files(tmp_path: Path):
    screen_file = tmp_path / "screen_candidate.yaml"
    screen_file.write_text(
        yaml.safe_dump({
            "schema": "rm27.openvino_recommendation.v1",
            "recommendation_kind": "screen_only",
            "auto_apply": False,
            "inference": {"schedule_mode": "pipeline"},
        }),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="screen_only"):
        bench.load_recommendation_overlay(screen_file)

    missing_prov = tmp_path / "old_recommended_overlay.yaml"
    missing_prov.write_text(yaml.safe_dump({"inference": {"schedule_mode": "pipeline"}}), encoding="utf-8")
    with pytest.raises(ValueError):
        bench.load_recommendation_overlay(missing_prov)

    formal_file = tmp_path / "recommended_overlay.yaml"
    formal_file.write_text(
        yaml.safe_dump({
            "schema": "rm27.openvino_recommendation.v1",
            "recommendation_kind": "paired_validated",
            "auto_apply": False,
            "provenance": {"git_commit": "abc1234", "video_sha256": "deadbeef"},
            "inference": {
                "schedule_mode": "serial",
                "car_openvino_device": "CPU",
                "armor_openvino_device": "CPU",
                "armor_pool_size": 16,
            },
        }),
        encoding="utf-8",
    )
    loaded = bench.load_recommendation_overlay(formal_file)
    assert loaded["recommendation_kind"] == "paired_validated"
    assert loaded["auto_apply"] is False


def test_run_benchmark_cleans_stale_recommendation_on_failure(tmp_path: Path):
    out_dir = tmp_path / "bench_out"
    out_dir.mkdir()
    stale = out_dir / "recommended_overlay.yaml"
    stale.write_text("stale: true\n", encoding="utf-8")
    fake_bin = tmp_path / "fake_missing_cpp"
    fake_bin.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
    fake_bin.chmod(0o755)
    with pytest.raises((FileNotFoundError, RuntimeError)):
        bench.run_benchmark(
            out_dir=out_dir,
            frames=10,
            start_frame=1500,
            cpp_bin=fake_bin,
            video=tmp_path / "nonexistent.mp4",
        )
    assert not stale.exists(), "stale recommended_overlay.yaml must be removed even on error"


# ---------------------------------------------------------------------------
# 4. Optional real C++ binary end-to-end checks (strict device + stop/restart)
# ---------------------------------------------------------------------------

def _resolve_cpp_bin() -> Path | None:
    env_bin = os.environ.get("RM27_RADAR_CPP_BIN")
    if env_bin and Path(env_bin).is_file() and os.access(env_bin, os.X_OK):
        return Path(env_bin)
    cand = ROOT / "cpp" / "build" / "radar_vision_cpp"
    if cand.is_file() and os.access(cand, os.X_OK):
        return cand
    return None


def test_cpp_strict_unavailable_device_and_clean_serial_restart(tmp_path: Path):
    cpp_bin = _resolve_cpp_bin()
    video = ROOT / "raw" / "ultra2025_radar_data" / "ultra2025_match.mp4"
    if cpp_bin is None or not video.is_file():
        pytest.skip("cpp binary or Ultra video unavailable")

    import launch_policy

    base_cfg = yaml.safe_load((ROOT / "configs" / "offline_video_template.yaml").read_text(encoding="utf-8"))
    base_cfg["global"].update(
        camera_mode="test", use_serial=False,
        test={"video_path": str(video), "start_frame": 1500, "loop": False},
    )
    base_cfg["inference"]["openvino_cache_dir"] = str(tmp_path / "ov_cache")
    eff_cfg = launch_policy.write_effective_config(
        launch_policy.video_profile(base_cfg, ROOT), tmp_path / "eff.yaml", project_root=ROOT
    )

    # Probe available devices so we only test strict failure for a truly absent device.
    probe = json.loads(subprocess.check_output(
        [str(cpp_bin), "--probe-devices", "--config", str(eff_cfg)], text=True
    ))
    avail = {d.split(".")[0] for d in probe.get("available_devices") or []}
    if "NPU" not in avail:
        bad = subprocess.run(
            [str(cpp_bin), "--config", str(eff_cfg), "--headless", "--frames", "2",
             "--car-device", "NPU", "--armor-device", "CPU", "--strict-device"],
            cwd=ROOT, capture_output=True, text=True, timeout=60,
        )
        assert bad.returncode != 0
        assert "device_unavailable" in (bad.stderr + bad.stdout)

    # Cold-start serial -> pipeline run (stopped cleanly) -> fresh serial restart must match cold-start serial.
    d_cold = tmp_path / "cold_serial.jsonl"
    d_pipe = tmp_path / "pipe.jsonl"
    d_restart = tmp_path / "restart_serial.jsonl"
    for sched, out_j, n_frames in (("serial", d_cold, 12), ("pipeline", d_pipe, 12), ("serial", d_restart, 12)):
        cp = subprocess.run(
            [str(cpp_bin), "--config", str(eff_cfg), "--headless", "--frames", str(n_frames),
             "--start-frame", "1500", "--schedule", sched, "--car-device", "CPU", "--armor-device", "CPU",
             "--armor-pool-size", "16", "--offline-deterministic", "--diag-jsonl", str(out_j)],
            cwd=ROOT, capture_output=True, text=True, timeout=120,
        )
        assert cp.returncode == 0, cp.stderr[-400:]

    cmp_proc = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "compare_replay_outputs.py"),
         str(d_cold), str(d_restart), "--require-measured", "--json"],
        cwd=ROOT, capture_output=True, text=True,
    )
    rep = json.loads(cmp_proc.stdout)
    assert cmp_proc.returncode == 0 and rep["ok"] is True and rep["diffs"] == []
    assert rep["measured_slots_a"] > 0


@pytest.mark.parametrize("problem", [
    "different_pool", "missing_p99", "invalid_fourth", "duplicate_repeat", "different_device",
    "missing_steady_fps", "strict_mismatch", "missing_effective_pool",
])
def test_reject_incomplete_or_mismatched_rounds(problem):
    pairs = [_pair(i, "CPU+CPU", 100, 105, 10, 75, 80, 12) for i in range(3)]
    candidate = pairs[1]["pipeline"]
    if problem == "different_pool":
        candidate.update(pool_size=4, requested_pool_size=4, effective_pool_size=4)
    elif problem == "missing_p99":
        candidate["e2e_wall_ms_p99"] = None
    elif problem == "invalid_fourth":
        pairs.append(_pair(3, "CPU+CPU", 100, 105, 10, 75, 80, 12, valid=False))
    elif problem == "duplicate_repeat":
        pairs[2] = pairs[0]
    elif problem == "different_device":
        candidate["car_device"] = "GPU"
    elif problem == "missing_steady_fps":
        candidate.pop("steady_fps")
    elif problem == "strict_mismatch":
        candidate["strict_device"] = True
    elif problem == "missing_effective_pool":
        candidate.pop("effective_pool_size")
    result = bench.evaluate_paired_selection({"CPU+CPU": pairs})
    if problem in ("invalid_fourth", "duplicate_repeat"):
        assert result["status"] != "validated"
    else:
        assert result["selected_schedule"] == "serial"


@pytest.mark.parametrize("problem", ["source_shift", "seq_gap", "clock_reversal", "warmup_only"])
def test_frame_alignment_after_warmup(tmp_path, problem):
    frames = _valid_frame_rows(4)
    timeline = _valid_timeline_entries(4)
    for n, frame in enumerate(frames):
        frame.update(stream_generation=1, seq=n + 1)
    if problem == "source_shift":
        for r in timeline:
            r["source_frame_idx"] += 1
    elif problem == "seq_gap":
        timeline[-1]["seq"] += 1
    elif problem == "clock_reversal":
        for field in timeline[2]:
            if field.endswith("_mono_ms"):
                timeline[2][field] -= 160
    elif problem == "warmup_only":
        for r in frames[1:]:
            r["targets"] = {}
    fp, tp = tmp_path / "frames.jsonl", tmp_path / "timeline.jsonl"
    _write_frames(fp, frames)
    _write_timeline(tp, timeline)
    result = bench._summarize_frames(fp, tp, warmup_frames=1, expected_total_frames=4)
    if problem == "warmup_only":
        assert result.get("steady_measured_slots", result["measured_slots"]) == 0
    else:
        assert not result["timeline_valid"]


@pytest.mark.parametrize("schedule,pool,effective,optimal,ok", [
    ("serial", 0, 8, 8, True), ("serial", 0, 16, 8, False),
    ("serial", 16, 16, 8, True), ("serial", 8, 16, 8, False),
    ("pipeline", 16, 16, 16, False), ("serial", 0, 16, None, False),
])
def test_deployment_requires_matching_schedule_and_pool(schedule, pool, effective, optimal, ok):
    cfg = dict(schedule_mode=schedule, armor_pool_size=pool)
    rounds = [dict(serial=dict(effective_pool_size=effective, optimal_requests=optimal))]
    assert bench._deployment_conditions_match(cfg, rounds) is ok


def test_explicit_missing_deployment_config_is_rejected(tmp_path):
    with pytest.raises(FileNotFoundError):
        bench._parse_deploy_layout(tmp_path / "missing.yaml")
