"""Fail-first regression tests for Phase A review edge cases in sim_eval."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sim" / "scripts"))

import sim_eval  # noqa: E402


def _make_payload(
    *,
    source_time: object = 100.0,
    side: str = "blue",
    robots: dict | None = None,
) -> str:
    if robots is None:
        robots = {
            target: {
                "valid": True,
                "state": "measured",
                "x_cm": 500.0 + idx * 100.0,
                "y_cm": 600.0,
            }
            for idx, target in enumerate(sim_eval.TARGET_ORDER)
        }
    return json.dumps(
        {
            "schema": sim_eval.SCHEMA_V1,
            "side": side,
            "source_time": source_time,
            "robots": robots,
        }
    )


def test_inflight_complete_checks_deadline_without_expire_timeouts() -> None:
    """Late complete(now=...) must be rejected if it already exceeded timeout_s."""
    tracker = sim_eval.InFlightRequestTracker(timeout_s=1.0)
    gen1 = tracker.issue("rm_robot_r1", now=0.0)
    assert gen1 == 1

    # No explicit expire_timeouts() call before complete() arrives at now=1.5 (>1.0s).
    accepted = tracker.complete(
        "rm_robot_r1",
        gen1,
        success=True,
        now=1.5,
    )
    assert accepted is False
    assert tracker.in_flight("rm_robot_r1") is False
    assert tracker.timeout_count == 1
    assert tracker.late_response_count == 1
    assert tracker.fault_summary() is not None

    # A fresh in-time round should still succeed.
    gen2 = tracker.issue("rm_robot_r1", now=2.0)
    assert gen2 == 2
    assert tracker.complete("rm_robot_r1", gen2, success=True, now=2.4) is True


def test_gt_ttl_gap_resets_freeze_stability_to_unstable() -> None:
    """Crossing gt_ttl_s must reset freeze stability counter instead of inheriting stale stability."""
    gt = sim_eval.GroundTruthTracker(
        gt_ttl_s=2.0,
        freeze_stable_tol_cm=1.0,
        freeze_stable_reads=2,
    )
    assert gt.record_readback(
        "rm_robot_r1",
        success=True,
        x_m=-5.0,
        y_m=0.0,
        z_m=0.0,
        stamp_sec=1.0,
        received_at=1.0,
    )
    assert gt.record_readback(
        "rm_robot_r1",
        success=True,
        x_m=-5.0,
        y_m=0.0,
        z_m=0.0,
        stamp_sec=1.5,
        received_at=1.5,
    )
    snap1 = gt.snapshot(now=1.6, mode="freeze")
    assert snap1["R1"].status == "ok"

    # Wait past gt_ttl_s (2.0s): only 1 readback arrives after the gap.
    assert gt.record_readback(
        "rm_robot_r1",
        success=True,
        x_m=-5.0,
        y_m=0.0,
        z_m=0.0,
        stamp_sec=5.0,
        received_at=5.0,
    )
    snap2 = gt.snapshot(now=5.1, mode="freeze")
    assert snap2["R1"].status == "unstable_gt"

    # Second readback within TTL restores stable valid freeze GT.
    assert gt.record_readback(
        "rm_robot_r1",
        success=True,
        x_m=-5.0,
        y_m=0.0,
        z_m=0.0,
        stamp_sec=5.2,
        received_at=5.2,
    )
    snap3 = gt.snapshot(now=5.3, mode="freeze")
    assert snap3["R1"].status == "ok"


def test_gt_rejects_non_monotonic_stamp() -> None:
    """Out-of-order or duplicate simulation stamp_sec must be rejected."""
    gt = sim_eval.GroundTruthTracker(
        gt_ttl_s=2.0,
        freeze_stable_tol_cm=1.0,
        freeze_stable_reads=2,
    )
    assert gt.record_readback(
        "rm_robot_r1",
        success=True,
        x_m=-5.0,
        y_m=0.0,
        z_m=0.0,
        stamp_sec=10.0,
        received_at=1.0,
    )
    # Same or older stamp_sec must not advance GT or freeze stability.
    assert (
        gt.record_readback(
            "rm_robot_r1",
            success=True,
            x_m=-5.0,
            y_m=0.0,
            z_m=0.0,
            stamp_sec=10.0,
            received_at=1.2,
        )
        is False
    )
    assert (
        gt.record_readback(
            "rm_robot_r1",
            success=True,
            x_m=-5.0,
            y_m=0.0,
            z_m=0.0,
            stamp_sec=9.5,
            received_at=1.4,
        )
        is False
    )
    snap = gt.snapshot(now=1.5, mode="freeze")
    assert snap["R1"].status == "unstable_gt"


def test_all_invalid_robots_rejected_preserving_liveness_or_window() -> None:
    """All-invalid telemetry (e.g. robots={}) must be rejected, unlike explicit 6-missing."""
    ev = sim_eval.SimEvaluator(
        sim_eval.EvalConfig(mode="freeze", expected_side="blue", window_size=10, freeze_stable_reads=2)
    )
    for target, x_cm in [("R1", 500.0), ("R3", 600.0), ("R4", 700.0), ("B1", 1900.0), ("B3", 2000.0), ("B4", 2100.0)]:
        model = sim_eval.MODEL_BY_TARGET[target]
        x_m = x_cm / 100.0 - 14.0
        for t in (1.0, 1.05):
            assert ev.record_gt_readback(
                model,
                success=True,
                x_m=x_m,
                y_m=0.0,
                z_m=0.0,
                stamp_sec=t,
                received_at=t,
            )

    valid_res = ev.ingest_telemetry(
        _make_payload(
            source_time=10.0,
            robots={
                t: {"valid": True, "state": "measured", "x_cm": x, "y_cm": 750.0}
                for t, x in [("R1", 500.0), ("R3", 600.0), ("R4", 700.0), ("B1", 1900.0), ("B3", 2000.0), ("B4", 2100.0)]
            },
        ),
        now=1.1,
    )
    assert valid_res.accepted is True
    assert ev.window_coverage() == 1.0
    prev_last_valid = ev.last_valid_telemetry_time
    prev_last_source = ev._last_source_time

    # Empty robots={} has 0 valid entries and 6 invalid_entries -> must reject!
    empty_res = ev.ingest_telemetry(
        _make_payload(source_time=11.0, robots={}),
        now=2.0,
    )
    assert empty_res.accepted is False
    assert ev.last_valid_telemetry_time == prev_last_valid
    assert ev._last_source_time == prev_last_source
    assert len(ev._window) == 1
    assert ev.window_coverage() == 1.0

    # Explicit 6-missing IS valid protocol telemetry (0/6 matched -> coverage 0.5 avg).
    missing_res = ev.ingest_telemetry(
        _make_payload(
            source_time=12.0,
            robots={t: {"valid": False, "state": "missing"} for t in sim_eval.TARGET_ORDER},
        ),
        now=2.2,
    )
    assert missing_res.accepted is True
    assert missing_res.frame is not None
    assert missing_res.frame.measured == 0
    assert missing_res.frame.missing == 6
    assert len(ev._window) == 2


def test_huge_int_does_not_raise_overflow_error() -> None:
    """Oversized Python integers (> float max) must return False, not OverflowError."""
    assert sim_eval.is_finite_number(10**400) is False
    parsed = sim_eval.parse_telemetry_payload(
        {
            "schema": sim_eval.SCHEMA_V1,
            "side": "blue",
            "source_time": 10**400,
            "robots": {t: {"valid": False, "state": "missing"} for t in sim_eval.TARGET_ORDER},
        },
        "blue",
    )
    assert parsed.ok is False
