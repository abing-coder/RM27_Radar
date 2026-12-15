"""Stage B synthetic acceptance tests: timestamp-aligned GT, pending queue, clock pause/rollback, and metrics."""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sim" / "scripts"))

import sim_eval  # noqa: E402


def _make_sim_eval_payload(
    *,
    run_id: str = "run-stageb",
    side: str = "blue",
    sim_epoch: int = 1,
    rx_seq: int = 1,
    proc_seq: int = 1,
    has_image_stamp: bool = True,
    image_stamp_ns: int | None = 1_000_000_000,
    robots: dict | None = None,
) -> str:
    if robots is None:
        robots = {
            t: {"valid": False, "state": "missing"}
            for t in sim_eval.TARGET_ORDER
        }
    return json.dumps(
        {
            "schema": sim_eval.SCHEMA_SIM_EVAL_V1,
            "run_id": run_id,
            "side": side,
            "sim_epoch": sim_epoch,
            "rx_seq": rx_seq,
            "proc_seq": proc_seq,
            "has_image_stamp": has_image_stamp,
            "image_stamp_ns": image_stamp_ns,
            "rx_mono_s": rx_seq * 0.05,
            "proc_done_mono_s": rx_seq * 0.05 + 0.03,
            "infer_ms": 30.0,
            "fps": 20.0,
            "source_time": 1700000000.0 + rx_seq * 0.05,
            "robots": robots,
        }
    )


def test_stage_b_120cm_per_s_200ms_delay_alignment_vs_arrival_mismatch() -> None:
    """At 1.2 m/s with 200ms inference delay, arrival pairing has ~24cm error while stamp pairing is <=1cm."""
    ev = sim_eval.StageBEvaluator(
        sim_eval.StageBConfig(
            mode="patrol",
            expected_side="blue",
            expected_run_id="run-motion",
            motion_mode="continuous",
            max_align_dt_ms=80.0,
            pending_wait_s=0.6,
        )
    )

    speed_mps = 1.2
    x0_m = -4.0

    # Populate 40 Hz GT from t=1.000s to 2.000s in sim time.
    for i in range(41):
        t = 1.0 + i * 0.025
        stamp_ns = 1_000_000_000 + i * 25_000_000
        ev.record_gt_readback(
            "rm_robot_r1",
            success=True,
            x_m=x0_m + speed_mps * t,
            y_m=0.0,
            z_m=0.0,
            stamp_sec=t,
            stamp_ns=stamp_ns,
            received_at=t,
            rtt_s=0.004,
        )
        for model in ("rm_robot_r3", "rm_robot_r4", "rm_robot_b1", "rm_robot_b3", "rm_robot_b4"):
            ev.record_gt_readback(
                model,
                success=True,
                x_m=2.0,
                y_m=1.0,
                z_m=0.0,
                stamp_sec=t,
                stamp_ns=stamp_ns,
                received_at=t,
                rtt_s=0.004,
            )

    arrival_errors_cm = []
    # 10 vision detections captured at t_img, arriving with 200ms pipeline latency.
    for k in range(10):
        t_img = 1.110 + k * 0.050
        img_stamp_ns = int(round(t_img * 1_000_000_000))
        true_x_cm, true_y_cm = sim_eval.world_to_referee_cm(x0_m + speed_mps * t_img, 0.0)
        arrival_gt_x_cm, arrival_gt_y_cm = sim_eval.world_to_referee_cm(
            x0_m + speed_mps * (t_img + 0.200), 0.0
        )
        arrival_errors_cm.append(
            math.hypot(true_x_cm - arrival_gt_x_cm, true_y_cm - arrival_gt_y_cm)
        )

        robots = {t: {"valid": False, "state": "missing"} for t in sim_eval.TARGET_ORDER}
        robots["R1"] = {
            "valid": True,
            "state": "measured",
            "x_cm": true_x_cm,
            "y_cm": true_y_cm,
        }
        res = ev.ingest_eval_frame(
            _make_sim_eval_payload(
                run_id="run-motion",
                rx_seq=k + 1,
                proc_seq=k + 1,
                image_stamp_ns=img_stamp_ns,
                robots=robots,
            ),
            now=t_img + 0.200,
        )
        assert res.accepted is True
        assert len(res.settled) == 1

    # Arrival-time baseline shows ~24.0 cm lag error; timestamp alignment eliminates it.
    assert min(arrival_errors_cm) >= 23.0
    m = ev.summary_metrics()
    assert m["expected_samples"] == 10
    assert m["paired_samples"] == 10
    assert m["pair_rate"] == 1.0
    assert m["mean_cm"] is not None and m["mean_cm"] <= 1.0
    assert m["median_cm"] is not None and m["median_cm"] <= 1.0
    assert m["p95_cm"] is not None and m["p95_cm"] <= 1.0
    assert m["dt_p50_ms"] is not None and m["dt_p50_ms"] <= 15.0
    assert m["dt_p95_ms"] is not None and m["dt_p95_ms"] <= 15.0


def test_stage_b_image_before_gt_queues_pending_and_settles_on_gt_arrival() -> None:
    """When telemetry arrives before future bracketing GT, frame waits in pending_frames and settles cleanly."""
    ev = sim_eval.StageBEvaluator(
        sim_eval.StageBConfig(
            mode="patrol",
            expected_side="blue",
            expected_run_id="run-pend",
            motion_mode="continuous",
            max_align_dt_ms=80.0,
            pending_wait_s=0.6,
        )
    )
    for model in sim_eval.EXPECTED_MODELS:
        ev.record_gt_readback(
            model,
            success=True,
            x_m=0.0,
            y_m=0.0,
            z_m=0.0,
            stamp_sec=2.0,
            stamp_ns=2_000_000_000,
            received_at=2.0,
        )

    r1_x, r1_y = sim_eval.world_to_referee_cm(0.015, 0.0)
    robots = {t: {"valid": False, "state": "missing"} for t in sim_eval.TARGET_ORDER}
    robots["R1"] = {"valid": True, "state": "measured", "x_cm": r1_x, "y_cm": r1_y}

    ingest = ev.ingest_eval_frame(
        _make_sim_eval_payload(
            run_id="run-pend",
            rx_seq=1,
            proc_seq=1,
            image_stamp_ns=2_015_000_000,
            robots=robots,
        ),
        now=2.020,
    )
    assert ingest.accepted is True
    assert ingest.queued is True
    assert ingest.settled == []
    assert len(ev.pending_frames) == 1
    assert ev.settled_count == 0

    # Feed next GT cycle (t=2.030s) across 6 cars; frame settles automatically once all 6 have >= 2.015s GT.
    settled_total = []
    for model in sim_eval.EXPECTED_MODELS:
        x_m = 0.030 if model == "rm_robot_r1" else 0.0
        settled_total.extend(
            ev.record_gt_readback(
                model,
                success=True,
                x_m=x_m,
                y_m=0.0,
                z_m=0.0,
                stamp_sec=2.030,
                stamp_ns=2_030_000_000,
                received_at=2.031,
            )
        )
    assert len(ev.pending_frames) == 0
    assert len(settled_total) == 1
    assert ev.settled_count == 1
    assert settled_total[0].paired_samples == 1
    assert settled_total[0].mean_cm is not None and settled_total[0].mean_cm <= 0.1


def test_stage_b_discrete_jump_rejected_vs_stationary_bracket_accepted() -> None:
    """In discrete mode, >tol jump across bracket rejects with discrete_jump_unproved while stationary pairs."""
    ev = sim_eval.StageBEvaluator(
        sim_eval.StageBConfig(
            mode="patrol",
            expected_side="blue",
            expected_run_id="run-disc",
            motion_mode="discrete",
            freeze_stable_tol_cm=1.0,
            max_align_dt_ms=80.0,
        )
    )
    for t_ns in (1_000_000_000, 1_025_000_000):
        for model in sim_eval.EXPECTED_MODELS:
            # R1 moves 3 cm between brackets; B1 moves 0.2 cm; others stay fixed.
            if model == "rm_robot_r1":
                x_m = 0.0 if t_ns == 1_000_000_000 else 0.03
            elif model == "rm_robot_b1":
                x_m = 1.0 if t_ns == 1_000_000_000 else 1.002
            else:
                x_m = 2.0
            ev.record_gt_readback(
                model,
                success=True,
                x_m=x_m,
                y_m=0.0,
                z_m=0.0,
                stamp_sec=t_ns * 1e-9,
                stamp_ns=t_ns,
                received_at=t_ns * 1e-9,
            )

    r1_x, r1_y = sim_eval.world_to_referee_cm(0.015, 0.0)
    b1_x, b1_y = sim_eval.world_to_referee_cm(1.001, 0.0)
    robots = {t: {"valid": False, "state": "missing"} for t in sim_eval.TARGET_ORDER}
    robots["R1"] = {"valid": True, "state": "measured", "x_cm": r1_x, "y_cm": r1_y}
    robots["B1"] = {"valid": True, "state": "measured", "x_cm": b1_x, "y_cm": b1_y}

    res = ev.ingest_eval_frame(
        _make_sim_eval_payload(
            run_id="run-disc",
            image_stamp_ns=1_012_000_000,
            robots=robots,
        ),
        now=1.05,
    )
    assert len(res.settled) == 1
    frame = res.settled[0]
    assert frame.expected_samples == 2
    assert frame.paired_samples == 1
    assert frame.pair_rate == 0.5
    assert frame.per_robot["R1"].gt_status == "discrete_jump_unproved"
    assert frame.per_robot["R1"].gt_xy is None
    assert frame.per_robot["B1"].gt_status == "ok"
    assert ev.robot_rejects["discrete_jump_unproved"] == 1


def test_stage_b_future_gt_only_and_pending_timeout_no_accuracy() -> None:
    """Future-only GT must be rejected immediately, and pending expiration must not report fake accuracy."""
    ev = sim_eval.StageBEvaluator(
        sim_eval.StageBConfig(
            mode="patrol",
            expected_side="blue",
            expected_run_id="run-nogt",
            motion_mode="continuous",
            pending_wait_s=0.5,
        )
    )
    for model in sim_eval.EXPECTED_MODELS:
        ev.record_gt_readback(
            model,
            success=True,
            x_m=0.0,
            y_m=0.0,
            z_m=0.0,
            stamp_sec=5.0,
            stamp_ns=5_000_000_000,
            received_at=5.0,
        )

    robots = {t: {"valid": False, "state": "missing"} for t in sim_eval.TARGET_ORDER}
    robots["R1"] = {"valid": True, "state": "measured", "x_cm": 1400.0, "y_cm": 750.0}

    # Older frame than earliest GT -> future_gt_only immediately without queueing.
    res_future = ev.ingest_eval_frame(
        _make_sim_eval_payload(
            run_id="run-nogt",
            rx_seq=1,
            proc_seq=1,
            image_stamp_ns=4_900_000_000,
            robots=robots,
        ),
        now=5.05,
    )
    assert len(res_future.settled) == 1
    assert res_future.settled[0].per_robot["R1"].gt_status == "future_gt_only"
    assert ev.robot_rejects["future_gt_only"] >= 1
    assert ev.summary_metrics()["mean_cm"] is None

    # Newer frame than latest GT -> queues, then expires after pending_wait_s without GT arrival.
    res_wait = ev.ingest_eval_frame(
        _make_sim_eval_payload(
            run_id="run-nogt",
            rx_seq=2,
            proc_seq=2,
            image_stamp_ns=5_100_000_000,
            robots=robots,
        ),
        now=5.10,
    )
    assert res_wait.queued is True
    assert len(ev.pending_frames) == 1

    expired = ev.try_settle_pending(now=5.65)
    assert len(expired) == 1
    assert expired[0].status == "pending_expired"
    assert ev.robot_rejects["pending_expired"] >= 1
    assert ev.summary_metrics()["mean_cm"] is None
    assert "mean_cm=null" in ev.format_report(now=5.65)


def test_stage_b_protocol_rejects_and_cross_run_epoch() -> None:
    """Reject wrong run_id, wrong side, epoch mismatch, missing stamp, duplicate/OOO stamps, and {} robots."""
    ev = sim_eval.StageBEvaluator(
        sim_eval.StageBConfig(mode="patrol", expected_side="blue", expected_run_id="run-A")
    )
    for model in sim_eval.EXPECTED_MODELS:
        for t_ns in (1_000_000_000, 1_100_000_000):
            ev.record_gt_readback(
                model,
                success=True,
                x_m=0.0,
                y_m=0.0,
                z_m=0.0,
                stamp_sec=t_ns * 1e-9,
                stamp_ns=t_ns,
                received_at=t_ns * 1e-9,
            )

    cases = [
        ("wrong_run_id", _make_sim_eval_payload(run_id="run-B", image_stamp_ns=1_050_000_000)),
        ("wrong_side", _make_sim_eval_payload(run_id="run-A", side="red", image_stamp_ns=1_050_000_000)),
        ("epoch_mismatch", _make_sim_eval_payload(run_id="run-A", sim_epoch=2, image_stamp_ns=1_050_000_000)),
        ("missing_image_stamp", _make_sim_eval_payload(run_id="run-A", has_image_stamp=False, image_stamp_ns=None)),
        ("all_invalid_robots", _make_sim_eval_payload(run_id="run-A", image_stamp_ns=1_050_000_000, robots={})),
    ]
    for reason, payload in cases:
        res = ev.ingest_eval_frame(payload, now=1.10)
        assert res.accepted is False
        assert res.reason == reason

    # Valid frame establishes last_image_stamp_ns = 1.050s.
    robots_ok = {t: {"valid": False, "state": "missing"} for t in sim_eval.TARGET_ORDER}
    robots_ok["R1"] = {"valid": True, "state": "measured", "x_cm": 1400.0, "y_cm": 750.0}
    ok_res = ev.ingest_eval_frame(
        _make_sim_eval_payload(run_id="run-A", rx_seq=1, proc_seq=1, image_stamp_ns=1_050_000_000, robots=robots_ok),
        now=1.12,
    )
    assert ok_res.accepted is True
    assert ev.settled_count == 1

    # Duplicate and out-of-order stamps must be rejected without settling again.
    dup = ev.ingest_eval_frame(
        _make_sim_eval_payload(run_id="run-A", rx_seq=2, proc_seq=2, image_stamp_ns=1_050_000_000, robots=robots_ok),
        now=1.15,
    )
    ooo = ev.ingest_eval_frame(
        _make_sim_eval_payload(run_id="run-A", rx_seq=3, proc_seq=3, image_stamp_ns=1_040_000_000, robots=robots_ok),
        now=1.16,
    )
    assert dup.reason == "duplicate_stamp"
    assert ooo.reason == "out_of_order_stamp"
    assert ev.settled_count == 1


def test_stage_b_clock_rollback_and_pause_resume(tmp_path: Path) -> None:
    """/clock pause halts patrol phase without advancing; /clock rollback clears GT + pending and bumps epoch."""
    # 1. StageBEvaluator rollback test + JSONL verification.
    jsonl_path = tmp_path / "stageb.jsonl"
    ev = sim_eval.StageBEvaluator(
        sim_eval.StageBConfig(
            mode="patrol",
            expected_side="blue",
            expected_run_id="run-rb",
            motion_mode="continuous",
            jsonl_path=str(jsonl_path),
        )
    )
    for model in sim_eval.EXPECTED_MODELS:
        ev.record_gt_readback(
            model, success=True, x_m=0.0, y_m=0.0, z_m=0.0,
            stamp_sec=10.0, stamp_ns=10_000_000_000, received_at=10.0,
        )
    ev.on_clock_msg(10_000_000_000, mono_now=10.0)
    robots = {t: {"valid": False, "state": "missing"} for t in sim_eval.TARGET_ORDER}
    robots["R1"] = {"valid": True, "state": "measured", "x_cm": 1400.0, "y_cm": 750.0}
    ev.ingest_eval_frame(
        _make_sim_eval_payload(run_id="run-rb", sim_epoch=1, image_stamp_ns=10_100_000_000, robots=robots),
        now=10.1,
    )
    assert len(ev.pending_frames) == 1

    # Pause (same /clock stamp)
    p_upd = ev.on_clock_msg(10_000_000_000, mono_now=10.2)
    assert p_upd.paused is True
    assert ev.clock.is_paused(10.2) is True

    # Rollback to 1.0s (> 500ms backwards)
    rb_upd = ev.on_clock_msg(1_000_000_000, mono_now=10.5)
    assert rb_upd.rollback is True
    assert rb_upd.sim_epoch == 2
    assert ev.current_epoch == 2
    assert len(ev.pending_frames) == 0
    assert ev.dropped_counts["rollback_dropped"] == 1
    assert ev.total_rejected["rollback_dropped"] == 1
    assert ev.rejected["rollback_dropped"] == 0
    assert ev.last_image_stamp_ns is None

    # After rollback, new epoch=2 GT & frame settle cleanly, plus check JSONL + FPS metrics.
    for model in sim_eval.EXPECTED_MODELS:
        for t_ns in (1_000_000_000, 1_050_000_000):
            ev.record_gt_readback(
                model, success=True, x_m=0.0, y_m=0.0, z_m=0.0,
                stamp_sec=t_ns * 1e-9, stamp_ns=t_ns, received_at=10.5 + (t_ns - 1_000_000_000) * 1e-9,
            )
    ev.ingest_eval_frame(
        _make_sim_eval_payload(run_id="run-rb", sim_epoch=2, rx_seq=1, proc_seq=1, image_stamp_ns=1_010_000_000, robots=robots),
        now=10.6,
    )
    ev.ingest_eval_frame(
        _make_sim_eval_payload(run_id="run-rb", sim_epoch=2, rx_seq=3, proc_seq=3, image_stamp_ns=1_030_000_000, robots=robots),
        now=10.7,
    )
    m = ev.summary_metrics()
    assert m["paired_samples"] == 2
    assert m["rx_fps"] is not None and m["rx_fps"] > 0.0
    assert m["proc_fps"] is not None and m["proc_fps"] > 0.0
    assert m["eval_fps"] is not None and m["eval_fps"] > 0.0
    ev.close()

    lines = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 3  # 1 rollback_dropped + 2 settled epoch=2 frames
    assert lines[0]["status"] == "rollback_dropped"
    assert isinstance(lines[1]["image_stamp_ns"], int)
    assert lines[1]["image_stamp_ns"] == 1_010_000_000

    # 2. Verify SimPatrolAndEvalNode pauses patrol elapsed on duplicate /clock and resumes cleanly.
    from tests.test_sim_node_faults import _load_node_module, FakeFuture

    mod, _ = _load_node_module()
    args = argparse.Namespace(
        freeze=False, rate=20.0, side="B", gt_rate=10.0, report_interval=2.0,
        telemetry_timeout=3.0, gt_ttl=2.0, service_timeout=1.0, freeze_stable_tol_cm=1.0,
        freeze_stable_reads=2, window_size=100, telemetry_topic="/rm_radar_algorithm/telemetry",
        eval_topic="/rm_radar_sim/eval_frame", eval_jsonl="", motion_mode="discrete",
        max_align_dt_ms=80.0, pending_wait_s=0.6, run_id="clock-test",
    )
    with patch.object(mod.time, "monotonic", return_value=1.0):
        node = mod.SimPatrolAndEvalNode(args)
    set_client = node.clients["/gazebo/set_entity_state"]
    set_client.next_handler = lambda req: FakeFuture(inline_result=SimpleNamespace(success=True))

    with patch.object(mod.time, "monotonic", return_value=1.00):
        node._on_clock(SimpleNamespace(clock=SimpleNamespace(sec=1, nanosec=0)))
        node._on_patrol_step()
    assert node.sim_elapsed == 0.0

    with patch.object(mod.time, "monotonic", return_value=1.05):
        node._on_clock(SimpleNamespace(clock=SimpleNamespace(sec=1, nanosec=50_000_000)))
        node._on_patrol_step()
    assert abs(node.sim_elapsed - 0.05) < 1e-6

    # Duplicate /clock (sim paused): elapsed must not advance and no writes dispatched.
    writes_before_pause = set_client.requests.__len__()
    with patch.object(mod.time, "monotonic", return_value=1.10):
        node._on_clock(SimpleNamespace(clock=SimpleNamespace(sec=1, nanosec=50_000_000)))
        node._on_patrol_step()
    assert abs(node.sim_elapsed - 0.05) < 1e-6
    assert len(set_client.requests) == writes_before_pause

    # Resume /clock -> elapsed advances normally again.
    with patch.object(mod.time, "monotonic", return_value=1.15):
        node._on_clock(SimpleNamespace(clock=SimpleNamespace(sec=1, nanosec=100_000_000)))
        node._on_patrol_step()
    assert abs(node.sim_elapsed - 0.10) < 1e-6
    assert len(set_client.requests) > writes_before_pause


def test_stage_c_bracket_150ms_prev_1ms_next_rejected_by_80ms_gate() -> None:
    """150ms prev + 1ms next bracket must fail 80ms gate cleanly (no 1ms nearest-neighbor masking)."""
    ev = sim_eval.StageBEvaluator(
        sim_eval.StageBConfig(
            mode="patrol",
            expected_side="blue",
            expected_run_id="run-gap",
            motion_mode="discrete",
            max_align_dt_ms=80.0,
        )
    )
    for stamp_ns, wall in ((1_000_000_000, 1.00), (1_151_000_000, 1.15)):
        for model in sim_eval.EXPECTED_MODELS:
            ev.record_gt_readback(
                model, success=True, x_m=0.0, y_m=0.0, z_m=0.0,
                stamp_sec=stamp_ns * 1e-9, stamp_ns=stamp_ns, received_at=wall,
            )
    robots = {t: {"valid": False, "state": "missing"} for t in sim_eval.TARGET_ORDER}
    robots["R1"] = {"valid": True, "state": "measured", "x_cm": 1400.0, "y_cm": 750.0}
    res = ev.ingest_eval_frame(
        _make_sim_eval_payload(
            run_id="run-gap", rx_seq=1, proc_seq=1, image_stamp_ns=1_150_000_000, robots=robots
        ),
        now=1.16,
    )
    assert len(res.settled) == 1
    frame = res.settled[0]
    r1 = frame.per_robot["R1"]
    assert r1.gt_status == "gt_gap_too_large"
    assert r1.dt_prev_ms == 150.0
    assert r1.dt_next_ms == 1.0
    assert r1.span_ms == 151.0
    assert ev.summary_metrics()["mean_cm"] is None


def test_stage_c_all_missing_with_six_valid_gt() -> None:
    """Six valid GT poses + all-missing telemetry must yield G/N=100%, P/M=null, P/G=0%, mean_cm=null."""
    ev = sim_eval.StageBEvaluator(
        sim_eval.StageBConfig(mode="freeze", expected_side="blue", expected_run_id="run-miss", freeze_stable_reads=2)
    )
    for stamp_ns, wall in ((1_000_000_000, 1.0), (1_050_000_000, 1.05)):
        for model in sim_eval.EXPECTED_MODELS:
            ev.record_gt_readback(
                model, success=True, x_m=0.0, y_m=0.0, z_m=0.0,
                stamp_sec=stamp_ns * 1e-9, stamp_ns=stamp_ns, received_at=wall,
            )
    ev.ingest_eval_frame(
        _make_sim_eval_payload(run_id="run-miss", rx_seq=1, proc_seq=1, image_stamp_ns=1_050_000_000),
        now=1.06,
    )
    m = ev.summary_metrics()["epoch_summary"]
    assert m["frames"] == 1
    assert m["all_missing_frames"] == 1
    assert m["N"] == 6 and m["G"] == 6 and m["M"] == 0 and m["P"] == 0
    assert m["gt_pair_rate"] == 1.0
    assert m["measured_pair_rate"] is None
    assert m["coverage"] == 0.0
    assert m["mean_cm"] is None


def test_stage_c_hand_computed_two_cars_valid_jump_timeout_and_offline_crosscheck(tmp_path: Path) -> None:
    """Hand-computed 2-car scenario (valid + jump + timeout) matches online, offline JSONL, and replay."""
    import docs.review.stage_b_audit as audit_mod

    def _run_once(jsonl_file: Path):
        ev = sim_eval.StageBEvaluator(
            sim_eval.StageBConfig(
                mode="patrol",
                expected_side="blue",
                expected_run_id="run-hand",
                motion_mode="discrete",
                max_align_dt_ms=80.0,
                pending_wait_s=0.5,
                freeze_stable_tol_cm=1.0,
                jsonl_path=str(jsonl_file),
            )
        )
        # Bracket 1 (t=1.00..1.05): both stationary at origin (1400, 750) cm
        for stamp_ns, wall in ((1_000_000_000, 1.00), (1_050_000_000, 1.05)):
            for model in sim_eval.EXPECTED_MODELS:
                ev.record_gt_readback(
                    model, success=True, x_m=0.0, y_m=0.0, z_m=0.0,
                    stamp_sec=stamp_ns * 1e-9, stamp_ns=stamp_ns, received_at=wall,
                )
        # Bracket 2 (t=2.00..2.05): R1 jumps by 5cm (0.0 -> 0.05m), B1 stays stationary at 0.0
        for stamp_ns, wall in ((2_000_000_000, 2.00), (2_050_000_000, 2.05)):
            for model in sim_eval.EXPECTED_MODELS:
                x_m = 0.05 if (stamp_ns == 2_050_000_000 and model == "rm_robot_r1") else 0.0
                ev.record_gt_readback(
                    model, success=True, x_m=x_m, y_m=0.0, z_m=0.0,
                    stamp_sec=stamp_ns * 1e-9, stamp_ns=stamp_ns, received_at=wall,
                )
        # Frame 1 (valid stationary at 1.02s): R1=(1403,754)->err 5.0cm, B1=(1400,762)->err 12.0cm
        r_f1 = {t: {"valid": False, "state": "missing"} for t in sim_eval.TARGET_ORDER}
        r_f1["R1"] = {"valid": True, "state": "measured", "x_cm": 1403.0, "y_cm": 754.0}
        r_f1["B1"] = {"valid": True, "state": "measured", "x_cm": 1400.0, "y_cm": 762.0}
        ev.ingest_eval_frame(
            _make_sim_eval_payload(run_id="run-hand", rx_seq=1, proc_seq=1, image_stamp_ns=1_020_000_000, robots=r_f1),
            now=1.06,
        )
        # Frame 2 (jump at 2.02s): R1 rejected (discrete_jump_unproved), B1=(1406,758)->err 10.0cm
        r_f2 = {t: {"valid": False, "state": "missing"} for t in sim_eval.TARGET_ORDER}
        r_f2["R1"] = {"valid": True, "state": "measured", "x_cm": 1400.0, "y_cm": 750.0}
        r_f2["B1"] = {"valid": True, "state": "measured", "x_cm": 1406.0, "y_cm": 758.0}
        ev.ingest_eval_frame(
            _make_sim_eval_payload(run_id="run-hand", rx_seq=2, proc_seq=2, image_stamp_ns=2_020_000_000, robots=r_f2),
            now=2.06,
        )
        # Frame 3 (pending timeout at 2.07s arriving at 3.00s, no GT >= 2.07s before deadline 3.50s)
        ev.ingest_eval_frame(
            _make_sim_eval_payload(run_id="run-hand", rx_seq=3, proc_seq=3, image_stamp_ns=2_070_000_000, robots=r_f2),
            now=3.00,
        )
        ev.record_gt_readback(
            "rm_robot_r1", success=True, x_m=0.0, y_m=0.0, z_m=0.0,
            stamp_sec=2.10, stamp_ns=2_100_000_000, received_at=4.00,
        )
        ev.try_settle_pending(now=4.00)
        summary = ev.summary_metrics()["epoch_summary"]
        ev.close(now=4.00)
        return summary

    j1, j2 = tmp_path / "run1.jsonl", tmp_path / "run2.jsonl"
    online1 = _run_once(j1)
    online2 = _run_once(j2)
    assert online1 == online2

    # Hand-computed: 3 frames -> N=18. F1 has 6 ok, F2 has 5 ok (R1 jump), F3 has 0 ok (expired) -> G=11.
    # Measured M = 2 + 2 + 2 = 6; Paired P = 2 + 1 + 0 = 3; Errors = [5.0, 12.0, 10.0] -> mean=9.0, med=10.0, max=12.0.
    assert online1["frames"] == 3 and online1["N"] == 18 and online1["G"] == 11 and online1["M"] == 6 and online1["P"] == 3
    assert abs(online1["mean_cm"] - 9.0) < 1e-6
    assert abs(online1["median_cm"] - 10.0) < 1e-6
    assert abs(online1["max_cm"] - 12.0) < 1e-6

    offline = sim_eval.recompute_jsonl_summary(j1, epoch=1)
    assert offline["N"] == online1["N"] and offline["G"] == online1["G"] and offline["M"] == online1["M"] and offline["P"] == online1["P"]
    assert abs(offline["mean_cm"] - online1["mean_cm"]) < 1e-6
    assert abs(offline["p95_cm"] - online1["p95_cm"]) < 1e-6
    assert offline["measured_rejects"] == online1["measured_rejects"]

    audit = audit_mod.audit(j1)
    assert audit["frames"] == 3
    assert abs(audit["error_cm"]["mean"] - 9.0) < 1e-6
    assert abs(audit["error_cm"]["p95"] - online1["p95_cm"]) < 1e-6


def test_stage_c_long_replay_over_100_frames_window_epoch_cumulative() -> None:
    """Replay >100 frames verifying window_size truncation vs full epoch_summary and cumulative across rollback."""
    ev = sim_eval.StageBEvaluator(
        sim_eval.StageBConfig(
            mode="patrol", expected_side="blue", expected_run_id="run-long",
            motion_mode="discrete", window_size=50, freeze_stable_tol_cm=1.0,
        )
    )
    for model in sim_eval.EXPECTED_MODELS:
        for t_ns, wall in ((1_000_000_000, 1.0), (10_000_000_000, 2.0)):
            pass
    for i in range(122):
        t_ns = 1_000_000_000 + i * 25_000_000
        wall = 1.0 + i * 0.025
        for model in sim_eval.EXPECTED_MODELS:
            ev.record_gt_readback(
                model, success=True, x_m=0.0, y_m=0.0, z_m=0.0,
                stamp_sec=t_ns * 1e-9, stamp_ns=t_ns, received_at=wall,
            )
    robots = {t: {"valid": False, "state": "missing"} for t in sim_eval.TARGET_ORDER}
    for i in range(120):
        t_ns = 1_000_000_000 + i * 25_000_000
        err_x = 1402.0 if i < 60 else 1420.0  # first 60 at 2cm, last 60 at 20cm
        robots["R1"] = {"valid": True, "state": "measured", "x_cm": err_x, "y_cm": 750.0}
        ev.ingest_eval_frame(
            _make_sim_eval_payload(run_id="run-long", rx_seq=i + 1, proc_seq=i + 1, image_stamp_ns=t_ns, robots=robots),
            now=5.0 + i * 0.025,
        )
    m = ev.summary_metrics()
    assert m["window_summary"]["frames"] == 50
    assert abs(m["window_summary"]["mean_cm"] - 20.0) < 1e-6
    assert m["epoch_summary"]["frames"] == 120
    assert abs(m["epoch_summary"]["mean_cm"] - 11.0) < 1e-6
    assert m["cumulative_summary"]["frames"] == 120

    ev.on_clock_rollback(2, mono_now=10.0)
    m2 = ev.summary_metrics()
    assert m2["epoch_summary"]["frames"] == 0 and m2["window_summary"]["frames"] == 0
    assert m2["cumulative_summary"]["frames"] == 120


def test_stage_c_jsonl_refuses_mixing_different_run_or_side(tmp_path: Path) -> None:
    """Appending a different run_id or side into an existing JSONL file must raise ValueError."""
    import pytest

    p = tmp_path / "single.jsonl"
    ev1 = sim_eval.StageBEvaluator(
        sim_eval.StageBConfig(mode="patrol", expected_side="blue", expected_run_id="run-1", jsonl_path=str(p))
    )
    for model in sim_eval.EXPECTED_MODELS:
        ev1.record_gt_readback(model, success=True, x_m=0.0, y_m=0.0, z_m=0.0, stamp_sec=1.0, stamp_ns=1_000_000_000, received_at=1.0)
    ev1.ingest_eval_frame(_make_sim_eval_payload(run_id="run-1", side="blue", image_stamp_ns=1_000_000_000), now=1.0)
    ev1.close()

    with pytest.raises(ValueError, match="Refusing to mix"):
        sim_eval.StageBEvaluator(
            sim_eval.StageBConfig(mode="patrol", expected_side="blue", expected_run_id="run-2", jsonl_path=str(p))
        )


def test_stage_c2_zero_stamp_accepted_when_flagged_valid() -> None:
    """t=0 image stamp must parse as valid when has_image_stamp=True and reject when flagged missing or <0."""
    parsed_zero = sim_eval.parse_sim_eval_payload(
        _make_sim_eval_payload(run_id="run-z", sim_epoch=2, rx_seq=1, proc_seq=1, has_image_stamp=True, image_stamp_ns=0)
    )
    assert parsed_zero.ok is True and parsed_zero.image_stamp_ns == 0

    parsed_miss = sim_eval.parse_sim_eval_payload(
        _make_sim_eval_payload(run_id="run-z", sim_epoch=2, rx_seq=1, proc_seq=1, has_image_stamp=False, image_stamp_ns=0)
    )
    assert parsed_miss.ok is False and parsed_miss.reason == "missing_image_stamp"

    parsed_neg = sim_eval.parse_sim_eval_payload(
        _make_sim_eval_payload(run_id="run-z", sim_epoch=2, rx_seq=1, proc_seq=1, has_image_stamp=True, image_stamp_ns=-1)
    )
    assert parsed_neg.ok is False and parsed_neg.reason == "bad_image_stamp"

    ev = sim_eval.StageBEvaluator(
        sim_eval.StageBConfig(mode="patrol", expected_side="blue", expected_run_id="run-z", max_align_dt_ms=80.0)
    )
    ev.on_clock_msg(5_000_000_000, 5.0)
    ev.on_clock_msg(0, 6.0)
    for model in sim_eval.EXPECTED_MODELS:
        ev.record_gt_readback(model, success=True, x_m=0.0, y_m=0.0, z_m=0.0, stamp_sec=0.0, stamp_ns=0, received_at=6.01)
    robots = {t: {"valid": False, "state": "missing"} for t in sim_eval.TARGET_ORDER}
    robots["R1"] = {"valid": True, "state": "measured", "x_cm": 1410.0, "y_cm": 750.0}
    res = ev.ingest_eval_frame(
        _make_sim_eval_payload(run_id="run-z", sim_epoch=2, rx_seq=1, proc_seq=1, has_image_stamp=True, image_stamp_ns=0, robots=robots),
        now=6.02,
    )
    assert res.accepted is True and len(res.settled) == 1
    m = ev.summary_metrics()
    assert m["paired_samples"] == 1 and abs(m["mean_cm"] - 10.0) < 1e-6
    assert m["epoch_summary"]["exact_samples"] == 1
