"""Phase 1 fail-first tests for Stage E recheck:
1. Cross-session / side-switch / roster-change / timestamp-rollback isolation in replay_stage_b_jsonl.
2. Full roundtrip persistence of infer_ms, infer_unit, and sim-clock availability timestamps.
3. No silent zero-latency fabrication when reliable avail_sim_stamp_ns is absent.
4. Out-of-order completion non-blocking / non-overwriting + fixed TX schedule & packet accounting.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import pytest

import rule_replay_2027 as rr
import sim_eval


def _slot_ok(xy=(100.0, 200.0), vis=(100.0, 200.0)) -> dict:
    err = ((vis[0] - xy[0]) ** 2 + (vis[1] - xy[1]) ** 2) ** 0.5
    return {
        "gt_status": "ok",
        "gt_xy": [float(xy[0]), float(xy[1])],
        "state": "measured",
        "vis_xy": [float(vis[0]), float(vis[1])],
        "err_cm": round(err, 3),
        "dt_ms": 0.0,
        "gt_selected_method": "exact",
        "assumed_stationary_bracket": False,
        "reject_reason": None,
    }


def _make_record(
    *,
    run_id: str,
    side: str,
    sim_epoch: int,
    seq: int,
    stamp_ns: int,
    robots: dict,
    infer_ms: float | None = 0.0,
    avail_sim_stamp_ns: int | None = None,
    avail_sim_epoch: int | None = None,
    avail_time_source: str = "ros_clock_proc_done",
) -> dict:
    rec = {
        "schema": "uprising.radar.sim_eval_record.v2",
        "run_id": run_id,
        "side": side,
        "sim_epoch": sim_epoch,
        "rx_seq": seq,
        "proc_seq": seq,
        "image_stamp_ns": stamp_ns,
        "mode": "patrol",
        "motion_mode": "discrete",
        "motion_source": "discrete_set_entity_state",
        "pairing_policy": "discrete_strict",
        "status": "ok",
        "robots": robots,
    }
    if infer_ms is not None:
        rec["infer_ms"] = infer_ms
        rec["infer_unit"] = "ms"
    if avail_sim_stamp_ns is not None:
        rec["avail_sim_stamp_ns"] = avail_sim_stamp_ns
        rec["avail_sim_epoch"] = sim_epoch if avail_sim_epoch is None else avail_sim_epoch
        rec["avail_time_source"] = avail_time_source
    return rec


def _make_14frame_run(
    *,
    run_id: str,
    side: str,
    sim_epoch: int = 1,
    targets: tuple[str, ...] = ("R1",),
    t0_ns: int = 1_000_000_000,
) -> List[dict]:
    rows = []
    for i in range(14):
        st_ns = t0_ns + i * 200_000_000
        robots = {t: _slot_ok() for t in targets}
        rows.append(
            _make_record(
                run_id=run_id,
                side=side,
                sim_epoch=sim_epoch,
                seq=i + 1,
                stamp_ns=st_ns,
                robots=robots,
                infer_ms=0.0,
                avail_sim_stamp_ns=st_ns,
            )
        )
    return rows


def test_p1_cross_session_and_side_switch_isolation(tmp_path: Path) -> None:
    blue = _make_14frame_run(run_id="blue-seg", side="blue")
    red = _make_14frame_run(run_id="red-seg", side="red")

    p_blue = tmp_path / "blue.jsonl"
    p_red = tmp_path / "red.jsonl"
    p_joint = tmp_path / "joint_br.jsonl"
    p_rb = tmp_path / "joint_rb.jsonl"
    p_6to8 = tmp_path / "joint_6to8.jsonl"
    p_ts_reset = tmp_path / "ts_reset_same_meta.jsonl"
    p_dup_file = tmp_path / "dup_same_file.jsonl"

    p_blue.write_text("".join(json.dumps(r) + "\n" for r in blue), encoding="utf-8")
    p_red.write_text("".join(json.dumps(r) + "\n" for r in red), encoding="utf-8")
    p_joint.write_text("".join(json.dumps(r) + "\n" for r in (blue + red)), encoding="utf-8")
    p_rb.write_text("".join(json.dumps(r) + "\n" for r in (red + blue)), encoding="utf-8")

    res_b = rr.replay_stage_b_jsonl(p_blue, tx_rate_hz=5.0)
    res_r = rr.replay_stage_b_jsonl(p_red, tx_rate_hz=5.0)
    assert res_b["rule_replay"]["side"] == "B"
    assert res_b["rule_replay"]["per_target"]["R1"]["P"] == pytest.approx(105.0, abs=1e-6)
    assert res_b["rule_replay"]["opponent_union_vulnerable_s"] == pytest.approx(0.0, abs=1e-6)
    assert res_r["rule_replay"]["side"] == "R"
    assert res_r["rule_replay"]["per_target"]["R1"]["P"] == pytest.approx(105.0, abs=1e-6)
    assert res_r["rule_replay"]["opponent_union_vulnerable_s"] == pytest.approx(0.0, abs=1e-6)

    # Mixed B->R must NEVER inherit first segment's side="B" or accumulate P=150, union=2.6s!
    res_j = rr.replay_stage_b_jsonl(p_joint, tx_rate_hz=5.0)
    rr_j = res_j["rule_replay"]
    assert rr_j["is_mixed_segments"] is True
    assert rr_j["aggregated_progress_valid"] is False
    assert rr_j["side"] == "mixed"
    assert rr_j["per_target"] is None
    assert rr_j["opponent_union_vulnerable_s"] is None
    assert len(res_j["segments"]) == 2
    assert res_j["segments"][0]["rule_replay"]["side"] == "B"
    assert res_j["segments"][0]["rule_replay"]["per_target"]["R1"]["P"] == pytest.approx(105.0, abs=1e-6)
    assert res_j["segments"][0]["rule_replay"]["opponent_union_vulnerable_s"] == pytest.approx(0.0, abs=1e-6)
    assert res_j["segments"][1]["rule_replay"]["side"] == "R"
    assert res_j["segments"][1]["rule_replay"]["per_target"]["R1"]["P"] == pytest.approx(105.0, abs=1e-6)
    assert res_j["segments"][1]["rule_replay"]["opponent_union_vulnerable_s"] == pytest.approx(0.0, abs=1e-6)

    # Mixed R->B equivalence
    res_rb = rr.replay_stage_b_jsonl(p_rb, tx_rate_hz=5.0)
    assert len(res_rb["segments"]) == 2
    assert res_rb["segments"][0]["rule_replay"]["side"] == "R"
    assert res_rb["segments"][1]["rule_replay"]["side"] == "B"
    assert res_rb["segments"][0]["rule_replay"]["per_target"]["R1"]["P"] == pytest.approx(105.0, abs=1e-6)
    assert res_rb["segments"][1]["rule_replay"]["per_target"]["R1"]["P"] == pytest.approx(105.0, abs=1e-6)

    # Roster change (6-car -> 8-car) with identical run_id/side/epoch splits cleanly
    seg6 = _make_14frame_run(
        run_id="same-run",
        side="blue",
        targets=("R1", "R3", "R4", "B1", "B3", "B4"),
        t0_ns=1_000_000_000,
    )
    seg8 = _make_14frame_run(
        run_id="same-run",
        side="blue",
        targets=("R1", "R3", "R4", "R7", "B1", "B3", "B4", "B7"),
        t0_ns=5_000_000_000,
    )
    p_6to8.write_text("".join(json.dumps(r) + "\n" for r in (seg6 + seg8)), encoding="utf-8")
    res_68 = rr.replay_stage_b_jsonl(p_6to8, tx_rate_hz=5.0)
    assert len(res_68["segments"]) == 2
    assert res_68["segments"][0]["vision_localization"]["target_count"] == 6
    assert res_68["segments"][1]["vision_localization"]["target_count"] == 8
    assert res_68["segments"][1]["rule_replay"]["per_target"]["R1"]["P"] == pytest.approx(105.0, abs=1e-6)

    # Same run/side/epoch with timestamp rollback splits cleanly
    seg_a = _make_14frame_run(run_id="same", side="blue", sim_epoch=1, t0_ns=10_000_000_000)
    seg_b = _make_14frame_run(run_id="same", side="blue", sim_epoch=1, t0_ns=1_000_000_000)
    p_ts_reset.write_text("".join(json.dumps(r) + "\n" for r in (seg_a + seg_b)), encoding="utf-8")
    res_ts = rr.replay_stage_b_jsonl(p_ts_reset, tx_rate_hz=5.0)
    assert len(res_ts["segments"]) == 2
    assert res_ts["segments"][0]["rule_replay"]["per_target"]["R1"]["P"] == pytest.approx(105.0, abs=1e-6)
    assert res_ts["segments"][1]["rule_replay"]["per_target"]["R1"]["P"] == pytest.approx(105.0, abs=1e-6)

    # Concatenating same file twice produces two identical independent segments
    p_dup_file.write_text("".join(json.dumps(r) + "\n" for r in (blue + blue)), encoding="utf-8")
    res_dup = rr.replay_stage_b_jsonl(p_dup_file, tx_rate_hz=5.0)
    assert len(res_dup["segments"]) == 2
    assert res_dup["segments"][0]["rule_replay"]["per_target"]["R1"]["P"] == pytest.approx(105.0, abs=1e-6)
    assert res_dup["segments"][1]["rule_replay"]["per_target"]["R1"]["P"] == pytest.approx(105.0, abs=1e-6)

    # Explicit raise policy rejects mixed inputs
    with pytest.raises(ValueError, match="mixed|segment"):
        rr.replay_stage_b_jsonl(p_joint, tx_rate_hz=5.0, multi_segment_policy="raise")


def test_p1_infer_ms_and_sim_clock_roundtrip_persistence(tmp_path: Path) -> None:
    jpath = tmp_path / "roundtrip.jsonl"
    ev = sim_eval.StageBEvaluator(
        sim_eval.StageBConfig(
            mode="patrol",
            expected_side="blue",
            expected_run_id="rt-01",
            expected_models={"rm_robot_r1": "R1"},
            jsonl_path=str(jpath),
        )
    )
    ev.on_clock_msg(1_045_000_000, 1.045)
    ev.record_gt_readback(
        "rm_robot_r1",
        success=True,
        x_m=-5.0,
        y_m=0.0,
        z_m=0.0,
        stamp_sec=1.0,
        stamp_ns=1_000_000_000,
        received_at=1.01,
    )
    ev.on_clock_msg(1_050_000_000, 1.050)
    payload = {
        "schema": sim_eval.SCHEMA_SIM_EVAL_V1,
        "run_id": "rt-01",
        "side": "blue",
        "sim_epoch": 1,
        "rx_seq": 1,
        "proc_seq": 1,
        "has_image_stamp": True,
        "image_stamp_ns": 1_000_000_000,
        "rx_mono_s": 1.005,
        "proc_done_mono_s": 1.0475,
        "infer_ms": 42.5,
        "infer_unit": "ms",
        "fps": 23.53,
        "source_time": 1700000001.0,
        "avail_sim_stamp_ns": 1_045_000_000,
        "avail_sim_epoch": 1,
        "avail_time_source": "ros_clock_proc_done",
        "robots": {"R1": {"valid": True, "state": "measured", "position_cm": {"x": 900, "y": 750}}},
    }
    res = ev.ingest_eval_frame(payload, now=1.050)
    assert res.accepted is True and len(res.settled) == 1
    ev.close(now=1.051)

    lines = [json.loads(ln) for ln in jpath.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 1
    row = lines[0]
    assert row["infer_ms"] == pytest.approx(42.5, abs=1e-6)
    assert row["infer_unit"] == "ms"
    assert row["avail_sim_stamp_ns"] == 1_045_000_000
    assert row["avail_sim_epoch"] == 1
    assert row["avail_time_source"] == "ros_clock_proc_done"
    assert row["rx_mono_s"] == pytest.approx(1.005, abs=1e-6)
    assert row["proc_done_mono_s"] == pytest.approx(1.0475, abs=1e-6)
    assert row["eval_rx_mono_s"] == pytest.approx(1.050, abs=1e-6)
    assert row["settled_mono_s"] == pytest.approx(1.050, abs=1e-6)
    assert row["eval_rx_sim_stamp_ns"] == 1_050_000_000
    assert row["settled_sim_stamp_ns"] == 1_050_000_000

    # Fallback when producer lacked avail_sim_stamp_ns, evaluator uses eval_rx_sim_stamp_ns (never wall+infer!)
    jpath2 = tmp_path / "roundtrip_fallback.jsonl"
    ev2 = sim_eval.StageBEvaluator(
        sim_eval.StageBConfig(
            mode="patrol",
            expected_side="blue",
            expected_run_id="rt-02",
            expected_models={"rm_robot_r1": "R1"},
            jsonl_path=str(jpath2),
        )
    )
    ev2.on_clock_msg(1_060_000_000, 1.060)
    ev2.record_gt_readback(
        "rm_robot_r1", success=True, x_m=-5.0, y_m=0.0, z_m=0.0, stamp_sec=1.0, stamp_ns=1_000_000_000, received_at=1.01
    )
    payload2 = {
        "schema": sim_eval.SCHEMA_SIM_EVAL_V1,
        "run_id": "rt-02",
        "side": "blue",
        "sim_epoch": 1,
        "rx_seq": 1,
        "proc_seq": 1,
        "has_image_stamp": True,
        "image_stamp_ns": 1_000_000_000,
        "infer_ms": 38.0,
        "robots": {"R1": {"valid": True, "state": "measured", "position_cm": {"x": 900, "y": 750}}},
    }
    ev2.ingest_eval_frame(payload2, now=1.060)
    ev2.close(now=1.061)
    row2 = json.loads(jpath2.read_text(encoding="utf-8").splitlines()[0])
    assert row2["infer_ms"] == pytest.approx(38.0, abs=1e-6)
    assert row2["avail_sim_stamp_ns"] == 1_060_000_000
    assert row2["avail_time_source"] == "ros_clock_eval_rx"


def test_p1_missing_avail_time_never_fabricates_zero_latency(tmp_path: Path) -> None:
    p = tmp_path / "no_avail.jsonl"
    rows = [
        _make_record(
            run_id="legacy-no-avail",
            side="blue",
            sim_epoch=1,
            seq=i + 1,
            stamp_ns=1_000_000_000 + i * 200_000_000,
            robots={"R1": _slot_ok()},
            infer_ms=None,
            avail_sim_stamp_ns=None,
        )
        for i in range(6)
    ]
    p.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    # Default mode must NOT fabricate zero-latency progress
    res = rr.replay_stage_b_jsonl(p, tx_rate_hz=5.0, link_delay_ms=0.0, packet_loss_rate=0.0)
    lk = res["rule_replay"]["link"]
    assert lk["availability_source"] == "missing"
    assert lk["missing_avail_time_frames"] == 6
    assert lk["avail_time_missing_rate"] == pytest.approx(1.0)
    assert lk["missing_infer_ms_frames"] == 6
    assert lk["tx_sent"] == 0
    assert res["rule_replay"]["per_target"]["R1"]["P"] == pytest.approx(0.0)

    # Explicit ideal_zero_latency mode documents assumption and reproduces ideal baseline
    res_ideal = rr.replay_stage_b_jsonl(
        p, tx_rate_hz=5.0, link_delay_ms=0.0, packet_loss_rate=0.0, availability_mode="ideal_zero_latency"
    )
    assert res_ideal["rule_replay"]["link"]["availability_source"] == "ideal_zero_latency"
    assert res_ideal["rule_replay"]["per_target"]["R1"]["P"] > 0.0


def test_p1_out_of_order_completion_and_stale_tx_accounting(tmp_path: Path) -> None:
    # Codex exact ordering counterexample:
    # Frame A: captured 1.00s (seq=1), available 1.50s, R1 error=300cm
    # Frame B: captured 1.10s (seq=2), available 1.15s, R1 accurate=0cm
    # At t_start=1.15s -> tick 1.15s sends B (+1 -> P=1.0), tick 1.40s (at 4Hz) sends B (+2 -> P=3.0),
    # tick 1.65s: even after A (cap 1.00s, avail 1.50s) arrives, B (cap 1.10s) MUST NOT be overwritten by A!
    # Also B was captured at 1.10s so at tx=1.65s with max_frame_age_s=0.5s, (1.65 - 1.10)=0.55 > 0.5 -> stale!
    p = tmp_path / "ooo.jsonl"
    rec_a = _make_record(
        run_id="ooo",
        side="blue",
        sim_epoch=1,
        seq=1,
        stamp_ns=1_000_000_000,
        avail_sim_stamp_ns=1_500_000_000,
        infer_ms=500.0,
        robots={"R1": _slot_ok(xy=(100.0, 200.0), vis=(400.0, 200.0))},
    )
    rec_b = _make_record(
        run_id="ooo",
        side="blue",
        sim_epoch=1,
        seq=2,
        stamp_ns=1_100_000_000,
        avail_sim_stamp_ns=1_150_000_000,
        infer_ms=50.0,
        robots={"R1": _slot_ok(xy=(100.0, 200.0), vis=(100.0, 200.0))},
    )
    p.write_text(json.dumps(rec_a) + "\n" + json.dumps(rec_b) + "\n", encoding="utf-8")
    gt_p = tmp_path / "ooo.gt.jsonl"
    gt_rows = [
        {"schema": "uprising.radar.sim_gt_sample.v1", "run_id": "ooo", "side": "blue", "sim_epoch": 1, "model": "rm_robot_r1", "target": "R1", "stamp_ns": sn, "x_cm": 100.0, "y_cm": 200.0, "z_cm": 0.0}
        for sn in (950_000_000, 1_150_000_000, 1_400_000_000, 1_650_000_000, 1_800_000_000)
    ]
    gt_p.write_text("".join(json.dumps(r) + "\n" for r in gt_rows), encoding="utf-8")

    # Test with tx_rate=4.0Hz: ticks at 1.15s (B delivered, +1 -> P=1.0), 1.40s (B delivered, +2 -> P=3.0)
    res = rr.replay_stage_b_jsonl(p, tx_rate_hz=4.0, link_delay_ms=0.0, packet_loss_rate=0.0, max_frame_age_s=0.5)
    lk = res["rule_replay"]["link"]
    # With t_start=1.15, t_end=1.50, 4.0Hz -> ticks at 1.15, 1.40 -> both use B cleanly (not blocked by A!)
    assert res["rule_replay"]["per_target"]["R1"]["P"] == pytest.approx(3.0, abs=1e-6)
    assert lk["scheduled_ticks"] == 2
    assert lk["tx_sent"] == 2
    assert lk["tx_attempts"] == 2
    assert lk["stale_skipped_ticks"] == 0
    assert lk["no_avail_ticks"] == 0
    assert lk["scheduled_ticks"] == lk["no_avail_ticks"] + lk["stale_skipped_ticks"] + lk["tx_sent"]
    assert lk["tx_sent"] == lk["tx_delivered"] + lk["tx_dropped"]

    # Add a third frame C at cap=1.20s, avail=2.10s to force ticks at 1.15, 1.40, 1.65 (stale!), 1.90 (stale!)
    rec_c = _make_record(
        run_id="ooo",
        side="blue",
        sim_epoch=1,
        seq=3,
        stamp_ns=1_200_000_000,
        avail_sim_stamp_ns=2_100_000_000,
        infer_ms=900.0,
        robots={"R1": _slot_ok(xy=(100.0, 200.0), vis=(100.0, 200.0))},
    )
    p2 = tmp_path / "ooo_stale.jsonl"
    p2.write_text(
        json.dumps(rec_a) + "\n" + json.dumps(rec_b) + "\n" + json.dumps(rec_c) + "\n", encoding="utf-8"
    )
    gt_p2 = tmp_path / "ooo_stale.gt.jsonl"
    gt_rows2 = gt_rows + [
        {"schema": "uprising.radar.sim_gt_sample.v1", "run_id": "ooo", "side": "blue", "sim_epoch": 1, "model": "rm_robot_r1", "target": "R1", "stamp_ns": sn, "x_cm": 100.0, "y_cm": 200.0, "z_cm": 0.0}
        for sn in (1_900_000_000, 2_200_000_000)
    ]
    gt_p2.write_text("".join(json.dumps(r) + "\n" for r in gt_rows2), encoding="utf-8")
    res2 = rr.replay_stage_b_jsonl(p2, tx_rate_hz=4.0, link_delay_ms=0.0, packet_loss_rate=0.0, max_frame_age_s=0.5)
    lk2 = res2["rule_replay"]["link"]
    # Ticks: 1.15 (B sent), 1.40 (B sent), 1.65 (A avail=1.50 must not overwrite B; B age=0.55>0.5 -> stale!), 1.90 (stale!)
    assert lk2["scheduled_ticks"] == 4
    assert lk2["stale_skipped_ticks"] == 2
    assert lk2["tx_sent"] == 2
    assert lk2["tx_delivered"] == 2
    assert lk2["empirical_loss_rate"] == pytest.approx(0.0)
    # P after B(+1)=1, B(+2)=3, then at 1.90 timeout fires (1.40 + 0.50 = 1.90):
    # default arrival_beats_timeout -> advance_to(1.90) fires 0.5s dropout -> 3.0 - 0.8 = 2.2
    assert res2["rule_replay"]["per_target"]["R1"]["P"] == pytest.approx(2.2, abs=1e-6)
