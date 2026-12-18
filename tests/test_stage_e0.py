"""Stage E0 fail-first tests: metric unification (E0.1), RX-time GT replay (E0.2),
and exact event-driven union vulnerable duration integration (E0.3).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

import rule_replay_2027 as rr
import sim_eval

REPO_ROOT = Path(__file__).resolve().parents[1]
STAGE_S2_LOG_DIR_ENV = "RM27_STAGE_S2_LOG_DIR"


def _make_record(
    *,
    run_id: str = "e0-test",
    side: str = "blue",
    epoch: int = 1,
    seq: int = 1,
    stamp_ns: int = 1_000_000_000,
    robots: dict,
    unexpected_valid_ids: list[str] | None = None,
    infer_ms: float | None = 0.0,
    avail_sim_stamp_ns: int | None = None,
) -> dict:
    rec = {
        "schema": "uprising.radar.sim_eval_record.v2",
        "run_id": run_id,
        "side": side,
        "sim_epoch": epoch,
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
    if avail_sim_stamp_ns is not None:
        rec["avail_sim_stamp_ns"] = avail_sim_stamp_ns
        rec["avail_sim_epoch"] = epoch
        rec["avail_time_source"] = "ros_clock_proc_done"
    if unexpected_valid_ids is not None:
        rec["unexpected_valid_ids"] = list(unexpected_valid_ids)
    return rec


def _slot(
    *,
    gt_status: str = "ok",
    gt_xy: list[float] | None = None,
    state: str = "missing",
    vis_xy: list[float] | None = None,
    gt_prev_stamp_ns: int | None = None,
    gt_prev_xy: list[float] | None = None,
    gt_next_stamp_ns: int | None = None,
    gt_next_xy: list[float] | None = None,
    reject_reason: str | None = None,
) -> dict:
    err_cm = None
    if gt_status == "ok" and gt_xy is not None and state == "measured" and vis_xy is not None:
        err_cm = round(((vis_xy[0] - gt_xy[0]) ** 2 + (vis_xy[1] - gt_xy[1]) ** 2) ** 0.5, 3)
    return {
        "gt_status": gt_status,
        "gt_xy": gt_xy,
        "state": state,
        "vis_xy": vis_xy,
        "err_cm": err_cm,
        "dt_ms": 0.0 if gt_status == "ok" else None,
        "gt_prev_stamp_ns": gt_prev_stamp_ns,
        "gt_prev_xy": gt_prev_xy,
        "gt_next_stamp_ns": gt_next_stamp_ns,
        "gt_next_xy": gt_next_xy,
        "gt_selected_method": "exact" if gt_status == "ok" else None,
        "assumed_stationary_bracket": False,
        "reject_reason": reject_reason,
    }


def test_e01_unified_vision_metrics_and_out_of_roster(tmp_path: Path):
    # Minimal single-frame fixture where target_count=4, G=3, M=3, P_pairs=2 (distinct!), unpaired_measured=1
    jpath = tmp_path / "distinct_counts.jsonl"
    rec = _make_record(
        robots={
            "R1": _slot(gt_status="ok", gt_xy=[500.0, 500.0], state="measured", vis_xy=[510.0, 500.0]),
            "R3": _slot(gt_status="ok", gt_xy=[800.0, 600.0], state="measured", vis_xy=[820.0, 600.0]),
            "R4": _slot(gt_status="ok", gt_xy=[900.0, 700.0], state="missing"),
            "B1": _slot(gt_status="no_gt", gt_xy=None, state="measured", vis_xy=[2000.0, 900.0], reject_reason="no_gt"),
        },
        unexpected_valid_ids=["R5"],
    )
    jpath.write_text(json.dumps(rec) + "\n", encoding="utf-8")

    s_eval = sim_eval.recompute_jsonl_summary(jpath)
    s_rep = rr.replay_stage_b_jsonl(jpath, tx_rate_hz=4.8, link_delay_ms=0.0, packet_loss_rate=0.0, seed=42)
    vis = s_rep["vision_localization"]

    for book in (s_eval, vis):
        assert book["frames"] == 1
        assert book["target_count"] == 4
        assert book["N"] == 4
        assert book["G"] == 3
        assert book["M"] == 3
        assert book["P_pairs"] == 2
        assert book["unpaired_measured"] == 1
        assert book["gt_pair_rate"] == pytest.approx(3 / 4)
        assert book["coverage"] == pytest.approx(2 / 3)
        assert book["pair_rate"] == pytest.approx(2 / 3)
        assert book["paired_slot_rate"] == pytest.approx(2 / 4)
        assert book["out_of_roster"]["unexpected_valid_counts"]["R5"] == 1

    # Duplicate-stamp rejection in recompute_jsonl_summary
    dup_path = tmp_path / "dup.jsonl"
    dup_path.write_text(json.dumps(rec) + "\n" + json.dumps(rec) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate image_stamp_ns"):
        sim_eval.recompute_jsonl_summary(dup_path)

    # Zero-denominator check (G=0, M=0 -> rates are None, never crash or 0.0 ambiguity)
    zero_path = tmp_path / "zero_denom.jsonl"
    zero_rec = _make_record(
        robots={
            "R1": _slot(gt_status="no_gt", gt_xy=None, state="missing", reject_reason="no_gt"),
            "B1": _slot(gt_status="no_gt", gt_xy=None, state="missing", reject_reason="no_gt"),
        }
    )
    zero_path.write_text(json.dumps(zero_rec) + "\n", encoding="utf-8")
    z_eval = sim_eval.recompute_jsonl_summary(zero_path)
    z_vis = rr.replay_stage_b_jsonl(zero_path)["vision_localization"]
    for book in (z_eval, z_vis):
        assert book["N"] == 2
        assert book["G"] == 0 and book["M"] == 0 and book["P_pairs"] == 0
        assert book["gt_pair_rate"] == 0.0
        assert book["coverage"] is None
        assert book["pair_rate"] is None
        assert book["paired_slot_rate"] == 0.0


def test_e01_baseline_blue_patrol_numbers_if_present():
    log_dir = os.environ.get(STAGE_S2_LOG_DIR_ENV, "").strip()
    if not log_dir:
        pytest.skip(f"{STAGE_S2_LOG_DIR_ENV} not set")
    baseline_patrol_jsonl = Path(log_dir) / "8car_blue_patrol_40hz.jsonl"
    if not baseline_patrol_jsonl.is_file():
        pytest.skip(f"Stage 2 patrol JSONL not present at {baseline_patrol_jsonl}")
    s_eval = sim_eval.recompute_jsonl_summary(baseline_patrol_jsonl)
    vis = rr.replay_stage_b_jsonl(baseline_patrol_jsonl)["vision_localization"]
    for book in (s_eval, vis):
        assert book["frames"] == 94
        assert book["target_count"] == 8
        assert book["N"] == 752
        assert book["G"] == 680
        assert book["M"] == 304
        assert book["P_pairs"] == 284
        assert book["unpaired_measured"] == 20
        assert book["gt_pair_rate"] == pytest.approx(680 / 752, abs=1e-6)
        assert book["coverage"] == pytest.approx(284 / 680, abs=1e-6)
        assert book["pair_rate"] == pytest.approx(284 / 304, abs=1e-6)
        assert book["paired_slot_rate"] == pytest.approx(284 / 752, abs=1e-6)


def test_e02_reception_time_gt_moving_vs_stationary_and_discrete_jump_unknown(tmp_path: Path):
    # Moving R1: capture at t=1.00s GT=(100,100), Vis=(100,100) [vision err=0cm].
    # At TX=1.00s + delay=200ms -> RX=1.20s: confirmed stationary GT bracket around 1.20s is (190,100)!
    # So rule_replay MUST score 90cm (semi_accurate +0.5), NOT 0cm (accurate +1.0)!
    j_move = tmp_path / "moving.jsonl"
    gt_move = tmp_path / "moving.gt.jsonl"
    j_move.write_text(
        json.dumps(
            _make_record(
                seq=1,
                stamp_ns=1_000_000_000,
                infer_ms=0.0,
                avail_sim_stamp_ns=1_000_000_000,
                robots={
                    "R1": _slot(gt_status="ok", gt_xy=[100.0, 100.0], state="measured", vis_xy=[100.0, 100.0]),
                },
            )
        )
        + "\n",
        encoding="utf-8",
    )
    gt_samples = [
        {"schema": "uprising.radar.sim_gt_sample.v1", "run_id": "e0-test", "side": "blue", "sim_epoch": 1, "model": "rm_robot_r1", "target": "R1", "stamp_ns": 980_000_000, "x_cm": 100.0, "y_cm": 100.0, "z_cm": 0.0},
        {"schema": "uprising.radar.sim_gt_sample.v1", "run_id": "e0-test", "side": "blue", "sim_epoch": 1, "model": "rm_robot_r1", "target": "R1", "stamp_ns": 1_020_000_000, "x_cm": 100.0, "y_cm": 100.0, "z_cm": 0.0},
        {"schema": "uprising.radar.sim_gt_sample.v1", "run_id": "e0-test", "side": "blue", "sim_epoch": 1, "model": "rm_robot_r1", "target": "R1", "stamp_ns": 1_180_000_000, "x_cm": 190.0, "y_cm": 100.0, "z_cm": 0.0},
        {"schema": "uprising.radar.sim_gt_sample.v1", "run_id": "e0-test", "side": "blue", "sim_epoch": 1, "model": "rm_robot_r1", "target": "R1", "stamp_ns": 1_220_000_000, "x_cm": 190.0, "y_cm": 100.0, "z_cm": 0.0},
    ]
    gt_move.write_text("\n".join(json.dumps(x) for x in gt_samples) + "\n", encoding="utf-8")

    r_0 = rr.replay_stage_b_jsonl(j_move, tx_rate_hz=4.8, link_delay_ms=0.0, packet_loss_rate=0.0)
    r_200 = rr.replay_stage_b_jsonl(j_move, tx_rate_hz=4.8, link_delay_ms=200.0, packet_loss_rate=0.0)
    assert r_0["vision_localization"]["mean_cm"] == pytest.approx(0.0, abs=1e-6)
    assert r_200["vision_localization"]["mean_cm"] == pytest.approx(0.0, abs=1e-6)
    assert r_0["rule_replay"]["per_target"]["R1"]["P"] == pytest.approx(1.0, abs=1e-6)
    # Must reflect 90cm semi-accurate (+0.5) at reception time, NOT 0cm (+1.0)!
    assert r_200["rule_replay"]["per_target"]["R1"]["P"] == pytest.approx(0.5, abs=1e-6)

    # Discrete jump unproved at reception time (1.18s=(100,100) -> 1.22s=(200,100)): MUST mark unknown!
    j_jump = tmp_path / "jump.jsonl"
    gt_jump = tmp_path / "jump.gt.jsonl"
    j_jump.write_text(j_move.read_text(encoding="utf-8"), encoding="utf-8")
    jump_samples = [
        {"schema": "uprising.radar.sim_gt_sample.v1", "run_id": "e0-test", "side": "blue", "sim_epoch": 1, "model": "rm_robot_r1", "target": "R1", "stamp_ns": 1_000_000_000, "x_cm": 100.0, "y_cm": 100.0, "z_cm": 0.0},
        {"schema": "uprising.radar.sim_gt_sample.v1", "run_id": "e0-test", "side": "blue", "sim_epoch": 1, "model": "rm_robot_r1", "target": "R1", "stamp_ns": 1_180_000_000, "x_cm": 100.0, "y_cm": 100.0, "z_cm": 0.0},
        {"schema": "uprising.radar.sim_gt_sample.v1", "run_id": "e0-test", "side": "blue", "sim_epoch": 1, "model": "rm_robot_r1", "target": "R1", "stamp_ns": 1_220_000_000, "x_cm": 200.0, "y_cm": 100.0, "z_cm": 0.0},
    ]
    gt_jump.write_text("\n".join(json.dumps(x) for x in jump_samples) + "\n", encoding="utf-8")
    r_jump = rr.replay_stage_b_jsonl(j_jump, tx_rate_hz=4.8, link_delay_ms=200.0, packet_loss_rate=0.0)
    r1_j = r_jump["rule_replay"]["per_target"]["R1"]
    assert r1_j["unknown_steps"] >= 1
    assert r1_j["P_upper"] > r1_j["P_lower"]


def test_e03_union_vulnerable_duration_counterexample_and_invariance(tmp_path: Path):
    # Codex exact counterexample:
    # Blue side, R1 only. 14 accurate points every 0.25s from t=0 to t=3.25s -> P = 105.0.
    # Next accurate point arrives at t=6.25s (default arrival_beats_timeout):
    #   t=3.75: x=-0.8 -> P=104.2
    #   t=4.25: x=-1.6 -> P=102.6
    #   t=4.75: x=-2.4 -> P=100.2
    #   t=5.25: x=-3.2 -> P=97.0  (< 100!)
    # Correct union vulnerable time = 5.25 - 3.25 = 2.0 s (old bug gave 3.0 s!).
    rep = rr.MatchProgressReplayer(side="B", targets=("R1",), exact_boundary_mode="arrival_beats_timeout")
    for k in range(14):
        rep.step(round(k * 0.25, 6), {"R1": 10.0})
    assert rep.trackers["R1"].P == pytest.approx(105.0, abs=1e-6)
    rep.step(6.25, {"R1": 10.0})
    assert rep.summary()["opponent_union_vulnerable_s"] == pytest.approx(2.0, abs=1e-6)

    # Inserting empty intermediate steps must produce the exact same 2.0 s duration
    rep_empty = rr.MatchProgressReplayer(side="B", targets=("R1",), exact_boundary_mode="arrival_beats_timeout")
    for k in range(14):
        rep_empty.step(round(k * 0.25, 6), {"R1": 10.0})
    for t_empty in (4.0, 4.9, 5.5):
        rep_empty.step(t_empty, {})
    rep_empty.step(6.25, {"R1": 10.0})
    assert rep_empty.summary()["opponent_union_vulnerable_s"] == pytest.approx(2.0, abs=1e-6)

    # Stationary control at (100,100) for both capture and reception -> 0 cm (+1.0) in both
    j_stat = tmp_path / "stationary.jsonl"
    gt_stat = tmp_path / "stationary.gt.jsonl"
    j_stat.write_text(
        json.dumps(
            _make_record(
                seq=1,
                stamp_ns=1_000_000_000,
                infer_ms=0.0,
                avail_sim_stamp_ns=1_000_000_000,
                robots={
                    "R1": _slot(gt_status="ok", gt_xy=[100.0, 100.0], state="measured", vis_xy=[100.0, 100.0]),
                },
            )
        )
        + "\n",
        encoding="utf-8",
    )
    stat_samples = [
        {"schema": "uprising.radar.sim_gt_sample.v1", "run_id": "e0-test", "side": "blue", "sim_epoch": 1, "model": "rm_robot_r1", "target": "R1", "stamp_ns": 980_000_000, "x_cm": 100.0, "y_cm": 100.0, "z_cm": 0.0},
        {"schema": "uprising.radar.sim_gt_sample.v1", "run_id": "e0-test", "side": "blue", "sim_epoch": 1, "model": "rm_robot_r1", "target": "R1", "stamp_ns": 1_020_000_000, "x_cm": 100.0, "y_cm": 100.0, "z_cm": 0.0},
        {"schema": "uprising.radar.sim_gt_sample.v1", "run_id": "e0-test", "side": "blue", "sim_epoch": 1, "model": "rm_robot_r1", "target": "R1", "stamp_ns": 1_180_000_000, "x_cm": 100.0, "y_cm": 100.0, "z_cm": 0.0},
        {"schema": "uprising.radar.sim_gt_sample.v1", "run_id": "e0-test", "side": "blue", "sim_epoch": 1, "model": "rm_robot_r1", "target": "R1", "stamp_ns": 1_220_000_000, "x_cm": 100.0, "y_cm": 100.0, "z_cm": 0.0},
    ]
    gt_stat.write_text("\n".join(json.dumps(x) for x in stat_samples) + "\n", encoding="utf-8")
    rs_0 = rr.replay_stage_b_jsonl(j_stat, tx_rate_hz=4.8, link_delay_ms=0.0, packet_loss_rate=0.0)
    rs_200 = rr.replay_stage_b_jsonl(j_stat, tx_rate_hz=4.8, link_delay_ms=200.0, packet_loss_rate=0.0)
    assert rs_0["rule_replay"]["per_target"]["R1"]["P"] == pytest.approx(1.0, abs=1e-6)
    assert rs_200["rule_replay"]["per_target"]["R1"]["P"] == pytest.approx(1.0, abs=1e-6)

    # 0x0305 <= 5 Hz clamp & multi-epoch rollback segmentation check (each epoch is isolated)
    j_ep = tmp_path / "epoch_rollback.jsonl"
    j_ep.write_text(
        "\n".join([
            json.dumps(_make_record(epoch=1, seq=1, stamp_ns=10_000_000_000, avail_sim_stamp_ns=10_000_000_000, robots={"R1": _slot(gt_status="ok", gt_xy=[100.0, 100.0], state="measured", vis_xy=[100.0, 100.0])})),
            json.dumps(_make_record(epoch=2, seq=2, stamp_ns=1_000_000_000, avail_sim_stamp_ns=1_000_000_000, robots={"R1": _slot(gt_status="ok", gt_xy=[200.0, 200.0], state="measured", vis_xy=[200.0, 200.0])})),
        ]) + "\n",
        encoding="utf-8",
    )
    r_ep = rr.replay_stage_b_jsonl(j_ep, tx_rate_hz=10.0, link_delay_ms=0.0)
    assert r_ep["rule_replay"]["tx_rate_hz"] == pytest.approx(5.0)
    assert r_ep["rule_replay"]["tx_rate_clamped"] is True
    assert r_ep["rule_replay"]["is_mixed_segments"] is True
    assert r_ep["rule_replay"]["aggregated_progress_valid"] is False
    assert r_ep["rule_replay"]["per_target"] is None
    assert len(r_ep["rule_replay"]["segments"]) == 2
    for seg in r_ep["rule_replay"]["segments"]:
        assert seg["per_target"]["R1"]["P"] == pytest.approx(1.0, abs=1e-6)
        assert seg["per_target"]["R1"]["dropouts"] == 0

    # Alternating two-car handoff + respawn preserving P and clearing x
    rep_alt = rr.MatchProgressReplayer(side="B", targets=("R1", "R3"))
    for k in range(14):
        rep_alt.step(round(k * 0.2, 6), {"R1": 10.0, "R3": 200.0})
    assert rep_alt.trackers["R1"].P == pytest.approx(105.0, abs=1e-6)
    # Build R3 while R1 decays below 100 after t=4.6 (2.6 + 2.0)
    for m in range(15):
        t = round(2.8 + m * 0.2, 6)
        rep_alt.step(t, {"R3": 10.0})
    assert rep_alt.trackers["R3"].P == pytest.approx(120.0, abs=1e-6)
    rep_alt.trackers["R3"].on_respawn(5.8)
    assert rep_alt.trackers["R3"].P == pytest.approx(120.0, abs=1e-6) and rep_alt.trackers["R3"].x == 0.0
