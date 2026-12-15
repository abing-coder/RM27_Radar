"""Stage S2 (8-car R7/B7), S3 (YAML isolation / calib reset), and S4 (2027 rule replayer) tests."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

import audit_field_terrain as aft
import sim_eval
import sim_scenes

REPO_ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------- #
# S2: 8-car scene (R7/B7), SDF assets, terrain audit & generic evaluator
# --------------------------------------------------------------------------- #
def test_s2_rules_2027_8car_scene_and_robot_assets():
    assert set(sim_scenes.BUILTIN_SCENES) >= {"legacy", "candidate_c2", "rules_2027_8car"}
    legacy = sim_scenes.get_scene("legacy")
    cand = sim_scenes.get_scene("candidate_c2")
    s8 = sim_scenes.get_scene("rules_2027_8car")
    assert len(legacy) == 6
    assert len(cand) == 6
    assert len(s8) == 8
    assert sim_scenes.scene_target_order(s8) == ("R1", "R3", "R4", "R7", "B1", "B3", "B4", "B7")

    for model_name, mat in [("rm_robot_r7", "RM/ArmorNum7"), ("rm_robot_b7", "RM/ArmorNum7")]:
        sdf_path = REPO_ROOT / "sim" / "gazebo" / "models" / model_name / "model.sdf"
        assert sdf_path.is_file(), f"Missing 8-car robot SDF: {sdf_path}"
        text = sdf_path.read_text(encoding="utf-8")
        assert mat in text


def test_s2_rules_2027_8car_passes_3d_terrain_and_separation(tmp_path: Path):
    from generate_sim_assets import write_worlds

    out = tmp_path / "w8"
    write_worlds(output_dir=out, scene_name="rules_2027_8car")
    report = aft.audit_all(
        world_path=out / "rmuc2027_radar_blue.world",
        scene="rules_2027_8car",
        scene_file=out / "scene.json",
        step_m=0.05,
        tol_mm=5.0,
    )
    assert report["all_passed"] is True
    assert len(report["spawns"]) == 8
    assert len(report["routes"]) == 8
    assert all(r["passed"] for r in report["spawns"])
    assert all(r["pass_rate"] == 1.0 for r in report["routes"])
    assert report["inter_robot_separation"]["min_xy_m"] >= 0.90


def test_s2_evaluator_supports_8car_1car_and_historical_6car(tmp_path: Path):
    s8 = sim_scenes.get_scene("rules_2027_8car")
    expected_8 = sim_scenes.scene_expected_models(s8)
    assert len(expected_8) == 8

    # 1. Single-car subset denominator check (N must be frames * 1, never frames * 6)
    ev1_path = tmp_path / "one_car.jsonl"
    ev1 = sim_eval.StageBEvaluator(
        sim_eval.StageBConfig(
            mode="freeze",
            expected_side="B",
            expected_run_id="r7-only",
            expected_models={"rm_robot_r7": "R7"},
            jsonl_path=str(ev1_path),
        )
    )
    ev1.record_gt_readback("rm_robot_r7", success=True, x_m=-7.0, y_m=2.0, z_m=-0.05, stamp_sec=0.95, received_at=0.95, stamp_ns=950_000_000)
    ev1.record_gt_readback("rm_robot_r7", success=True, x_m=-7.0, y_m=2.0, z_m=-0.05, stamp_sec=1.0, received_at=1.0, stamp_ns=1_000_000_000)
    ev1.ingest_eval_frame(
        {
            "schema": sim_eval.SCHEMA_SIM_EVAL_V1,
            "run_id": "r7-only",
            "side": "blue",
            "sim_epoch": 1,
            "rx_seq": 1,
            "proc_seq": 1,
            "has_image_stamp": True,
            "image_stamp_ns": 1_000_000_000,
            "robots": {"R7": {"valid": True, "state": "measured", "position_cm": {"x": 700, "y": 950}}},
        },
        now=1.02,
    )
    ev1.close()
    s1 = sim_eval.recompute_jsonl_summary(ev1_path)
    assert s1["N"] == 1
    assert s1["G"] == 1
    assert s1["P"] == 1
    assert s1["P_pairs"] == 1

    # 2. 8-car scoring check including R7 & B7
    ev8_path = tmp_path / "eight_car.jsonl"
    ev8 = sim_eval.StageBEvaluator(
        sim_eval.StageBConfig(
            mode="freeze",
            expected_side="B",
            expected_run_id="c2-8car",
            expected_models=expected_8,
            jsonl_path=str(ev8_path),
        )
    )
    for model_name, spec in s8.items():
        x, y, z = spec.spawn_pose[:3]
        ev8.record_gt_readback(model_name, success=True, x_m=x, y_m=y, z_m=z, stamp_sec=1.95, received_at=1.95, stamp_ns=1_950_000_000)
        ev8.record_gt_readback(model_name, success=True, x_m=x, y_m=y, z_m=z, stamp_sec=2.0, received_at=2.0, stamp_ns=2_000_000_000)
    robots_msg = {}
    for model_name, spec in s8.items():
        rx_cm, ry_cm = sim_eval.world_to_referee_cm(spec.spawn_pose[0], spec.spawn_pose[1])
        robots_msg[spec.target] = {"valid": True, "state": "measured", "position_cm": {"x": round(rx_cm), "y": round(ry_cm)}}
    ev8.ingest_eval_frame(
        {
            "schema": sim_eval.SCHEMA_SIM_EVAL_V1,
            "run_id": "c2-8car",
            "side": "blue",
            "sim_epoch": 1,
            "rx_seq": 1,
            "proc_seq": 1,
            "has_image_stamp": True,
            "image_stamp_ns": 2_000_000_000,
            "robots": robots_msg,
        },
        now=2.02,
    )
    ev8.close()
    s8_sum = sim_eval.recompute_jsonl_summary(ev8_path)
    assert s8_sum["N"] == 8
    assert s8_sum["G"] == 8
    assert s8_sum["P"] == 8 and s8_sum["P_pairs"] == 8

    # 3. Historical 6-car JSONL compatibility check (no expected_models / R7 / B7 / N_expected)
    hist_6 = tmp_path / "hist_6car.jsonl"
    hist_6.write_text(
        json.dumps({
            "schema": "uprising.radar.sim_eval_record.v2",
            "run_id": "hist-6",
            "side": "blue",
            "sim_epoch": 1,
            "rx_seq": 1,
            "proc_seq": 1,
            "image_stamp_ns": 3_000_000_000,
            "mode": "freeze",
            "motion_mode": "discrete",
            "motion_source": "freeze_static",
            "pairing_policy": "discrete_strict",
            "status": "ok",
            "N": 6,
            "G": 6,
            "M": 1,
            "P": 1,
            "robots": {
                t: {
                    "gt_status": "ok",
                    "gt_xy": [1000.0, 500.0],
                    "state": "measured" if t == "R1" else "missing",
                    "vis_xy": [1005.0, 505.0] if t == "R1" else None,
                    "err_cm": 7.071 if t == "R1" else None,
                    "dt_ms": 0.0,
                    "gt_selected_method": "exact",
                    "assumed_stationary_bracket": False,
                    "reject_reason": None,
                }
                for t in ("R1", "R3", "R4", "B1", "B3", "B4")
            },
        })
        + "\n",
        encoding="utf-8",
    )
    h_sum = sim_eval.recompute_jsonl_summary(hist_6)
    assert h_sum["frames"] == 1
    assert h_sum["N"] == h_sum["frames"] * 6
    assert h_sum["G"] == 6 and h_sum["P"] == 1 and h_sum["P_pairs"] == 1


# --------------------------------------------------------------------------- #
# S3: Runtime isolation & calibration retry clean reset
# --------------------------------------------------------------------------- #
def test_s3_sim_radar_no_inplace_repo_yaml_write_and_has_run_dir():
    sh_text = (REPO_ROOT / "scripts" / "sim_radar.sh").read_text(encoding="utf-8")
    assert "--run-dir" in sh_text
    assert 'open(path, "w"' not in sh_text.split("SIM_YAML")[0] or 'RUN_SIM_YAML' in sh_text
    # Ensure $REPO_ROOT/configs/sim.yaml is only copied/read, never opened in 'w' mode directly
    assert 'python3 - "$REPO_ROOT/configs/sim.yaml"' not in sh_text


def test_s3_calibration_button4_clears_self_T():
    cal_text = (REPO_ROOT / "python" / "calibration.py").read_text(encoding="utf-8")
    body = cal_text.split("def button4_clicked", 1)[1].split("def ", 1)[0]
    assert "self.T = []" in body


# --------------------------------------------------------------------------- #
# S4: Pure-data RMUC 2027 mark progress & vulnerability replay engine
# --------------------------------------------------------------------------- #
def test_s4_rule_book_p114_exact_sequence_and_boundaries():
    import rule_replay_2027 as rr

    tracker = rr.RobotProgressTracker(is_opponent=True)
    # 15 accurate hits @ 5 Hz -> 1, 3, 6, 10, 15, ..., 120
    ps = []
    t = 0.0
    for i in range(15):
        t = round((i + 1) * 0.2, 6)
        ps.append(round(tracker.apply_measurement(t, 40.0).P, 4))
    assert ps == [1.0, 3.0, 6.0, 10.0, 15.0, 21.0, 28.0, 36.0, 45.0, 55.0, 66.0, 78.0, 91.0, 105.0, 120.0]

    # 5 consecutive errors -> 119.2, 117.6, 115.2, 112.0, 108.0
    err_ps = []
    for _ in range(5):
        t = round(t + 0.2, 6)
        err_ps.append(round(tracker.apply_measurement(t, 200.0).P, 4))
    assert err_ps == [119.2, 117.6, 115.2, 112.0, 108.0]

    # 1.0s data dropout (at t=4.5 -> 103.2, at t=5.0 -> 97.6) then 2 accurate hits (5.2 -> 98.6, 5.4 -> 100.6)
    tracker.advance_to(5.0)
    assert round(tracker.P, 4) == 97.6
    p1 = round(tracker.apply_measurement(5.2, 10.0).P, 4)
    p2 = round(tracker.apply_measurement(5.4, 10.0).P, 4)
    assert (p1, p2) == (98.6, 100.6)

    # Boundaries: 79.99 (acc +1.0), 80.0 (semi +0.5), 159.99 (semi +0.5), 160.0 (err -0.8), clamps [0, 150], respawn
    tb = rr.RobotProgressTracker(is_opponent=True)
    assert round(tb.apply_measurement(0.2, 79.99).x, 4) == 1.0
    assert round(tb.apply_measurement(0.4, 80.0).x, 4) == 1.5   # semi continues streak (+0.5)
    assert round(tb.apply_measurement(0.6, 159.99).x, 4) == 2.0
    assert round(tb.apply_measurement(0.8, 160.0).x, 4) == -0.8
    # Clamp at 0 & 150
    for k in range(30):
        tb.apply_measurement(1.0 + k * 0.2, 300.0)
    assert tb.P == 0.0
    for k in range(40):
        tb.apply_measurement(10.0 + k * 0.2, 10.0)
    assert tb.P == 150.0
    # Respawn keeps P, resets x = 0.0
    saved_p = tb.P
    tb.on_respawn(20.0)
    assert tb.P == saved_p and tb.x == 0.0
    assert round(tb.apply_measurement(20.2, 10.0).x, 4) == 1.0

    # Exact 0.5s tie-break policy test (documented explicit assumption)
    ta = rr.RobotProgressTracker(is_opponent=True, exact_boundary_mode="arrival_beats_timeout")
    ta.apply_measurement(0.0, 10.0)
    ta.apply_measurement(0.5, 10.0)
    assert ta.dropouts == 0 and round(ta.P, 4) == 3.0
    to = rr.RobotProgressTracker(is_opponent=True, exact_boundary_mode="timeout_first")
    to.apply_measurement(0.0, 10.0)
    to.apply_measurement(0.5, 10.0)
    assert to.dropouts == 1  # timeout fired first at dt=0.5s, then arrival started fresh streak (+1.0)


def test_s4_union_double_vuln_unknown_bounds_and_deterministic_replay(tmp_path: Path):
    import rule_replay_2027 as rr

    # Union vulnerable duration: R1 & R3 simultaneously >=100 for 60s unlocks ONCE (NOT twice!), capped at 2 uses (30s each)
    rep = rr.MatchProgressReplayer(side="B", targets=("R1", "R3", "R4", "R7", "B1", "B3", "B4", "B7"))
    for step in range(400):  # 0.2s * 400 = 80s
        t = round((step + 1) * 0.2, 6)
        rep.step(
            t_s=t,
            errors_by_target={"R1": 10.0, "R3": 10.0, "R4": 200.0, "R7": 200.0, "B1": 10.0, "B3": 200.0, "B4": 200.0, "B7": 200.0},
            gt_known_by_target={k: True for k in rep.targets},
        )
    s = rep.summary()
    assert 60.0 <= s["opponent_union_vulnerable_s"] <= 80.0
    # After 80s of continuous mark (crossing 100 at ~2.8s -> 77.2s >= 60s, < 120s), double_vuln_unlocks must be strictly 1!
    assert s["double_vulnerability_unlocks"] == 1
    assert s["rule_thresholds"]["ally_marked_reached"]["B1"] is True  # P>=50 reached

    # Missing GT marked 'unknown' -> never counted as dropout/error, yields lower/upper bounds
    r_unk = rr.RobotProgressTracker(is_opponent=True)
    r_unk.apply_measurement(0.2, 10.0)
    r_unk.apply_unknown(0.4)
    r_unk.apply_unknown(0.8)  # crosses 0.5s while GT is unknown!
    assert r_unk.unknown_steps == 2
    assert r_unk.dropouts == 0
    assert r_unk.P_upper > r_unk.P_lower

    # Deterministic Stage B JSONL replay with 130ms / 200ms link models & separate books
    jpath = tmp_path / "mini_stage_b.jsonl"
    rows = []
    for idx in range(30):
        t_ns = int((idx + 1) * 200_000_000)
        rows.append(json.dumps({
            "schema": "uprising.radar.sim_eval_record.v2",
            "run_id": "replay-test",
            "side": "blue",
            "sim_epoch": 1,
            "rx_seq": idx + 1,
            "proc_seq": idx + 1,
            "image_stamp_ns": t_ns,
            "mode": "patrol",
            "motion_mode": "discrete",
            "motion_source": "discrete_set_entity_state",
            "pairing_policy": "discrete_strict",
            "status": "ok",
            "robots": {
                "R1": {"gt_status": "ok", "gt_xy": [1000.0, 500.0], "state": "measured", "vis_xy": [1010.0, 505.0], "err_cm": 11.18, "dt_ms": 0.0, "gt_selected_method": "exact", "assumed_stationary_bracket": False, "reject_reason": None},
                "R7": {"gt_status": "gt_gap_too_large" if idx % 5 == 0 else "ok", "gt_xy": None if idx % 5 == 0 else [800.0, 900.0], "state": "measured", "vis_xy": [815.0, 905.0], "err_cm": None if idx % 5 == 0 else 15.811, "dt_ms": 0.0, "gt_selected_method": "exact", "assumed_stationary_bracket": False, "reject_reason": "gt_gap_too_large" if idx % 5 == 0 else None},
                "B1": {"gt_status": "ok", "gt_xy": [2000.0, 1000.0], "state": "missing", "vis_xy": None, "err_cm": None, "dt_ms": 0.0, "gt_selected_method": "exact", "assumed_stationary_bracket": False, "reject_reason": None},
            },
        }))
    jpath.write_text("\n".join(rows) + "\n", encoding="utf-8")

    out_130_a = rr.replay_stage_b_jsonl(jpath, tx_rate_hz=4.8, link_delay_ms=130.0, packet_loss_rate=0.01, seed=7)
    out_130_b = rr.replay_stage_b_jsonl(jpath, tx_rate_hz=4.8, link_delay_ms=130.0, packet_loss_rate=0.01, seed=7)
    out_200 = rr.replay_stage_b_jsonl(jpath, tx_rate_hz=4.8, link_delay_ms=200.0, packet_loss_rate=0.03, seed=7)
    assert out_130_a == out_130_b
    assert "vision_localization" in out_130_a and "rule_replay" in out_130_a
    assert "P_pairs" in out_130_a["vision_localization"]
    assert out_200["rule_replay"]["link"]["packet_loss_rate"] == 0.03
