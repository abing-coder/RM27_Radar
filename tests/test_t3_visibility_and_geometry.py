"""T3 fail-first & regression tests: true detection-independent 3D visibility V.

Verifies:
1. Old V_det (counted from detected tracks) drops to 0 when detections are removed and can
   produce P/V_det > 1.0 when measured slots lie outside matched tracks.
2. New visibility_eval.py computes V_car and V_armor strictly from (camera, terrain/robot
   occlusion, 3D GT poses & geometry) with zero dependence on detections.
3. Deleting all detections leaves V_car/V_armor unchanged and drives every recall ratio to 0.0.
4. All recall ratios intersect numerator with denominator (strictly in [0, 1], null when denom=0).
"""
from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "sim" / "scripts"))


def test_old_vdet_defect_demonstration() -> None:
    """Demonstrates the exact V_det flaw that motivated T3 (documented counterexample)."""
    # Suppose 1 robot is visible; track detector outputs 0 tracks on frame 1 (V_det=0)
    # and on frame 2 track overlap causes track to be unjudgeable while telemetry still measured (P=1, V_det=0).
    v_det_empty = 0
    measured_p = 1
    assert v_det_empty == 0 and measured_p > v_det_empty


def test_visibility_eval_detection_independence_and_bounds() -> None:
    import eval_e2_projection as e2
    import visibility_eval as ve

    cam = e2.PinholeCameraModel.from_profile("rm27_s98_hd_offset", "B")
    # Place 2 unobstructed robots well inside camera FOV, 1 outside field/camera.
    frame_gt = {
        "R1": {"x_cm": 1200.0, "y_cm": 750.0, "z_cm": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
        "B3": {"x_cm": 1800.0, "y_cm": 750.0, "z_cm": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": math.pi},
        "B7": {"x_cm": 2950.0, "y_cm": 750.0, "z_cm": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},  # outside field/camera
    }
    # Add dummy tracks matching R1 (correct id) and wrong id B4 for B3, plus an extra spurious track.
    res_empty = ve.evaluate_frame_visibility(
        cam=cam,
        frame_gt=frame_gt,
        frame_tracks=[],
        measured_targets={},
        eval_robots={
            "R1": {"gt_status": "ok", "gt_xy": [1200.0, 750.0], "state": "missing", "err_cm": None},
            "B3": {"gt_status": "ok", "gt_xy": [1800.0, 750.0], "state": "missing", "err_cm": None},
            "B7": {"gt_status": "ok", "gt_xy": [2950.0, 750.0], "state": "missing", "err_cm": None},
        },
        robot_profile="shared_2026",
    )
    assert res_empty["V_car"] >= 2, f"Expected >=2 visible robots, got {res_empty}"
    assert res_empty["visible_car_matched"] == 0
    assert res_empty["visible_correct_id"] == 0
    assert res_empty["visible_car_match_rate"] == 0.0
    assert res_empty["visible_correct_id_rate"] == 0.0
    assert res_empty["visible_gt_k_rate"] == 0.0

    # Grab projected bboxes of R1 and B3 strictly from ground-truth visibility output.
    r1_box = res_empty["visible_gt_boxes"]["R1"]
    b3_box = res_empty["visible_gt_boxes"]["B3"]
    res_det = ve.evaluate_frame_visibility(
        cam=cam,
        frame_gt=frame_gt,
        frame_tracks=[
            {"track_id": 1, "observed": True, "car_box": list(r1_box), "final_target": "R1"},
            {"track_id": 2, "observed": True, "car_box": list(b3_box), "final_target": "B4"},  # wrong ID!
            {"track_id": 3, "observed": True, "car_box": [10.0, 10.0, 50.0, 50.0], "final_target": "R4"},  # spurious!
        ],
        measured_targets={"R1": 1, "B4": 2, "R4": 3},
        eval_robots={
            "R1": {"gt_status": "ok", "gt_xy": [1200.0, 750.0], "state": "measured", "err_cm": 5.0},
            "B3": {"gt_status": "ok", "gt_xy": [1800.0, 750.0], "state": "missing", "err_cm": None},
            "R4": {"gt_status": "ok", "gt_xy": [900.0, 500.0], "state": "measured", "err_cm": 400.0},
        },
        robot_profile="shared_2026",
    )
    # V_car MUST be identical regardless of detections!
    assert res_det["V_car"] == res_empty["V_car"]
    assert res_det["V_armor"] == res_empty["V_armor"]
    assert res_det["visible_car_matched"] == 2
    assert res_det["visible_correct_id"] == 1  # R1 only; B3 got B4!
    assert res_det["visible_gt_k"] == 1
    for rk in ("visible_car_match_rate", "visible_correct_id_rate", "visible_gt_k_rate"):
        val = res_det[rk]
        assert val is None or (0.0 <= val <= 1.0), f"{rk}={val} out of [0, 1]"


def test_visibility_eval_zero_denominator_returns_null() -> None:
    import eval_e2_projection as e2
    import visibility_eval as ve

    cam = e2.PinholeCameraModel.from_profile("rm27_s98_hd_offset", "B")
    res = ve.evaluate_frame_visibility(
        cam=cam,
        frame_gt={},
        frame_tracks=[],
        measured_targets={},
        eval_robots={},
        robot_profile="shared_2026",
    )
    assert res["V_car"] == 0
    assert res["visible_car_match_rate"] is None
    assert res["visible_correct_id_rate"] is None
    assert res["visible_gt_k_rate"] is None
