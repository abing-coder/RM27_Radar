from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "sim" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import eval_e2_projection as e2  # noqa: E402
import robot_profiles as rp  # noqa: E402
import stage4_visibility_eval as sve  # noqa: E402


def _cam_b() -> e2.PinholeCameraModel:
    return e2.PinholeCameraModel.from_profile("rm27_s98_hd", "B")


def _geoms() -> dict[str, rp.RobotGeometrySpec]:
    return {r: rp.get_robot_geometry_spec("shared_2026", r) for r in ("1", "3", "4", "7")}


def _world_to_ref(wx: float, wy: float, wz: float = 0.0, yaw: float = 0.0) -> dict:
    return {
        "x_cm": (wx + 14.0) * 100.0,
        "y_cm": (wy + 7.5) * 100.0,
        "z_cm": wz * 100.0,
        "roll": 0.0,
        "pitch": 0.0,
        "yaw": yaw,
    }


def test_p1_one_car_box_overlapping_two_robots_is_strictly_one_to_one() -> None:
    cam = _cam_b()
    vs = sve.VisibilityScene(cam, has_complete_field_geometry=True)
    # Place B1 and B3 close along same camera ray/region so a single big car box covers both
    frame_gt = {
        "B1": _world_to_ref(6.0, 0.0, 0.0, math.pi),
        "B3": _world_to_ref(4.5, 0.1, 0.0, math.pi),
    }
    vis = vs.evaluate_frame_visibility(frame_gt, _geoms())
    b1 = vis["B1"]["bbox"]
    b3 = vis["B3"]["bbox"]
    assert b1 is not None and b3 is not None
    union_box = [min(b1[0], b3[0]), min(b1[1], b3[1]), max(b1[2], b3[2]), max(b1[3], b3[3])]
    match = sve.match_car_boxes_one_to_one([union_box], vis)
    assert len(match["gt_to_det"]) == 1, f"Single det box must match at most 1 GT robot, got {match}"
    assert len(match["det_to_gt"]) == 1


def test_p1_wall_pedestal_and_robot_occlusion_detection() -> None:
    cam = _cam_b()
    geoms = _geoms()
    gt_open = {"B1": _world_to_ref(6.0, 0.0, 0.0, math.pi)}

    # 1. Static wall blocking B1 completely
    vs_wall = sve.VisibilityScene(cam, static_obstacle_aabbs=[(8.0, 8.4, -2.0, 2.0, 0.0, 2.5)])
    res_wall = vs_wall.evaluate_frame_visibility(gt_open, geoms)["B1"]
    assert res_wall["visibility_class"] == "occluded_field"
    assert res_wall["body_visible_ratio"] == 0.0
    assert res_wall["armor_is_visible"] is False

    # 2. Pedestal/railing box blocking B1 completely
    ped = [{"name": "test_rail", "kind": "railing", "bounds": (13.0, 13.1, -2.0, 2.0, 0.0, 4.5)}]
    vs_ped = sve.VisibilityScene(cam, pedestal_boxes=ped, has_complete_field_geometry=True)
    res_ped = vs_ped.evaluate_frame_visibility(gt_open, geoms)["B1"]
    assert res_ped["visibility_class"] == "occluded_pedestal"
    assert res_ped["body_is_visible"] is False

    # 3. Inter-robot occlusion: big hero B1 directly in front of B3 along line of sight from cam (14.68,0,3.78)
    cam_pos = np.array([14.68, 0.0, 3.78])
    p_far = np.array([4.0, 0.0, 0.0])
    # Place blocker closer to camera along line from cam_pos to (4.0, 0.0, 0.25)
    t = 0.78
    p_blk = cam_pos + t * (np.array([4.0, 0.0, 0.25]) - cam_pos)
    blk_geom = rp.get_robot_geometry_spec("shared_2026", "1")
    gt_pair = {
        "B3": _world_to_ref(4.0, 0.0, 0.0, math.pi),
        "B1": _world_to_ref(float(p_blk[0]), float(p_blk[1]), max(0.0, float(p_blk[2] - 0.25)), math.pi),
    }
    vs_rob = sve.VisibilityScene(cam, has_complete_field_geometry=True)
    res_pair = vs_rob.evaluate_frame_visibility(gt_pair, {"1": blk_geom, "3": geoms["3"]})
    assert res_pair["B3"]["body_visible_ratio"] < res_pair["B1"]["body_visible_ratio"]
    assert "robot" in res_pair["B3"]["body_blockers"]


def test_p1_back_facing_armor_only_and_zero_visible_null_rates() -> None:
    cam = _cam_b()
    vs = sve.VisibilityScene(cam, has_complete_field_geometry=True)
    # Single armor mount pointing strictly away (-X) from Blue camera (+X)
    import sim_armor_module as sam
    back_mount = (sam.ArmorMountSpec("back_only", -0.315, 0.0, 0.175, math.pi, -math.radians(15.0), 0.0, "-X"),)
    base_g = _geoms()["3"]
    back_g = rp.RobotGeometrySpec(
        profile="basic", role="3",
        bbox_min_xyz=base_g.bbox_min_xyz, bbox_max_xyz=base_g.bbox_max_xyz,
        bumper_half_xy=base_g.bumper_half_xy,
        wheel_contacts_local=base_g.wheel_contacts_local,
        wheel_edges_local=base_g.wheel_edges_local,
        body_envelope_local=base_g.body_envelope_local,
        armor_mounts_local=back_mount,
        required_headroom_m=base_g.required_headroom_m,
        swept_radius_m=base_g.swept_radius_m,
        mass_kg=base_g.mass_kg,
    )
    res = vs.evaluate_frame_visibility({"B3": _world_to_ref(6.0, 0.0, 0.0, 0.0)}, {"3": back_g})["B3"]
    assert res["armor_facing_any"] is False
    assert res["armor_visible_ratio"] == 0.0
    assert res["armor_is_visible"] is False

    # Zero-visible slice must yield null rates, never 0.0 or crash
    agg = sve._SliceAgg().to_dict()
    for k in ("car_recall_visible", "query_nonempty_rate", "visible_armor_recall", "id_acc", "coverage", "pair_rate", "lt80_over_G", "lt80_over_N"):
        assert agg[k]["rate"] is None


def test_p1_alignment_ledger_and_wrong_id_unqueried_stale_hold(tmp_path: Path) -> None:
    run_dir = tmp_path / "run_case"
    (run_dir / "diag").mkdir(parents=True)
    cam = _cam_b()
    gt_b1 = _world_to_ref(6.0, 0.0, 0.0, math.pi)
    gt_r1 = _world_to_ref(-6.0, 0.0, 0.0, 0.0)
    vs = sve.VisibilityScene(cam, has_complete_field_geometry=True)
    vmap = vs.evaluate_frame_visibility({"B1": gt_b1, "R1": gt_r1}, _geoms())
    b1_box = list(vmap["B1"]["bbox"])
    r1_box = list(vmap["R1"]["bbox"])

    # GT log at stamp 1s
    gt_rows = [
        {"run_id": "r1", "sim_epoch": 1, "target": "B1", "stamp_ns": 1_000_000_000, **gt_b1},
        {"run_id": "r1", "sim_epoch": 1, "target": "R1", "stamp_ns": 1_000_000_000, **gt_r1},
    ]
    (run_dir / "eval.gt.jsonl").write_text("\n".join(json.dumps(x) for x in gt_rows) + "\n", encoding="utf-8")

    # Diag has 2 frames (proc_seq 1 and diag-only proc_seq 2); frame 1: B1 unqueried wrong-ID=R1, R1 queried empty
    diag_rows = [
        {
            "run_id": "r1", "sim_epoch": 1, "proc_seq": 1, "image_stamp_ns": 1_000_000_000,
            "raw_car_detections": [{"box": b1_box, "confidence": 0.9}, {"box": r1_box, "confidence": 0.9}],
            "tracks": [
                {"track_id": 1, "observed": True, "car_box": b1_box, "armor_queried": False, "armors": [],
                 "final_state": "measured", "final_target": "R1", "has_projection": False, "proj_input_px": [0.0, 0.0]},
                {"track_id": 2, "observed": True, "car_box": r1_box, "armor_queried": True, "armors": [],
                 "final_state": "occlusion_hold", "final_target": "", "has_projection": False, "proj_input_px": [0.0, 0.0]},
            ],
        },
        {
            "run_id": "r1", "sim_epoch": 1, "proc_seq": 2, "image_stamp_ns": 1_200_000_000,
            "raw_car_detections": [], "tracks": [],
        },
    ]
    (run_dir / "diag" / "diag_frames.jsonl").write_text("\n".join(json.dumps(x) for x in diag_rows) + "\n", encoding="utf-8")

    # Eval has proc_seq 1 (B1 stale occlusion_hold, R1 measured wrong) + eval-only proc_seq 3
    eval_rows = [
        {
            "run_id": "r1", "sim_epoch": 1, "proc_seq": 1, "image_stamp_ns": 1_000_000_000, "side": "blue",
            "robots": {
                "B1": {"gt_status": "ok", "state": "occlusion_hold", "err_cm": 50.0, "gt_source": "exact"},
                "R1": {"gt_status": "ok", "state": "measured", "err_cm": 250.0, "gt_source": "exact"},
            },
        },
        {
            "run_id": "r1", "sim_epoch": 1, "proc_seq": 3, "image_stamp_ns": 1_400_000_000, "side": "blue",
            "robots": {
                "B1": {"gt_status": "ok", "state": "missing", "err_cm": None},
                "R1": {"gt_status": "ok", "state": "missing", "err_cm": None},
            },
        },
    ]
    (run_dir / "eval.jsonl").write_text("\n".join(json.dumps(x) for x in eval_rows) + "\n", encoding="utf-8")

    res = sve.evaluate_run_v2(run_dir, side="B", robot_profile="shared_2026", camera_profile="rm27_s98_hd")
    al = res["alignment"]
    assert al["diag_frames"] == 2
    assert al["eval_frames"] == 2
    assert al["matched_frames"] == 1
    assert al["diag_only_count"] == 1
    assert al["eval_only_count"] == 1

    ov = res["slices"]["overall"]
    # B1 stale occlusion_hold MUST NOT be counted as M or P; R1 measured err=250cm => err_ge160=1
    assert ov["M"] == 1 and ov["P"] == 1 and ov["err_ge160"] == 1 and ov["err_lt80"] == 0
    # Unqueried B1 wrong-ID track counted as id_judgeable=1, id_correct=0, armor_queried=0
    b1_sl = res["slices"]["by_target"]["B1"]
    assert b1_sl["armor_queried"] == 0
    assert b1_sl["id_judgeable"] == 1 and b1_sl["id_correct"] == 0
    # R1 queried with empty armor list => query_nonempty_rate == 0.0
    r1_sl = res["slices"]["by_target"]["R1"]
    assert r1_sl["armor_queried"] == 1 and r1_sl["armor_nonempty"] == 0
    assert r1_sl["query_nonempty_rate"]["rate"] == 0.0
    # Placeholder (0,0) with has_projection=False must be excluded from projector evaluation
    assert not res["projectors_fair"]
