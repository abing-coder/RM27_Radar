from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "sim" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


def test_s50_car_recall_denominator_subset_invariant(tmp_path: Path) -> None:
    import eval_e2_projection as e2
    import stage4_visibility_eval as sve

    cam = e2.PinholeCameraModel.from_profile("legacy_4p3m", "B")
    # Place R1 clearly visible near arena center-left (world (-2.0, 0.0, 0.0))
    wx, wy, wz = -2.0, 0.0, 0.0
    rx_cm, ry_cm = e2.world_xy_to_referee_cm(wx, wy)
    # Compute approximate projected pixel bbox for a dummy detection box
    import robot_profiles as rp
    import label_patrol_tracks_independent as lpt

    geom = rp.get_robot_geometry_spec("basic", "1")
    proj = lpt.project_gt_robot_bbox(cam, rx_cm, ry_cm, 0.0, robot_geom=geom)
    assert proj is not None
    det_box = list(proj["bbox"])

    gt_rows = [
        {"run_id": "t1", "sim_epoch": 1, "target": "R1", "stamp_ns": 1_000_000_000, "x_cm": rx_cm, "y_cm": ry_cm, "z_cm": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
        {"run_id": "t1", "sim_epoch": 1, "target": "R1", "stamp_ns": 1_200_000_000, "x_cm": rx_cm, "y_cm": ry_cm, "z_cm": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
        {"run_id": "t1", "sim_epoch": 1, "target": "R1", "stamp_ns": 1_400_000_000, "x_cm": rx_cm, "y_cm": ry_cm, "z_cm": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
    ]
    diag_rows = [
        {
            "run_id": "t1", "sim_epoch": 1, "proc_seq": 1, "image_stamp_ns": 1_000_000_000,
            "raw_car_detections": [{"box": det_box, "confidence": 0.8}],
            "tracks": [{"track_id": 1, "observed": True, "car_box": det_box, "armor_queried": False, "armors": [], "final_target": "", "final_state": ""}],
        },
        {
            "run_id": "t1", "sim_epoch": 1, "proc_seq": 2, "image_stamp_ns": 1_200_000_000,
            "raw_car_detections": [{"box": det_box, "confidence": 0.8}],
            "tracks": [{"track_id": 1, "observed": True, "car_box": det_box, "armor_queried": False, "armors": [], "final_target": "", "final_state": ""}],
        },
    ]
    eval_rows = [
        # Frame 1: strict GT ok & car hit
        {
            "run_id": "t1", "sim_epoch": 1, "proc_seq": 1, "image_stamp_ns": 1_000_000_000,
            "robots": {"R1": {"gt_status": "ok", "gt_selected_method": "exact", "state": "missing"}},
        },
        # Frame 2: strict GT NOT ok, but nearest-120ms GT exists & hits car!
        {
            "run_id": "t1", "sim_epoch": 1, "proc_seq": 2, "image_stamp_ns": 1_200_000_000,
            "robots": {"R1": {"gt_status": "missing_gt", "state": "missing"}},
        },
        # Frame 3: eval_only (diag missing), strict GT ok
        {
            "run_id": "t1", "sim_epoch": 1, "proc_seq": 3, "image_stamp_ns": 1_400_000_000,
            "robots": {"R1": {"gt_status": "ok", "gt_selected_method": "exact", "state": "missing"}},
        },
    ]
    _write_jsonl(tmp_path / "eval.gt.jsonl", gt_rows)
    _write_jsonl(tmp_path / "diag" / "diag_frames.jsonl", diag_rows)
    _write_jsonl(tmp_path / "eval.jsonl", eval_rows)

    res = sve.evaluate_run_v2(
        tmp_path,
        side="B",
        robot_profile="basic",
        camera_profile="legacy_4p3m",
        has_complete_field_geometry=True,
    )
    r1 = res["slices"]["by_target"]["R1"]
    assert r1["car_recall_all_gt"]["num"] <= r1["car_recall_all_gt"]["den"]
    assert r1["car_recall_all_gt"]["num"] == 1
    assert r1["car_recall_all_gt"]["den"] == 2
    assert r1["car_recall_strict_gt_diag"]["num"] == 1
    assert r1["car_recall_strict_gt_diag"]["den"] == 1
    assert r1["car_recall_visible"]["num"] <= r1["car_recall_visible"]["den"]
    assert r1["missing_diag"] == 1


def test_s50_visible_armor_one_to_one_region_matching(tmp_path: Path) -> None:
    import eval_e2_projection as e2
    import robot_profiles as rp
    import stage4_visibility_eval as sve

    cam = e2.PinholeCameraModel.from_profile("legacy_4p3m", "B")
    # Two visible cars facing blue camera (+X): R1 at (-1, -1.5), R4 at (-1, +1.5)
    r1x, r1y = e2.world_xy_to_referee_cm(-1.0, -1.5)
    r4x, r4y = e2.world_xy_to_referee_cm(-1.0, 1.5)
    geom1 = rp.get_robot_geometry_spec("basic", "1")
    geom4 = rp.get_robot_geometry_spec("basic", "4")
    vis_scene = sve.VisibilityScene(cam, has_complete_field_geometry=True)
    frame_gt = {
        "R1": {"x_cm": r1x, "y_cm": r1y, "z_cm": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
        "R4": {"x_cm": r4x, "y_cm": r4y, "z_cm": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
    }
    vis_map = vis_scene.evaluate_frame_visibility(frame_gt, {"1": geom1, "4": geom4})
    assert vis_map["R1"]["armor_is_visible"] and vis_map["R4"]["armor_is_visible"]
    # Build an armor detection box sitting directly on R4's front armor, attached to R1's track!
    r4_corners = vis_map["R4"]["armors"]["front"]["corners_uv"]
    r4_arm_box = [
        min(p[0] for p in r4_corners),
        min(p[1] for p in r4_corners),
        max(p[0] for p in r4_corners),
        max(p[1] for p in r4_corners),
    ]

    _write_jsonl(tmp_path / "eval.gt.jsonl", [
        {"run_id": "t2", "sim_epoch": 1, "target": "R1", "stamp_ns": 1_000_000_000, **frame_gt["R1"]},
        {"run_id": "t2", "sim_epoch": 1, "target": "R4", "stamp_ns": 1_000_000_000, **frame_gt["R4"]},
    ])
    _write_jsonl(tmp_path / "diag" / "diag_frames.jsonl", [
        {
            "run_id": "t2", "sim_epoch": 1, "proc_seq": 1, "image_stamp_ns": 1_000_000_000,
            "raw_car_detections": [
                {"box": list(vis_map["R1"]["bbox"]), "confidence": 0.9},
                {"box": list(vis_map["R4"]["bbox"]), "confidence": 0.9},
            ],
            "tracks": [
                {
                    "track_id": 1, "observed": True, "car_box": list(vis_map["R1"]["bbox"]),
                    "armor_queried": True,
                    "armors": [{"raw_class_name": "R4", "confidence": 0.7, "box": r4_arm_box}],
                    "final_target": "", "final_state": "",
                },
                {
                    "track_id": 2, "observed": True, "car_box": list(vis_map["R4"]["bbox"]),
                    "armor_queried": True, "armors": [], "final_target": "", "final_state": "",
                },
            ],
        }
    ])
    _write_jsonl(tmp_path / "eval.jsonl", [
        {
            "run_id": "t2", "sim_epoch": 1, "proc_seq": 1, "image_stamp_ns": 1_000_000_000,
            "robots": {
                "R1": {"gt_status": "ok", "gt_selected_method": "exact", "state": "missing"},
                "R4": {"gt_status": "ok", "gt_selected_method": "exact", "state": "missing"},
            },
        }
    ])

    res = sve.evaluate_run_v2(
        tmp_path,
        side="B",
        robot_profile="basic",
        camera_profile="legacy_4p3m",
        has_complete_field_geometry=True,
    )
    r1 = res["slices"]["by_target"]["R1"]
    assert res["schema"] == "uprising.radar.stage4_ablation.v3"
    assert r1["query_nonempty_rate"]["num"] == 1
    assert r1["query_nonempty_rate"]["den"] == 1
    assert r1["visible_armor_car_hit_rate"]["num"] == 0
    assert r1["visible_armor_car_hit_rate"]["den"] == 1
    assert r1["visible_armor_plate_hit_rate"]["num"] == 0
    assert r1["neighbor_armor_in_roi"] == 1


def test_s50_align_reads_gt_selected_method_and_keeps_stamp_mismatch(tmp_path: Path) -> None:
    import stage4_visibility_eval as sve

    _write_jsonl(tmp_path / "eval.gt.jsonl", [
        {"run_id": "t3", "sim_epoch": 1, "target": "R1", "stamp_ns": 1_000_000_000, "x_cm": 1200.0, "y_cm": 750.0, "z_cm": 0.0},
        {"run_id": "t3", "sim_epoch": 1, "target": "R1", "stamp_ns": 2_000_000_000, "x_cm": 1200.0, "y_cm": 750.0, "z_cm": 0.0},
        {"run_id": "t3", "sim_epoch": 1, "target": "R1", "stamp_ns": 3_000_000_000, "x_cm": 1200.0, "y_cm": 750.0, "z_cm": 0.0},
    ])
    _write_jsonl(tmp_path / "diag" / "diag_frames.jsonl", [
        {"run_id": "t3", "sim_epoch": 1, "proc_seq": 1, "image_stamp_ns": 1_000_000_000, "raw_car_detections": [], "tracks": []},
        {"run_id": "t3", "sim_epoch": 1, "proc_seq": 2, "image_stamp_ns": 2_000_000_000, "raw_car_detections": [], "tracks": []},
        # Intentionally mismatched stamp vs eval proc_seq=3
        {"run_id": "t3", "sim_epoch": 1, "proc_seq": 3, "image_stamp_ns": 3_999_000_000, "raw_car_detections": [], "tracks": []},
    ])
    _write_jsonl(tmp_path / "eval.jsonl", [
        {"run_id": "t3", "sim_epoch": 1, "proc_seq": 1, "image_stamp_ns": 1_000_000_000,
         "robots": {"R1": {"gt_status": "ok", "gt_selected_method": "exact", "state": "missing"}}},
        {"run_id": "t3", "sim_epoch": 1, "proc_seq": 2, "image_stamp_ns": 2_000_000_000,
         "robots": {"R1": {"gt_status": "ok", "gt_selected_method": "discrete_stationary_hold", "state": "missing"}}},
        {"run_id": "t3", "sim_epoch": 1, "proc_seq": 3, "image_stamp_ns": 3_000_000_000,
         "robots": {"R1": {"gt_status": "ok", "gt_selected_method": "exact", "state": "missing"}}},
    ])

    aligned = sve.align_run_logs(tmp_path / "diag" / "diag_frames.jsonl", tmp_path / "eval.jsonl", tmp_path / "eval.gt.jsonl")
    assert aligned["ledger"]["stamp_mismatches"] == 1
    assert aligned["ledger"]["gt_sources_eval"] == {"exact": 2, "discrete_stationary_hold": 1}
    assert len(aligned.get("stamp_mismatch_eval_rows", [])) == 1

    res = sve.evaluate_run_v2(
        tmp_path,
        side="B",
        robot_profile="basic",
        camera_profile="legacy_4p3m",
        has_complete_field_geometry=True,
    )
    # Stamp-mismatched eval row MUST stay in E2E ledger N/G!
    assert res["slices"]["by_target"]["R1"]["N"] == 3
    assert res["slices"]["by_target"]["R1"]["G"] == 3


def test_s50_gt_series_partitioned_by_run_epoch_target(tmp_path: Path) -> None:
    import label_patrol_tracks_independent as lpt

    gt_path = tmp_path / "eval.gt.jsonl"
    _write_jsonl(gt_path, [
        {"run_id": "runA", "sim_epoch": 1, "target": "R1", "stamp_ns": 1_000_000_000, "x_cm": 500.0, "y_cm": 500.0, "z_cm": 0.0},
        # Exact duplicate
        {"run_id": "runA", "sim_epoch": 1, "target": "R1", "stamp_ns": 1_000_000_000, "x_cm": 500.0, "y_cm": 500.0, "z_cm": 0.0},
        # Timestamp conflict in same partition
        {"run_id": "runA", "sim_epoch": 1, "target": "R1", "stamp_ns": 2_000_000_000, "x_cm": 600.0, "y_cm": 500.0, "z_cm": 0.0},
        {"run_id": "runA", "sim_epoch": 1, "target": "R1", "stamp_ns": 2_000_000_000, "x_cm": 900.0, "y_cm": 500.0, "z_cm": 0.0},
        # Same timestamp in epoch 2 (MUST NOT collide with epoch 1!)
        {"run_id": "runA", "sim_epoch": 2, "target": "R1", "stamp_ns": 1_000_000_000, "x_cm": 1500.0, "y_cm": 800.0, "z_cm": 0.0},
        # Same timestamp in runB
        {"run_id": "runB", "sim_epoch": 1, "target": "R1", "stamp_ns": 1_000_000_000, "x_cm": 2000.0, "y_cm": 900.0, "z_cm": 0.0},
    ])
    part = lpt.load_gt_series_partitioned(gt_path)
    assert part["duplicate_rows"] == 1
    assert part["timestamp_conflicts"] == 1

    f_ep1 = lpt.lookup_frame_gt_partitioned(part, 1_000_000_000, run_id="runA", sim_epoch=1)
    f_ep2 = lpt.lookup_frame_gt_partitioned(part, 1_000_000_000, run_id="runA", sim_epoch=2)
    f_runb = lpt.lookup_frame_gt_partitioned(part, 1_000_000_000, run_id="runB", sim_epoch=1)
    f_conf = lpt.lookup_frame_gt_partitioned(part, 2_000_000_000, run_id="runA", sim_epoch=1)
    f_miss = lpt.lookup_frame_gt_partitioned(part, 5_000_000_000, run_id="runA", sim_epoch=1)
    assert f_ep1["R1"]["x_cm"] == 500.0
    assert f_ep2["R1"]["x_cm"] == 1500.0
    assert f_runb["R1"]["x_cm"] == 2000.0
    assert "R1" not in f_conf  # conflicting timestamp excluded instead of silently picking one
    assert f_miss == {}


def test_s50_eval_image_span_stopping_and_rates(tmp_path: Path) -> None:
    import run_stage4_ablation as rsa

    eval_p = tmp_path / "eval.jsonl"
    _write_jsonl(eval_p, [
        {"run_id": "p", "sim_epoch": 1, "proc_seq": 1, "image_stamp_ns": 1_000_000_000, "robots": {}},
        {"run_id": "p", "sim_epoch": 1, "proc_seq": 2, "image_stamp_ns": 30_000_000_000, "robots": {}},
        {"run_id": "p", "sim_epoch": 1, "proc_seq": 3, "image_stamp_ns": 60_880_000_000, "robots": {}},  # 59.880s < 60.0s!
    ])
    st = rsa.check_eval_span_status(eval_p, min_eval_span_s=60.0)
    assert st["eval_img_span_s"] == pytest.approx(59.880, abs=1e-3)
    assert st["eval_span_met"] is False
    assert st["eval_img_hz"] == pytest.approx(2 / 59.880, abs=5e-4)

    _write_jsonl(eval_p, [
        {"run_id": "p", "sim_epoch": 1, "proc_seq": 1, "image_stamp_ns": 1_000_000_000, "robots": {}},
        {"run_id": "p", "sim_epoch": 1, "proc_seq": 2, "image_stamp_ns": 31_000_000_000, "robots": {}},
        {"run_id": "p", "sim_epoch": 1, "proc_seq": 3, "image_stamp_ns": 61_200_000_000, "robots": {}},  # 60.200s >= 60.0s
    ])
    st2 = rsa.check_eval_span_status(eval_p, min_eval_span_s=60.0)
    assert st2["eval_img_span_s"] == pytest.approx(60.200, abs=1e-3)
    assert st2["eval_span_met"] is True


def test_s50_armor_sdf_whitelist_and_isolation_profiles(tmp_path: Path) -> None:
    import generate_sim_assets as gsa
    import run_stage4_ablation as rsa

    chain = [
        ("angle15_large", "angle15_large"),
        ("sf_housing_small", "sf_housing_small"),
        ("sf_mount_recess", "sf_mount_recess"),
        ("sf_lightbar_small", "sf_lightbar_small"),
        ("sf_glyph_dotmatrix", "sf_glyph_dotmatrix"),
    ]
    dirs = {}
    for key, prof in chain + [("angle15", "angle15"), ("dotmatrix", "dotmatrix")]:
        rdir = tmp_path / key / "run"
        gsa.write_worlds(
            scene_name="rules_2027_8car",
            output_dir=rdir / "worlds",
            camera_profile="legacy_4p3m",
            lighting_profile="legacy",
            robot_profile=prof,
            models_out_dir=rdir / "models",
        )
        dirs[key] = rdir

    # Old A1->A2 and A2->A3 MUST be flagged as multi-attribute confounded
    conf_12 = rsa.verify_sdf_whitelist_diff(
        dirs["angle15_large"], dirs["angle15"], allowed_keys={"armor_plate_size"}, side="B"
    )
    assert conf_12["passed"] is False
    assert len(conf_12["unexpected_changes"]) >= 1

    conf_23 = rsa.verify_sdf_whitelist_diff(
        dirs["angle15"], dirs["dotmatrix"], allowed_keys={"armor_sticker_material"}, side="B"
    )
    assert conf_23["passed"] is False

    # Pure single-factor chain MUST pass each whitelist cleanly
    assert rsa.verify_sdf_whitelist_diff(dirs["angle15_large"], dirs["sf_housing_small"], allowed_keys={"armor_plate_size"}, side="B")["passed"] is True
    assert rsa.verify_sdf_whitelist_diff(dirs["sf_housing_small"], dirs["sf_mount_recess"], allowed_keys={"armor_mount_xyz"}, side="B")["passed"] is True
    assert rsa.verify_sdf_whitelist_diff(dirs["sf_mount_recess"], dirs["sf_lightbar_small"], allowed_keys={"armor_lightbar_size_and_offset"}, side="B")["passed"] is True
    assert rsa.verify_sdf_whitelist_diff(dirs["sf_lightbar_small"], dirs["sf_glyph_dotmatrix"], allowed_keys={"armor_sticker_material", "armor_sticker_scale", "material_sha256"}, side="B")["passed"] is True


def test_s50_visible_armor_plates_visible_unconditional(tmp_path: Path) -> None:
    import eval_e2_projection as e2
    import robot_profiles as rp
    import stage4_visibility_eval as sve

    cam = e2.PinholeCameraModel.from_profile("legacy_4p3m", "B")
    r1x, r1y = e2.world_xy_to_referee_cm(-1.0, -1.5)
    r4x, r4y = e2.world_xy_to_referee_cm(-1.0, 1.5)
    geom1 = rp.get_robot_geometry_spec("basic", "1")
    geom4 = rp.get_robot_geometry_spec("basic", "4")
    vis_scene = sve.VisibilityScene(cam, has_complete_field_geometry=True)
    frame_gt = {
        "R1": {"x_cm": r1x, "y_cm": r1y, "z_cm": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
        "R4": {"x_cm": r4x, "y_cm": r4y, "z_cm": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
    }
    vis_map = vis_scene.evaluate_frame_visibility(frame_gt, {"1": geom1, "4": geom4})
    assert vis_map["R1"]["armor_is_visible"] and vis_map["R4"]["armor_is_visible"]
    r1_corners = vis_map["R1"]["armors"]["front"]["corners_uv"]
    r1_arm_box = [
        min(p[0] for p in r1_corners),
        min(p[1] for p in r1_corners),
        max(p[0] for p in r1_corners),
        max(p[1] for p in r1_corners),
    ]
    n_r1_plates = len(sve._visible_plate_bboxes(vis_map["R1"]))
    n_r4_plates = len(sve._visible_plate_bboxes(vis_map["R4"]))
    assert n_r1_plates >= 1 and n_r4_plates >= 1

    _write_jsonl(tmp_path / "eval.gt.jsonl", [
        {"run_id": "t4", "sim_epoch": 1, "target": "R1", "stamp_ns": 1_000_000_000, **frame_gt["R1"]},
        {"run_id": "t4", "sim_epoch": 1, "target": "R4", "stamp_ns": 1_000_000_000, **frame_gt["R4"]},
    ])
    # Only R1 is detected & queried; R4 is completely undetected!
    _write_jsonl(tmp_path / "diag" / "diag_frames.jsonl", [
        {
            "run_id": "t4", "sim_epoch": 1, "proc_seq": 1, "image_stamp_ns": 1_000_000_000,
            "raw_car_detections": [{"box": list(vis_map["R1"]["bbox"]), "confidence": 0.9}],
            "tracks": [
                {
                    "track_id": 1, "observed": True, "car_box": list(vis_map["R1"]["bbox"]),
                    "armor_queried": True,
                    "armors": [{"raw_class_name": "R1", "confidence": 0.85, "box": r1_arm_box}],
                    "final_target": "R1", "final_state": "measured",
                }
            ],
        }
    ])
    _write_jsonl(tmp_path / "eval.jsonl", [
        {
            "run_id": "t4", "sim_epoch": 1, "proc_seq": 1, "image_stamp_ns": 1_000_000_000,
            "robots": {
                "R1": {"gt_status": "ok", "gt_selected_method": "exact", "state": "measured", "err_cm": 15.0},
                "R4": {"gt_status": "ok", "gt_selected_method": "exact", "state": "missing"},
            },
        }
    ])

    res = sve.evaluate_run_v2(
        tmp_path,
        side="B",
        robot_profile="basic",
        camera_profile="legacy_4p3m",
        has_complete_field_geometry=True,
    )
    en = res["slices"]["enemy"]
    assert en["visible_armor_plates_visible"] == n_r1_plates + n_r4_plates
    assert en["queried_visible_armor_plates"] == n_r1_plates
    assert en["visible_armor_plates_visible"] > en["queried_visible_armor_plates"]
    assert en["visible_armor_plates_matched"] == 1
    assert en["visible_armor_plate_hit_rate"]["rate"] == pytest.approx(1.0 / (n_r1_plates + n_r4_plates), abs=1e-6)
    assert en["queried_visible_armor_plate_hit_rate"]["rate"] == pytest.approx(1.0 / n_r1_plates, abs=1e-6)
    assert 0.0 <= en["visible_armor_plate_hit_rate"]["rate"] <= 1.0
