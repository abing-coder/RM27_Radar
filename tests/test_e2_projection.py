from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest


SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "sim" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import audit_field_terrain as aft  # noqa: E402
import eval_e2_projection as e2  # noqa: E402
import sim_camera_profiles as scp  # noqa: E402


def _hd_h_pair(side: str) -> np.ndarray:
    prof = scp.get_camera_profile("rm27_s98_hd_offset")
    return np.stack(
        [
            scp.compute_homography_for_profile(prof, side, z_plane=0.0),
            scp.compute_homography_for_profile(prof, side, z_plane=0.30),
        ],
        axis=0,
    )


def test_e2_camera_and_referee_coordinate_roundtrip() -> None:
    for side in ("B", "R"):
        cam = e2.PinholeCameraModel.from_gazebo_side(side)
        for wx, wy, wz in ((-6.0, 2.0, 0.0), (5.5, -2.0, 0.0), (0.0, 0.0, 0.30), (1.0, 2.0, 0.30)):
            uv = cam.project_world(wx, wy, wz)
            assert uv is not None
            rx, ry = e2.world_xy_to_referee_cm(wx, wy)
            wx2, wy2 = e2.referee_cm_to_world_xy(rx, ry)
            assert abs(wx2 - wx) < 1e-9
            assert abs(wy2 - wy) < 1e-9

            g0 = e2.Homography2LayerProjector(side, h_pair=_hd_h_pair(side))
            res = g0.project(uv[0], uv[1])
            assert res.ok
            assert res.referee_xy_cm is not None
            err = np.hypot(res.referee_xy_cm[0] - rx, res.referee_xy_cm[1] - ry)
            assert err < 1.0, f"G0 round-trip error too high on side={side}: {err}"


def test_e2_g1_local_planes_subcm_on_crowned_ground_and_elevated() -> None:
    for side in ("B", "R"):
        cam = e2.PinholeCameraModel.from_gazebo_side(side)
        g1 = e2.LocalTerrainPlanesProjector(cam, audit=None)
        for wx, wy, zone in ((-6.5, 2.0, "cad_0"), (6.5, -2.0, "cad_0"), (1.8, 2.5, "cad_8"), (-1.8, -2.5, "cad_8")):
            import sim_scenes

            wz = sim_scenes.surface_z_for_zone(wy, zone)
            uv = cam.project_world(wx, wy, wz)
            assert uv is not None
            r = g1.project(uv[0], uv[1])
            assert r.ok and r.referee_xy_cm is not None
            gt = e2.world_xy_to_referee_cm(wx, wy)
            assert np.hypot(r.referee_xy_cm[0] - gt[0], r.referee_xy_cm[1] - gt[1]) < 1.0


def test_e2_g2_open3d_raycast_accuracy_and_invalid_reasons() -> None:
    pytest.importorskip("open3d")
    audit = aft.FieldCollisionAudit(aft.OFFICIAL_MODEL_DIR, aft.BLUE_WORLD_PATH)
    bundle = e2.RayMeshOpen3DProjector.build_scene_from_audit(audit)

    for side in ("B", "R"):
        cam = e2.PinholeCameraModel.from_gazebo_side(side)
        g2 = e2.RayMeshOpen3DProjector(cam, bundle)

        # Sky ray must report no_hit
        sky = g2.project(float(cam.width // 2), 5.0)
        assert not sky.ok
        assert sky.invalid_reason == "no_hit"

        # Steep central obstacle / pillar ray must report steep_wall_or_obstacle
        wall_uv = cam.project_world(0.0, 0.0, 1.4)
        assert wall_uv is not None
        wall = g2.project(*wall_uv)
        assert not wall.ok
        assert wall.invalid_reason == "steep_wall_or_obstacle"

        # Ideal CAD drivable point round-trip must be sub-2cm
        pts = e2.filter_unoccluded_points(e2.sample_ideal_field_control_points(audit, cam), g2)
        assert len(pts) >= 40
        errs = []
        for p in pts[:40]:
            r = g2.project(p["u"], p["v"])
            if r.ok and r.referee_xy_cm is not None:
                errs.append(np.hypot(r.referee_xy_cm[0] - p["ref_xy"][0], r.referee_xy_cm[1] - p["ref_xy"][1]))
        assert len(errs) >= 35
        assert max(errs) < 2.0


def test_e2_from_gazebo_side_normalizes_blue_and_red() -> None:
    import numpy as np
    from eval_e2_projection import PinholeCameraModel

    cam_b = PinholeCameraModel.from_gazebo_side("B")
    cam_blue = PinholeCameraModel.from_gazebo_side("blue")
    cam_r = PinholeCameraModel.from_gazebo_side("R")
    cam_red = PinholeCameraModel.from_gazebo_side("red")
    assert np.allclose(cam_b.R_ow, cam_blue.R_ow)
    assert np.allclose(cam_b.t_ow, cam_blue.t_ow)
    assert np.allclose(cam_r.R_ow, cam_red.R_ow)
    assert np.allclose(cam_r.t_ow, cam_red.t_ow)


def test_e2_no_hardcoded_user_scratch_defaults() -> None:
    src = (Path(__file__).resolve().parents[1] / "sim" / "scripts" / "eval_e2_projection.py").read_text(encoding="utf-8")
    assert "/home/abing/.gemini/" not in src


def _make_g2_or_stub(cam, audit, g1):
    try:
        import open3d  # noqa: F401
        from eval_e2_projection import RayMeshOpen3DProjector

        return RayMeshOpen3DProjector(cam, RayMeshOpen3DProjector.build_scene_from_audit(audit))
    except ImportError:
        return g1


def test_e2_recorded_boxes_err_cm_mutation_invariant(tmp_path: Path) -> None:
    import json
    import audit_field_terrain as aft
    from eval_e2_projection import (
        Homography2LayerProjector,
        LocalTerrainPlanesProjector,
        PinholeCameraModel,
        benchmark_recorded_boxes,
    )

    cam_r = PinholeCameraModel.from_gazebo_side("R")
    g0 = Homography2LayerProjector("R", h_pair=_hd_h_pair("R"))
    audit = aft.FieldCollisionAudit(aft.OFFICIAL_MODEL_DIR, aft.BLUE_WORLD_PATH)
    g1 = LocalTerrainPlanesProjector(cam_r, audit=audit)
    g2 = _make_g2_or_stub(cam_r, audit, g1)

    from label_patrol_tracks_independent import project_gt_robot_bbox

    p_r1 = project_gt_robot_bbox(cam_r, 877.0, 490.0, -6.9)
    p_r3 = project_gt_robot_bbox(cam_r, 1170.0, 1020.0, 22.8)
    assert p_r1 is not None and p_r3 is not None

    gt_path = tmp_path / "eval.gt.jsonl"
    gt_rows = [
        {"run_id": "r1", "sim_epoch": 1, "side": "red", "target": "R1", "stamp_ns": 1_000_000_000, "x_cm": 877.0, "y_cm": 490.0, "z_cm": -6.9},
        {"run_id": "r1", "sim_epoch": 1, "side": "red", "target": "R3", "stamp_ns": 1_000_000_000, "x_cm": 1170.0, "y_cm": 1020.0, "z_cm": 22.8},
    ]
    gt_path.write_text("\n".join(json.dumps(r) for r in gt_rows) + "\n", encoding="utf-8")

    b1 = p_r1["bbox"]
    b3 = p_r3["bbox"]
    diag_path = tmp_path / "diag_frames.jsonl"
    diag_row = {
        "run_id": "r1",
        "sim_epoch": 1,
        "proc_seq": 1,
        "rx_seq": 1,
        "image_stamp_ns": 1_000_000_000,
        "side": "red",
        "tracks": [
            {
                "track_id": 1,
                "observed": True,
                "car_box": list(b1),
                "proj_input_px": [0.5 * (b1[0] + b1[2]), b1[1] + 0.92 * (b1[3] - b1[1])],
                "box_bottom_foot_px": [0.5 * (b1[0] + b1[2]), b1[3]],
                "raw_proj_referee_xy": [880.0, 492.0],
                "filtered_referee_xy": [882.0, 491.0],
                "final_target": "R1",
                "final_state": "measured",
            },
            {
                "track_id": 2,
                "observed": True,
                "car_box": list(b3),
                "proj_input_px": [0.5 * (b3[0] + b3[2]), b3[1] + 0.92 * (b3[3] - b3[1])],
                "box_bottom_foot_px": [0.5 * (b3[0] + b3[2]), b3[3]],
                "raw_proj_referee_xy": [1165.0, 1025.0],
                "filtered_referee_xy": [1160.0, 1022.0],
                "final_target": "R7",
                "final_state": "measured",
            },
        ],
    }
    diag_path.write_text(json.dumps(diag_row) + "\n", encoding="utf-8")

    eval_a = tmp_path / "eval_a.jsonl"
    eval_b = tmp_path / "eval_b.jsonl"
    base_eval = {
        "run_id": "r1",
        "sim_epoch": 1,
        "proc_seq": 1,
        "rx_seq": 1,
        "image_stamp_ns": 1_000_000_000,
        "side": "red",
        "robots": {
            "R1": {"state": "measured", "vis_xy": [882.0, 491.0], "gt_xy": [877.0, 490.0], "err_cm": 5.1},
            "R3": {"state": "missing", "vis_xy": None, "gt_xy": [1170.0, 1020.0], "err_cm": None},
            "R7": {"state": "measured", "vis_xy": [1160.0, 1022.0], "gt_xy": [500.0, 900.0], "err_cm": 671.0},
        },
    }
    eval_a.write_text(json.dumps(base_eval) + "\n", encoding="utf-8")
    mut_eval = json.loads(json.dumps(base_eval))
    mut_eval["robots"]["R1"]["err_cm"] = 999.0
    mut_eval["robots"]["R7"]["err_cm"] = None
    eval_b.write_text(json.dumps(mut_eval) + "\n", encoding="utf-8")

    res_a = benchmark_recorded_boxes("R", g0, g1, g2, patrol_runs=[("R", diag_path, eval_a, gt_path)])
    res_b = benchmark_recorded_boxes("R", g0, g1, g2, patrol_runs=[("R", diag_path, eval_b, gt_path)])
    assert res_a["status"] == "ok"
    assert res_a["samples"] == 2
    assert res_a["level4_same_px_092"] == res_b["level4_same_px_092"]
    assert res_a["common_valid_092"] == res_b["common_valid_092"]


def test_e2_five_tuple_join_rejects_misaligned_run_or_epoch(tmp_path: Path) -> None:
    import json
    from eval_e2_projection import index_eval_rows_5tuple

    eval_path = tmp_path / "eval.jsonl"
    eval_path.write_text(
        json.dumps({"run_id": "runA", "sim_epoch": 1, "proc_seq": 10, "rx_seq": 10, "image_stamp_ns": 5000, "robots": {}})
        + "\n",
        encoding="utf-8",
    )
    idx = index_eval_rows_5tuple(eval_path)
    assert ("runA", 1, 10, 10, 5000) in idx
    assert ("runB", 1, 10, 10, 5000) not in idx
    assert ("runA", 2, 10, 10, 5000) not in idx
    assert ("runA", 1, 10, 10, 5001) not in idx


def test_e2_missing_inputs_not_run_status_and_cli_fails(tmp_path: Path) -> None:
    import pytest
    import audit_field_terrain as aft
    from eval_e2_projection import (
        Homography2LayerProjector,
        LocalTerrainPlanesProjector,
        PinholeCameraModel,
        benchmark_recorded_boxes,
        main,
    )

    cam = PinholeCameraModel.from_gazebo_side("R")
    g0 = Homography2LayerProjector("R", h_pair=_hd_h_pair("R"))
    audit = aft.FieldCollisionAudit(aft.OFFICIAL_MODEL_DIR, aft.BLUE_WORLD_PATH)
    g1 = LocalTerrainPlanesProjector(cam, audit=audit)
    g2 = _make_g2_or_stub(cam, audit, g1)
    res = benchmark_recorded_boxes("R", g0, g1, g2, e1a_root=tmp_path / "nonexistent")
    assert res["status"] == "not_run_missing_input"
    assert res["samples"] == 0

    with pytest.raises((FileNotFoundError, SystemExit)):
        main(["--out-dir", str(tmp_path / "out"), "--e1a-root", str(tmp_path / "nonexistent")])
