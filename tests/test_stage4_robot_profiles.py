from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "sim" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


def test_p3_robot_profiles_shared_2026_and_fail_fast_on_missing_cache(tmp_path: Path) -> None:
    import generate_sim_assets as gsa
    import robot_profiles as rp

    spec = rp.get_robot_geometry_spec("shared_2026", "1")
    assert spec.is_cad_backed is True
    assert len(spec.armor_mounts_local) == 4
    for retired in ("basic", "cad", "cad_mat"):
        with pytest.raises(ValueError, match="shared_2026"):
            rp.get_robot_geometry_spec(retired, "1")

    empty_cache = tmp_path / "empty_cache"
    empty_cache.mkdir()
    with pytest.raises(FileNotFoundError, match="convert_shared_robot"):
        gsa.write_worlds(
            output_dir=tmp_path / "w",
            scene_name="match_2027",
            robot_profile="shared_2026",
            models_out_dir=tmp_path / "m",
            asset_cache_dir=empty_cache,
        )


def test_p3_terrain_audit_uses_shared_2026_geometry() -> None:
    import audit_field_terrain as aft
    import robot_profiles as rp

    eng = aft.FieldCollisionAudit()
    geom = rp.get_robot_geometry_spec("shared_2026", "1")
    res = aft.audit_pose_3d(eng, -9.6, -2.45, 0.0, robot_geom=geom)
    assert len(res["wheel_supports"]) >= 5

    rep = aft.audit_all(step_m=0.10, scene="match_2027", robot_profile="shared_2026")
    assert rep["robot_profile"] == "shared_2026"
    assert rep["all_passed"] is True
    assert rep["inter_robot_separation"]["passed"] is True


def test_p3_independent_labeler_6dof_and_armor_px_width(tmp_path: Path) -> None:
    import eval_e2_projection as e2
    import label_patrol_tracks_independent as lpt
    import robot_profiles as rp

    cam_b = e2.PinholeCameraModel.from_profile("rm27_s98_hd", "B")
    g1 = rp.get_robot_geometry_spec("shared_2026", "1")

    p1 = lpt.project_gt_robot_bbox(cam_b, 800.0, 500.0, 0.0, roll=0.02, pitch=-0.01, yaw=0.45, robot_geom=g1)
    p2 = lpt.project_gt_robot_bbox(cam_b, 800.0, 500.0, 0.0, roll=0.02, pitch=-0.01, yaw=1.35, robot_geom=g1)
    assert p1 is not None and p2 is not None
    assert p1["bbox"] != p2["bbox"]
    assert p1["max_armor_width_px"] > 0.0
    assert p1["max_armor_width_px"] < 240.0

    gt_path = tmp_path / "eval.gt.jsonl"
    gt_path.write_text(
        json.dumps({"target": "R1", "stamp_ns": 1_000_000_000, "x_cm": 800.0, "y_cm": 500.0, "z_cm": 0.0, "roll": 0.02, "pitch": -0.01, "yaw": 0.45}) + "\n",
        encoding="utf-8",
    )
    diag_path = tmp_path / "diag.jsonl"
    diag_path.write_text(
        json.dumps({
            "proc_seq": 1,
            "side": "blue",
            "image_stamp_ns": 1_000_000_000,
            "tracks": [{"track_id": 1, "observed": True, "car_box": list(p1["bbox"])}],
        }) + "\n",
        encoding="utf-8",
    )
    out_path = tmp_path / "labels.jsonl"
    summary = lpt.label_patrol_sequence(
        diag_path,
        gt_path,
        out_path,
        side="B",
        robot_profile="shared_2026",
        camera_profile="rm27_s98_hd",
    )
    assert summary["judgeable_roster"] == 1
    row = json.loads(out_path.read_text(encoding="utf-8").strip())
    assert row["tracks"]["1"]["true_label"] == "R1"
    assert row["tracks"]["1"]["expected_armor_width_px"] > 0.0
