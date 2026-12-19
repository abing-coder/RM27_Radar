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


def test_p3_robot_profiles_distinct_per_role_and_fail_fast_on_missing_cache(tmp_path: Path) -> None:
    import generate_sim_assets as gsa
    import robot_profiles as rp

    specs = {r: rp.get_robot_geometry_spec("cad", r) for r in ("1", "3", "4", "7")}
    # Must NOT have identical AABB, wheel contacts, or armor mounts across 1, 3, 4, 7
    spans = {r: tuple(round(bmax - bmin, 4) for bmin, bmax in zip(s.bbox_min_xyz, s.bbox_max_xyz)) for r, s in specs.items()}
    assert len(set(spans.values())) == 4, f"Expected 4 distinct CAD silhouettes (incl. 3 vs 4), got {spans}"
    assert specs["3"].bbox_max_xyz != specs["4"].bbox_max_xyz or specs["3"].wheel_contacts_local != specs["4"].wheel_contacts_local
    assert specs["1"].swept_radius_m > specs["3"].swept_radius_m
    assert specs["7"].armor_mounts_local != specs["1"].armor_mounts_local

    # Missing external converted cache must fail fast with explicit path + conversion command, never silently fall back
    empty_cache = tmp_path / "empty_cache"
    empty_cache.mkdir()
    with pytest.raises(FileNotFoundError, match="convert_cad_robots"):
        gsa.write_worlds(
            output_dir=tmp_path / "w",
            scene_name="rules_2027_8car",
            robot_profile="cad",
            models_out_dir=tmp_path / "m",
            asset_cache_dir=empty_cache,
        )


def test_p3_terrain_audit_uses_per_role_geometry_under_cad() -> None:
    import audit_field_terrain as aft
    import robot_profiles as rp

    eng = aft.FieldCollisionAudit()
    r1_geom = rp.get_robot_geometry_spec("cad", "1")
    r7_geom = rp.get_robot_geometry_spec("cad", "7")
    res_bad_basic = aft.audit_pose_3d(eng, -7.5, -1.6, 0.0, robot_geom=r1_geom)
    assert len(res_bad_basic["wheel_supports"]) >= 5
    # Under cad, audit uses role-specific headroom (different from legacy 0.58 if role is tall hero/sentry)
    assert r1_geom.required_headroom_m != r7_geom.required_headroom_m

    rep = aft.audit_all(step_m=0.10, scene="rules_2027_8car", robot_profile="cad")
    assert rep["robot_profile"] == "cad"
    assert rep["all_passed"] is True
    assert rep["inter_robot_separation"]["passed"] is True


def test_p3_independent_labeler_6dof_per_role_and_armor_px_width(tmp_path: Path) -> None:
    import eval_e2_projection as e2
    import label_patrol_tracks_independent as lpt
    import robot_profiles as rp

    cam_b = e2.PinholeCameraModel.from_profile("rm27_s98", "B")
    g1 = rp.get_robot_geometry_spec("cad", "1")
    g3 = rp.get_robot_geometry_spec("cad", "3")

    # Same world center, rotated 6-DOF pose -> distinct projected bboxes and valid armor pixel width estimate
    p1 = lpt.project_gt_robot_bbox(cam_b, 800.0, 500.0, 0.0, roll=0.02, pitch=-0.01, yaw=0.45, robot_geom=g1)
    p3 = lpt.project_gt_robot_bbox(cam_b, 800.0, 500.0, 0.0, roll=0.02, pitch=-0.01, yaw=0.45, robot_geom=g3)
    assert p1 is not None and p3 is not None
    assert p1["bbox"] != p3["bbox"]
    assert p1["max_armor_width_px"] > 0.0
    assert p1["max_armor_width_px"] < 120.0

    # Sequence labeling carries armor width metadata cleanly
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
        robot_profile="cad",
        camera_profile="rm27_s98",
    )
    assert summary["judgeable_roster"] == 1
    row = json.loads(out_path.read_text(encoding="utf-8").strip())
    assert row["tracks"]["1"]["true_label"] == "R1"
    assert row["tracks"]["1"]["expected_armor_width_px"] > 0.0
