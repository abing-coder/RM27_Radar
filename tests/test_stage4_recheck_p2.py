from __future__ import annotations

import json
import sys
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "sim" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


def test_p2_non_default_camera_missing_calibration_fails_fast(tmp_path: Path) -> None:
    import stage4_visibility_eval as sve

    run_dir = tmp_path / "run_missing_cal"
    run_dir.mkdir(parents=True)
    (run_dir / "eval.jsonl").write_text("", encoding="utf-8")
    (run_dir / "eval.gt.jsonl").write_text("", encoding="utf-8")
    (run_dir / "diag").mkdir()
    (run_dir / "diag" / "diag_frames.jsonl").write_text("", encoding="utf-8")

    with pytest.raises(FileNotFoundError, match="isolated calibration|arrays_sim_blue"):
        sve.evaluate_run_v2(
            run_dir,
            side="B",
            robot_profile="basic",
            camera_profile="rm27_s98",
            require_isolated_cal=True,
        )

    # Verify sim_radar.sh contains the exact fail-fast guard and rejects missing isolated npy
    sh_txt = (REPO_ROOT / "scripts" / "sim_radar.sh").read_text(encoding="utf-8")
    assert 'if [[ "$CAMERA_PROFILE" != "legacy_4p3m" && -z "$WORLD_FILE_OVERRIDE" ]]; then' in sh_txt
    assert "refusing fallback to legacy calibration" in sh_txt

    probe = (
        'CAMERA_PROFILE="rm27_s98"; WORLD_FILE_OVERRIDE=""; RUN_DIR="$1"; '
        'if [[ "$CAMERA_PROFILE" != "legacy_4p3m" && -z "$WORLD_FILE_OVERRIDE" ]]; then '
        'if [[ ! -f "$RUN_DIR/worlds/arrays_sim_blue.npy" || ! -f "$RUN_DIR/worlds/arrays_sim_red.npy" ]]; then '
        'echo "missing_cal" >&2; exit 1; fi; fi'
    )
    proc = subprocess.run(["bash", "-c", probe, "_", str(tmp_path / "empty_run")], capture_output=True, text=True)
    assert proc.returncode == 1
    assert "missing_cal" in proc.stderr


def test_p2_railing_positive_control_detects_in_fov_occlusion() -> None:
    import sim_camera_profiles as scp

    pos_prof = scp.get_camera_profile("rm27_s98_railing_positive_test")
    noped_prof = scp.get_camera_profile("rm27_s98_nopedestal")
    s98_prof = scp.get_camera_profile("rm27_s98")

    assert pos_prof.poses["blue"][2] < s98_prof.poses["blue"][2]
    assert noped_prof.poses == s98_prof.poses
    assert noped_prof.has_pedestal is False
    assert s98_prof.has_pedestal is True

    m_pos = scp.pedestal_occlusion_metrics("blue", pos_prof)
    m_noped = scp.pedestal_occlusion_metrics("blue", noped_prof)
    assert m_pos["in_fov_occluded_rays"] > 0
    assert m_pos["railing_occluded_rays"] > 0
    assert m_noped["in_fov_occluded_rays"] == 0
    assert m_noped["railing_occluded_rays"] == 0


def test_p2_single_factor_sdf_diffs(tmp_path: Path) -> None:
    import generate_sim_assets as gsa
    import run_stage4_ablation as rsa

    specs = [
        ("SF_A0_basic_25deg_large", "basic", "legacy_4p3m", "legacy"),
        ("SF_A1_basic_15deg_large", "angle15_large", "legacy_4p3m", "legacy"),
        ("SF_A2_basic_15deg_small", "angle15", "legacy_4p3m", "legacy"),
        ("SF_A3_basic_15deg_dotmatrix", "dotmatrix", "legacy_4p3m", "legacy"),
        ("SF_C0_s98_nopedestal", "basic", "rm27_s98_nopedestal", "legacy"),
        ("SF_C1_s98_withpedestal", "basic", "rm27_s98", "legacy"),
    ]
    results = []
    for vid, rprof, cprof, lprof in specs:
        vdir = tmp_path / vid
        rdir = vdir / "run"
        gsa.write_worlds(
            scene_name="rules_2027_8car",
            output_dir=rdir / "worlds",
            camera_profile=cprof,
            lighting_profile=lprof,
            robot_profile=rprof,
            models_out_dir=(rdir / "models" if rprof != "basic" else None),
        )
        var = rsa.AblationVariant(vid, "", "B", "rules_2027_8car", rprof, cprof, lprof, True, 20.0, 22, 5.5, 60.0, 201, 19201)
        results.append({"variant_id": vid, "sdf_params": rsa.extract_sdf_summary(vdir, var)})

    diffs = rsa.compute_sdf_diffs(results)
    # basic -> angle15_large: tilt only, plate size and mount xyz unchanged
    d_tilt = diffs["SF_A0_basic_25deg_large__vs__SF_A1_basic_15deg_large"]
    assert set(d_tilt.keys()) == {"armor_tilt_deg"}
    assert d_tilt["armor_tilt_deg"]["from"] == pytest.approx(25.21, abs=0.05)
    assert d_tilt["armor_tilt_deg"]["to"] == pytest.approx(15.0, abs=0.05)

    # angle15_large -> angle15: size & mount only, tilt remains 15.0 deg, still legacy sticker
    d_size = diffs["SF_A1_basic_15deg_large__vs__SF_A2_basic_15deg_small"]
    assert "armor_tilt_deg" not in d_size
    assert "uses_dotmatrix_material" not in d_size
    assert d_size["armor_size_wh_m"]["from"] == [0.195, 0.155]
    assert d_size["armor_size_wh_m"]["to"] == [0.14, 0.125]

    # angle15 -> dotmatrix: adds dot-matrix screen/material only, keeping 15.0 deg and 140x125mm
    d_dm = diffs["SF_A2_basic_15deg_small__vs__SF_A3_basic_15deg_dotmatrix"]
    assert set(d_dm.keys()) == {"uses_dotmatrix_material"}
    assert d_dm["uses_dotmatrix_material"] == {"from": False, "to": True}

    # rm27_s98_nopedestal -> rm27_s98: pedestal/railing only, identical camera pose/FOV/resolution
    d_ped = diffs["SF_C0_s98_nopedestal__vs__SF_C1_s98_withpedestal"]
    assert set(d_ped.keys()) == {"has_pedestal_model"}
    assert d_ped["has_pedestal_model"] == {"from": False, "to": True}


def test_p2_gzserver_pid_matcher_skips_xvfb_wrapper() -> None:
    import run_stage4_ablation as rsa

    world_path = Path("/tmp/run_abc/worlds/rmuc2027_radar_blue.world")
    lines = [
        f"1001 12.0 4096 xvfb-run /bin/sh /usr/bin/xvfb-run -a gzserver {world_path}",
        f"1002 0.1 2048 bash bash -c gzserver {world_path}",
        f"1003 185.5 524288 gzserver gzserver --verbose -s libgazebo_ros_init.so {world_path}",
        "1004 95.0 262144 radar_vision_cpp ./cpp/build/radar_vision_cpp --config /tmp/s4-V6_blue/cfg.yaml",
        "1005 150.0 409600 gzserver gzserver /tmp/other_run/worlds/rmuc2027_radar_red.world",
    ]
    hits = [rsa._match_ps_line(ln, "s4-V6_blue", world_path=world_path) for ln in lines]
    assert hits[0] is None
    assert hits[1] is None
    assert hits[2] == ("gz", 1003, 185.5, 512.0)
    assert hits[3] == ("cpp", 1004, 95.0, 256.0)
    assert hits[4] is None


def test_p2_suite_builders_are_isolated() -> None:
    import run_stage4_ablation as rsa

    sf = rsa.build_single_factor_variants()
    assert len(sf) == 10
    assert len({v.ros_domain_id for v in sf}) == 10
    assert len({v.gazebo_port for v in sf}) == 10
    assert "3.78m" in {v.variant_id: v for v in rsa.build_ablation_variants()}["V5_basic_s98cam"].description

    v6 = rsa.build_v6_recheck_variants()
    assert len(v6) == 12
    assert len({v.ros_domain_id for v in v6}) == 12
    assert len({v.gazebo_port for v in v6}) == 12
    patrols = [v for v in v6 if not v.freeze]
    assert len(patrols) == 6
    assert all(v.min_sim_elapsed_s >= 60.0 for v in patrols)
    assert all(v.max_wall_s >= 200.0 for v in patrols)
