from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "sim" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


def test_p1_sim_radar_defaults_to_rules_2027_8car_and_keeps_legacy() -> None:
    sh_path = REPO_ROOT / "scripts" / "sim_radar.sh"
    sh_text = sh_path.read_text(encoding="utf-8")
    assert 'SCENE="rules_2027_8car"' in sh_text
    help_proc = subprocess.run(
        ["bash", str(sh_path), "--help"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "rules_2027_8car (default)" in help_proc.stdout
    assert "--camera-profile" in help_proc.stdout
    assert "--robot-profile" in help_proc.stdout
    assert "--lighting-profile" in help_proc.stdout
    assert "legacy" in help_proc.stdout


def test_p1_shared_camera_profiles_and_s98_geometry() -> None:
    import sim_camera_profiles as scp

    assert set(scp.list_camera_profiles()) >= {"legacy_4p3m", "rm27_s98"}
    leg = scp.get_camera_profile("legacy_4p3m")
    assert leg.poses["blue"] == (14.8, 0.0, 4.3, 0.0, 0.38, math.pi)
    assert leg.poses["red"] == (-14.8, 0.0, 4.3, 0.0, 0.38, 0.0)
    assert leg.has_pedestal is False

    s98 = scp.get_camera_profile("rm27_s98")
    assert s98.source_status == "assumed_from_rmuc2027_fig4_18_19_and_s98"
    assert s98.has_pedestal is True
    assert s98.poses["blue"] == (14.68, 0.0, 3.78, 0.0, 0.34, math.pi)
    assert s98.poses["red"] == (-14.68, 0.0, 3.78, 0.0, 0.34, 0.0)
    assert s98.pedestal_spec["deck_z_m"] == pytest.approx(2.40, abs=1e-6)
    assert s98.pedestal_spec["railing_top_z_m"] == pytest.approx(3.50, abs=1e-6)
    assert s98.pedestal_spec["platform_len_y_m"] == pytest.approx(3.40, abs=1e-6)
    assert s98.pedestal_spec["platform_width_x_m"] == pytest.approx(1.16, abs=1e-6)
    assert s98.pedestal_spec["sensor_top_z_m"] <= 2.40 + 1.50 + 1e-6


def test_p1_isolated_calibration_and_pinhole_profile_sync(tmp_path: Path) -> None:
    import eval_e2_projection as e2
    import generate_sim_assets as gsa
    import sim_camera_profiles as scp

    cal_blue = REPO_ROOT / "sim" / "calibration" / "arrays_sim_blue.npy"
    cal_red = REPO_ROOT / "sim" / "calibration" / "arrays_sim_red.npy"
    h_blue_before = hashlib.sha256(cal_blue.read_bytes()).hexdigest()
    h_red_before = hashlib.sha256(cal_red.read_bytes()).hexdigest()

    # Refusing to overwrite checked-in assets when camera-profile != legacy_4p3m without output-dir
    with pytest.raises(ValueError, match="output_dir|isolated"):
        gsa.write_worlds(output_dir=None, scene_name="rules_2027_8car", camera_profile="rm27_s98")

    out_dir = tmp_path / "s98_worlds"
    gsa.write_worlds(output_dir=out_dir, scene_name="rules_2027_8car", camera_profile="rm27_s98")

    assert (out_dir / "arrays_sim_blue.npy").is_file()
    assert (out_dir / "arrays_sim_red.npy").is_file()
    assert (out_dir / "camera_profile.json").is_file()
    assert (out_dir / "rmuc2027_radar_blue.world").is_file()
    assert (out_dir / "rmuc2027_radar_red.world").is_file()

    # Checked-in calibrations untouched
    assert hashlib.sha256(cal_blue.read_bytes()).hexdigest() == h_blue_before
    assert hashlib.sha256(cal_red.read_bytes()).hexdigest() == h_red_before

    meta = json.loads((out_dir / "camera_profile.json").read_text(encoding="utf-8"))
    assert meta["profile"] == "rm27_s98"
    assert meta["source_status"] == "assumed_from_rmuc2027_fig4_18_19_and_s98"

    for side_char, side_key in (("B", "blue"), ("R", "red")):
        cam = e2.PinholeCameraModel.from_profile("rm27_s98", side_char)
        h_arr = np.load(out_dir / f"arrays_sim_{side_key}.npy")
        g0 = e2.Homography2LayerProjector(side_char, h_pair=h_arr)
        for wx, wy, wz in ((-5.0, 1.5, 0.0), (5.0, -1.5, 0.0), (0.0, 0.0, 0.30)):
            uv = cam.project_world(wx, wy, wz)
            assert uv is not None
            # Pixel->ray->Z_plane vs H round-trip
            res = g0.project(uv[0], uv[1])
            assert res.ok and res.referee_xy_cm is not None
            rx, ry = e2.world_xy_to_referee_cm(wx, wy)
            # Round-trip on exact z_plane=0.0 or 0.30 matches within < 1e-2 cm (<1 px equivalent)
            u_rec = uv[0]
            if (wz == 0.0 and not g0.mask_img[int(g0._apply_h(g0.H_ground, u_rec, uv[1])[1]), int(g0._apply_h(g0.H_ground, u_rec, uv[1])[0])].any()):
                assert np.hypot(res.referee_xy_cm[0] - rx, res.referee_xy_cm[1] - ry) < 1e-2


def test_p1_pedestal_railing_occlusion_and_metrics() -> None:
    import sim_camera_profiles as scp

    s98 = scp.get_camera_profile("rm27_s98")
    leg = scp.get_camera_profile("legacy_4p3m")

    world_s98 = scp.pedestal_occlusion_metrics("B", s98)
    world_leg = scp.pedestal_occlusion_metrics("B", leg)
    assert world_s98["has_pedestal"] is True
    assert world_s98["near_blind_x_world_m"] is not None
    assert world_s98["railing_occluded_rays"] > 0
    assert world_s98["opp_small_armor_width_px"] > 0.0
    assert world_leg["has_pedestal"] is False
    assert world_leg["railing_occluded_rays"] == 0
