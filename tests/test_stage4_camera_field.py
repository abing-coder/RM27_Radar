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


def test_p1_sim_radar_defaults_to_high_fidelity_match_2027() -> None:
    sh_path = REPO_ROOT / "scripts" / "sim_radar.sh"
    sh_text = sh_path.read_text(encoding="utf-8")
    assert 'SCENE="match_2027"' in sh_text
    assert 'ROBOT_PROFILE="shared_2026"' in sh_text
    assert 'CAMERA_PROFILE="rm27_s98_hd_offset"' in sh_text
    assert 'LIGHTING_PROFILE="realistic"' in sh_text
    help_proc = subprocess.run(
        ["bash", str(sh_path), "--help"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "match_2027 (default" in help_proc.stdout
    assert "rm27_s98_hd_offset (default)" in help_proc.stdout
    assert "shared_2026 (default" in help_proc.stdout
    assert "realistic (default" in help_proc.stdout


def test_p1_shared_camera_profiles_and_s98_geometry() -> None:
    import sim_camera_profiles as scp

    assert scp.list_camera_profiles() == ["rm27_s98_hd_offset", "rm27_s98_hd", "rm27_s98_hd_blind"]
    s98 = scp.get_camera_profile("rm27_s98_hd")
    assert s98.source_status == "assumed_from_rmuc2027_fig4_18_19_and_s98"
    assert s98.has_pedestal is True
    assert s98.width == 3200 and s98.height == 2000
    assert s98.poses["blue"] == (14.68, 0.0, 3.78, 0.0, 0.34, math.pi)
    assert s98.poses["red"] == (-14.68, 0.0, 3.78, 0.0, 0.34, 0.0)
    assert s98.pedestal_spec["deck_z_m"] == pytest.approx(2.40, abs=1e-6)
    assert s98.pedestal_spec["railing_top_z_m"] == pytest.approx(3.50, abs=1e-6)
    assert s98.pedestal_spec["platform_len_y_m"] == pytest.approx(3.40, abs=1e-6)
    assert s98.pedestal_spec["platform_width_x_m"] == pytest.approx(1.16, abs=1e-6)
    assert s98.pedestal_spec["sensor_top_z_m"] <= 2.40 + 1.50 + 1e-6

    off = scp.get_camera_profile("rm27_s98_hd_offset")
    assert off.poses["blue"][1] == pytest.approx(0.85, abs=1e-6)
    assert off.poses["red"][1] == pytest.approx(-0.85, abs=1e-6)


def test_p1_isolated_calibration_and_pinhole_profile_sync(tmp_path: Path) -> None:
    import eval_e2_projection as e2
    import generate_sim_assets as gsa

    with pytest.raises(ValueError, match="output_dir|isolated"):
        gsa.write_worlds(output_dir=None, scene_name="match_2027", camera_profile="rm27_s98_hd")

    out_dir = tmp_path / "s98_worlds"
    gsa.write_worlds(output_dir=out_dir, scene_name="match_2027", camera_profile="rm27_s98_hd")

    assert (out_dir / "arrays_sim_blue.npy").is_file()
    assert (out_dir / "arrays_sim_red.npy").is_file()
    assert (out_dir / "camera_profile.json").is_file()
    assert (out_dir / "rmuc2027_radar_blue.world").is_file()
    assert (out_dir / "rmuc2027_radar_red.world").is_file()

    meta = json.loads((out_dir / "camera_profile.json").read_text(encoding="utf-8"))
    assert meta["profile"] == "rm27_s98_hd"
    assert meta["source_status"] == "assumed_from_rmuc2027_fig4_18_19_and_s98"

    for side_char, side_key in (("B", "blue"), ("R", "red")):
        cam = e2.PinholeCameraModel.from_profile("rm27_s98_hd", side_char)
        h_arr = np.load(out_dir / f"arrays_sim_{side_key}.npy")
        g0 = e2.Homography2LayerProjector(side_char, h_pair=h_arr)
        for wx, wy, wz in ((-5.0, 1.5, 0.0), (5.0, -1.5, 0.0), (0.0, 0.0, 0.30)):
            uv = cam.project_world(wx, wy, wz)
            assert uv is not None
            res = g0.project(uv[0], uv[1])
            assert res.ok and res.referee_xy_cm is not None
            rx, ry = e2.world_xy_to_referee_cm(wx, wy)
            u_rec = uv[0]
            if wz == 0.0 and not g0.mask_img[int(g0._apply_h(g0.H_ground, u_rec, uv[1])[1]), int(g0._apply_h(g0.H_ground, u_rec, uv[1])[0])].any():
                assert np.hypot(res.referee_xy_cm[0] - rx, res.referee_xy_cm[1] - ry) < 1e-2


def test_p1_pedestal_railing_occlusion_and_metrics() -> None:
    import sim_camera_profiles as scp

    s98 = scp.get_camera_profile("rm27_s98_hd")
    noped = scp.RM27_S98_NOPEDESTAL_PROFILE

    world_s98 = scp.pedestal_occlusion_metrics("B", s98)
    world_noped = scp.pedestal_occlusion_metrics("B", noped)
    assert world_s98["has_pedestal"] is True
    assert world_s98["near_blind_x_world_m"] is not None
    assert world_s98["railing_occluded_rays"] > 0
    assert world_s98["opp_small_armor_width_px"] > 0.0
    assert world_noped["has_pedestal"] is False
    assert world_noped["railing_occluded_rays"] == 0
