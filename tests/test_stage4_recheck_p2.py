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
            robot_profile="shared_2026",
            camera_profile="rm27_s98_hd_offset",
            require_isolated_cal=True,
        )

    # Verify sim_radar.sh always checks isolated calibration metadata and SHA-256 checksums.
    sh_txt = (REPO_ROOT / "scripts" / "sim_radar.sh").read_text(encoding="utf-8")
    assert "missing isolated calibration artifact" in sh_txt
    assert "camera_profile.json mismatch" in sh_txt
    assert "calibration checksum mismatch" in sh_txt


def test_p2_railing_positive_control_detects_in_fov_occlusion() -> None:
    import sim_camera_profiles as scp

    pos_prof = scp.RM27_S98_RAILING_POSITIVE_TEST_PROFILE
    noped_prof = scp.RM27_S98_NOPEDESTAL_PROFILE
    s98_prof = scp.get_camera_profile("rm27_s98_hd")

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
