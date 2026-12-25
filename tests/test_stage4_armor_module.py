from __future__ import annotations

import hashlib
import json
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "sim" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


def test_p2_retired_armor_profiles_rejected() -> None:
    import generate_sim_assets as gsa
    import robot_profiles as rp

    assert rp.list_robot_profiles() == ["shared_2026"]
    for retired in ("basic", "angle15", "dotmatrix", "cad", "cad_mat"):
        with pytest.raises(ValueError, match="shared_2026"):
            rp.get_robot_geometry_spec(retired, "3")
        with pytest.raises(ValueError, match="shared_2026"):
            gsa.write_robot_models(models_out_dir=REPO_ROOT / "sim" / "_unused", robot_profile=retired)


def test_p2_armor_module_s120_s130_geometry_and_dotmatrix(tmp_path: Path) -> None:
    import robot_profiles as rp
    import sim_armor_module as sam

    cfg = sam.ArmorModuleConfig()
    assert math.isclose(abs(cfg.pitch_rad), math.radians(15.0), abs_tol=1e-6)
    assert cfg.plate_w == pytest.approx(0.140, abs=1e-4)
    assert cfg.plate_h == pytest.approx(0.125, abs=1e-4)
    assert cfg.is_official_glyph is False
    assert cfg.pattern_version == "sim_approx_dotmatrix_v1"

    spec = rp.get_robot_geometry_spec("shared_2026", "3")
    checks = sam.verify_armor_mounts_s120_s130(spec.armor_mounts_local, bumper_half_xy=spec.bumper_half_xy, role="3")
    assert checks["passed"] is True
    for face_name, info in checks["faces"].items():
        assert info["normal_to_up_deg"] == pytest.approx(75.0, abs=0.01), face_name
        assert info["xy_dir_err_deg"] < 0.01, face_name
        assert 0.0 < info["lower_edge_z_m"] <= 0.40, face_name
        assert info["recessed_behind_bumper"] is True, face_name
    assert checks["lower_edge_spread_m"] <= 0.10

    assets_dir = tmp_path / "armor_assets"
    meta = sam.write_dotmatrix_armor_assets(assets_dir, config=cfg)
    assert meta["is_official_glyph"] is False
    assert meta["pattern_version"] == "sim_approx_dotmatrix_v1"
    for d in ("1", "3", "4", "7"):
        tex_p = assets_dir / "textures" / f"rm27_dotmatrix_{d}.png"
        assert tex_p.is_file()
        img = cv2.imread(str(tex_p))
        assert img is not None and img.shape == (256, 256, 3)
    mat_txt = (assets_dir / "scripts" / "rm27_dotmatrix.material").read_text(encoding="utf-8")
    assert "RM27/DotMatrixNum7" in mat_txt
    assert "RM27/RedLightBar" in mat_txt
    assert "RM27/BlueLightBar" in mat_txt


def test_p2_isolated_shared_2026_generation_keeps_repo_untouched(tmp_path: Path) -> None:
    import generate_sim_assets as gsa

    repo_mat = REPO_ROOT / "sim" / "gazebo" / "models" / "rm_field" / "materials" / "scripts" / "rm_field.material"
    h_mat = hashlib.sha256(repo_mat.read_bytes()).hexdigest()

    out_w = tmp_path / "shared_2026" / "worlds"
    out_m = tmp_path / "shared_2026" / "models"
    gsa.write_worlds(
        output_dir=out_w,
        scene_name="match_2027",
        robot_profile="shared_2026",
        models_out_dir=out_m,
        armor_emissive=0.55,
    )
    sdf_txt = (out_m / "rm_robot_r7" / "model.sdf").read_text(encoding="utf-8")
    root = ET.fromstring(sdf_txt)
    plate = root.find(".//visual[@name='armor_front_plate']")
    assert plate is not None
    p_vals = [float(x) for x in plate.findtext("pose").split()]
    assert math.isclose(p_vals[4], -math.radians(15.0), abs_tol=1e-4)
    size_vals = [float(x) for x in plate.findtext("geometry/box/size").split()]
    assert size_vals[1] == pytest.approx(0.140, abs=1e-4)
    assert size_vals[2] == pytest.approx(0.125, abs=1e-4)
    assert "RM27/DotMatrixNum7" in sdf_txt

    assert hashlib.sha256(repo_mat.read_bytes()).hexdigest() == h_mat


def test_p2_static_field_armors_audit() -> None:
    import sim_armor_module as sam

    audit = sam.audit_static_field_armors()
    assert audit["count"] == 12
    assert audit["all_base_or_outpost"] is True
    assert audit["min_z_m"] > 1.0
