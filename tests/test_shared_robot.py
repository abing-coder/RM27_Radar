"""Small synthetic cache, no external assembly, GPU or ROS required."""
import hashlib
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sim/scripts"))
import convert_cad_robots as cad
import convert_shared_robot as shared
import generate_sim_assets as assets
import robot_profiles as profiles
import sim_camera_profiles as cameras


def make_cache(root):
    out = root / "shared_2026"
    out.mkdir()
    meshes = {}
    for key in ("rubber", "carbon", "dark", "aluminum", "shell"):
        file = out / f"{key}.stl"
        cad.write_binary_stl_triangles(file, cad.box_triangles((0, .1, 0, .1, 0, .1)))
        meshes[key] = {"lod0_stl": file.name, "sha256": hashlib.sha256(file.read_bytes()).hexdigest()}
    meta = dict(cad.ROLE_ROBOT_METADATA["1"], bbox_min_xyz=[-.425, -.405, 0],
                bbox_max_xyz=[.425, .405, .64], swept_radius_m=.588,
                required_headroom_m=.69, meshes=meshes)
    (out / "manifest.json").write_text(json.dumps({"schema": "shared_2026.v1", "roles": {"shared": meta}}))


def test_shared_mesh_integrity(tmp_path):
    with pytest.raises(FileNotFoundError, match="convert_shared_robot"):
        profiles.get_robot_geometry_spec("shared_2026", "R7", asset_cache_dir=tmp_path)
    make_cache(tmp_path)
    (tmp_path / "shared_2026/dark.stl").write_bytes(b"bad")
    with pytest.raises(ValueError, match="mesh mismatch"):
        profiles.require_shared_manifest(tmp_path)


def test_reject_unknown_step_before_extraction(tmp_path):
    (tmp_path / shared.SOURCES["1"][0]).write_bytes(b"wrong revision")
    with pytest.raises(ValueError, match="Unexpected STEP"):
        shared.convert(tmp_path, tmp_path / "no_ocp")


def test_shared_body_independent_armor_and_geometry(tmp_path):
    make_cache(tmp_path)
    assets.write_robot_models(models_out_dir=tmp_path / "models", robot_profile="shared_2026",
                              asset_cache_dir=tmp_path)
    mesh_sets = set()
    for color, team in (("r", "Red"), ("b", "Blue")):
        for digit in "1347":
            spec = profiles.get_robot_geometry_spec("shared_2026", color.upper() + digit,
                                                    asset_cache_dir=tmp_path)
            assert spec.role == digit and spec.is_cad_backed
            assert len(spec.armor_mounts_local) == 4
            model = ET.parse(tmp_path / f"models/rm_robot_{color}{digit}/model.sdf")
            names = [n.text for n in model.findall(".//material/script/name")]
            assert names.count("RM27/DotMatrixNum" + digit) == 4
            assert names.count("RM27/" + team + "LightBar") == 8
            meshes = tuple(n.text for n in model.findall(".//mesh/uri") if n.text.endswith(".stl"))
            assert len(meshes) == 5
            mesh_sets.add(meshes)
    assert len(mesh_sets) == 1


@pytest.mark.parametrize("name", ["rm27_s98_hd", "rm27_s98_hd_offset"])
def test_hd_intrinsics_and_isolated_models(tmp_path, name):
    world = tmp_path / "worlds"
    assets.write_worlds(output_dir=world, scene_name="rules_2027_8car", camera_profile=name)
    model = ET.parse(tmp_path / "models/radar_camera/model.sdf")
    profile = cameras.get_camera_profile(name)
    assert int(model.findtext(".//image/width")) == profile.width == 3200
    assert int(model.findtext(".//image/height")) == profile.height == 2000
    assert float(model.findtext(".//sensor/update_rate")) == profile.fps
    for side in ("blue", "red"):
        H = np.load(world / f"arrays_sim_{side}.npy")
        assert H.shape == (2, 3, 3) and np.isfinite(H).all()
        assert abs(profile.poses[side][1]) == (.85 if name.endswith("_offset") else 0)
    with pytest.raises(ValueError, match="isolated"):
        assets.write_worlds(output_dir=None, camera_profile=name)
