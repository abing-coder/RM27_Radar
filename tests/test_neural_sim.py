"""Regression checks for opt-in OpenVINO simulation training and reporting."""
import copy
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sim/scripts"))

import collect_neural
import neural_config


def test_arrangement_changes_role_positions_and_is_repeatable():
    poses = collect_neural.arrangement(random.Random(1))
    assert len(poses) == 8
    assert poses == collect_neural.arrangement(random.Random(1))
    assert poses != collect_neural.arrangement(random.Random(2))
    assert {key[-2:] for key in poses} == {c+d for c in "rb" for d in "1347"}
    # No fixed blue/red half rule in the captures.
    assert any(k.endswith("b1") and p[0] < 0 for seed in range(10)
               for k, p in collect_neural.arrangement(random.Random(seed)).items())


def fake_pair(folder):
    for name in ["car", "armor"]:
        names = ["car"] if name == "car" else [s+d for s in "BR" for d in "123457"]
        (folder / f"{name}.yaml").write_text(json.dumps({"names": names}))
        for suffix in ["xml", "bin"]:
            (folder / f"{name}.{suffix}").write_text(name)
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.iterdir()}
    (folder / "manifest.json").write_text(json.dumps(dict(hashes=hashes, roi=160, car_hw=[480, 768])))


def test_neural_pair_preserves_thresholds(tmp_path):
    fake_pair(tmp_path)
    config = yaml.safe_load((ROOT / "configs/sim.yaml").read_text())
    old = copy.deepcopy(config)
    neural_config.select_models(config, tmp_path)
    assert config["paths"]["models"]["car"] == str(tmp_path / "car.xml")
    assert config["inference"]["car_img_size"] == [480, 768]
    assert config["algorithm"]["vehicle_tracker"].pop("associate_plate_team")
    assert config["algorithm"]["vehicle_tracker"] == old["algorithm"]["vehicle_tracker"]
    assert config["inference"]["armor_conf_threshold"] == old["inference"]["armor_conf_threshold"]
    assert config["algorithm"]["identity"] == old["algorithm"]["identity"]
    assert config["projection"] == old["projection"]


@pytest.mark.parametrize("filename", ["armor.bin", "car.xml", "armor.yaml"])
def test_neural_pair_corruption_stops_before_switch(tmp_path, filename):
    fake_pair(tmp_path)
    (tmp_path / filename).write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        neural_config.select_models({}, tmp_path)


@pytest.mark.parametrize("args", [
    ["--shared-neural", "--shared-demo"], ["--shared-demo", "--shared-neural"],
    ["--neural-dir", "/unused"], ["--shared-neural", "--neural-dir", "/no-such-model-dir"],
])
def test_no_silent_optical_or_model_fallback(args):
    result = subprocess.run(["bash", "scripts/sim_radar.sh", *args], cwd=ROOT,
                            capture_output=True, text=True, timeout=5)
    assert result.returncode == 1
    assert "Starting gzserver" not in result.stdout


def test_neural_output_abi():
    torch = pytest.importorskip("torch")
    import train_neural as trainer
    for armor, shape in ((False, (1, 5760, 6)), (True, (1, 1600, 17))):
        h, w = (160, 160) if armor else trainer.CAR_HW
        net = trainer.Detector(trainer.network(armor), armor).eval()
        with torch.no_grad():
            out = net(torch.zeros((1, 3, h, w)))
        assert tuple(out.shape) == shape
        assert torch.all(out[:, :, 2:4] > 0)
        assert torch.isfinite(out).all()
        assert torch.allclose(out[:, :, 5:].sum(dim=2), torch.ones_like(out[:, :, 4]))


def test_armor_score_requires_same_box_and_class(monkeypatch):
    pytest.importorskip("torch")
    import compare_neural as compare
    monkeypatch.setattr(compare, "project", lambda row, geom: [
        ((50, 50, 100, 100), (50, 75, 20, 20), 5)])
    frame = {"proc_seq": 1, "tracks": [{"car_box": [0, 0, 100, 100], "observed": True,
        "armors": [{"box": [40, 65, 60, 85], "raw_class_name": "B1"},
                   {"box": [70, 5, 80, 15], "raw_class_name": "B7"}]}]}
    assert compare.score([frame], [{}], None)["B7"] == {
        "expected": 1, "car": 1, "plate": 1, "as_B1": 1}
    non_consec = dict(frame, proc_seq=3)
    with pytest.raises(ValueError, match="consecutive"):
        compare.score([non_consec], [{}], None)


@pytest.mark.parametrize("mode,source", [
    ("legacy", "car_bottom"), ("crown", "shared_crown"), ("fused", "shared_fused"),
])
def test_shared_localization_is_runtime_only(tmp_path, mode, source):
    fake_pair(tmp_path)
    cfg = yaml.safe_load((ROOT / "configs/sim.yaml").read_text())
    original = copy.deepcopy(cfg["projection"])
    neural_config.select_models(cfg, tmp_path, mode)
    assert cfg["projection"] == {**original, "point_source": source}


@pytest.mark.parametrize("args", [
    ["--sim-localization", "unknown"],
    ["--shared-neural", "--sim-localization", "unknown"],
])
def test_localization_guard(args):
    result = subprocess.run(["bash", "scripts/sim_radar.sh", *args], cwd=ROOT,
                            capture_output=True, text=True, timeout=5)
    assert result.returncode == 1 and "--sim-localization" in result.stderr
    assert "Starting gzserver" not in result.stdout
