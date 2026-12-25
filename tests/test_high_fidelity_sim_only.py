"""Contract checks ensuring simulation uses only the single high-fidelity setup."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
SIM_SCRIPT = ROOT / "scripts" / "sim_radar.sh"
SIM_SCRIPTS_DIR = ROOT / "sim" / "scripts"
HAS_SIM = SIM_SCRIPT.is_file() and SIM_SCRIPTS_DIR.is_dir()

if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))


def _make_fake_high_fidelity_cache(root: Path) -> Path:
    cache = root / "assets"
    shared = cache / "shared_2026"
    shared.mkdir(parents=True)
    meshes = {}
    for bucket in ("dark", "rubber", "carbon", "aluminum", "shell"):
        stl = shared / f"{bucket}.stl"
        stl.write_bytes(b"solid " + bucket.encode() + b"\nendsolid\n")
        meshes[bucket] = {
            "lod0_stl": stl.name,
            "sha256": hashlib.sha256(stl.read_bytes()).hexdigest(),
        }
    (shared / "manifest.json").write_text(
        json.dumps({"schema": "shared_2026.v1", "roles": {"shared": {"meshes": meshes}}}),
        encoding="utf-8",
    )

    models = cache / "neural_v1" / "models"
    models.mkdir(parents=True)
    hashes = {}
    for name, cls_names in (("car", ["car"]), ("armor", [c + d for c in "BR" for d in "123457"])):
        (models / f"{name}.xml").write_text("<net/>", encoding="utf-8")
        (models / f"{name}.bin").write_bytes(name.encode())
        (models / f"{name}.yaml").write_text(json.dumps({"names": cls_names}), encoding="utf-8")
        for ext in ("xml", "bin", "yaml"):
            p = models / f"{name}.{ext}"
            hashes[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
    (models / "manifest.json").write_text(
        json.dumps({"car_hw": [480, 768], "roi": 160, "hashes": hashes}),
        encoding="utf-8",
    )
    return cache


def _run_sh(args: list[str], *, env_extra: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)
    return subprocess.run(
        ["bash", str(SIM_SCRIPT), *args],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
    )


@pytest.mark.skipif(not HAS_SIM, reason="sim_radar.sh exists only on sim/gazebo")
def test_sim_radar_help_shows_high_fidelity_only():
    cp = _run_sh(["--help"])
    assert cp.returncode == 0
    for required in ("match_2027", "shared_2026", "rm27_s98_hd_offset", "realistic", "shared_fused"):
        assert required in cp.stdout, f"missing {required!r} in --help"
    for retired in ("--shared-demo", "rules_2027_8car", "candidate_c2", "legacy_4p3m", "--sim-dotmatrix-dir"):
        assert retired not in cp.stdout, f"retired token {retired!r} still listed in --help"
    assert "basic" not in cp.stdout


@pytest.mark.skipif(not HAS_SIM, reason="sim_radar.sh exists only on sim/gazebo")
@pytest.mark.parametrize(
    "args",
    [
        ["--scene", "rules_2027_8car"],
        ["--scene", "candidate_c2"],
        ["--scene", "legacy"],
        ["--robot-profile", "basic"],
        ["--robot-profile", "cad_mat"],
        ["--camera-profile", "legacy_4p3m"],
        ["--lighting-profile", "legacy"],
        ["--shared-demo"],
        ["--sim-dotmatrix-dir", "/tmp/unused"],
    ],
)
def test_sim_radar_rejects_retired_flags_before_gazebo(args: list[str]):
    cp = _run_sh(args)
    assert cp.returncode != 0, f"expected rejection for {args}, got rc=0"
    combined = cp.stdout + cp.stderr
    assert "Starting gzserver" not in combined
    assert any(tok in combined for tok in ("retired", "no longer supported", "only supports", "已退役")), (
        f"expected explicit retired-option message for {args}, got:\n{combined}"
    )


@pytest.mark.skipif(not HAS_SIM, reason="sim_radar.sh exists only on sim/gazebo")
def test_shared_neural_compat_noop_does_not_override_camera_profile():
    sh_text = SIM_SCRIPT.read_text(encoding="utf-8")
    assert 'SCENE="match_2027"' in sh_text
    assert 'CAMERA_PROFILE="rm27_s98_hd_offset"' in sh_text
    assert 'SIM_LOCALIZATION="fused"' in sh_text
    assert "SCENE_EXPLICIT" not in sh_text
    # Ensure --shared-neural never overwrites CAMERA_PROFILE in either order.
    assert '--shared-neural)' in sh_text
    idx = sh_text.index("--shared-neural)")
    block = sh_text[idx : idx + 220]
    assert "CAMERA_PROFILE=" not in block
    assert "SCENE=" not in block
    assert "ROBOT_PROFILE=" not in block
    # Verify both argument orders keep explicit --camera-profile rm27_s98_hd without clobbering.
    for order in (
        ["--shared-neural", "--camera-profile", "rm27_s98_hd", "--sim-localization", "unknown"],
        ["--camera-profile", "rm27_s98_hd", "--shared-neural", "--sim-localization", "unknown"],
    ):
        cp = _run_sh(order)
        assert cp.returncode != 0
        assert "--sim-localization" in cp.stderr
        assert "camera-profile" not in cp.stderr


@pytest.mark.skipif(not HAS_SIM, reason="sim_radar.sh exists only on sim/gazebo")
@pytest.mark.parametrize(
    "remove_rel",
    [
        "",
        "shared_2026/manifest.json",
        "shared_2026/shell.stl",
        "neural_v1/models/manifest.json",
        "neural_v1/models/armor.bin",
    ],
)
def test_missing_asset_fails_fast_before_gazebo(tmp_path: Path, remove_rel: str):
    if remove_rel:
        cache = _make_fake_high_fidelity_cache(tmp_path)
        target = cache / remove_rel
        target.unlink()
        expected = remove_rel
    else:
        cache = tmp_path / "empty_cache"
        cache.mkdir()
        expected = "shared_2026/manifest.json"
    cp = _run_sh([], env_extra={"RM27_ASSET_CACHE_DIR": str(cache)})
    assert cp.returncode != 0
    combined = cp.stdout + cp.stderr
    assert "Starting gzserver" not in combined
    assert expected in combined, f"expected missing path {expected!r} in output:\n{combined}"
    assert "sim/README.md" in combined


@pytest.mark.skipif(not HAS_SIM, reason="sim_assets.py exists only on sim/gazebo")
def test_sim_assets_checker_cli_and_override(tmp_path: Path):
    cache = _make_fake_high_fidelity_cache(tmp_path)
    alt_models = tmp_path / "alt_models"
    shutil.copytree(cache / "neural_v1" / "models", alt_models)
    cp_ok = subprocess.run(
        [sys.executable, str(SIM_SCRIPTS_DIR / "sim_assets.py"), "--asset-cache-dir", str(cache), "--neural-dir", str(alt_models), "--json"],
        cwd=ROOT, capture_output=True, text=True,
    )
    assert cp_ok.returncode == 0, cp_ok.stdout + cp_ok.stderr
    rep = json.loads(cp_ok.stdout)
    assert rep["ok"] is True
    assert Path(rep["asset_cache_dir"]) == cache.resolve()
    assert Path(rep["neural_dir"]) == alt_models.resolve()


@pytest.mark.skipif(not HAS_SIM, reason="sim_dotmatrix retired only on sim/gazebo")
def test_legacy_sim_files_actually_deleted():
    for rel in (
        "cpp/include/radar/sim_dotmatrix.hpp",
        "cpp/src/sim_dotmatrix.cpp",
        "cpp/tests/test_sim_dotmatrix.cpp",
        "sim/gazebo/worlds/rmuc2027_radar_blue.world",
        "sim/gazebo/worlds/rmuc2027_radar_red.world",
        "sim/gazebo/models/radar_camera/model.sdf",
        "sim/calibration/arrays_sim_blue.npy",
        "sim/scripts/run_stage4_ablation.py",
        "sim/scripts/run_stage3_regression.py",
    ):
        assert not (ROOT / rel).exists(), f"legacy file should be deleted: {rel}"


def test_launcher_sim_tab_high_fidelity_or_disabled(tmp_path: Path, monkeypatch):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    PyQt5 = pytest.importorskip("PyQt5")
    from PyQt5.QtWidgets import QApplication
    import launcher

    app = QApplication.instance() or QApplication([])
    if not HAS_SIM:
        # On main: sim tab must stay disabled and MUST NOT inspect empty local cache.
        monkeypatch.setenv("RM27_ASSET_CACHE_DIR", str(tmp_path / "empty_main_cache"))
        win = launcher.MatchLauncher(initial_tab=3)
        assert not win.is_sim_branch
        assert not win.btn_run_sim.isEnabled()
        assert not hasattr(win, "sim_profile")
        assert not hasattr(win, "sim_scene")
        win.close()
        app.processEvents()
        return

    # On sim/gazebo with empty cache: button disabled and missing path shown.
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setenv("RM27_ASSET_CACHE_DIR", str(empty))
    win_bad = launcher.MatchLauncher(initial_tab=3)
    assert win_bad.is_sim_branch
    assert not hasattr(win_bad, "sim_profile")
    assert not hasattr(win_bad, "sim_scene")
    assert [win_bad.sim_camera.itemText(i) for i in range(win_bad.sim_camera.count())] == [
        "rm27_s98_hd_offset",
        "rm27_s98_hd",
    ]
    assert not win_bad.btn_run_sim.isEnabled()
    assert "shared_2026/manifest.json" in win_bad.sim_asset_hint.text()
    win_bad.close()

    # On sim/gazebo with valid cache: button enabled and command matches bare CLI.
    cache = _make_fake_high_fidelity_cache(tmp_path)
    monkeypatch.setenv("RM27_ASSET_CACHE_DIR", str(cache))
    win_ok = launcher.MatchLauncher(initial_tab=3)
    assert win_ok.btn_run_sim.isEnabled()
    assert win_ok.sim_frames.value() == 0
    cmd = win_ok.build_sim_command()
    assert cmd[0].endswith("scripts/sim_radar.sh")
    assert "--shared-neural" not in cmd
    assert "--scene" not in cmd
    assert "--robot-profile" not in cmd
    assert "--lighting-profile" not in cmd
    # Default camera/schedule/side should stay minimal and match bare sim_radar.sh.
    assert "--camera-profile" not in cmd
    assert "--schedule" not in cmd
    win_ok.sim_camera.setCurrentText("rm27_s98_hd")
    win_ok.sim_side.setCurrentText("R")
    cmd_r = win_ok.build_sim_command()
    assert "--camera-profile" in cmd_r and "rm27_s98_hd" in cmd_r
    assert "--side" in cmd_r and "R" in cmd_r
    win_ok.close()
    app.processEvents()
