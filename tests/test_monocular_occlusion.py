"""Pure-shared tests for monocular occlusion switches, diagnostics, and plate association."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))


def _resolve_cpp_bin() -> Path | None:
    env_bin = os.environ.get("RM27_RADAR_CPP_BIN")
    if env_bin and Path(env_bin).is_file() and os.access(env_bin, os.X_OK):
        return Path(env_bin)
    cand = ROOT / "cpp" / "build" / "radar_vision_cpp"
    if cand.is_file() and os.access(cand, os.X_OK):
        return cand
    return None


def test_diag_switch_invariance_zero_output_change(tmp_path: Path):
    cpp_bin = _resolve_cpp_bin()
    video = ROOT / "raw" / "ultra2025_radar_data" / "ultra2025_match.mp4"
    if cpp_bin is None or not video.is_file():
        pytest.skip("radar_vision_cpp or Ultra video unavailable")

    import launch_policy

    base_cfg = yaml.safe_load((ROOT / "configs" / "offline_video_template.yaml").read_text(encoding="utf-8"))
    base_cfg["global"].update(
        camera_mode="test", use_serial=False,
        test={"video_path": str(video), "start_frame": 1500, "loop": False},
    )
    base_cfg["inference"]["openvino_cache_dir"] = str(tmp_path / "ov_cache")
    eff_cfg = launch_policy.write_effective_config(
        launch_policy.video_profile(base_cfg, ROOT), tmp_path / "eff.yaml", project_root=ROOT
    )

    help_cp = subprocess.run([str(cpp_bin), "--help"], cwd=ROOT, capture_output=True, text=True)
    has_sim_diag = "--sim-diag-dir" in (help_cp.stdout + help_cp.stderr)

    d_off = tmp_path / "off.jsonl"
    d_on = tmp_path / "on.jsonl"
    sim_diag = tmp_path / "sim_diag"
    on_extra = ["--proj-diag-details"]
    if has_sim_diag:
        on_extra = ["--sim-diag-dir", str(sim_diag), "--sim-diag-no-jpg", *on_extra]
    for extra, out_j in (([], d_off), (on_extra, d_on)):
        cp = subprocess.run(
            [str(cpp_bin), "--config", str(eff_cfg), "--headless", "--frames", "12",
             "--start-frame", "1500", "--schedule", "serial", "--car-device", "CPU",
             "--armor-device", "CPU", "--armor-pool-size", "16", "--offline-deterministic",
             "--diag-jsonl", str(out_j), *extra],
            cwd=ROOT, capture_output=True, text=True, timeout=120,
        )
        assert cp.returncode == 0, cp.stderr[-400:]

    if has_sim_diag:
        # Ensure --sim-diag-no-jpg wrote zero JPG images.
        assert list(sim_diag.glob("*.jpg")) == []
        assert (sim_diag / "diag_frames.jsonl").is_file()
    cmp_proc = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "compare_replay_outputs.py"),
         str(d_off), str(d_on), "--require-measured", "--json"],
        cwd=ROOT, capture_output=True, text=True,
    )
    rep = json.loads(cmp_proc.stdout)
    assert cmp_proc.returncode == 0 and rep["ok"] is True and rep["diffs"] == []


def test_plate_association_module_and_edge_cases():
    """Fail-first until Step 2 adds pure-shared cpp/{include,src}/plate_association.{hpp,cpp}."""
    hpp = ROOT / "cpp" / "include" / "radar" / "plate_association.hpp"
    cpp = ROOT / "cpp" / "src" / "plate_association.cpp"
    assert hpp.is_file() and cpp.is_file(), "pure-shared plate_association.{hpp,cpp} must exist"


def test_candidate_occlusion_cpp_gate():
    """Fail-first until Step 2 enables occlusion-aware shared_fused depth/layer handling."""
    cpp_bin = _resolve_cpp_bin()
    if cpp_bin is None:
        pytest.skip("cpp binary not found")
    test_exe = cpp_bin.parent / "test_monocular_occlusion_cpp"
    if not test_exe.is_file():
        pytest.skip("test_monocular_occlusion_cpp not built in same dir")
    cp = subprocess.run([str(test_exe), "--mode", "candidate"], cwd=ROOT, capture_output=True, text=True)
    assert cp.returncode == 0, cp.stdout + cp.stderr
