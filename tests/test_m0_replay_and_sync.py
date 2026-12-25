from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import compare_replay_outputs as cro  # noqa: E402
import dual_branch_sync_check as dbsc  # noqa: E402


def test_m0_manifest_schema_positive_and_missing_field() -> None:
    manifest_path = REPO_ROOT / "configs" / "shared_monocular_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert dbsc.validate_manifest_schema(manifest) == []

    bad = dict(manifest)
    bad.pop("pure_shared_files")
    errs = dbsc.validate_manifest_schema(bad)
    assert any("pure_shared_files" in e for e in errs)

    bad_br = dict(manifest)
    bad_br["branches"] = {"competition": "refs/heads/main"}
    errs2 = dbsc.validate_manifest_schema(bad_br)
    assert any("simulation" in e for e in errs2)


def test_m0_sync_check_missing_ref_readme_and_exception(tmp_path: Path) -> None:
    manifest_path = REPO_ROOT / "configs" / "shared_monocular_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    # Use a pure-shared file committed on both branches so the unit test stays self-contained.
    committed_manifest = dict(manifest)
    committed_manifest["pure_shared_files"] = ["python/preflight_check.py"]

    # Missing git ref must fail explicitly
    rep_miss = dbsc.check_dual_branch_sync(
        REPO_ROOT, committed_manifest, main_ref="refs/heads/nonexistent_xyz", sim_ref="refs/heads/sim/gazebo"
    )
    assert rep_miss["ok"] is False
    assert any("missing git ref" in e for e in rep_miss["errors"])

    # Changing a non-excepted file without updating README must fail
    rep_rm = dbsc.check_dual_branch_sync(
        REPO_ROOT,
        committed_manifest,
        main_ref="refs/heads/main",
        sim_ref="refs/heads/main",
        changed_files_by_branch={"main": ["cpp/src/projector.cpp"]},
        require_readme_on_change=True,
    )
    assert rep_rm["ok"] is False
    assert any("README.md" in e for e in rep_rm["errors"])

    # Changing only a declared branch-only exception passes README gate
    rep_exc = dbsc.check_dual_branch_sync(
        REPO_ROOT,
        committed_manifest,
        main_ref="refs/heads/main",
        sim_ref="refs/heads/main",
        changed_files_by_branch={"main": ["configs/competition.yaml"]},
        require_readme_on_change=True,
    )
    assert rep_exc["ok"] is True


def test_m0_compare_replay_outputs_positive_and_negative() -> None:
    row_a = {
        "frame_idx": 1,
        "clock_domain": "offline",
        "targets": {
            "R1": {
                "state": "measured",
                "track_id": 1,
                "layer": "ground",
                "valid": True,
                "reject_reason": "",
                "fallback_reason": "",
                "source_used": "car_bottom",
                "raw_position_cm": [1400.000, 750.000],
                "filtered_position_cm": [1400.000, 750.000],
                "predicted_position_cm": None,
                "position_cm": [1400.000, 750.000],
            }
        },
    }
    row_b_ok = json.loads(json.dumps(row_a))
    row_b_ok["targets"]["R1"]["raw_position_cm"] = [1400.005, 750.004]
    ok, diffs = cro.compare_replay_rows([row_a], [row_b_ok], float_tol_cm=0.01)
    assert ok is True and diffs == []

    # Float drift > 0.01 cm must fail
    row_b_drift = json.loads(json.dumps(row_a))
    row_b_drift["targets"]["R1"]["raw_position_cm"] = [1400.05, 750.0]
    ok2, diffs2 = cro.compare_replay_rows([row_a], [row_b_drift], float_tol_cm=0.01)
    assert ok2 is False and len(diffs2) == 1

    # Discrete state mismatch must fail
    row_b_state = json.loads(json.dumps(row_a))
    row_b_state["targets"]["R1"]["state"] = "occlusion_hold"
    ok3, diffs3 = cro.compare_replay_rows([row_a], [row_b_state], float_tol_cm=0.01)
    assert ok3 is False and any("R1.state" in e for e in diffs3[0]["errors"])


def test_m0_calibration_scale_contract(tmp_path: Path) -> None:
    import os
    import numpy as np

    python_dir = str(REPO_ROOT / "python")
    if python_dir not in sys.path:
        sys.path.insert(0, python_dir)
    import calibration_solver as cs

    # Standard 1500x2800 vertical map center maps to (1400, 750) cm for both sides.
    for side in ("B", "R"):
        cm = cs.map_point_to_referee_cm(np.array([750.0, 1400.0]), side=side)
        assert np.hypot(cm[0] - 1400.0, cm[1] - 750.0) <= 1e-6
        cm_half = cs.map_point_to_referee_cm(
            np.array([375.0, 700.0]),
            side=side,
            origin_x=0.0,
            origin_y=0.0,
            span_x=750.0,
            span_y=1400.0,
        )
        assert np.hypot(cm_half[0] - 1400.0, cm_half[1] - 750.0) <= 1e-6

    # Non-positive calibration span must fail explicitly with calibration_scale_mismatch.
    with pytest.raises(cs.CalibrationValidationError, match="calibration_scale_mismatch"):
        cs.build_calibration_metadata(
            side="B",
            map_season="2027",
            map_mask_path=None,
            image_width=1920,
            image_height=1080,
            span_x=0.0,
            span_y=1400.0,
        )

    good_meta = cs.build_calibration_metadata(
        side="B",
        map_season="2027",
        map_mask_path=None,
        image_width=1920,
        image_height=1080,
        span_x=750.0,
        span_y=1400.0,
    )
    out_npy = tmp_path / "half.npy"
    cs.save_calibration_bundle_atomic(out_npy, np.stack([np.eye(3, dtype=np.float64)] * 2), good_meta)
    assert out_npy.is_file() and cs.calibration_meta_path_for(out_npy).is_file()

    # If the C++ calibration projector test binary is available alongside the configured binary, verify it too.
    env_bin = os.environ.get("RM27_RADAR_CPP_BIN")
    cand_dirs = [Path(env_bin).resolve().parent] if env_bin else []
    cand_dirs.append(REPO_ROOT / "cpp" / "build")
    for d in cand_dirs:
        exe = d / "test_m1_calibration_projector_cpp"
        if exe.is_file() and os.access(exe, os.X_OK):
            proc = subprocess.run([str(exe)], cwd=str(REPO_ROOT), capture_output=True, text=True)
            assert proc.returncode == 0, proc.stderr + proc.stdout
            assert "PASSED" in proc.stdout
            break
