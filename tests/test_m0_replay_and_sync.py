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
    # Use a pure-shared file already committed on main so the unit test works before/after committing M0.
    committed_manifest = dict(manifest)
    committed_manifest["pure_shared_files"] = ["docs/review/monocular_probe.py"]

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


def test_m0_monocular_probe_exists_and_runs_cleanly() -> None:
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "docs" / "review" / "monocular_probe.py")],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert "case=standard_1_1 side=B center_cm=1400,750 OK" in proc.stdout
    assert "case=half_no_meta side=B rejected=calibration_scale_mismatch OK" in proc.stdout
    assert "case=half_with_meta side=R center_cm=1400,750 OK" in proc.stdout
