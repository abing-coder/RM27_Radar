"""V1.0 system contract tests (P0 fail-first -> P1..P4 passing).

Covers:
1. Controlled YAML immutability when saving user/session configs.
2. Offline default template independence from main-only configs/demo.yaml.
3. 4-state readiness separation (process_running, telemetry_ready, bridge_online, referee_confirmed).
4. 2027 protocol self-test (in-memory loopback only, zero real serial/referee writes).
5. Session report no-GT safety (never prints 0.0 cm error when GT is missing).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_v1_offline_template_independent_of_demo_yaml():
    tmpl = ROOT / "configs" / "offline_video_template.yaml"
    assert tmpl.is_file(), "pure-shared configs/offline_video_template.yaml must exist"
    data = yaml.safe_load(tmpl.read_text(encoding="utf-8"))
    assert data["runtime"]["profile"] == "demo"
    assert data["referee"]["transport"] == "disabled"
    assert data["global"]["camera_mode"] == "test"
    # On sim/gazebo, demo.yaml does not exist; offline launch must never require it.
    import launch_policy

    assert hasattr(launch_policy, "default_offline_config_path"), (
        "launch_policy must expose default_offline_config_path() using offline_video_template.yaml"
    )
    resolved = Path(launch_policy.default_offline_config_path(ROOT))
    assert resolved.resolve() == tmpl.resolve()


def test_v1_session_config_write_preserves_controlled_yamls(tmp_path: Path):
    import launch_policy

    controlled = [
        ROOT / "config.yaml",
        ROOT / "configs" / "offline_video_template.yaml",
    ]
    for extra in (ROOT / "configs" / "competition.yaml", ROOT / "configs" / "sim.yaml"):
        if extra.is_file():
            controlled.append(extra)
    before = {str(p): _sha256(p) for p in controlled}

    assert hasattr(launch_policy, "write_effective_config"), (
        "launch_policy must provide write_effective_config() writing outside controlled YAMLs"
    )
    base_cfg = yaml.safe_load((ROOT / "configs" / "offline_video_template.yaml").read_text(encoding="utf-8"))
    session_dir = tmp_path / "session_001"
    out_cfg = launch_policy.write_effective_config(
        base_cfg,
        session_dir / "effective_config.yaml",
        overrides={
            "global": {"state": "R"},
            "inference": {"schedule_mode": "pipeline", "car_openvino_device": "CPU", "armor_openvino_device": "CPU"},
        },
    )
    assert Path(out_cfg).is_file()
    saved = yaml.safe_load(Path(out_cfg).read_text(encoding="utf-8"))
    assert saved["global"]["state"] == "R"
    assert saved["inference"]["schedule_mode"] == "pipeline"
    assert saved["referee"]["transport"] == "disabled"

    after = {str(p): _sha256(p) for p in controlled}
    assert after == before, "Controlled YAMLs must not be mutated"


def test_v1_four_state_readiness_separation():
    import launch_policy

    s0 = launch_policy.build_readiness_status(False, {})
    assert "telemetry_ready" in s0, "build_readiness_status must separate telemetry_ready from vision_running"
    assert s0 == {
        "vision_running": False,
        "telemetry_ready": False,
        "bridge_online": False,
        "tx_written": False,
        "referee_confirmed": False,
    }
    # Process running + bridge online, but no telemetry frame and no referee packet yet.
    s1 = launch_policy.build_readiness_status(
        True,
        {"radio_online": True, "last_ack": {"written": False}},
        telemetry_ready=False,
    )
    assert s1["vision_running"] is True
    assert s1["telemetry_ready"] is False
    assert s1["bridge_online"] is True
    assert s1["referee_confirmed"] is False

    # Telemetry ready without bridge or referee confirmation (offline video mode).
    s2 = launch_policy.build_readiness_status(
        True,
        {},
        telemetry_ready=True,
    )
    assert s2["vision_running"] is True
    assert s2["telemetry_ready"] is True
    assert s2["bridge_online"] is False
    assert s2["referee_confirmed"] is False


def test_v1_protocol_selftest_loopback_contract():
    import protocol_selftest

    report = protocol_selftest.run_protocol_selftest()
    assert report["ok"] is True
    assert report["hardware_touched"] is False
    checks = {c["name"]: c["ok"] for c in report["checks"]}
    for required in (
        "roles_2027_and_reserved_zero",
        "frame_0305_layout_endian_crc",
        "rate_split_telemetry_vs_tx",
        "stale_0p5s_filter",
        "disconnect_recovery",
        "duplicate_frame_suppression",
        "disabled_transport_zero_output",
    ):
        assert checks.get(required) is True, f"protocol selftest failed/missing: {required}"


def test_v1_session_report_no_gt_never_prints_zero_error(tmp_path: Path):
    import session_report

    sdir = tmp_path / "sess_nogt"
    sdir.mkdir()
    (sdir / "session_manifest.json").write_text(
        json.dumps(
            {
                "schema": "rm27.session_manifest.v1",
                "session_id": "test_nogt",
                "git_sha": "deadbeef",
                "camera_mode": "test",
                "schedule_mode": "serial",
                "resolved_car_device": "CPU",
                "resolved_armor_device": "CPU",
                "publish_disabled": True,
                "frames_processed": 2,
                "has_ground_truth": False,
                "warnings": [],
                "drops": 0,
            }
        ),
        encoding="utf-8",
    )
    rows = [
        {
            "frame_idx": 1,
            "source_frame_idx": 1500,
            "capture_time_ns": 0,
            "stream_generation": 1,
            "targets": {
                "R1": {"state": "measured", "valid": True, "position_cm": [1200.0, 600.0], "confidence": 0.9},
                "R3": {"state": "occlusion_hold", "valid": True, "position_cm": [1100.0, 500.0]},
            },
        },
        {
            "frame_idx": 2,
            "source_frame_idx": 1501,
            "capture_time_ns": 33333333,
            "stream_generation": 1,
            "targets": {
                "R1": {"state": "measured", "valid": True, "position_cm": [1205.0, 602.0], "confidence": 0.91},
                "R3": {"state": "missing", "valid": False, "position_cm": None},
            },
        },
    ]
    (sdir / "frames.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    summary = session_report.generate_session_report(sdir)
    assert summary["has_ground_truth"] is False
    assert summary["mean_error_cm"] is None
    assert summary["measured_slots"] == 2
    assert summary["occlusion_hold_slots"] == 1
    md = (sdir / "session_report.md").read_text(encoding="utf-8")
    assert "未提供" in md
    assert "0.0 cm" not in md and "0.00 cm" not in md


def test_nuc_matrix_includes_competition_and_fallback():
    from tools import nuc_benchmark as bench
    layouts = {(car, armor, schedule, strict)
               for _, car, armor, schedule, _, _, strict in bench.CASES}
    for armor in ("NPU", "CPU"):
        for schedule in ("pipeline", "serial"):
            assert ("GPU", armor, schedule, True) in layouts


def test_benchmark_does_not_recommend_fast_incorrect_or_incomplete_case():
    from tools import nuc_benchmark as bench
    ref = dict(status="ok", wall_fps=10, e2e_wall_ms_p95=50, parity_ok=True,
               validated=True, record_overlay=False)
    for override in (dict(parity_ok=False), dict(validated=False), dict(record_overlay=True),
                     dict(status="unavailable"), dict(e2e_wall_ms_p95=None)):
        bad = dict(ref, wall_fps=100, **override)
        assert bench.choose_best([bad, ref]) is ref
        assert bench.choose_best([bad]) is None
    assert bench.choose_best([dict(ref, wall_fps=20, e2e_wall_ms_p95=200), ref]) is ref


def test_ultra_calibration_scoped_to_known_offline_input(tmp_path, monkeypatch):
    import launch_policy as policy
    cfg = {"global": {"state": "B", "map_season": "2027", "camera_mode": "test",
                      "test": {"video_path": "ultra2025_match.mp4"}},
           "runtime": {"profile": "demo"}}
    video = tmp_path / "ultra2025_match.mp4"
    video.write_bytes(b"known-data")
    assert policy.video_profile(cfg, tmp_path) == cfg
    monkeypatch.setattr(policy, "ULTRA_VIDEO_HASH", hashlib.sha256(video.read_bytes()).hexdigest())
    with pytest.raises(FileNotFoundError):
        policy.video_profile(cfg, tmp_path)
    folder = tmp_path / "calibration"
    folder.mkdir()
    for name in ("blue.npy", "map.jpg", "map_blue.jpg", "map_mask.ultra2025.png"):
        (folder / name).touch()
    result = policy.video_profile(cfg, tmp_path)
    assert result["global"]["map_season"] == "ultra2025"
    assert result["paths"]["calibration"]["blue"].endswith("calibration/blue.npy")
    assert cfg["global"]["map_season"] == "2027"
    cfg["global"]["state"] = "R"
    with pytest.raises(ValueError):
        policy.video_profile(cfg, tmp_path)
    cfg["runtime"]["profile"] = "competition"
    assert policy.video_profile(cfg, tmp_path) == cfg
