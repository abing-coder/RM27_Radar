from pathlib import Path
import importlib
import os
import pytest
import yaml


def test_competition_prefers_cpp_and_blocks_python_dual_publish(tmp_path):
    launch_policy = importlib.import_module("launch_policy")
    # Build fake project layout
    (tmp_path / "cpp" / "build").mkdir(parents=True)
    cpp_bin = tmp_path / "cpp" / "build" / "radar_vision_cpp"
    cpp_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    cpp_bin.chmod(0o755)
    (tmp_path / "python").mkdir()
    (tmp_path / "python" / "main.py").write_text("# ref\n", encoding="utf-8")

    cfg = {"runtime": {"profile": "competition"}}
    spec = launch_policy.resolve_vision_launch_command(tmp_path, cfg, python_exe="/usr/bin/python3")
    assert spec.executable == str(cpp_bin)
    assert spec.is_official_publisher is True

    ref_spec = launch_policy.resolve_vision_launch_command(
        tmp_path, cfg, python_exe="/usr/bin/python3", reference_python=True
    )
    assert ref_spec.env["RM27_DISABLE_OFFICIAL_PUBLISH"] == "1"
    assert ref_spec.is_official_publisher is False

    # Missing C++ binary in competition mode must fail fast, never silently launch Python publisher.
    cpp_bin.unlink()
    with pytest.raises(RuntimeError):
        launch_policy.resolve_vision_launch_command(tmp_path, cfg, python_exe="/usr/bin/python3")


def test_four_level_readiness_separation():
    launch_policy = importlib.import_module("launch_policy")
    st = launch_policy.build_readiness_status(
        vision_running=True,
        transport_snapshot={
            "radio_online": False,
            "last_ack": None,
            "last_referee_packet_at": None,
        },
    )
    assert st["vision_running"] is True
    assert st["bridge_online"] is False
    assert st["tx_written"] is False
    assert st["referee_confirmed"] is False

    st2 = launch_policy.build_readiness_status(
        vision_running=True,
        transport_snapshot={
            "radio_online": True,
            "last_ack": {"written": True},
            "last_referee_packet_at": 1234.5,
        },
    )
    assert st2 == {
        "vision_running": True,
        "telemetry_ready": False,
        "bridge_online": True,
        "tx_written": True,
        "referee_confirmed": True,
    }


def test_demo_and_competition_configs_present_and_valid():
    root = Path(__file__).resolve().parents[1]
    demo = yaml.safe_load((root / "configs" / "demo.yaml").read_text(encoding="utf-8"))
    comp = yaml.safe_load((root / "configs" / "competition.yaml").read_text(encoding="utf-8"))
    assert demo["runtime"]["profile"] == "demo"
    assert demo["referee"]["transport"] == "disabled"
    assert demo["global"]["camera_mode"] == "test"
    assert (root / demo["paths"]["test_img"]).exists()
    assert comp["runtime"]["profile"] == "competition"
    assert comp["global"]["map_season"] == "2027"
    assert comp["global"]["camera_mode"] == "hik"
    assert comp["referee"]["transport"] == "radio_ros"
    assert comp["referee"]["publish_policy"] == "fresh_measured_only"
    assert 2 not in comp["armor_confirmation"]["allowed_numbers"]
    assert 2 not in comp["blind_zone"]["roles"]


def test_disable_official_publish_env_blocks_radio_ros(monkeypatch):
    from referee_transport import RadioRosTransport, FakeTransportBlockedError
    monkeypatch.setenv("RM27_DISABLE_OFFICIAL_PUBLISH", "1")
    assert FakeTransportBlockedError is not None
    with pytest.raises(RuntimeError):
        t = RadioRosTransport("R")
        t.publish_telemetry({"schema": "uprising.radar.telemetry.v1"})
