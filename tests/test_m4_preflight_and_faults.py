"""Tests for M4 read-only preflight check, fault injection, and launcher propagation."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

from preflight_check import run_preflight_check


def _make_valid_env(tmp_path: Path, *, side: str = "B", profile: str = "demo", transport: str = "disabled"):
    mask_path = tmp_path / "mask.png"
    mask_path.write_bytes(b"fake-mask-bytes")
    mask_sha = hashlib.sha256(b"fake-mask-bytes").hexdigest()

    calib_path = tmp_path / "calib_b.npy"
    np.save(calib_path, np.stack([np.eye(3, dtype=np.float64)] * 2))
    meta_path = tmp_path / "calib_b.meta.json"
    meta_path.write_text(
        json.dumps({
            "schema_version": 1,
            "side": side,
            "map_mask_sha256": mask_sha,
            "portrait_roi": {"origin_x": 0.0, "origin_y": 0.0, "span_x": 1500.0, "span_y": 2800.0},
        }),
        encoding="utf-8",
    )

    car_dir = tmp_path / "car_ov"
    armor_dir = tmp_path / "armor_ov"
    for d in (car_dir, armor_dir):
        d.mkdir(parents=True, exist_ok=True)
        (d / "model.xml").write_text("<net/>", encoding="utf-8")
        (d / "model.bin").write_bytes(b"\x00\x01")

    cfg = {
        "runtime": {"profile": profile, "allow_serial_fallback": False},
        "global": {"state": side, "map_season": "2027", "camera_mode": "test" if profile != "competition" else "hik"},
        "projection": {"point_source": "car_bottom", "car_x_ratio": 0.5, "car_y_ratio": 0.92},
        "position_filter": {"type": "kalman", "window_size": 5},
        "blind_zone": {"enabled": False, "mode": "legacy"},
        "inference": {"openvino_device": "CPU"},
        "referee": {"transport": transport},
        "camera_params": {"device_serial": "DA1234567" if profile == "competition" else ""},
        "paths": {
            "calibration": {"blue": str(calib_path), "red": str(calib_path)},
            "map_images": {"mask": str(mask_path)},
            "models": {"car": str(car_dir), "armor_batch": str(armor_dir)},
        },
    }
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return cfg_path, cfg, calib_path, meta_path, car_dir


def test_m4_preflight_valid_demo(tmp_path):
    cfg_path, *_ = _make_valid_env(tmp_path)
    report = run_preflight_check(cfg_path, repo_root=tmp_path)
    assert report["ok"] is True
    assert report["publish_disabled"] is True
    assert report["clock_domain"] == "offline_replay"


def test_m4_preflight_fault_injection_matrix(tmp_path):
    cfg_path, cfg, calib_path, meta_path, car_dir = _make_valid_env(tmp_path)

    # 1. Missing calibration file
    calib_path.unlink()
    r = run_preflight_check(cfg_path, repo_root=tmp_path)
    assert not r["ok"] and any(c["name"] == "calibration_file" and not c["ok"] for c in r["checks"])
    np.save(calib_path, np.stack([np.eye(3, dtype=np.float64)] * 2))

    # 2. Side mismatch in metadata
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["side"] = "R"
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    r2 = run_preflight_check(cfg_path, repo_root=tmp_path)
    assert not r2["ok"] and any("calibration_side_mismatch" in c["detail"] for c in r2["checks"])

    # 3. Mask SHA-256 mismatch
    meta["side"] = "B"
    meta["map_mask_sha256"] = "deadbeef"
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    r3 = run_preflight_check(cfg_path, repo_root=tmp_path)
    assert not r3["ok"] and any("sha256 mismatch" in c["detail"] for c in r3["checks"])

    # 4. Missing model file
    (car_dir / "model.bin").unlink()
    r4 = run_preflight_check(cfg_path, repo_root=tmp_path)
    assert not r4["ok"] and any(c["name"] == "model_car" and not c["ok"] for c in r4["checks"])

    # 5. Offline demo profile refuses enabled publish
    cfg["referee"]["transport"] = "radio_ros"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    r5 = run_preflight_check(cfg_path, repo_root=tmp_path)
    assert not r5["ok"] and any(c["name"] == "offline_publish_disabled" and not c["ok"] for c in r5["checks"])


def test_m4_preflight_competition_no_ros_and_missing_serial(tmp_path):
    cfg_path, cfg, *_ = _make_valid_env(tmp_path, profile="competition", transport="radio_ros")
    cfg["camera_params"]["device_serial"] = ""
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    r = run_preflight_check(cfg_path, repo_root=tmp_path, has_ros2=False)
    assert not r["ok"]
    names = {c["name"] for c in r["checks"] if not c["ok"]}
    assert "camera_serial" in names
    assert "ros2_support" in names


def test_m4_preflight_rejects_unknown_modes_and_sim_modes_on_main(tmp_path):
    cfg_path, cfg, *_ = _make_valid_env(tmp_path)
    cfg["projection"]["point_source"] = "shared_fused"
    cfg["position_filter"]["type"] = "magic_filter"
    cfg["blind_zone"]["mode"] = "unknown_bz"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    r = run_preflight_check(cfg_path, repo_root=tmp_path, allow_sim_modes=False)
    assert not r["ok"]
    names = {c["name"] for c in r["checks"] if not c["ok"]}
    assert {"point_source", "position_filter", "blind_zone_mode"} <= names


def test_m4_launcher_propagates_config_and_disables_python_publish():
    lp = ROOT / "python" / "launch_policy.py"
    if not lp.is_file():
        pytest.skip("launch_policy.py absent")
    from launch_policy import build_readiness_status, resolve_vision_launch_command

    spec_py = resolve_vision_launch_command(
        ROOT, {"runtime": {"profile": "demo"}}, config_path="configs/demo.yaml", reference_python=True
    )
    assert spec_py.is_official_publisher is False
    assert spec_py.env.get("RM27_DISABLE_OFFICIAL_PUBLISH") == "1"

    st = build_readiness_status(True, {"radio_online": True, "last_ack": {"written": True}})
    assert st["vision_running"] is True
    assert st["bridge_online"] is True
    assert st["tx_written"] is True
    assert st["referee_confirmed"] is False
