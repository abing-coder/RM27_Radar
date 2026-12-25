"""P1 fail-first & regression tests for field calibration, path protection, holdout units, and video matching."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

import cv2
import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

import calibration_solver as cs  # noqa: E402
import launch_policy as lp  # noqa: E402
import preflight_check as pc  # noqa: E402


def _cpp_bin() -> Path:
    env = os.environ.get("RM27_RADAR_CPP_BIN", "").strip()
    if env:
        p = Path(env)
        if p.is_file() and os.access(p, os.X_OK):
            return p
    cand = ROOT / "cpp" / "build" / "radar_vision_cpp"
    if cand.is_file() and os.access(cand, os.X_OK):
        return cand
    pytest.skip("radar_vision_cpp binary not found (set RM27_RADAR_CPP_BIN)")


def _make_video(path: Path, n_frames: int = 8, w: int = 160, h: int = 120) -> list[np.ndarray]:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (w, h))
    assert writer.isOpened()
    for i in range(n_frames):
        frm = np.full((h, w, 3), (i * 30 % 255, (50 + i * 20) % 255, (210 - i * 15) % 255), dtype=np.uint8)
        cv2.rectangle(frm, (15 + i * 8, 25), (45 + i * 8, 75), (255, 255, 255), -1)
        writer.write(frm)
    writer.release()
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, frm = cap.read()
        if not ok:
            break
        frames.append(frm)
    cap.release()
    assert len(frames) == n_frames
    return frames


def test_p1_calibration_import_has_no_config_side_effect() -> None:
    proc = subprocess.run(
        [
            sys.executable, "-B", "-c",
            "import sys; sys.path.insert(0, 'python'); import calibration; "
            "assert calibration.CONFIG_PATH is None, calibration.CONFIG_PATH; "
            "assert calibration.config == {}, calibration.config; "
            "print('IMPORT_OK')",
        ],
        cwd=str(ROOT), capture_output=True, text=True, timeout=20,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    assert "IMPORT_OK" in proc.stdout


def test_p1_read_test_calibration_image_strict_no_fallback(tmp_path: Path) -> None:
    import calibration

    vid = tmp_path / "sample.avi"
    frames = _make_video(vid, n_frames=8)
    img_good = tmp_path / "good.png"
    arr = np.full((100, 120, 3), (40, 180, 90), dtype=np.uint8)
    assert cv2.imwrite(str(img_good), arr)

    cfg = {
        "global": {"state": "B", "test": {"video_path": str(vid), "start_frame": 4}},
        "paths": {"test_img": str(img_good)},
    }
    got = calibration.read_test_calibration_image(cfg)
    assert got.shape == frames[4].shape
    assert np.array_equal(got, frames[4])

    # Explicit --image overrides config video_path
    got_img = calibration.read_test_calibration_image(cfg, image_override=str(img_good))
    assert np.array_equal(got_img, arr)

    # Missing, empty, corrupt, out-of-range video must raise instead of falling back to test_img
    missing = tmp_path / "missing.mp4"
    empty = tmp_path / "empty.mp4"
    empty.write_bytes(b"")
    corrupt = tmp_path / "corrupt.mp4"
    corrupt.write_bytes(b"corrupt-bytes" * 16)
    for bad_vid, sf in ((missing, 0), (empty, 0), (corrupt, 0), (vid, 99)):
        bad_cfg = {
            "global": {"state": "B", "test": {"video_path": str(bad_vid), "start_frame": sf}},
            "paths": {"test_img": str(img_good)},
        }
        with pytest.raises((FileNotFoundError, ValueError, RuntimeError)):
            calibration.read_test_calibration_image(bad_cfg)

    with pytest.raises(ValueError):
        calibration.read_test_calibration_image(cfg, video_override=str(vid), image_override=str(img_good))


def test_p1_protected_paths_and_atomic_bundle_safety(tmp_path: Path) -> None:
    import calibration

    # Repo examples and Ultra assets must be refused
    for rel in (
        "assets/calibration/arrays_test_blue.npy",
        "assets/calibration/arrays_test_red.npy",
        "raw/ultra2025_radar_data/calibration/blue.npy",
    ):
        target = ROOT / rel
        assert calibration.is_protected_calibration_path(target, repo_root=ROOT) is True
        with pytest.raises(ValueError, match="protected"):
            calibration.resolve_writable_calibration_path(target, side="B", repo_root=ROOT)

    # Controlled YAML configs must not be overwritten by update_config_state
    for rel in lp.CONTROLLED_YAML_RELPATHS:
        p = ROOT / rel
        if p.is_file():
            with pytest.raises(ValueError, match="controlled YAML"):
                calibration.update_config_state("R", config_path=str(p))

    # Writable temp target works atomically across generation 1 and failed generation 2
    out_npy = tmp_path / "user_calib_b.npy"
    out_npz = tmp_path / "user_calib_b_points.npz"
    out_meta = cs.calibration_meta_path_for(out_npy)
    mask = tmp_path / "mask.png"
    cv2.imwrite(str(mask), np.zeros((2800, 1500, 3), dtype=np.uint8))

    H1 = np.stack([np.eye(3, dtype=np.float64), np.eye(3, dtype=np.float64)], axis=0)
    H2 = np.stack([np.diag([1.0, 1.0, 1.0]), np.array([[1.0, 0.0, 5.0], [0.0, 1.0, 2.0], [0.0, 0.0, 1.0]])], axis=0)
    resolved = calibration.resolve_writable_calibration_path(out_npy, side="B", repo_root=ROOT)
    assert resolved == out_npy.resolve()

    m1 = cs.build_calibration_metadata(side="B", map_season="2027", map_mask_path=mask, image_width=1600, image_height=1000)
    cs.save_calibration_bundle_atomic(
        resolved, H1, m1, points_npz_path=out_npz, points_payload={"image_points": np.zeros((2, 4, 2))}
    )
    meta1 = json.loads(out_meta.read_text(encoding="utf-8"))
    npy1_bytes = out_npy.read_bytes()
    npz1_bytes = out_npz.read_bytes()
    meta1_bytes = out_meta.read_bytes()

    m2 = cs.build_calibration_metadata(side="B", map_season="2027", map_mask_path=mask, image_width=1600, image_height=1000)
    with pytest.raises(RuntimeError):
        cs.save_calibration_bundle_atomic(
            resolved, H2, m2, points_npz_path=out_npz,
            points_payload={"image_points": np.ones((2, 4, 2))}, fail_after_meta_for_test=True,
        )
    assert out_npy.read_bytes() == npy1_bytes
    assert out_npz.read_bytes() == npz1_bytes
    assert out_meta.read_bytes() == meta1_bytes
    assert json.loads(out_meta.read_text(encoding="utf-8"))["generation_id"] == meta1["generation_id"]


def test_p1_wait_for_first_frame_bounds_timeout_and_error() -> None:
    import calibration

    t0 = time.monotonic()
    with pytest.raises(TimeoutError):
        calibration.wait_for_first_frame(lambda: None, timeout_s=0.15, poll_s=0.02)
    assert time.monotonic() - t0 < 1.0

    with pytest.raises(RuntimeError, match="camera boom"):
        calibration.wait_for_first_frame(lambda: None, timeout_s=1.0, poll_s=0.02, error_getter=lambda: "camera boom")

    box = {"img": None}
    def _deliver():
        time.sleep(0.05)
        box["img"] = np.zeros((10, 10, 3), dtype=np.uint8)
    threading.Thread(target=_deliver, daemon=True).start()
    got = calibration.wait_for_first_frame(lambda: box["img"], timeout_s=1.0, poll_s=0.01)
    assert got.shape == (10, 10, 3)


def test_p1_two_plane_holdout_units_and_empty_returns_none() -> None:
    H_g = np.array([[1.5, 0.0, 10.0], [0.0, 2.0, 20.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    H_e = np.array([[1.2, 0.0, 30.0], [0.0, 1.8, 40.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    mats = np.stack([H_g, H_e], axis=0)

    def _fwd(H, pts):
        arr = np.asarray(pts, dtype=np.float64)
        hom = np.concatenate([arr, np.ones((arr.shape[0], 1))], axis=1)
        p = hom @ H.T
        return p[:, :2] / p[:, 2:3]

    # Empty holdout must return None (never 0.0 cm)
    empty = cs.evaluate_two_plane_holdout(
        mats, [], [], [], [], side="B", span_x=1500.0, span_y=2800.0,
    )
    assert empty["ground"]["error_cm"]["mean"] is None
    assert empty["elevated"]["error_cm"]["mean"] is None
    assert empty["overall"]["error_cm"]["mean"] is None
    assert empty["ground"]["reproj_px"]["mean"] is None
    assert empty["ground"]["map_unit"]["mean"] is None

    # Non-empty holdout across edges, near/far, and two-layer boundary
    g_img = [[100.0, 100.0], [900.0, 1300.0], [500.0, 600.0]]
    g_map = _fwd(H_g, g_img)
    g_map[0, 0] += 3.0  # 3 map_unit shift on ground -> 3.0 cm on 1500x2800, 2.0 px inverse shift
    e_img = [[50.0, 50.0], [1100.0, 1400.0]]
    e_map = _fwd(H_e, e_img)
    e_map[1, 1] += 3.6  # 3.6 map_unit shift -> 3.6 cm, 2.0 px inverse shift

    res = cs.evaluate_two_plane_holdout(
        mats, g_img, g_map, e_img, e_map, side="B", span_x=1500.0, span_y=2800.0,
        ground_meta=[{"layer": "ground", "distance_m": 8.0, "is_edge": True},
                     {"layer": "ground_elevated_boundary", "distance_m": 22.0},
                     {"layer": "ground", "distance_m": 12.0}],
        elevated_meta=[{"layer": "elevated", "distance_m": 10.0, "is_edge": True},
                       {"layer": "elevated_boundary", "distance_m": 24.0}],
    )
    assert abs(res["ground"]["map_unit"]["mean"] - 1.0) < 1e-6
    assert abs(res["ground"]["error_cm"]["mean"] - 1.0) < 1e-6
    assert abs(res["ground"]["reproj_px"]["mean"] - (2.0 / 3.0)) < 1e-6
    assert abs(res["elevated"]["map_unit"]["mean"] - 1.8) < 1e-6
    assert abs(res["elevated"]["reproj_px"]["mean"] - 1.0) < 1e-6
    assert res["overall"]["count"] == 5
    assert "ground_elevated_boundary" in res["ground"]["by_layer_cm"]
    assert "near" in res["ground"]["by_range_cm"] and "far" in res["ground"]["by_range_cm"]
    assert "edge" in res["ground"]["by_region_cm"] and "interior" in res["ground"]["by_region_cm"]


def test_p1_recalibration_reload_and_metadata_rejections(tmp_path: Path) -> None:
    bin_path = _cpp_bin()
    mask_27 = ROOT / "assets/maps/2027/map_mask27.png"
    test_img = ROOT / "assets/test_images/test_image.jpg"
    calib = tmp_path / "field_blue.npy"
    npz = tmp_path / "field_blue_points.npz"
    cfg_path = tmp_path / "field.yaml"

    tpl = yaml.safe_load((ROOT / "configs/offline_video_template.yaml").read_text(encoding="utf-8"))
    tpl["paths"]["calibration"]["blue"] = str(calib)
    cfg_path.write_text(yaml.safe_dump(tpl, allow_unicode=True, sort_keys=False), encoding="utf-8")

    # Gen 1 save -> preflight OK -> C++ load OK
    H1 = np.stack([np.eye(3, dtype=np.float64), np.eye(3, dtype=np.float64)], axis=0)
    m1 = cs.build_calibration_metadata(side="B", map_season="2027", map_mask_path=mask_27, image_width=1600, image_height=1000)
    cs.save_calibration_bundle_atomic(calib, H1, m1, points_npz_path=npz, points_payload={"g": np.zeros((4, 2))})
    gen1 = json.loads(cs.calibration_meta_path_for(calib).read_text())["generation_id"]
    rep1 = pc.run_preflight_check(cfg_path, repo_root=ROOT)
    assert rep1["ok"] is True
    assert gen1[:8] in " ".join(c["detail"] for c in rep1["checks"] if c["name"] == "calibration_metadata")
    p1 = subprocess.run([str(bin_path), "--config", str(cfg_path), "--headless", "--frames", "1"], cwd=str(ROOT), capture_output=True, text=True, timeout=30)
    assert p1.returncode == 0, p1.stderr

    # Gen 2 recalibrate -> preflight & C++ both pick up gen 2
    H2 = H1.copy()
    H2[0, 0, 2] = 10.0
    m2 = cs.build_calibration_metadata(side="B", map_season="2027", map_mask_path=mask_27, image_width=1600, image_height=1000)
    cs.save_calibration_bundle_atomic(calib, H2, m2, points_npz_path=npz, points_payload={"g": np.ones((4, 2))})
    gen2 = json.loads(cs.calibration_meta_path_for(calib).read_text())["generation_id"]
    assert gen2 != gen1
    rep2 = pc.run_preflight_check(cfg_path, repo_root=ROOT)
    assert rep2["ok"] is True
    assert gen2[:8] in " ".join(c["detail"] for c in rep2["checks"] if c["name"] == "calibration_metadata")
    p2 = subprocess.run([str(bin_path), "--config", str(cfg_path), "--headless", "--frames", "1"], cwd=str(ROOT), capture_output=True, text=True, timeout=30)
    assert p2.returncode == 0, p2.stderr

    # Legacy .npy without sidecar: accepted offline on 1500x2800 mask, rejected in competition
    legacy = tmp_path / "legacy.npy"
    np.save(legacy, H1)
    tpl["paths"]["calibration"]["blue"] = str(legacy)
    cfg_leg = tmp_path / "legacy.yaml"
    cfg_leg.write_text(yaml.safe_dump(tpl, allow_unicode=True, sort_keys=False), encoding="utf-8")
    assert pc.run_preflight_check(cfg_leg, repo_root=ROOT)["ok"] is True
    p_leg = subprocess.run([str(bin_path), "--config", str(cfg_leg), "--headless", "--frames", "1"], cwd=str(ROOT), capture_output=True, text=True, timeout=30)
    assert p_leg.returncode == 0, p_leg.stderr

    tpl_comp = yaml.safe_load(yaml.safe_dump(tpl))
    tpl_comp["runtime"]["profile"] = "competition"
    tpl_comp["global"]["camera_mode"] = "hik"
    tpl_comp["referee"]["transport"] = "radio_ros"
    tpl_comp["camera_params"]["device_serial"] = "TESTSERIAL"
    cfg_comp = tmp_path / "comp.yaml"
    cfg_comp.write_text(yaml.safe_dump(tpl_comp, allow_unicode=True, sort_keys=False), encoding="utf-8")
    rep_comp = pc.run_preflight_check(cfg_comp, repo_root=ROOT, has_ros2=True)
    assert rep_comp["ok"] is False
    assert any("calibration_metadata_missing_in_competition" in c["detail"] for c in rep_comp["checks"] if not c["ok"])

    # Wrong side, wrong season, wrong mask hash, torn mixed-gen rejected by BOTH preflight and C++
    bad_calib = tmp_path / "bad.npy"
    bad_meta_p = cs.calibration_meta_path_for(bad_calib)
    for label, mut in (
        ("side", {"side": "R"}),
        ("season", {"map_season": "2026"}),
        ("mask", {"map_mask_sha256": "0" * 64}),
        ("gen", {"npy_sha256": "f" * 64}),
    ):
        np.save(bad_calib, H1)
        bm = cs.build_calibration_metadata(side="B", map_season="2027", map_mask_path=mask_27, image_width=1600, image_height=1000)
        bm["npy_sha256"] = cs.sha256_file(bad_calib)
        bm.update(mut)
        bad_meta_p.write_text(json.dumps(bm), encoding="utf-8")
        tpl["paths"]["calibration"]["blue"] = str(bad_calib)
        c_bad = tmp_path / f"bad_{label}.yaml"
        c_bad.write_text(yaml.safe_dump(tpl, allow_unicode=True, sort_keys=False), encoding="utf-8")
        assert pc.run_preflight_check(c_bad, repo_root=ROOT)["ok"] is False, label
        pc_cpp = subprocess.run([str(bin_path), "--config", str(c_bad), "--headless", "--frames", "1"], cwd=str(ROOT), capture_output=True, text=True, timeout=30)
        assert pc_cpp.returncode != 0, f"C++ must reject {label}"


def test_p1_ultra_video_profile_fingerprint_guard(tmp_path: Path) -> None:
    # Fake file with identical filename MUST NOT trigger ultra2025 auto-matching
    fake_dir = tmp_path / "raw/ultra2025_radar_data"
    fake_dir.mkdir(parents=True)
    (fake_dir / "ultra2025_match.mp4").write_bytes(b"not-ultra-video")
    cfg = {
        "runtime": {"profile": "demo"},
        "global": {"state": "B", "map_season": "2027", "camera_mode": "test",
                   "test": {"video_path": "raw/ultra2025_radar_data/ultra2025_match.mp4"}},
        "paths": {"map_images": {"mask": "assets/maps/2027/map_mask27.png"}},
    }
    matched_fake = lp.video_profile(cfg, tmp_path)
    assert matched_fake["global"]["map_season"] == "2027"

    # Real Ultra video (if present in repo) requires blue side and matches ultra2025
    real_ultra = ROOT / "raw/ultra2025_radar_data/ultra2025_match.mp4"
    if not real_ultra.is_file():
        pytest.skip("Ultra 2025 video not present")
    matched = lp.video_profile(cfg, ROOT)
    assert matched["global"]["map_season"] == "ultra2025"
    cfg_red = yaml.safe_load(yaml.safe_dump(cfg))
    cfg_red["global"]["state"] = "R"
    with pytest.raises(ValueError, match="蓝方"):
        lp.video_profile(cfg_red, ROOT)
