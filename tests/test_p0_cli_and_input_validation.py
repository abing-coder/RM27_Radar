"""P0 fail-first & regression tests for direct CLI launch, strict arg parsing, media overrides, and preflight parity."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
import sys

import cv2
import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

import preflight_check as pc  # noqa: E402


def _cpp_bin() -> Path:
    env = os.environ.get("RM27_RADAR_CPP_BIN", "").strip()
    if env:
        p = Path(env).resolve()
        if p.is_file() and os.access(p, os.X_OK):
            return p
    cand = (ROOT / "cpp" / "build" / "radar_vision_cpp").resolve()
    if cand.is_file() and os.access(cand, os.X_OK):
        return cand
    pytest.skip("radar_vision_cpp binary not found (set RM27_RADAR_CPP_BIN)")


def _sha256_bytes(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_synthetic_video(path: Path, n_frames: int = 15, w: int = 160, h: int = 120) -> list[str]:
    """Write a lossless-ish MJPG AVI where each frame has a distinct solid+stripe pattern and return decoded SHAs."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(path), fourcc, 10.0, (w, h))
    assert writer.isOpened(), f"failed to create synthetic video at {path}"
    for i in range(n_frames):
        frame = np.full((h, w, 3), (i * 15 % 255, (80 + i * 11) % 255, (200 - i * 10) % 255), dtype=np.uint8)
        cv2.rectangle(frame, (10 + i * 5, 20), (40 + i * 5, 80), (255, 255, 255), -1)
        cv2.putText(frame, f"F{i:02d}", (8, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        writer.write(frame)
    writer.release()

    cap = cv2.VideoCapture(str(path))
    assert cap.isOpened()
    shas: list[str] = []
    while True:
        ok, frm = cap.read()
        if not ok:
            break
        shas.append(_sha256_bytes(frm))
    cap.release()
    assert len(shas) == n_frames
    return shas


def _make_distinct_images(base_dir: Path) -> tuple[Path, Path, str, str]:
    img_a = base_dir / "img_a.png"
    img_b_dir = base_dir / "测试 路径"
    img_b_dir.mkdir(parents=True, exist_ok=True)
    img_b = img_b_dir / "img_b.png"

    a = np.full((120, 160, 3), (30, 120, 220), dtype=np.uint8)
    cv2.rectangle(a, (20, 20), (90, 90), (255, 255, 255), -1)
    b = np.full((120, 160, 3), (220, 40, 80), dtype=np.uint8)
    cv2.circle(b, (80, 60), 35, (0, 255, 0), -1)

    assert cv2.imwrite(str(img_a), a)
    assert cv2.imencode(".png", b)[0]
    img_b.write_bytes(cv2.imencode(".png", b)[1].tobytes())

    dec_a = cv2.imread(str(img_a), cv2.IMREAD_COLOR)
    dec_b = cv2.imdecode(np.frombuffer(img_b.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
    sha_a = _sha256_bytes(dec_a)
    sha_b = _sha256_bytes(dec_b)
    assert sha_a != sha_b
    return img_a, img_b, sha_a, sha_b


def _load_template() -> dict:
    return yaml.safe_load((ROOT / "configs" / "offline_video_template.yaml").read_text(encoding="utf-8"))


def _write_cfg(path: Path, cfg: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return path


def _run_bin(bin_path: Path, args: list[str], *, cwd: Path = ROOT, timeout: int = 30) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(bin_path), *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


@pytest.mark.parametrize(
    "bad_args",
    [
        ["--config", "configs/offline_video_template.yaml", "--bogus-flag", "--headless", "--frames", "1"],
        ["--headless", "--frames", "1", "--config"],
        ["--config", "configs/offline_video_template.yaml", "--headless", "--frames", "1", "--video"],
        ["--config", "configs/offline_video_template.yaml", "--headless", "--frames", "1", "--image"],
        ["--config", "configs/offline_video_template.yaml", "--frames", "-1", "--headless"],
        ["--config", "configs/offline_video_template.yaml", "--frames", "abc", "--headless"],
        ["--config", "configs/offline_video_template.yaml", "--frames", "10abc", "--headless"],
        ["--config", "configs/offline_video_template.yaml", "--speed", "0", "--headless", "--frames", "1"],
        ["--config", "configs/offline_video_template.yaml", "--speed", "-1", "--headless", "--frames", "1"],
        ["--config", "configs/offline_video_template.yaml", "--speed", "nan", "--headless", "--frames", "1"],
        ["--config", "configs/offline_video_template.yaml", "--speed", "inf", "--headless", "--frames", "1"],
        ["--config", "configs/offline_video_template.yaml", "--loop", "2", "--headless", "--frames", "1"],
        ["--config", "configs/offline_video_template.yaml", "--start-frame", "-1", "--headless", "--frames", "1"],
        ["--config", "configs/offline_video_template.yaml", "--side", "X", "--headless", "--frames", "1"],
        ["--config", "configs/offline_video_template.yaml", "--side", "RB", "--headless", "--frames", "1"],
        ["--config", "configs/offline_video_template.yaml", "--armor-pool-size", "-1", "--headless", "--frames", "1"],
        ["--config", "configs/offline_video_template.yaml", "--debug-delay-ms", "-5", "--headless", "--frames", "1"],
        ["--config", "configs/offline_video_template.yaml", "--video", "a.mp4", "--image", "b.png", "--headless", "--frames", "1"],
        ["--config", "configs/offline_video_template.yaml", "--occlusion-aware", "--no-occlusion-aware", "--headless", "--frames", "1"],
    ],
)
def test_p0_cli_rejects_invalid_and_conflicting_args(bad_args: list[str]) -> None:
    bin_path = _cpp_bin()
    try:
        proc = _run_bin(bin_path, bad_args, timeout=15)
    except subprocess.TimeoutExpired:
        pytest.fail(f"command hung instead of rejecting invalid args: {bad_args}")
    assert proc.returncode != 0, f"expected non-zero for {bad_args}, got 0\nstdout={proc.stdout}\nstderr={proc.stderr}"
    assert proc.stderr.strip(), f"expected explicit error on stderr for {bad_args}"


def _absolutize_template_paths(cfg: dict) -> dict:
    p = cfg.setdefault("paths", {})
    if p.get("test_img"):
        p["test_img"] = str(ROOT / p["test_img"])
    cal = p.get("calibration") or {}
    for k in ("red", "blue"):
        if cal.get(k):
            cal[k] = str(ROOT / cal[k])
    for section in (p.get("map_images") or {}, *(v for v in (p.get("map_presets") or {}).values() if isinstance(v, dict))):
        for k, v in list(section.items()):
            if isinstance(v, str) and v and not Path(v).is_absolute():
                section[k] = str(ROOT / v)
    md = p.get("models") or {}
    for k, v in list(md.items()):
        if isinstance(v, str) and v and not Path(v).is_absolute():
            md[k] = str(ROOT / v)
    return cfg


def test_p0_omitted_config_reads_root_config_with_zero_publish_guard_and_preset_calib(tmp_path: Path) -> None:
    bin_path = _cpp_bin()
    help_proc = _run_bin(bin_path, ["--help"])
    assert help_proc.returncode == 0
    assert "--video" in help_proc.stdout
    assert "--image" in help_proc.stdout
    assert "config.yaml" in help_proc.stdout

    # 1. Safe zero-publish config.yaml in cwd succeeds on bare launch and logs [Startup]
    safe_cfg = _absolutize_template_paths(_load_template())
    safe_dir = tmp_path / "safe_cwd"
    _write_cfg(safe_dir / "config.yaml", safe_cfg)
    proc = _run_bin(bin_path, ["--headless", "--frames", "1"], cwd=safe_dir)
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    startup_lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("[Startup]")]
    assert len(startup_lines) == 1, f"expected single [Startup] line, got:\n{proc.stdout}"
    sline = startup_lines[0]
    for token in (
        "config=config.yaml",
        "input=",
        "start_frame=",
        "side=",
        "map_season=",
        "map=",
        "calib=",
        "openvino=",
        "schedule=",
        "referee=disabled",
        "publish_disabled=true",
    ):
        assert token in sline, f"missing {token!r} in startup summary: {sline}"

    # 2. Risky config.yaml (radio_ros or competition) MUST be refused on bare launch
    for idx, (prof, trans) in enumerate((("offline", "radio_ros"), ("competition", "disabled"))):
        bad_cfg = _absolutize_template_paths(_load_template())
        bad_cfg["runtime"]["profile"] = prof
        bad_cfg["referee"]["transport"] = trans
        bad_dir = tmp_path / f"bad_cwd_{idx}"
        _write_cfg(bad_dir / "config.yaml", bad_cfg)
        bproc = _run_bin(bin_path, ["--headless", "--frames", "1"], cwd=bad_dir)
        assert bproc.returncode == 2, f"expected rc=2 for bare launch ({prof},{trans}), got {bproc.returncode}\n{bproc.stdout}\n{bproc.stderr}"
        assert "[StartupCheck] FAILED" in bproc.stderr

    # 3. map_presets optional calib_blue auto-binds calibration in both preflight and C++
    ultra_vid = ROOT / "raw/ultra2025_radar_data/ultra2025_match.mp4"
    ultra_blue = ROOT / "raw/ultra2025_radar_data/calibration/blue.npy"
    if ultra_vid.is_file() and ultra_blue.is_file():
        pcfg = _load_template()
        pcfg["global"]["map_season"] = "ultra2025"
        pcfg["global"]["state"] = "B"
        pcfg["global"]["test"]["video_path"] = str(ultra_vid)
        pcfg["global"]["test"]["start_frame"] = 1500
        pcfg["paths"]["map_presets"]["ultra2025"] = {
            "red": "assets/maps/2026/red.jpg",
            "blue": "raw/ultra2025_radar_data/calibration/map_blue.jpg",
            "mask": "raw/ultra2025_radar_data/calibration/map_mask.ultra2025.png",
            "backup": "raw/ultra2025_radar_data/calibration/map.jpg",
            "calib_blue": "raw/ultra2025_radar_data/calibration/blue.npy",
        }
        pyaml = _write_cfg(tmp_path / "preset_calib.yaml", pcfg)
        rep = pc.run_preflight_check(pyaml, repo_root=ROOT)
        assert rep["ok"] is True, rep["checks"]
        assert rep["effective_calib"] == "raw/ultra2025_radar_data/calibration/blue.npy"
        p_cpp = _run_bin(bin_path, ["--config", str(pyaml), "--headless", "--frames", "1"])
        assert p_cpp.returncode == 0, f"stderr={p_cpp.stderr}"
        assert "calib=raw/ultra2025_radar_data/calibration/blue.npy" in p_cpp.stdout

        # Repo root bare launch check when main config.yaml uses ultra2025
        root_cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
        if (root_cfg.get("global") or {}).get("map_season") == "ultra2025" and (root_cfg.get("referee") or {}).get("transport") == "disabled":
            rproc = _run_bin(bin_path, ["--headless", "--frames", "3", "--start-frame", "1500"], cwd=ROOT)
            assert rproc.returncode == 0, f"stderr={rproc.stderr}\nstdout={rproc.stdout}"
            assert "config=config.yaml" in rproc.stdout
            assert "map_season=ultra2025" in rproc.stdout
            assert "calib=raw/ultra2025_radar_data/calibration/blue.npy" in rproc.stdout
            assert "referee=disabled" in rproc.stdout


def test_p0_video_and_image_overrides_unicode_spaces_and_readonly(tmp_path: Path) -> None:
    bin_path = _cpp_bin()
    vid = tmp_path / "测试 视频" / "sample 15.avi"
    shas = _make_synthetic_video(vid, n_frames=15)
    img_a, img_b, sha_a, sha_b = _make_distinct_images(tmp_path)

    # 1. --video overrides template static image, honors --start-frame and --frames, writes exact frame SHAs
    diag_vid = tmp_path / "diag_vid.jsonl"
    p_vid = _run_bin(
        bin_path,
        [
            "--config", "configs/offline_video_template.yaml",
            "--video", str(vid),
            "--start-frame", "5",
            "--frames", "3",
            "--headless",
            "--offline-deterministic",
            "--diag-jsonl", str(diag_vid),
        ],
    )
    assert p_vid.returncode == 0, f"stderr={p_vid.stderr}\nstdout={p_vid.stdout}"
    assert f"test_video:{vid}" in p_vid.stdout
    rows_v = _read_jsonl(diag_vid)
    assert [r["source_frame_idx"] for r in rows_v] == [5, 6, 7]
    assert [r["frame_sha256"] for r in rows_v] == shas[5:8]

    # 2. Relative path works for --video and --image
    rel_vid = os.path.relpath(vid, ROOT)
    diag_rel = tmp_path / "diag_rel.jsonl"
    p_rel = _run_bin(
        bin_path,
        [
            "--config", "configs/offline_video_template.yaml",
            "--video", rel_vid,
            "--start-frame", "2",
            "--frames", "1",
            "--headless",
            "--diag-jsonl", str(diag_rel),
        ],
    )
    assert p_rel.returncode == 0, f"stderr={p_rel.stderr}"
    assert _read_jsonl(diag_rel)[0]["frame_sha256"] == shas[2]

    # 3. --image clears pre-existing global.test.video_path and distinct images give distinct SHAs
    cfg = _load_template()
    cfg["global"]["test"]["video_path"] = str(vid)
    cfg_dir = tmp_path / "ro_cfg"
    cfg_path = _write_cfg(cfg_dir / "has_video.yaml", cfg)
    before_sha = _sha256_file(cfg_path)
    before_mtime = cfg_path.stat().st_mtime_ns
    os.chmod(cfg_dir, stat.S_IRUSR | stat.S_IXUSR)
    try:
        diag_a = tmp_path / "diag_a.jsonl"
        diag_b = tmp_path / "diag_b.jsonl"
        pa = _run_bin(
            bin_path,
            ["--config", str(cfg_path), "--image", str(img_a), "--headless", "--frames", "1", "--diag-jsonl", str(diag_a)],
        )
        pb = _run_bin(
            bin_path,
            ["--config", str(cfg_path), "--image", str(img_b), "--headless", "--frames", "1", "--diag-jsonl", str(diag_b)],
        )
        assert pa.returncode == 0, f"stderr={pa.stderr}"
        assert pb.returncode == 0, f"stderr={pb.stderr}"
        assert f"test_image:{img_a}" in pa.stdout
        assert f"test_image:{img_b}" in pb.stdout
        assert _read_jsonl(diag_a)[0]["frame_sha256"] == sha_a
        assert _read_jsonl(diag_b)[0]["frame_sha256"] == sha_b
    finally:
        os.chmod(cfg_dir, stat.S_IRWXU)

    assert _sha256_file(cfg_path) == before_sha
    assert cfg_path.stat().st_mtime_ns == before_mtime


def test_p0_bad_media_inputs_fail_without_fallback(tmp_path: Path) -> None:
    bin_path = _cpp_bin()
    missing_vid = tmp_path / "missing.mp4"
    empty_vid = tmp_path / "empty.mp4"
    empty_vid.write_bytes(b"")
    corrupt_vid = tmp_path / "corrupt.mp4"
    corrupt_vid.write_bytes(b"not a real video file" * 16)
    empty_img = tmp_path / "empty.png"
    empty_img.write_bytes(b"")
    corrupt_img = tmp_path / "corrupt.png"
    corrupt_img.write_bytes(b"not an image" * 16)
    dir_path = tmp_path / "some_dir"
    dir_path.mkdir()
    good_vid = tmp_path / "good.avi"
    _make_synthetic_video(good_vid, n_frames=5)

    for args in (
        ["--config", "configs/offline_video_template.yaml", "--video", str(missing_vid), "--headless", "--frames", "1"],
        ["--config", "configs/offline_video_template.yaml", "--video", str(empty_vid), "--headless", "--frames", "1"],
        ["--config", "configs/offline_video_template.yaml", "--video", str(corrupt_vid), "--headless", "--frames", "1"],
        ["--config", "configs/offline_video_template.yaml", "--video", str(dir_path), "--headless", "--frames", "1"],
        ["--config", "configs/offline_video_template.yaml", "--video", str(good_vid), "--start-frame", "99", "--headless", "--frames", "1"],
        ["--config", "configs/offline_video_template.yaml", "--image", str(missing_vid), "--headless", "--frames", "1"],
        ["--config", "configs/offline_video_template.yaml", "--image", str(empty_img), "--headless", "--frames", "1"],
        ["--config", "configs/offline_video_template.yaml", "--image", str(corrupt_img), "--headless", "--frames", "1"],
        ["--config", "configs/offline_video_template.yaml", "--image", str(dir_path), "--headless", "--frames", "1"],
    ):
        proc = _run_bin(bin_path, args)
        assert proc.returncode != 0, f"expected non-zero for {args}, stdout={proc.stdout}"
        assert "test_image:assets/test_images/test_image.jpg" not in proc.stdout, f"unexpected fallback for {args}"


def test_p0_media_overrides_rejected_on_non_offline_configs(tmp_path: Path) -> None:
    bin_path = _cpp_bin()
    img_a, _, _, _ = _make_distinct_images(tmp_path)

    cases = [
        {"runtime": {"profile": "competition"}, "referee": {"transport": "disabled"}, "global": {"camera_mode": "test"}},
        {"runtime": {"profile": "offline"}, "referee": {"transport": "radio_ros"}, "global": {"camera_mode": "test"}},
        {"runtime": {"profile": "demo"}, "referee": {"transport": "disabled"}, "global": {"camera_mode": "video"}},
    ]
    for idx, patch in enumerate(cases):
        cfg = _load_template()
        for k, v in patch.items():
            cfg.setdefault(k, {}).update(v)
        cfg_path = _write_cfg(tmp_path / f"blocked_{idx}.yaml", cfg)
        proc = _run_bin(bin_path, ["--config", str(cfg_path), "--image", str(img_a), "--headless", "--frames", "1"])
        assert proc.returncode != 0, f"case {idx} should reject --image, stdout={proc.stdout}"
        rep = pc.run_preflight_check(cfg_path, repo_root=ROOT, image_override=str(img_a))
        assert rep["ok"] is False, f"preflight case {idx} should reject --image"


def test_p0_preflight_validates_media_inputs_and_overrides(tmp_path: Path) -> None:
    good_vid = tmp_path / "good.avi"
    _make_synthetic_video(good_vid, n_frames=5)
    img_a, _, _, _ = _make_distinct_images(tmp_path)
    missing = tmp_path / "missing.mp4"
    empty = tmp_path / "empty.mp4"
    empty.write_bytes(b"")
    corrupt = tmp_path / "corrupt.mp4"
    corrupt.write_bytes(b"junk" * 20)
    d = tmp_path / "adir"
    d.mkdir()

    # Baseline template passes
    rep_tpl = pc.run_preflight_check(ROOT / "configs/offline_video_template.yaml", repo_root=ROOT)
    assert rep_tpl["ok"] is True
    assert "effective_input" in rep_tpl

    # Valid video/image overrides pass
    rep_v = pc.run_preflight_check(
        ROOT / "configs/offline_video_template.yaml", repo_root=ROOT, video_override=str(good_vid), start_frame_override=2
    )
    assert rep_v["ok"] is True
    assert rep_v["effective_input"].startswith("test_video:")

    rep_i = pc.run_preflight_check(
        ROOT / "configs/offline_video_template.yaml", repo_root=ROOT, image_override=str(img_a)
    )
    assert rep_i["ok"] is True
    assert rep_i["effective_input"].startswith("test_image:")

    # Conflicts and bad inputs fail with non-zero CLI exit code
    for args in (
        ["--config", "configs/offline_video_template.yaml", "--video", str(missing), "--json"],
        ["--config", "configs/offline_video_template.yaml", "--video", str(empty), "--json"],
        ["--config", "configs/offline_video_template.yaml", "--video", str(corrupt), "--json"],
        ["--config", "configs/offline_video_template.yaml", "--video", str(d), "--json"],
        ["--config", "configs/offline_video_template.yaml", "--video", str(good_vid), "--start-frame", "99", "--json"],
        ["--config", "configs/offline_video_template.yaml", "--image", str(missing), "--json"],
        ["--config", "configs/offline_video_template.yaml", "--image", str(empty), "--json"],
        ["--config", "configs/offline_video_template.yaml", "--video", str(good_vid), "--image", str(img_a), "--json"],
    ):
        proc = subprocess.run(
            [sys.executable, "-B", str(ROOT / "python/preflight_check.py"), *args],
            cwd=str(ROOT), capture_output=True, text=True, timeout=30,
        )
        assert proc.returncode == 1, f"expected rc=1 for {args}, got {proc.returncode}: {proc.stdout} {proc.stderr}"
        if proc.stdout.strip().startswith("{"):
            assert json.loads(proc.stdout)["ok"] is False

    # Bad YAML video_path fails (matches bad.yaml defect)
    cfg = _load_template()
    cfg["global"]["test"]["video_path"] = str(missing)
    bad_yaml = _write_cfg(tmp_path / "bad.yaml", cfg)
    rep_bad = pc.run_preflight_check(bad_yaml, repo_root=ROOT)
    assert rep_bad["ok"] is False
