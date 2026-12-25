"""P2 tests: static image clock parity, playback controls/seek/reset, session report, and protocol boundaries."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import time

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

import launch_policy as lp  # noqa: E402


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


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _make_numbered_video(path: Path, n_frames: int = 80, w: int = 320, h: int = 240) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 20.0, (w, h))
    assert writer.isOpened()
    for i in range(n_frames):
        frm = np.full((h, w, 3), (30, 50 + (i * 2) % 180, 90), dtype=np.uint8)
        cv2.putText(frm, f"{i:03d}", (40, 140), cv2.FONT_HERSHEY_SIMPLEX, 2.5, (255, 255, 255), 5)
        writer.write(frm)
    writer.release()
    return path


def _append_cmd(ctrl_path: Path, payload: dict) -> None:
    with ctrl_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(payload) + "\n")
        fh.flush()


def _wait_status(status_path: Path, pred, timeout_s: float = 12.0) -> dict:
    deadline = time.monotonic() + timeout_s
    last: dict = {}
    while time.monotonic() < deadline:
        if status_path.is_file():
            try:
                last = json.loads(status_path.read_text(encoding="utf-8"))
                if pred(last):
                    return last
            except Exception:
                pass
        time.sleep(0.05)
    raise AssertionError(f"timed out waiting for status condition; last={last}")


def test_p2_static_image_clock_deterministic_and_steady_mono(tmp_path: Path) -> None:
    bin_path = _cpp_bin()
    det_a = tmp_path / "det_a.jsonl"
    det_b = tmp_path / "det_b.jsonl"
    for out_p in (det_a, det_b):
        proc = subprocess.run(
            [
                str(bin_path), "--config", "configs/offline_video_template.yaml",
                "--headless", "--offline-deterministic", "--frames", "10", "--diag-jsonl", str(out_p),
            ],
            cwd=str(ROOT), capture_output=True, text=True, timeout=30,
        )
        assert proc.returncode == 0, proc.stderr

    rows_a = _read_jsonl(det_a)
    rows_b = _read_jsonl(det_b)
    assert len(rows_a) == 10 and len(rows_b) == 10
    assert all(r["clock_domain"] == "offline_deterministic_image" for r in rows_a)
    assert [r["capture_time_ns"] for r in rows_a] == [i * 40_000_000 for i in range(10)]
    cmp_proc = subprocess.run(
        [
            sys.executable, "-B", str(ROOT / "tools/compare_replay_outputs.py"),
            str(det_a), str(det_b), "--time-tol-ns", "0", "--require-measured",
        ],
        cwd=str(ROOT), capture_output=True, text=True, timeout=20,
    )
    assert cmp_proc.returncode == 0, cmp_proc.stdout + cmp_proc.stderr

    # Normal real-time window run (skip cleanly if xvfb-run unavailable)
    xvfb = subprocess.run(["which", "xvfb-run"], capture_output=True, text=True)
    if xvfb.returncode != 0:
        pytest.skip("xvfb-run not available")
    win_j = tmp_path / "win.jsonl"
    env = dict(os.environ, GDK_BACKEND="x11")
    wp = subprocess.run(
        [
            "xvfb-run", "-a", "-s", "-screen 0 1920x1080x24",
            str(bin_path), "--config", "configs/offline_video_template.yaml",
            "--frames", "10", "--diag-jsonl", str(win_j),
        ],
        cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=30,
    )
    assert wp.returncode == 0, wp.stderr
    wrows = _read_jsonl(win_j)
    assert len(wrows) == 10
    assert all(r["clock_domain"] == "steady_mono" for r in wrows)
    stamps = [r["capture_time_ns"] for r in wrows]
    assert all(b > a for a, b in zip(stamps, stamps[1:]))


def test_p2_playback_controls_seek_reset_speed_loop_and_session_report(tmp_path: Path) -> None:
    bin_path = _cpp_bin()
    vid = _make_numbered_video(tmp_path / "numbered_80.avi", n_frames=80)
    ctrl = tmp_path / "control.jsonl"
    status = tmp_path / "status.json"
    sess = tmp_path / "session_1"
    diag = tmp_path / "diag.jsonl"
    ctrl.write_text("", encoding="utf-8")

    # 1. Interactive control lifecycle: pause -> step -> seek +30 -> seek -30 -> speed -> loop -> restart -> stop
    proc = subprocess.Popen(
        [
            str(bin_path), "--config", "configs/offline_video_template.yaml",
            "--video", str(vid), "--headless", "--loop", "0", "--speed", "1.0",
            "--control-file", str(ctrl), "--status-json", str(status),
            "--session-dir", str(sess), "--diag-jsonl", str(diag),
        ],
        cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    try:
        st0 = _wait_status(status, lambda s: s.get("running") and s.get("frame_idx", 0) >= 1)
        _append_cmd(ctrl, {"action": "pause"})
        st_p = _wait_status(status, lambda s: s.get("paused") is True)
        f_paused = st_p["frame_idx"]

        _append_cmd(ctrl, {"action": "step"})
        st_step = _wait_status(status, lambda s: s.get("frame_idx", 0) >= f_paused + 1)
        gen0 = st_step["stream_generation"]

        _append_cmd(ctrl, {"action": "seek", "frame": min(75, st_step["source_frame_idx"] + 30)})
        st_fwd = _wait_status(status, lambda s: s.get("stream_generation", 0) > gen0)
        gen1 = st_fwd["stream_generation"]
        assert st_fwd["source_frame_idx"] >= 25

        _append_cmd(ctrl, {"action": "seek", "frame": max(0, st_fwd["source_frame_idx"] - 30)})
        st_back = _wait_status(status, lambda s: s.get("stream_generation", 0) > gen1)
        gen2 = st_back["stream_generation"]

        _append_cmd(ctrl, {"action": "set_speed", "speed": 2.5})
        st_spd1 = _wait_status(status, lambda s: abs(float(s.get("playback_speed", 0.0)) - 2.5) < 0.05)
        _append_cmd(ctrl, {"action": "set_speed", "speed": 0.5})
        _wait_status(status, lambda s: abs(float(s.get("playback_speed", 0.0)) - 0.5) < 0.05)

        _append_cmd(ctrl, {"action": "set_loop", "loop": True})
        _wait_status(status, lambda s: s.get("loop") is True)
        _append_cmd(ctrl, {"action": "set_loop", "loop": False})
        _wait_status(status, lambda s: s.get("loop") is False)

        _append_cmd(ctrl, {"action": "restart"})
        st_rst = _wait_status(status, lambda s: s.get("stream_generation", 0) > gen2 and s.get("source_frame_idx") == 0)
        assert st_rst["paused"] is False

        _append_cmd(ctrl, {"action": "stop"})
        proc.wait(timeout=15)
        assert proc.returncode == 0
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)

    rows = _read_jsonl(diag)
    gens = {r["stream_generation"] for r in rows}
    assert len(gens) >= 4, f"expected >=4 stream generations across seek+seek+restart, got {gens}"
    # Validate row schema, target uniqueness, coordinate bounds, and valid flag semantics
    for r in rows:
        tmap = r["targets"]
        assert isinstance(tmap, dict)
        for name, entry in tmap.items():
            assert entry["state"] in ("measured", "occlusion_hold", "blind_prediction", "missing")
            for k in ("raw_position_cm", "filtered_position_cm", "predicted_position_cm", "position_cm"):
                assert k in entry
            if entry["valid"]:
                assert entry["state"] == "measured"
                px, py = entry["position_cm"]
                assert 0.0 <= px <= 2800.0 and 0.0 <= py <= 1500.0

    # Session report runs cleanly against generated session dir
    rep = subprocess.run(
        [sys.executable, "-B", str(ROOT / "python/session_report.py"), str(sess)],
        cwd=str(ROOT), capture_output=True, text=True, timeout=20,
    )
    assert rep.returncode == 0, rep.stderr + rep.stdout

    # Normal EOF exits 0 cleanly and writes fresh session without reusing old session
    sess2 = tmp_path / "session_eof"
    eof_proc = subprocess.run(
        [
            str(bin_path), "--config", "configs/offline_video_template.yaml",
            "--video", str(vid), "--start-frame", "75", "--loop", "0", "--headless",
            "--session-dir", str(sess2),
        ],
        cwd=str(ROOT), capture_output=True, text=True, timeout=20,
    )
    assert eof_proc.returncode == 0, eof_proc.stderr
    assert sess2.is_dir() and (sess2 / "session_manifest.json").is_file()
    man2 = json.loads((sess2 / "session_manifest.json").read_text(encoding="utf-8"))
    assert man2["frames_processed"] == 5


def test_p2_protocol_selftest_and_readiness_layers() -> None:
    proc = subprocess.run(
        [sys.executable, "-B", str(ROOT / "python/protocol_selftest.py"), "--json"],
        cwd=str(ROOT), capture_output=True, text=True, timeout=20,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    data = json.loads(proc.stdout)
    assert data["ok"] is True

    # Readiness layers remain distinct
    s0 = lp.build_readiness_status(True, None, telemetry_ready=False)
    assert s0 == {
        "vision_running": True,
        "telemetry_ready": False,
        "bridge_online": False,
        "tx_written": False,
        "referee_confirmed": False,
    }
    s1 = lp.build_readiness_status(True, {"radio_online": True, "last_ack": {"written": True}}, telemetry_ready=True)
    assert s1["telemetry_ready"] is True and s1["bridge_online"] is True
    assert s1["tx_written"] is True and s1["referee_confirmed"] is False
    s2 = lp.build_readiness_status(
        True, {"radio_online": True, "last_ack": {"written": True}, "last_referee_packet_at": 123.4}, telemetry_ready=True
    )
    assert s2["referee_confirmed"] is True
