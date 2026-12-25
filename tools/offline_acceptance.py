#!/usr/bin/env python3
"""Repeatable offline acceptance check for RMUC 2027 monocular radar station.

Reuses preflight_check, protocol_selftest, compare_replay_outputs, session_report,
and launch_policy without touching real cameras, ROS publishers, or referee links.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Optional

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

import launch_policy as lp  # noqa: E402
import preflight_check as pc  # noqa: E402


def _default_cpp_bin() -> Path:
    env = os.environ.get("RM27_RADAR_CPP_BIN", "").strip()
    if env:
        return Path(env)
    return ROOT / "cpp" / "build" / "radar_vision_cpp"


def _sha256_bytes(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _make_synth_video(path: Path, n_frames: int = 12, w: int = 160, h: int = 120) -> list[str]:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"failed to open VideoWriter for {path}")
    for i in range(n_frames):
        frm = np.full((h, w, 3), (i * 18 % 255, (60 + i * 14) % 255, (210 - i * 12) % 255), dtype=np.uint8)
        cv2.rectangle(frm, (12 + i * 6, 20), (42 + i * 6, 80), (255, 255, 255), -1)
        writer.write(frm)
    writer.release()
    cap = cv2.VideoCapture(str(path))
    shas: list[str] = []
    try:
        while True:
            ok, frm = cap.read()
            if not ok:
                break
            shas.append(_sha256_bytes(frm))
    finally:
        cap.release()
    if len(shas) != n_frames:
        raise RuntimeError(f"expected {n_frames} synthetic frames, got {len(shas)}")
    return shas


def _run_cmd(args: list[str], *, cwd: Path = ROOT, env: Optional[dict[str, str]] = None, timeout: int = 60) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        args,
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def _check_window_mode(cpp_bin: Path, cfg_path: str) -> dict[str, Any]:
    if shutil.which("xvfb-run") is None or shutil.which("xwininfo") is None:
        return {"name": "window_smoke", "status": "uncovered", "ok": True, "detail": "xvfb-run or xwininfo unavailable"}
    env = dict(os.environ, GDK_BACKEND="x11")
    script = (
        f'"{cpp_bin}" --config "{cfg_path}" --frames 20 >/dev/null 2>&1 & '
        'pid=$!; fi=0; fm=0; '
        'for k in $(seq 1 40); do '
        '  kill -0 "$pid" 2>/dev/null || break; '
        '  tree=$(xwininfo -root -tree 2>/dev/null || true); '
        '  echo "$tree" | grep -q \'"img"\' && fi=1 || true; '
        '  echo "$tree" | grep -q \'"map_main"\' && fm=1 || true; '
        '  [ "$fi" = 1 ] && [ "$fm" = 1 ] && break; '
        '  sleep 0.25; '
        'done; '
        'wait "$pid"; rc=$?; echo "WIN=$fi,$fm,$rc"; exit $rc'
    )
    proc = _run_cmd(["xvfb-run", "-a", "-s", "-screen 0 1920x1080x24", "bash", "-c", script], env=env, timeout=60)
    win_ok = proc.returncode == 0 and "WIN=1,1,0" in proc.stdout

    hl_script = (
        f'"{cpp_bin}" --config "{cfg_path}" --headless --frames 5 >/dev/null 2>&1 & '
        'pid=$!; fi=0; fm=0; '
        'for k in $(seq 1 20); do '
        '  kill -0 "$pid" 2>/dev/null || break; '
        '  tree=$(xwininfo -root -tree 2>/dev/null || true); '
        '  echo "$tree" | grep -q \'"img"\' && fi=1 || true; '
        '  echo "$tree" | grep -q \'"map_main"\' && fm=1 || true; '
        '  sleep 0.1; '
        'done; '
        'wait "$pid"; rc=$?; echo "HL=$fi,$fm,$rc"; exit $rc'
    )
    hl_proc = _run_cmd(["xvfb-run", "-a", "-s", "-screen 0 1920x1080x24", "bash", "-c", hl_script], env=env, timeout=60)
    hl_ok = hl_proc.returncode == 0 and "HL=0,0,0" in hl_proc.stdout
    ok = win_ok and hl_ok
    return {
        "name": "window_smoke",
        "status": "pass" if ok else "fail",
        "ok": ok,
        "detail": f"window={proc.stdout.strip()} headless={hl_proc.stdout.strip()}",
    }


def run_acceptance(
    cpp_bin: Path,
    *,
    peer_cpp_bin: Optional[Path] = None,
    out_dir: Optional[Path] = None,
    check_windows: bool = False,
) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    if not (cpp_bin.is_file() and os.access(cpp_bin, os.X_OK)):
        return {
            "ok": False,
            "cpp_bin": str(cpp_bin),
            "checks": [{"name": "cpp_binary", "status": "fail", "ok": False, "detail": f"missing executable: {cpp_bin}"}],
        }
    if peer_cpp_bin is not None and not (peer_cpp_bin.is_file() and os.access(peer_cpp_bin, os.X_OK)):
        return {
            "ok": False,
            "cpp_bin": str(cpp_bin),
            "peer_cpp_bin": str(peer_cpp_bin),
            "checks": [{"name": "peer_cpp_binary", "status": "fail", "ok": False, "detail": f"missing executable: {peer_cpp_bin}"}],
        }

    tmp_ctx = None
    if out_dir is None:
        tmp_ctx = tempfile.TemporaryDirectory(prefix="rm27_offline_accept_")
        work = Path(tmp_ctx.name)
    else:
        work = out_dir
        work.mkdir(parents=True, exist_ok=True)

    try:
        tpl_path = ROOT / "configs" / "offline_video_template.yaml"
        # 1. Read-only preflight on template
        rep_tpl = pc.run_preflight_check(tpl_path, repo_root=ROOT)
        checks.append({
            "name": "preflight_template",
            "status": "pass" if rep_tpl["ok"] else "fail",
            "ok": bool(rep_tpl["ok"]),
            "detail": f"effective_input={rep_tpl.get('effective_input')} errors={rep_tpl['summary']['errors']}",
        })

        # 2. Bad input rejection (preflight + C++ both reject missing video without fallback)
        missing_vid = work / "missing.mp4"
        pf_bad = _run_cmd([sys.executable, "-B", str(ROOT / "python/preflight_check.py"), "--config", str(tpl_path), "--video", str(missing_vid), "--json"])
        cpp_bad = _run_cmd([str(cpp_bin), "--config", str(tpl_path), "--video", str(missing_vid), "--headless", "--frames", "1"])
        no_fb = "test_image:assets/test_images/test_image.jpg" not in cpp_bad.stdout
        bad_ok = pf_bad.returncode == 1 and cpp_bad.returncode != 0 and no_fb
        checks.append({
            "name": "bad_input_rejection",
            "status": "pass" if bad_ok else "fail",
            "ok": bad_ok,
            "detail": f"preflight_rc={pf_bad.returncode} cpp_rc={cpp_bad.returncode} no_fallback={no_fb}",
        })

        # 3. Offline in-memory protocol self-test
        proto = _run_cmd([sys.executable, "-B", str(ROOT / "python/protocol_selftest.py"), "--json"])
        proto_ok = False
        proto_detail = f"rc={proto.returncode}"
        if proto.returncode == 0 and proto.stdout.strip():
            pdata = json.loads(proto.stdout)
            proto_ok = pdata.get("ok") is True and pdata.get("hardware_touched") is False
            proto_detail = f"ok={pdata.get('ok')} hardware_touched={pdata.get('hardware_touched')} checks={len(pdata.get('checks', []))}"
        checks.append({"name": "protocol_selftest", "status": "pass" if proto_ok else "fail", "ok": proto_ok, "detail": proto_detail})

        # 4. Synthetic video & distinct images override verification
        vid = work / "synth_12.avi"
        shas = _make_synth_video(vid, n_frames=12)
        diag_vid = work / "synth_vid.jsonl"
        pv = _run_cmd([
            str(cpp_bin), "--config", str(tpl_path), "--video", str(vid),
            "--start-frame", "3", "--frames", "4", "--headless", "--offline-deterministic",
            "--diag-jsonl", str(diag_vid),
        ])
        img_a = work / "img_a.png"
        img_b = work / "img_b.png"
        arr_a = np.full((120, 160, 3), (20, 120, 220), dtype=np.uint8)
        arr_b = np.full((120, 160, 3), (220, 30, 80), dtype=np.uint8)
        cv2.imwrite(str(img_a), arr_a)
        cv2.imwrite(str(img_b), arr_b)
        da = work / "img_a.jsonl"
        db = work / "img_b.jsonl"
        pa = _run_cmd([str(cpp_bin), "--config", str(tpl_path), "--image", str(img_a), "--headless", "--frames", "1", "--diag-jsonl", str(da)])
        pb = _run_cmd([str(cpp_bin), "--config", str(tpl_path), "--image", str(img_b), "--headless", "--frames", "1", "--diag-jsonl", str(db)])
        syn_ok = False
        syn_detail = f"vid_rc={pv.returncode} a_rc={pa.returncode} b_rc={pb.returncode}"
        if pv.returncode == 0 and pa.returncode == 0 and pb.returncode == 0:
            rows_v = _read_jsonl(diag_vid)
            sha_a = _read_jsonl(da)[0]["frame_sha256"]
            sha_b = _read_jsonl(db)[0]["frame_sha256"]
            idx_ok = [r["source_frame_idx"] for r in rows_v] == [3, 4, 5, 6]
            sha_ok = [r["frame_sha256"] for r in rows_v] == shas[3:7]
            img_ok = (sha_a == _sha256_bytes(cv2.imread(str(img_a)))) and (sha_b == _sha256_bytes(cv2.imread(str(img_b)))) and (sha_a != sha_b)
            syn_ok = idx_ok and sha_ok and img_ok
            syn_detail = f"idx_ok={idx_ok} sha_ok={sha_ok} img_distinct_ok={img_ok}"
        checks.append({"name": "synthetic_media_override", "status": "pass" if syn_ok else "fail", "ok": syn_ok, "detail": syn_detail})

        # 5. Static image deterministic parity (self or cross-binary)
        bin_b = peer_cpp_bin if peer_cpp_bin is not None else cpp_bin
        st_a = work / "static_a.jsonl"
        st_b = work / "static_b.jsonl"
        psa = _run_cmd([str(cpp_bin), "--config", str(tpl_path), "--headless", "--offline-deterministic", "--frames", "15", "--diag-jsonl", str(st_a)])
        psb = _run_cmd([str(bin_b), "--config", str(tpl_path), "--headless", "--offline-deterministic", "--frames", "15", "--diag-jsonl", str(st_b)])
        cmp_st = _run_cmd([
            sys.executable, "-B", str(ROOT / "tools/compare_replay_outputs.py"),
            str(st_a), str(st_b), "--time-tol-ns", "0", "--require-measured",
        ]) if (psa.returncode == 0 and psb.returncode == 0) else None
        st_ok = cmp_st is not None and cmp_st.returncode == 0
        checks.append({
            "name": "static_deterministic_parity",
            "status": "pass" if st_ok else "fail",
            "ok": st_ok,
            "detail": (cmp_st.stdout.strip() if cmp_st is not None else f"rc_a={psa.returncode} rc_b={psb.returncode}"),
        })

        # 6. Session recording & session_report.py
        sess_dir = work / "session_smoke"
        psess = _run_cmd([str(cpp_bin), "--config", str(tpl_path), "--headless", "--frames", "5", "--session-dir", str(sess_dir)])
        srep = _run_cmd([sys.executable, "-B", str(ROOT / "python/session_report.py"), str(sess_dir)]) if psess.returncode == 0 else None
        sess_ok = srep is not None and srep.returncode == 0
        checks.append({
            "name": "session_report",
            "status": "pass" if sess_ok else "fail",
            "ok": sess_ok,
            "detail": f"run_rc={psess.returncode} report_rc={srep.returncode if srep else 'skip'}",
        })

        # 7. Optional Ultra 2025 clip parity (marked uncovered when external asset absent)
        ultra_path = ROOT / "raw" / "ultra2025_radar_data" / "ultra2025_match.mp4"
        if ultra_path.is_file():
            base_cfg = yaml.safe_load(tpl_path.read_text(encoding="utf-8"))
            base_cfg["global"]["test"]["video_path"] = "raw/ultra2025_radar_data/ultra2025_match.mp4"
            base_cfg["global"]["test"]["start_frame"] = 1500
            matched = lp.video_profile(base_cfg, ROOT)
            ultra_yaml = lp.write_effective_config(matched, work / "ultra1500.yaml", project_root=ROOT)
            ua = work / "ultra_a.jsonl"
            ub = work / "ultra_b.jsonl"
            pua = _run_cmd([str(cpp_bin), "--config", str(ultra_yaml), "--headless", "--offline-deterministic", "--frames", "20", "--diag-jsonl", str(ua)])
            pub = _run_cmd([str(bin_b), "--config", str(ultra_yaml), "--headless", "--offline-deterministic", "--frames", "20", "--diag-jsonl", str(ub)])
            cmp_u = _run_cmd([
                sys.executable, "-B", str(ROOT / "tools/compare_replay_outputs.py"),
                str(ua), str(ub), "--time-tol-ns", "0", "--require-measured",
            ]) if (pua.returncode == 0 and pub.returncode == 0) else None
            u_ok = cmp_u is not None and cmp_u.returncode == 0
            checks.append({
                "name": "ultra2025_replay",
                "status": "pass" if u_ok else "fail",
                "ok": u_ok,
                "detail": (cmp_u.stdout.strip() if cmp_u is not None else f"rc_a={pua.returncode} rc_b={pub.returncode}"),
            })
        else:
            checks.append({
                "name": "ultra2025_replay",
                "status": "uncovered",
                "ok": True,
                "detail": "external Ultra 2025 video not present; covered by synthetic_media_override",
            })

        # 8. Optional X11 window vs headless smoke check
        if check_windows:
            checks.append(_check_window_mode(cpp_bin, str(tpl_path)))
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()

    ok_all = all(c["ok"] for c in checks)
    return {
        "ok": ok_all,
        "cpp_bin": str(cpp_bin),
        "peer_cpp_bin": str(peer_cpp_bin) if peer_cpp_bin is not None else None,
        "checks": checks,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cpp-bin", type=Path, default=_default_cpp_bin(), help="Primary radar_vision_cpp executable")
    ap.add_argument("--peer-cpp-bin", type=Path, default=None, help="Optional peer executable for cross-branch parity")
    ap.add_argument("--out-dir", type=Path, default=None, help="Optional directory to retain logs/artifacts")
    ap.add_argument("--check-windows", action="store_true", help="Verify img/map_main under xvfb-run and 0 windows in --headless")
    ap.add_argument("--json", action="store_true", help="Emit JSON report")
    args = ap.parse_args(argv)

    report = run_acceptance(
        args.cpp_bin,
        peer_cpp_bin=args.peer_cpp_bin,
        out_dir=args.out_dir,
        check_windows=args.check_windows,
    )
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        status = "OK" if report["ok"] else "FAIL"
        print(f"[OfflineAccept {status}] cpp_bin={report['cpp_bin']}")
        for c in report["checks"]:
            print(f"  [{c['status'].upper()}] {c['name']}: {c['detail']}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
