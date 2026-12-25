"""Read-only preflight check for RMUC 2027 monocular radar configurations (M4).

Does NOT open cameras, serial ports, ROS publishers, or Gazebo services, and does NOT modify files.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any, Mapping, Optional

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

from blind_zone_predictor import normalize_blind_zone_mode
from calibration_solver import calibration_meta_path_for
from projection_anchor import normalize_point_source


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_path(base_dir: Path, raw: str) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else (base_dir / p)


def _check_model_dir(base_dir: Path, raw: str, label: str, checks: list[dict[str, Any]]) -> None:
    if not raw:
        checks.append({"name": f"model_{label}", "level": "ERROR", "ok": False, "detail": "missing path"})
        return
    p = _resolve_path(base_dir, raw)
    if p.is_dir():
        xmls = list(p.glob("*.xml"))
        bins = list(p.glob("*.bin"))
        ok = bool(xmls and bins)
        detail = f"found xml={len(xmls)} bin={len(bins)} in {p}" if ok else f"missing .xml/.bin in {p}"
        checks.append({"name": f"model_{label}", "level": "OK" if ok else "ERROR", "ok": ok, "detail": detail})
    elif p.is_file():
        checks.append({"name": f"model_{label}", "level": "OK", "ok": True, "detail": f"file exists: {p}"})
    else:
        checks.append({"name": f"model_{label}", "level": "ERROR", "ok": False, "detail": f"not found: {p}"})


def _resolve_media_path(base_dir: Path, raw: str, *, from_cli_override: bool) -> Path:
    p = Path(raw)
    if p.is_absolute():
        return p
    return p if from_cli_override else (base_dir / p)


def _validate_test_video(path: Path, raw: str, start_frame: int, checks: list[dict[str, Any]]) -> None:
    if not path.is_file():
        checks.append({"name": "test_media_input", "level": "ERROR", "ok": False, "detail": f"test video not found or not a regular file: {raw}"})
        return
    try:
        if path.stat().st_size == 0:
            checks.append({"name": "test_media_input", "level": "ERROR", "ok": False, "detail": f"test video is empty: {raw}"})
            return
    except OSError as exc:
        checks.append({"name": "test_media_input", "level": "ERROR", "ok": False, "detail": f"cannot stat test video {raw}: {exc}"})
        return
    if start_frame < 0:
        checks.append({"name": "test_media_input", "level": "ERROR", "ok": False, "detail": f"start_frame must be >= 0, got {start_frame}"})
        return
    try:
        import cv2
    except Exception:
        checks.append({"name": "test_media_input", "level": "WARN", "ok": True, "detail": f"video exists ({path}); cv2 unavailable for decode check"})
        return
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        checks.append({"name": "test_media_input", "level": "ERROR", "ok": False, "detail": f"failed to open test video: {raw}"})
        return
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total <= 0:
            checks.append({"name": "test_media_input", "level": "ERROR", "ok": False, "detail": f"test video has zero readable frames: {raw}"})
            return
        if start_frame >= total:
            checks.append({"name": "test_media_input", "level": "ERROR", "ok": False, "detail": f"start_frame {start_frame} out of range (total={total}): {raw}"})
            return
        if start_frame > 0:
            seek_ok = cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
            actual = cap.get(cv2.CAP_PROP_POS_FRAMES)
            if not seek_ok or abs(actual - float(start_frame)) > 1.5:
                checks.append({"name": "test_media_input", "level": "ERROR", "ok": False, "detail": f"seek failed requested={start_frame} actual={actual}: {raw}"})
                return
        ok, frame = cap.read()
        if not ok or frame is None or frame.size == 0:
            checks.append({"name": "test_media_input", "level": "ERROR", "ok": False, "detail": f"failed to decode frame {start_frame} from video: {raw}"})
            return
        checks.append({"name": "test_media_input", "level": "OK", "ok": True, "detail": f"test_video:{raw} frames={total} start_frame={start_frame} shape={frame.shape[1]}x{frame.shape[0]}"})
    finally:
        cap.release()


def _validate_test_image(path: Path, raw: str, checks: list[dict[str, Any]]) -> None:
    if not path.is_file():
        checks.append({"name": "test_media_input", "level": "ERROR", "ok": False, "detail": f"test image not found or not a regular file: {raw}"})
        return
    try:
        data = path.read_bytes()
    except OSError as exc:
        checks.append({"name": "test_media_input", "level": "ERROR", "ok": False, "detail": f"cannot read test image {raw}: {exc}"})
        return
    if not data:
        checks.append({"name": "test_media_input", "level": "ERROR", "ok": False, "detail": f"test image is empty: {raw}"})
        return
    try:
        import cv2
        import numpy as np
    except Exception:
        checks.append({"name": "test_media_input", "level": "WARN", "ok": True, "detail": f"image exists ({path}); cv2 unavailable for decode check"})
        return
    img = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None or img.size == 0:
        checks.append({"name": "test_media_input", "level": "ERROR", "ok": False, "detail": f"failed to decode test image: {raw}"})
        return
    checks.append({"name": "test_media_input", "level": "OK", "ok": True, "detail": f"test_image:{raw} shape={img.shape[1]}x{img.shape[0]}"})


def run_preflight_check(
    config_path: str | Path,
    *,
    repo_root: Optional[Path] = None,
    has_ros2: Optional[bool] = None,
    allow_sim_modes: bool = False,
    video_override: Optional[str] = None,
    image_override: Optional[str] = None,
    start_frame_override: Optional[int] = None,
) -> dict[str, Any]:
    cfg_path = Path(config_path)
    base_dir = Path(repo_root) if repo_root is not None else ROOT
    checks: list[dict[str, Any]] = []

    if not cfg_path.is_file():
        return {
            "ok": False,
            "config_path": str(cfg_path),
            "checks": [{"name": "config_exists", "level": "ERROR", "ok": False, "detail": f"missing {cfg_path}"}],
            "summary": {"errors": 1, "warnings": 0},
            "clock_domain": "unknown",
            "publish_disabled": None,
        }

    try:
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    except Exception as exc:
        return {
            "ok": False,
            "config_path": str(cfg_path),
            "checks": [{"name": "config_yaml", "level": "ERROR", "ok": False, "detail": str(exc)}],
            "summary": {"errors": 1, "warnings": 0},
            "clock_domain": "unknown",
            "publish_disabled": None,
        }
    if not isinstance(cfg, Mapping):
        return {
            "ok": False,
            "config_path": str(cfg_path),
            "checks": [{"name": "config_yaml", "level": "ERROR", "ok": False, "detail": "root must be a mapping"}],
            "summary": {"errors": 1, "warnings": 0},
            "clock_domain": "unknown",
            "publish_disabled": None,
        }

    g = dict(cfg.get("global") or {})
    rt = dict(cfg.get("runtime") or {})
    proj = dict(cfg.get("projection") or {})
    inf = dict(cfg.get("inference") or {})
    paths = dict(cfg.get("paths") or {})
    ref = dict(cfg.get("referee") or {})
    cam_params = dict(cfg.get("camera_params") or {})
    bz = dict(cfg.get("blind_zone") or {})
    alg = dict(cfg.get("algorithm") or {})
    pf = dict(cfg.get("position_filter") or alg.get("position_filter") or {})

    profile = str(rt.get("profile") or "offline").strip().lower()
    side = str(g.get("state") or "").strip().upper()
    cam_mode = str(g.get("camera_mode") or "test").strip().lower()
    season = str(g.get("map_season") or "").strip()
    transport = str(ref.get("transport") or "radio_ros").strip().lower()
    publish_disabled = transport == "disabled" or bool(rt.get("disable_publish", False))

    clock_domain = (
        "sim_ros_clock" if cam_mode == "ros2" else ("camera_capture" if cam_mode == "hik" else "offline_replay")
    )

    if side in ("R", "B"):
        checks.append({"name": "side", "level": "OK", "ok": True, "detail": side})
    else:
        checks.append({"name": "side", "level": "ERROR", "ok": False, "detail": f"invalid global.state={side!r}"})

    # Projection / filter / blind-zone mode validation
    try:
        ps = normalize_point_source(str(proj.get("point_source", "car_bottom")), allow_sim_modes=allow_sim_modes)
        checks.append({"name": "point_source", "level": "OK", "ok": True, "detail": ps})
    except ValueError as exc:
        checks.append({"name": "point_source", "level": "ERROR", "ok": False, "detail": str(exc)})

    ftype = str(pf.get("type", "kalman")).strip().lower()
    if ftype in ("", "kalman", "none", "raw", "off", "sliding_window", "window"):
        checks.append({"name": "position_filter", "level": "OK", "ok": True, "detail": ftype or "kalman"})
    else:
        checks.append({"name": "position_filter", "level": "ERROR", "ok": False, "detail": f"unknown type={ftype!r}"})

    try:
        bmode = normalize_blind_zone_mode(str(bz.get("mode", "legacy")))
        checks.append({"name": "blind_zone_mode", "level": "OK", "ok": True, "detail": bmode})
    except ValueError as exc:
        checks.append({"name": "blind_zone_mode", "level": "ERROR", "ok": False, "detail": str(exc)})

    # Media input & CLI override checks (keeps parity with radar_vision_cpp P0 rules)
    test_cfg = dict(g.get("test") or {})
    start_frame = int(start_frame_override) if start_frame_override is not None else int(test_cfg.get("start_frame", 0) or 0)
    effective_input = f"{cam_mode}"
    override_conflict = False
    if video_override is not None and image_override is not None:
        checks.append({"name": "media_override_conflict", "level": "ERROR", "ok": False, "detail": "--video and --image are mutually exclusive"})
        effective_input = "conflict"
        override_conflict = True
    elif video_override is not None or image_override is not None:
        ov_val = video_override if video_override is not None else image_override
        if not str(ov_val).strip():
            checks.append({"name": "media_override_policy", "level": "ERROR", "ok": False, "detail": "empty media override path"})
        elif profile == "competition" or transport != "disabled" or cam_mode != "test":
            checks.append({
                "name": "media_override_policy",
                "level": "ERROR",
                "ok": False,
                "detail": f"--video/--image require offline zero-publish mode (profile!=competition, transport=disabled, camera_mode=test); got profile={profile} transport={transport} camera_mode={cam_mode}",
            })
            override_conflict = True

    if not override_conflict and cam_mode == "test":
        if video_override is not None:
            eff_video_raw = str(video_override)
            eff_img_raw = ""
            from_cli = True
        elif image_override is not None:
            eff_video_raw = ""
            eff_img_raw = str(image_override)
            from_cli = True
        else:
            eff_video_raw = str(test_cfg.get("video_path") or "")
            eff_img_raw = str(paths.get("test_img") or "")
            from_cli = False
        if eff_video_raw:
            effective_input = f"test_video:{eff_video_raw}"
            _validate_test_video(_resolve_media_path(base_dir, eff_video_raw, from_cli_override=from_cli), eff_video_raw, start_frame, checks)
        elif eff_img_raw:
            effective_input = f"test_image:{eff_img_raw}"
            _validate_test_image(_resolve_media_path(base_dir, eff_img_raw, from_cli_override=from_cli), eff_img_raw, checks)
        else:
            effective_input = "test_unset"
    elif start_frame < 0:
        checks.append({"name": "test_media_input", "level": "ERROR", "ok": False, "detail": f"start_frame must be >= 0, got {start_frame}"})

    # Map mask resolution
    map_images = dict(paths.get("map_images") or {})
    presets = dict(paths.get("map_presets") or {})
    active_preset: dict[str, Any] = {}
    if season and season in presets and isinstance(presets[season], Mapping):
        active_preset = dict(presets[season])
        map_images.update(active_preset)
    mask_raw = str(map_images.get("mask") or "")
    mask_path = _resolve_path(base_dir, mask_raw) if mask_raw else None
    mask_sha = ""
    if mask_path and mask_path.is_file():
        mask_sha = _sha256_file(mask_path)
        checks.append({"name": "map_mask", "level": "OK", "ok": True, "detail": f"{mask_path} sha256={mask_sha[:12]}"})
    else:
        checks.append({"name": "map_mask", "level": "ERROR", "ok": False, "detail": f"missing mask: {mask_raw}"})

    # Calibration check + sidecar metadata consistency
    calib_cfg = dict(paths.get("calibration") or {})
    side_key = "red" if side == "R" else "blue"
    calib_preset_key = "calib_red" if side == "R" else "calib_blue"
    calib_raw = str(active_preset.get(calib_preset_key) or calib_cfg.get(side_key) or "")
    calib_path = _resolve_path(base_dir, calib_raw) if calib_raw else None
    if calib_path and calib_path.is_file():
        calib_sha = _sha256_file(calib_path)
        meta_path = calibration_meta_path_for(calib_path)
        if meta_path.is_file():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                mside = str(meta.get("side") or "").upper()
                mseason = str(meta.get("map_season") or "").strip()
                mnpy_sha = str(meta.get("npy_sha256") or "").strip()
                sx = float(meta.get("scale_x", 1.0))
                sy = float(meta.get("scale_y", 1.0))
                cx = float(meta.get("crop_x", 0.0))
                cy = float(meta.get("crop_y", 0.0))
                import math as _math
                if mside and side in ("R", "B") and mside != side:
                    checks.append({
                        "name": "calibration_metadata",
                        "level": "ERROR",
                        "ok": False,
                        "detail": f"calibration_side_mismatch: meta={mside} cfg={side}",
                    })
                elif mnpy_sha and mnpy_sha != calib_sha:
                    checks.append({
                        "name": "calibration_metadata",
                        "level": "ERROR",
                        "ok": False,
                        "detail": f"calibration_generation_mismatch: npy_sha256 meta={mnpy_sha[:12]} actual={calib_sha[:12]}",
                    })
                elif meta.get("map_mask_sha256") and mask_sha and meta["map_mask_sha256"] != mask_sha:
                    checks.append({
                        "name": "calibration_metadata",
                        "level": "ERROR",
                        "ok": False,
                        "detail": "calibration_mask_hash_mismatch: map_mask_sha256 mismatch between metadata and active mask",
                    })
                elif mseason and season and mseason != season:
                    checks.append({
                        "name": "calibration_metadata",
                        "level": "ERROR",
                        "ok": False,
                        "detail": f"calibration_season_mismatch: meta={mseason} cfg={season}",
                    })
                elif not (_math.isfinite(sx) and _math.isfinite(sy) and sx > 0.0 and sy > 0.0 and _math.isfinite(cx) and _math.isfinite(cy)):
                    checks.append({
                        "name": "calibration_metadata",
                        "level": "ERROR",
                        "ok": False,
                        "detail": f"calibration_crop_scale_invalid: crop=({cx},{cy}) scale=({sx},{sy})",
                    })
                elif bool(meta.get("undistorted", False)) and bool(cfg.get("projection", {}).get("runtime_undistort", False)):
                    checks.append({
                        "name": "calibration_metadata",
                        "level": "ERROR",
                        "ok": False,
                        "detail": "double_undistortion: metadata already undistorted while runtime_undistort=true",
                    })
                else:
                    checks.append({
                        "name": "calibration_metadata",
                        "level": "OK",
                        "ok": True,
                        "detail": f"metadata_known=true gen={str(meta.get('generation_id', ''))[:8]} sha256={calib_sha[:12]}",
                    })
            except Exception as exc:
                checks.append({
                    "name": "calibration_metadata",
                    "level": "ERROR",
                    "ok": False,
                    "detail": f"corrupt metadata json: {exc}",
                })
        else:
            if profile == "competition":
                checks.append({
                    "name": "calibration_metadata",
                    "level": "ERROR",
                    "ok": False,
                    "detail": f"calibration_metadata_missing_in_competition: missing sidecar for {calib_path}",
                })
            else:
                checks.append({
                    "name": "calibration_metadata",
                    "level": "WARN",
                    "ok": True,
                    "detail": f"legacy .npy without sidecar metadata (sha256={calib_sha[:12]}); metadata_known=false",
                })
    else:
        checks.append({
            "name": "calibration_file",
            "level": "ERROR",
            "ok": False,
            "detail": f"missing calibration file: {calib_raw}",
        })

    # Models & OpenVINO devices
    models_cfg = dict(paths.get("models") or {})
    _check_model_dir(base_dir, str(models_cfg.get("car") or ""), "car", checks)
    _check_model_dir(base_dir, str(models_cfg.get("armor_batch") or ""), "armor_batch", checks)
    ov_dev = str(inf.get("openvino_device") or "CPU").upper()
    checks.append({
        "name": "openvino_device",
        "level": "OK",
        "ok": True,
        "detail": f"default={ov_dev} car={str(inf.get('car_openvino_device') or ov_dev).upper()} armor={str(inf.get('armor_openvino_device') or ov_dev).upper()}",
    })

    # V1 read-only runtime diagnostics: binary, OpenVINO probe, disk free, Python deps.
    cpp_bin = base_dir / "cpp" / "build" / "radar_vision_cpp"
    if cpp_bin.is_file() and os.access(cpp_bin, os.X_OK):
        checks.append({
            "name": "cpp_binary",
            "level": "OK",
            "ok": True,
            "detail": f"executable ready: {cpp_bin}",
            "fix_cmd": "",
        })
        try:
            proc = subprocess.run(
                [str(cpp_bin), "--probe-devices", "--config", str(cfg_path)],
                capture_output=True,
                text=True,
                timeout=15,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                probe = json.loads(proc.stdout)
                devs = probe.get("available_devices") or []
                cw = bool(probe.get("cache_writable", False))
                checks.append({
                    "name": "openvino_probe",
                    "level": "OK" if (devs and cw) else "WARN",
                    "ok": True,
                    "detail": f"ov={probe.get('ov_version', '?')} devices={devs} cache_writable={cw}",
                    "fix_cmd": "" if cw else "mkdir -p .runtime/ov_cache && chmod u+w .runtime/ov_cache",
                    "probe": probe,
                })
            else:
                checks.append({
                    "name": "openvino_probe",
                    "level": "WARN",
                    "ok": True,
                    "detail": f"probe returned rc={proc.returncode}",
                    "fix_cmd": "bash scripts/build_v1.sh --ros2 off",
                })
        except Exception as exc:
            checks.append({
                "name": "openvino_probe",
                "level": "WARN",
                "ok": True,
                "detail": f"probe error: {exc}",
                "fix_cmd": "bash scripts/build_v1.sh --ros2 off",
            })
    else:
        checks.append({
            "name": "cpp_binary",
            "level": "WARN",
            "ok": True,
            "detail": f"missing executable at {cpp_bin}",
            "fix_cmd": "bash scripts/build_v1.sh --ros2 off",
        })

    try:
        du = shutil.disk_usage(base_dir)
        free_gb = du.free / (1024 ** 3)
        lvl = "OK" if free_gb >= 1.0 else "WARN"
        checks.append({
            "name": "disk_space",
            "level": lvl,
            "ok": True,
            "detail": f"free={free_gb:.1f} GB",
            "fix_cmd": "" if lvl == "OK" else "rm -rf .runtime/ov_cache/* # free disk space",
        })
    except Exception:
        pass

    missing_deps = [m for m in ("cv2", "yaml", "PyQt5") if importlib.util.find_spec(m) is None]
    if missing_deps:
        checks.append({
            "name": "python_deps",
            "level": "WARN",
            "ok": True,
            "detail": f"missing optional python modules: {missing_deps}",
            "fix_cmd": f"pip install {' '.join('opencv-python' if m == 'cv2' else ('pyyaml' if m == 'yaml' else m) for m in missing_deps)}",
        })
    else:
        checks.append({
            "name": "python_deps",
            "level": "OK",
            "ok": True,
            "detail": "cv2, yaml, PyQt5 available",
            "fix_cmd": "",
        })

    # Camera / offline publish policy checks
    if profile == "competition":
        serial = str(cam_params.get("device_serial") or "").strip()
        if cam_mode != "hik":
            checks.append({"name": "camera_mode", "level": "ERROR", "ok": False, "detail": f"competition requires hik, got {cam_mode}"})
        if not serial:
            checks.append({"name": "camera_serial", "level": "ERROR", "ok": False, "detail": "competition requires non-empty camera_params.device_serial"})
        else:
            checks.append({"name": "camera_serial", "level": "OK", "ok": True, "detail": serial})
        if bool(rt.get("allow_serial_fallback", False)):
            checks.append({"name": "serial_fallback", "level": "ERROR", "ok": False, "detail": "competition forbids allow_serial_fallback=true"})
        if has_ros2 is False:
            checks.append({"name": "ros2_support", "level": "ERROR", "ok": False, "detail": "competition requires RADAR_ENABLE_ROS2=ON"})
        if season != "2027":
            checks.append({"name": "map_season", "level": "ERROR", "ok": False, "detail": f"competition requires map_season='2027', got {season!r}"})
        if transport != "radio_ros":
            checks.append({"name": "publish_policy", "level": "ERROR", "ok": False, "detail": f"competition expects radio_ros, got {transport!r}"})
    elif profile == "demo":
        if not publish_disabled:
            checks.append({"name": "offline_publish_disabled", "level": "ERROR", "ok": False, "detail": "demo profile requires referee.transport='disabled'"})
        else:
            checks.append({"name": "offline_publish_disabled", "level": "OK", "ok": True, "detail": "disabled"})
    else:
        checks.append({
            "name": "offline_publish_disabled",
            "level": "OK" if publish_disabled else "WARN",
            "ok": True,
            "detail": "disabled" if publish_disabled else f"transport={transport} (verify non-production target)",
        })

    errors = sum(1 for c in checks if c["level"] == "ERROR")
    warnings = sum(1 for c in checks if c["level"] == "WARN")
    return {
        "ok": errors == 0,
        "config_path": str(cfg_path),
        "profile": profile,
        "side": side,
        "camera_mode": cam_mode,
        "effective_input": effective_input,
        "effective_calib": calib_raw,
        "start_frame": start_frame,
        "clock_domain": clock_domain,
        "publish_disabled": publish_disabled,
        "checks": checks,
        "summary": {"errors": errors, "warnings": warnings},
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True, help="YAML config path to inspect (read-only)")
    ap.add_argument("--video", default=None, help="Override test video path (offline zero-publish only)")
    ap.add_argument("--image", default=None, help="Override test image path and clear video_path (offline zero-publish only)")
    ap.add_argument("--start-frame", type=int, default=None, help="Override video start frame index")
    ap.add_argument("--json", action="store_true", help="Print JSON report")
    ap.add_argument("--allow-sim-modes", action="store_true", help="Allow sim-only point_source values")
    args = ap.parse_args(argv)

    report = run_preflight_check(
        args.config,
        allow_sim_modes=args.allow_sim_modes,
        video_override=args.video,
        image_override=args.image,
        start_frame_override=args.start_frame,
    )
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        status = "OK" if report["ok"] else "FAIL"
        print(f"[Preflight {status}] config={report['config_path']} clock={report.get('clock_domain')} publish_disabled={report.get('publish_disabled')}")
        for c in report["checks"]:
            print(f"  [{c['level']}] {c['name']}: {c['detail']}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
