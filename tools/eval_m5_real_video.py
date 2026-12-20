"""Real-video no-publish regression runner (R0: shared template, preflight, provenance, multi-clip)."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any, Sequence

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

from preflight_check import run_preflight_check  # noqa: E402


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _model_dir_sha256(path: Path) -> str:
    if path.is_file():
        return sha256_file(path)
    if not path.is_dir():
        return ""
    h = hashlib.sha256()
    for p in sorted(path.glob("*")):
        if p.is_file() and p.suffix in (".xml", ".bin", ".yaml"):
            h.update(p.name.encode("utf-8"))
            h.update(sha256_file(p).encode("ascii"))
    return h.hexdigest()


def _decoded_clip_sha256(video_path: Path, start_frame: int, frames: int) -> dict[str, Any]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"failed to open video: {video_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if start_frame < 0 or (total > 0 and start_frame >= total):
        cap.release()
        raise ValueError(f"start_frame={start_frame} out of range for total_frames={total}")
    if start_frame > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    digest = hashlib.sha256()
    lumas: list[float] = []
    read_count = 0
    for _ in range(frames):
        ok, frame = cap.read()
        if not ok or frame is None or frame.size == 0:
            break
        digest.update(frame.tobytes())
        lumas.append(float(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).mean()))
        read_count += 1
    cap.release()
    if read_count < frames:
        raise RuntimeError(f"early EOF decoding {video_path} start={start_frame}: got {read_count}/{frames} frames")
    return {
        "video_total_frames": total,
        "video_fps": fps,
        "width": w,
        "height": h,
        "decoded_frames": read_count,
        "decoded_bgr_sha256": digest.hexdigest(),
        "mean_luma": float(np.mean(lumas)) if lumas else None,
    }


def _git_info() -> dict[str, str]:
    try:
        rev = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
        br = subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=ROOT, text=True).strip()
        return {"git_rev": rev, "branch": br}
    except Exception:
        return {"git_rev": "unknown", "branch": "unknown"}


def _parse_clips(spec: str) -> list[tuple[int, int]]:
    clips: list[tuple[int, int]] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" in part:
            s_str, n_str = part.split(":", 1)
            clips.append((int(s_str), int(n_str)))
        else:
            clips.append((int(part), 150))
    if not clips:
        raise ValueError(f"no valid clips in {spec!r}")
    return clips


def _apply_ultra2025_preset(cfg: dict[str, Any]) -> None:
    base = ROOT / "raw" / "ultra2025_radar_data" / "calibration"
    images = {
        "blue": str(Path("raw/ultra2025_radar_data/calibration/map_blue.jpg")),
        "mask": str(Path("raw/ultra2025_radar_data/calibration/map_mask.ultra2025.png")),
        "backup": str(Path("raw/ultra2025_radar_data/calibration/map.jpg")),
    }
    for rel in [*images.values(), "raw/ultra2025_radar_data/calibration/blue.npy"]:
        if not (ROOT / rel).is_file():
            raise FileNotFoundError(f"missing Ultra2025 asset: {rel}")
    cfg.setdefault("global", {}).update(state="B", map_season="ultra2025")
    cfg.setdefault("paths", {}).update(
        map_images=images,
        map_presets={"ultra2025": images},
        calibration={"blue": "raw/ultra2025_radar_data/calibration/blue.npy", "season": "ultra2025"},
    )
    _ = base


def run_regression(
    cpp_bin: Path,
    base_config: Path,
    video_path: Path,
    out_json: Path,
    *,
    clips: Sequence[tuple[int, int]] = ((0, 150),),
    ultra2025: bool = False,
    variants: dict[str, dict[str, Any]] | None = None,
    save_diag_dir: Path | None = None,
) -> dict[str, Any]:
    if not cpp_bin.is_file():
        raise FileNotFoundError(f"missing C++ binary: {cpp_bin}")
    if not video_path.is_file():
        raise FileNotFoundError(f"missing video: {video_path}")
    if not base_config.is_file():
        raise FileNotFoundError(f"missing config template: {base_config}")

    video_sha = sha256_file(video_path)
    if variants is None:
        variants = {
            "A0_car_bottom_092": {"point_source": "car_bottom", "car_x_ratio": 0.5, "car_y_ratio": 0.92},
            "A1_car_bottom_100": {"point_source": "car_bottom", "car_x_ratio": 0.5, "car_y_ratio": 1.00},
            "A2_armor_bottom_150": {"point_source": "armor_bottom", "armor_x_ratio": 0.5, "armor_y_ratio": 1.50},
            "A3_joint_armor_car": {"point_source": "joint_armor_car", "car_y_ratio": 0.92, "armor_y_ratio": 1.50},
        }

    base_cfg = yaml.safe_load(base_config.read_text(encoding="utf-8"))
    if ultra2025:
        _apply_ultra2025_preset(base_cfg)

    clip_results: dict[str, Any] = {}
    git_meta = _git_info()

    with tempfile.TemporaryDirectory(prefix="rm27-m5-vid-") as tmp:
        tmp_p = Path(tmp)
        for start_frame, n_frames in clips:
            clip_key = f"{start_frame}_{start_frame + n_frames - 1}"
            dec_info = _decoded_clip_sha256(video_path, start_frame, n_frames)
            v_results: dict[str, Any] = {}
            for vname, proj_ov in variants.items():
                cfg = json.loads(json.dumps(base_cfg))
                cfg.setdefault("runtime", {})["profile"] = "demo"
                cfg["runtime"]["warmup_frames"] = 0
                cfg.setdefault("referee", {})["transport"] = "disabled"
                cfg.setdefault("global", {})["camera_mode"] = "test"
                cfg["global"].setdefault("test", {})["video_path"] = str(video_path)
                cfg["global"]["test"]["loop"] = False
                cfg["global"]["test"]["start_frame"] = int(start_frame)
                cfg.setdefault("inference", {})["openvino_device"] = "CPU"
                cfg["inference"]["car_openvino_device"] = "CPU"
                cfg["inference"]["armor_openvino_device"] = "CPU"
                cfg["inference"]["openvino_cache_dir"] = str(tmp_p / "ov_cache")
                cfg.setdefault("projection", {}).update(proj_ov)

                cfg_file = tmp_p / f"{clip_key}_{vname}.yaml"
                cfg_text = yaml.safe_dump(cfg, sort_keys=True)
                cfg_file.write_text(cfg_text, encoding="utf-8")

                pf = run_preflight_check(cfg_file, repo_root=ROOT)
                if not pf["ok"]:
                    raise RuntimeError(f"preflight failed for {clip_key}/{vname}: {pf['checks']}")

                diag_file = (
                    (save_diag_dir / f"{clip_key}_{vname}.diag.jsonl")
                    if save_diag_dir is not None
                    else (tmp_p / f"{clip_key}_{vname}.diag.jsonl")
                )
                if save_diag_dir is not None:
                    save_diag_dir.mkdir(parents=True, exist_ok=True)

                proc = subprocess.run(
                    [
                        str(cpp_bin),
                        "--config", str(cfg_file),
                        "--headless",
                        "--frames", str(n_frames),
                        "--diag-jsonl", str(diag_file),
                    ],
                    cwd=str(ROOT),
                    capture_output=True,
                    text=True,
                    timeout=300,
                )
                if proc.returncode != 0:
                    raise RuntimeError(f"{clip_key}/{vname} failed ({proc.returncode}): {proc.stderr[-500:]}")
                if not diag_file.is_file():
                    raise RuntimeError(f"{clip_key}/{vname}: missing diag output {diag_file}")
                rows = [json.loads(l) for l in diag_file.read_text(encoding="utf-8").splitlines() if l.strip()]
                if len(rows) != n_frames:
                    raise RuntimeError(f"{clip_key}/{vname}: expected {n_frames} diag rows, got {len(rows)}")

                totals = np.asarray([r["total_ms"] for r in rows], dtype=np.float64)
                car_ms = np.asarray([r["car_ms"] for r in rows], dtype=np.float64)
                armor_ms = np.asarray([r["armor_ms"] for r in rows], dtype=np.float64)
                measured_slots = sum(
                    1 for r in rows for t in r["targets"].values() if t["state"] == "measured"
                )
                active_frames = sum(1 for r in rows if r["active_tracks"] > 0)
                armor_frames = sum(1 for r in rows if r["armors"] > 0)
                span_s = (
                    (rows[-1]["capture_time_ns"] - rows[0]["capture_time_ns"]) / 1e9
                    if len(rows) >= 2 and "capture_time_ns" in rows[0] and "capture_time_ns" in rows[-1]
                    else 0.0
                )

                paths_cfg = cfg.get("paths") or {}
                mask_p = ROOT / str((paths_cfg.get("map_images") or {}).get("mask") or "")
                side_key = "red" if str((cfg.get("global") or {}).get("state", "B")).upper() == "R" else "blue"
                calib_p = ROOT / str((paths_cfg.get("calibration") or {}).get(side_key) or "")
                car_m = ROOT / str((paths_cfg.get("models") or {}).get("car") or "")
                arm_m = ROOT / str((paths_cfg.get("models") or {}).get("armor_batch") or "")
                arm_yaml = ROOT / "configs" / "armor.yaml"

                v_results[vname] = {
                    "frames": len(rows),
                    "span_s": span_s,
                    "total_ms_p50": float(np.median(totals)),
                    "total_ms_p95": float(np.percentile(totals, 95)),
                    "car_ms_mean": float(np.mean(car_ms)),
                    "armor_ms_mean": float(np.mean(armor_ms)),
                    "avg_fps": float(1000.0 / np.mean(totals)) if np.mean(totals) > 0 else None,
                    "cars_total": int(sum(r["cars"] for r in rows)),
                    "cars_mean": float(np.mean([r["cars"] for r in rows])),
                    "active_tracks_frames": active_frames,
                    "armors_total": int(sum(r["armors"] for r in rows)),
                    "armor_frames": armor_frames,
                    "measured_target_slots": measured_slots,
                    "cm_error": "未验证（缺同步车心真值）",
                    "effective_config_sha256": hashlib.sha256(cfg_text.encode("utf-8")).hexdigest(),
                    "provenance": {
                        "car_model_sha256": _model_dir_sha256(car_m),
                        "armor_model_sha256": _model_dir_sha256(arm_m),
                        "armor_yaml_sha256": sha256_file(arm_yaml) if arm_yaml.is_file() else "",
                        "map_mask_sha256": sha256_file(mask_p) if mask_p.is_file() else "",
                        "calib_sha256": sha256_file(calib_p) if calib_p.is_file() else "",
                    },
                }
            clip_results[clip_key] = {
                "start_frame": start_frame,
                "frames_requested": n_frames,
                "decoded_info": dec_info,
                "variants": v_results,
            }

    first_clip = next(iter(clip_results.values()))
    payload = {
        "schema": "rm27.m5_real_video_regression.v2",
        "video_path": str(video_path),
        "video_sha256": video_sha,
        "video_total_frames": first_clip["decoded_info"]["video_total_frames"],
        "video_fps": first_clip["decoded_info"]["video_fps"],
        "video_size": [first_clip["decoded_info"]["width"], first_clip["decoded_info"]["height"]],
        "ultra2025_preset": ultra2025,
        "git": git_meta,
        "cpp_bin": str(cpp_bin),
        "base_config": str(base_config),
        "publish_disabled": True,
        "cm_accuracy_status": "未验证（缺同步车心真值）",
        "clips": clip_results,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cpp-bin", required=True)
    ap.add_argument("--config", default="configs/offline_video_template.yaml")
    ap.add_argument("--video", default="raw/ultra2025_radar_data/ultra2025_match.mp4")
    ap.add_argument("--clips", default="", help="Comma-separated start:frames list, e.g. 0:150,1500:150,3000:150")
    ap.add_argument("--frames", type=int, default=150)
    ap.add_argument("--start-frame", type=int, default=0)
    ap.add_argument("--ultra2025", action="store_true", help="Bind matching Ultra2025 blue calibration and map")
    ap.add_argument("--a0-only", action="store_true", help="Run only A0_car_bottom_092")
    ap.add_argument("--save-diag-dir", type=Path, default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    clips = _parse_clips(args.clips) if args.clips else [(args.start_frame, args.frames)]
    variants = (
        {"A0_car_bottom_092": {"point_source": "car_bottom", "car_x_ratio": 0.5, "car_y_ratio": 0.92}}
        if args.a0_only
        else None
    )
    payload = run_regression(
        Path(args.cpp_bin),
        Path(args.config),
        Path(args.video),
        Path(args.out),
        clips=clips,
        ultra2025=args.ultra2025,
        variants=variants,
        save_diag_dir=args.save_diag_dir,
    )
    print(f"Wrote {args.out} (sha256={payload['video_sha256'][:12]}, git={payload['git']['branch']}@{payload['git']['git_rev']})")
    for ckey, cdata in payload["clips"].items():
        print(f"  [clip {ckey}] mean_luma={cdata['decoded_info']['mean_luma']:.2f} bgr_sha={cdata['decoded_info']['decoded_bgr_sha256'][:12]}")
        for vname, v in cdata["variants"].items():
            print(
                f"    {vname}: span={v['span_s']:.3f}s p50={v['total_ms_p50']:.1f}ms fps={v['avg_fps']:.1f} "
                f"cars={v['cars_total']} armors={v['armors_total']} ({v['armor_frames']}f) meas={v['measured_target_slots']}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
