"""Real-video no-publish regression runner for M5 (A0..A3 timing, stability, zero-GT honesty)."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
from typing import Any

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_regression(
    cpp_bin: Path,
    base_config: Path,
    video_path: Path,
    out_json: Path,
    *,
    frames: int = 150,
    start_frame: int = 0,
) -> dict[str, Any]:
    if not video_path.is_file():
        raise FileNotFoundError(f"missing video: {video_path}")
    cap = cv2.VideoCapture(str(video_path))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    video_fps = float(cap.get(cv2.CAP_PROP_FPS))
    cap.release()
    video_sha = sha256_file(video_path)

    variants = {
        "A0_car_bottom_092": {"point_source": "car_bottom", "car_x_ratio": 0.5, "car_y_ratio": 0.92},
        "A1_car_bottom_100": {"point_source": "car_bottom", "car_x_ratio": 0.5, "car_y_ratio": 1.00},
        "A2_armor_bottom_150": {"point_source": "armor_bottom", "armor_x_ratio": 0.5, "armor_y_ratio": 1.50},
        "A3_joint_armor_car": {"point_source": "joint_armor_car", "car_y_ratio": 0.92, "armor_y_ratio": 1.50},
    }

    base_cfg = yaml.safe_load(base_config.read_text(encoding="utf-8"))
    results: dict[str, Any] = {}

    with tempfile.TemporaryDirectory(prefix="rm27-m5-vid-") as tmp:
        tmp_p = Path(tmp)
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
            cfg.setdefault("projection", {}).update(proj_ov)
            cfg_file = tmp_p / f"{vname}.yaml"
            diag_file = tmp_p / f"{vname}.diag.jsonl"
            cfg_file.write_text(yaml.safe_dump(cfg), encoding="utf-8")

            proc = subprocess.run(
                [
                    str(cpp_bin),
                    "--config", str(cfg_file),
                    "--headless",
                    "--frames", str(frames),
                    "--diag-jsonl", str(diag_file),
                ],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                timeout=300,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"{vname} failed ({proc.returncode}): {proc.stderr[-500:]}")
            rows = [json.loads(l) for l in diag_file.read_text(encoding="utf-8").splitlines() if l.strip()]
            totals = np.asarray([r["total_ms"] for r in rows], dtype=np.float64)
            car_ms = np.asarray([r["car_ms"] for r in rows], dtype=np.float64)
            armor_ms = np.asarray([r["armor_ms"] for r in rows], dtype=np.float64)
            measured_slots = sum(
                1 for r in rows for t in r["targets"].values() if t["state"] == "measured"
            )
            active_frames = sum(1 for r in rows if r["active_tracks"] > 0)
            results[vname] = {
                "frames": len(rows),
                "total_ms_p50": float(np.median(totals)) if totals.size else None,
                "total_ms_p95": float(np.percentile(totals, 95)) if totals.size else None,
                "car_ms_mean": float(np.mean(car_ms)) if car_ms.size else None,
                "armor_ms_mean": float(np.mean(armor_ms)) if armor_ms.size else None,
                "avg_fps": float(1000.0 / np.mean(totals)) if totals.size and np.mean(totals) > 0 else None,
                "cars_mean": float(np.mean([r["cars"] for r in rows])) if rows else None,
                "active_tracks_frames": active_frames,
                "armors_total": int(sum(r["armors"] for r in rows)),
                "measured_target_slots": measured_slots,
                "cm_error": "未验证（缺同步车心真值）",
            }

    payload = {
        "schema": "rm27.m5_real_video_regression.v1",
        "video_path": str(video_path),
        "video_sha256": video_sha,
        "video_total_frames": total_frames,
        "video_fps": video_fps,
        "start_frame": int(start_frame),
        "frames_evaluated": int(frames),
        "publish_disabled": True,
        "cm_accuracy_status": "未验证（缺同步车心真值）",
        "variants": results,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cpp-bin", required=True)
    ap.add_argument("--config", default="configs/demo.yaml")
    ap.add_argument("--video", default="raw/ultra2025_radar_data/ultra2025_match.mp4")
    ap.add_argument("--frames", type=int, default=150)
    ap.add_argument("--start-frame", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    payload = run_regression(
        Path(args.cpp_bin),
        Path(args.config),
        Path(args.video),
        Path(args.out),
        frames=args.frames,
        start_frame=args.start_frame,
    )
    print(f"Wrote {args.out} (sha256={payload['video_sha256'][:12]}, start={payload['start_frame']}, frames={payload['frames_evaluated']})")
    for k, v in payload["variants"].items():
        print(
            f"  {k}: p50={v['total_ms_p50']:.1f}ms p95={v['total_ms_p95']:.1f}ms "
            f"fps={v['avg_fps']:.1f} cars={v['cars_mean']:.2f} active_f={v['active_tracks_frames']} "
            f"armors={v['armors_total']} meas_slots={v['measured_target_slots']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
