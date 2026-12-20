"""Real compiled C++ tracker, identity, filter, and blind-zone single-factor ablation (R3).

Drives `monocular_replay_cpp` directly (no Python re-implementation of C++ logic).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import subprocess
import tempfile
from typing import Any

import cv2
import numpy as np
import yaml


def _write_identity_assets(tmp: Path) -> tuple[Path, Path, Path]:
    npy = tmp / "id_h.npy"
    mask = tmp / "id_mask.png"
    cfg = tmp / "replay.yaml"
    H = np.stack([np.eye(3, dtype=np.float64), np.eye(3, dtype=np.float64)], axis=0)
    np.save(npy, H)
    cv2.imwrite(str(mask), np.zeros((2800, 1500, 3), dtype=np.uint8))
    cfg.write_text(
        yaml.safe_dump({
            "global": {"state": "B", "map_size": [2800, 1500]},
            "paths": {
                "calibration": {"blue": str(npy), "red": str(npy)},
                "map_images": {"mask": str(mask), "backup": str(mask)},
            },
            "algorithm": {
                "vehicle_tracker": {
                    "confirm_hits": 1, "low_confidence": 0.1, "high_confidence": 0.3, "remove_seconds": 3.0
                },
                "identity": {
                    "confirm_hits": 2, "min_confidence": 0.5, "min_margin": 0.1, "decay": 0.85, "switch_hits": 4
                },
                "lost_target": {"predict_seconds": 1.0},
            },
            "projection": {"point_source": "car_bottom", "car_x_ratio": 0.5, "car_y_ratio": 0.92},
            "blind_zone": {"enabled": False, "mode": "legacy"},
        }),
        encoding="utf-8",
    )
    return npy, mask, cfg


def _run_replay(replay_bin: Path, cfg: Path, frames: list[dict[str, Any]], tmp: Path, tag: str) -> list[dict[str, Any]]:
    inp = tmp / f"{tag}.in.jsonl"
    out = tmp / f"{tag}.out.jsonl"
    inp.write_text("\n".join(json.dumps(r) for r in frames) + "\n", encoding="utf-8")
    proc = subprocess.run([str(replay_bin), str(cfg), str(inp), str(out)], capture_output=True, text=True, timeout=60)
    if proc.returncode != 0:
        raise RuntimeError(f"monocular_replay_cpp failed for {tag}: {proc.stderr[-400:]}")
    return [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines() if l.strip()]


def _identity_sequence(overrides: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, tuple[float, float]]]]:
    """Deterministic multi-target sequence:
      - Frames 1..5: R7 misclassified as R1 on frame 2, then R7; R3 steady; B4 opposite-color neighbor.
      - Frames 6..10: same-color crossing between R7 and R3 + color-conflicting noise on B4.
      - Frames 11..13: full occlusion (all dets missing).
      - Frames 14..18: reappearance with swapped tracks (R7 jumps far from old slot).
      - Frames 19..24: 1->7 brief flickers + recovery.
    """
    frames: list[dict[str, Any]] = []
    gt: list[dict[str, tuple[float, float]]] = []

    def car_box(cx: float, cy_foot: float, w: float = 100.0, h: float = 120.0) -> list[float]:
        return [cx - w / 2.0, cy_foot - 0.92 * h, cx + w / 2.0, cy_foot + 0.08 * h]

    def ref_from_px(cx: float, cy: float) -> tuple[float, float]:
        # Side B with identity H on 1500x2800 vertical map: referee=(cy, cx).
        return (cy, cx)

    for f in range(1, 25):
        ts = f * 0.1
        dets: list[dict[str, Any]] = []
        evs: list[dict[str, Any]] = []
        gt_f: dict[str, tuple[float, float]] = {}

        if f <= 5:
            p7 = (300.0, 500.0)
            p3 = (800.0, 500.0)
            pb4 = (550.0, 1000.0)
            dets = [
                {"box": car_box(*p7), "confidence": 0.9},
                {"box": car_box(*p3), "confidence": 0.9},
                {"box": car_box(*pb4), "confidence": 0.9},
            ]
            l7 = "R1" if f == 2 else "R7"
            evs = [
                {"car_det_idx": 0, "label": l7, "confidence": 0.85, "light_color": "R", "color_committed": True, "box": [p7[0] - 15, p7[1] - 40, p7[0] + 15, p7[1] - 15]},
                {"car_det_idx": 1, "label": "R3", "confidence": 0.90, "light_color": "R", "color_committed": True, "box": [p3[0] - 15, p3[1] - 40, p3[0] + 15, p3[1] - 15]},
                {"car_det_idx": 2, "label": "B4", "confidence": 0.90, "light_color": "B", "color_committed": True, "box": [pb4[0] - 15, pb4[1] - 40, pb4[0] + 15, pb4[1] - 15]},
            ]
            gt_f = {"R7": ref_from_px(*p7), "R3": ref_from_px(*p3), "B4": ref_from_px(*pb4)}
        elif f <= 10:
            t = (f - 5) / 5.0
            p7 = (300.0 + 500.0 * t, 500.0)
            p3 = (800.0 - 500.0 * t, 500.0)
            pb4 = (550.0, 1000.0)
            dets = [
                {"box": car_box(*p7), "confidence": 0.9},
                {"box": car_box(*p3), "confidence": 0.9},
                {"box": car_box(*pb4), "confidence": 0.9},
            ]
            # Inject color-conflict noise on B4 (model says R4, light bar is B!).
            b4_lbl = "R4" if f in (7, 8) else "B4"
            evs = [
                {"car_det_idx": 0, "label": "R7", "confidence": 0.90, "light_color": "R", "color_committed": True, "box": [p7[0] - 15, p7[1] - 40, p7[0] + 15, p7[1] - 15]},
                {"car_det_idx": 1, "label": "R3", "confidence": 0.90, "light_color": "R", "color_committed": True, "box": [p3[0] - 15, p3[1] - 40, p3[0] + 15, p3[1] - 15]},
                {"car_det_idx": 2, "label": b4_lbl, "confidence": 0.72, "light_color": "B", "color_committed": True, "box": [pb4[0] - 15, pb4[1] - 40, pb4[0] + 15, pb4[1] - 15]},
            ]
            gt_f = {"R7": ref_from_px(*p7), "R3": ref_from_px(*p3), "B4": ref_from_px(*pb4)}
        elif f <= 13:
            # Full occlusion.
            gt_f = {}
        else:
            # Reappearance: R7 spawns at x=1000 (distant from previous track), plus brief flicker on frames 19-20.
            p7 = (1000.0, 800.0)
            p3 = (300.0, 500.0)
            pb4 = (550.0, 1000.0)
            dets = [
                {"box": car_box(*p7), "confidence": 0.9},
                {"box": car_box(*p3), "confidence": 0.9},
                {"box": car_box(*pb4), "confidence": 0.9},
            ]
            l7 = "R1" if f in (19, 20) else "R7"
            evs = [
                {"car_det_idx": 0, "label": l7, "confidence": 0.88 if l7 == "R7" else 0.62, "light_color": "R", "color_committed": True, "box": [p7[0] - 15, p7[1] - 40, p7[0] + 15, p7[1] - 15]},
                {"car_det_idx": 1, "label": "R3", "confidence": 0.92, "light_color": "R", "color_committed": True, "box": [p3[0] - 15, p3[1] - 40, p3[0] + 15, p3[1] - 15]},
                {"car_det_idx": 2, "label": "B4", "confidence": 0.92, "light_color": "B", "color_committed": True, "box": [pb4[0] - 15, pb4[1] - 40, pb4[0] + 15, pb4[1] - 15]},
            ]
            gt_f = {"R7": ref_from_px(*p7), "R3": ref_from_px(*p3), "B4": ref_from_px(*pb4)}

        row: dict[str, Any] = {
            "frame_idx": f,
            "timestamp_s": ts,
            "clock_domain": "video_media_time",
            "img_w": 1500,
            "img_h": 2800,
            "car_dets": dets,
            "armor_evs": evs,
        }
        if f == 1:
            row["config_overrides"] = overrides
        frames.append(row)
        gt.append(gt_f)
    return frames, gt


def _eval_identity_rows(rows: list[dict[str, Any]], gt: list[dict[str, tuple[float, float]]]) -> dict[str, Any]:
    wrong_id_frames = 0
    ge160 = 0
    measured_slots = 0
    errs: list[float] = []
    recovery_frames = None
    saw_reappear = False
    for idx, (row, gt_f) in enumerate(zip(rows, gt)):
        fnum = idx + 1
        targets = row.get("targets") or {}
        for name, ent in targets.items():
            if ent.get("state") != "measured" or not ent.get("position_cm"):
                continue
            measured_slots += 1
            px, py = ent["position_cm"]
            if name not in gt_f:
                wrong_id_frames += 1
                ge160 += 1
            else:
                e = math.hypot(px - gt_f[name][0], py - gt_f[name][1])
                errs.append(e)
                if e >= 160.0:
                    wrong_id_frames += 1
                    ge160 += 1
        if fnum >= 14 and not saw_reappear:
            r7 = targets.get("R7", {})
            if r7.get("state") == "measured" and r7.get("position_cm") and "R7" in gt_f:
                if math.hypot(r7["position_cm"][0] - gt_f["R7"][0], r7["position_cm"][1] - gt_f["R7"][1]) < 80.0:
                    recovery_frames = fnum - 14
                    saw_reappear = True
    return {
        "measured_slots": measured_slots,
        "wrong_id_slots": wrong_id_frames,
        "ge_160cm": ge160,
        "recovery_frames_after_occlusion": recovery_frames,
        "mean_err_cm": float(np.mean(errs)) if errs else None,
        "p95_err_cm": float(np.percentile(errs, 95)) if errs else None,
        "max_err_cm": float(np.max(errs)) if errs else None,
    }


def _filter_sequence(filter_type: str) -> tuple[list[dict[str, Any]], list[tuple[int, str, tuple[float, float]]]]:
    """Static jitter (1..12), steady motion (13..24), abrupt stop (25..36)."""
    rng = np.random.default_rng(42)
    frames: list[dict[str, Any]] = []
    gt_pts: list[tuple[int, str, tuple[float, float]]] = []

    def car_box(cx: float, cy_foot: float, w: float = 80.0, h: float = 100.0) -> list[float]:
        return [cx - w / 2.0, cy_foot - 0.92 * h, cx + w / 2.0, cy_foot + 0.08 * h]

    for f in range(1, 37):
        ts = f * 0.1
        if f <= 12:
            true_x, true_y = 600.0, 1000.0
            phase = "static"
        elif f <= 24:
            true_x, true_y = 600.0, 1000.0 + (f - 12) * 35.0
            phase = "move"
        else:
            true_x, true_y = 600.0, 1000.0 + 12 * 35.0
            phase = "stop"
        nx = float(true_x + rng.normal(0.0, 5.0))
        ny = float(true_y + rng.normal(0.0, 5.0))
        row: dict[str, Any] = {
            "frame_idx": f,
            "timestamp_s": ts,
            "clock_domain": "video_media_time",
            "img_w": 1500,
            "img_h": 2800,
            "car_dets": [{"box": car_box(nx, ny), "confidence": 0.95}],
            "armor_evs": [{"car_det_idx": 0, "label": "R1", "confidence": 0.95, "light_color": "R", "color_committed": True, "box": [nx - 12, ny - 35, nx + 12, ny - 10]}],
        }
        if f == 1:
            row["config_overrides"] = {
                "position_filter_type": filter_type,
                "position_filter_window": 5,
            }
        frames.append(row)
        # On side B identity map: referee=(ny, nx)
        gt_pts.append((f, phase, (true_y, true_x)))
    return frames, gt_pts


def _blind_sequence(mode: str) -> tuple[list[dict[str, Any]], int]:
    frames: list[dict[str, Any]] = []
    # R1 approaches blind zone near (1200, 750) then disappears for 15 frames (3.0s at 5Hz).
    for f in range(1, 21):
        ts = f * 0.2
        row: dict[str, Any] = {
            "frame_idx": f,
            "timestamp_s": ts,
            "clock_domain": "video_media_time",
            "img_w": 1500,
            "img_h": 2800,
            "car_dets": [],
            "armor_evs": [],
        }
        if f <= 5:
            cy = 1000.0 + f * 40.0
            cx = 750.0
            row["car_dets"] = [{"box": [cx - 40, cy - 92, cx + 40, cy + 8], "confidence": 0.95}]
            row["armor_evs"] = [{"car_det_idx": 0, "label": "R1", "confidence": 0.95, "light_color": "R", "color_committed": True, "box": [cx - 10, cy - 30, cx + 10, cy - 10]}]
        if f == 1:
            row["config_overrides"] = {
                "lost_predict_seconds": 0.0,
                "blind_zone_enabled": True,
                "blind_zone_mode": mode,
            }
        frames.append(row)
    return frames, 15


def run_ablation(replay_bin: Path, out_json: Path) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="rm27-r3-cpp-") as tmp_s:
        tmp = Path(tmp_s)
        _, _, cfg = _write_identity_assets(tmp)

        id_variants = {
            "I0_baseline": {
                "history_window_frames": 0, "switch_margin": 0.0, "stale_label_timeout_s": 0.0,
                "reset_filter_on_track_switch": True, "gate_color_conflict": True,
                "require_fresh_evidence_for_confirm": True,
            },
            "I1_pnx_history_w5_m015_t15": {
                "history_window_frames": 5, "switch_margin": 0.15, "stale_label_timeout_s": 1.5,
                "reset_filter_on_track_switch": True, "gate_color_conflict": True,
                "require_fresh_evidence_for_confirm": True,
            },
            "I2_no_reset_filter_on_switch": {
                "history_window_frames": 0, "switch_margin": 0.0, "stale_label_timeout_s": 0.0,
                "reset_filter_on_track_switch": False, "gate_color_conflict": True,
                "require_fresh_evidence_for_confirm": True,
            },
            "I3_no_color_gate": {
                "history_window_frames": 0, "switch_margin": 0.0, "stale_label_timeout_s": 0.0,
                "reset_filter_on_track_switch": True, "gate_color_conflict": False,
                "require_fresh_evidence_for_confirm": True,
            },
            "I4_no_fresh_confirm": {
                "history_window_frames": 0, "switch_margin": 0.0, "stale_label_timeout_s": 0.0,
                "reset_filter_on_track_switch": True, "gate_color_conflict": True,
                "require_fresh_evidence_for_confirm": False,
            },
        }
        id_out: dict[str, Any] = {}
        for name, ov in id_variants.items():
            seq, gt = _identity_sequence(ov)
            rows = _run_replay(replay_bin, cfg, seq, tmp, f"id_{name}")
            id_out[name] = _eval_identity_rows(rows, gt)

        filt_out: dict[str, Any] = {}
        for ftype, label in (("none", "none"), ("kalman", "kalman"), ("sliding_window", "sliding_window_5")):
            seq, gt_pts = _filter_sequence(ftype)
            rows = _run_replay(replay_bin, cfg, seq, tmp, f"flt_{label}")
            by_phase: dict[str, list[float]] = {"static": [], "move": [], "stop": []}
            for row, (_, phase, gxy) in zip(rows, gt_pts):
                r1 = (row.get("targets") or {}).get("R1") or {}
                pos = r1.get("filtered_position_cm") or r1.get("position_cm")
                if r1.get("state") == "measured" and pos:
                    by_phase[phase].append(math.hypot(pos[0] - gxy[0], pos[1] - gxy[1]))
            filt_out[label] = {
                f"{p}_rmse_cm": (float(math.sqrt(np.mean(np.square(v)))) if v else None)
                for p, v in by_phase.items()
            }

        bz_out: dict[str, Any] = {}
        for mode in ("legacy", "pnx_fixed", "route_2027"):
            seq, occ_len = _blind_sequence(mode)
            rows = _run_replay(replay_bin, cfg, seq, tmp, f"bz_{mode}")
            pred_cnt = 0
            stop_reasons: dict[str, int] = {}
            for row in rows[5:]:
                r1 = (row.get("targets") or {}).get("R1") or {}
                if r1.get("state") == "blind_prediction":
                    pred_cnt += 1
                sr = r1.get("blind_stop_reason") or ""
                if sr:
                    stop_reasons[sr] = stop_reasons.get(sr, 0) + 1
            bz_out[mode] = {
                "blind_prediction_frames": pred_cnt,
                "occlusion_frames": occ_len,
                "stop_reasons": stop_reasons,
            }

    payload = {
        "schema": "rm27.r3_cpp_tracker_ablation.v1",
        "engine": "compiled_monocular_replay_cpp",
        "replay_bin": str(replay_bin),
        "identity_ablation": id_out,
        "filter_ablation": filt_out,
        "blind_zone_ablation": bz_out,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--replay-bin", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rep = run_ablation(Path(args.replay_bin), Path(args.out))
    print(f"Wrote {args.out}")
    print("  Identity:")
    for k, v in rep["identity_ablation"].items():
        print(f"    {k}: meas={v['measured_slots']} wrong={v['wrong_id_slots']} recov={v['recovery_frames_after_occlusion']} mean={v['mean_err_cm']}")
    print("  Filters:")
    for k, v in rep["filter_ablation"].items():
        print(f"    {k}: static={v['static_rmse_cm']:.2f} move={v['move_rmse_cm']:.2f} stop={v['stop_rmse_cm']:.2f}")
    print("  Blind zone:")
    for k, v in rep["blind_zone_ablation"].items():
        print(f"    {k}: pred={v['blind_prediction_frames']}/{v['occlusion_frames']} stops={v['stop_reasons']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
