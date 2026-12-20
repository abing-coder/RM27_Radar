"""Synthetic controlled ablation for M3: motion filters (none/kalman/sliding_window) & blind-zone B0/B1/B2."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

from blind_zone_predictor import (
    BlindZoneConfig,
    BlindZoneRoute,
    BlindZoneTrackCache,
    predict_blind_zone,
)


def _eval_filters() -> dict[str, Any]:
    rng = np.random.default_rng(42)
    # 60 frames @ 20Hz: static (0-19), constant velocity +x 200cm/s (20-39), sharp stop (40-59)
    dt = 0.05
    gt = []
    pos = np.array([1000.0, 750.0])
    for i in range(60):
        if 20 <= i < 40:
            pos = pos + np.array([200.0 * dt, 0.0])
        elif i >= 40:
            pos = pos  # sharp stop
        gt.append(pos.copy())
    meas = [g + rng.normal(0.0, 6.0, size=2) for g in gt]

    def _run_none(samples):
        return list(samples)

    def _run_window(samples, w=5):
        buf, out = [], []
        for s in samples:
            buf.append(s)
            if len(buf) > w:
                buf.pop(0)
            out.append(np.mean(buf, axis=0))
        return out

    def _run_kalman(samples):
        x = np.array([samples[0][0], samples[0][1], 0.0, 0.0])
        P = np.eye(4) * 100.0
        H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.float64)
        R = np.eye(2) * 36.0
        F = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float64)
        q = 40.0
        Q = np.array([
            [dt**4/4*q, 0, dt**3/2*q, 0],
            [0, dt**4/4*q, 0, dt**3/2*q],
            [dt**3/2*q, 0, dt**2*q, 0],
            [0, dt**3/2*q, 0, dt**2*q],
        ])
        out = [x[:2].copy()]
        for s in samples[1:]:
            x = F @ x
            P = F @ P @ F.T + Q
            S = H @ P @ H.T + R
            K = P @ H.T @ np.linalg.inv(S)
            x = x + K @ (s - H @ x)
            P = (np.eye(4) - K @ H) @ P
            out.append(x[:2].copy())
        return out

    out = {}
    for name, fn in [
        ("none", _run_none),
        ("kalman", _run_kalman),
        ("sliding_window_5", lambda s: _run_window(s, 5)),
    ]:
        preds = fn(meas)
        errs_static = [float(np.linalg.norm(preds[i] - gt[i])) for i in range(20)]
        errs_move = [float(np.linalg.norm(preds[i] - gt[i])) for i in range(20, 40)]
        errs_stop = [float(np.linalg.norm(preds[i] - gt[i])) for i in range(40, 50)]
        out[name] = {
            "static_rmse_cm": float(np.sqrt(np.mean(np.square(errs_static)))),
            "move_rmse_cm": float(np.sqrt(np.mean(np.square(errs_move)))),
            "stop_lag_rmse_cm": float(np.sqrt(np.mean(np.square(errs_stop)))),
        }
    return out


def _eval_blind_zone() -> dict[str, Any]:
    rt = BlindZoneRoute("r1_corridor", ((500.0, 750.0), (1100.0, 750.0)), 100.0, 20.0, 0.8, 5.0)
    # Robot enters at t=0, pos=(500,750), v=(150,0), occluded for 3.0s
    ts_list = [i * 0.2 for i in range(1, 16)]
    gt = [(500.0 + 150.0 * t, 750.0) for t in ts_list]
    configs = {
        "B0_legacy": BlindZoneConfig(enabled=True, mode="legacy", roles=(1, 7), points={"R1": [(950.0, 750.0)]}),
        "B1_pnx_fixed": BlindZoneConfig(enabled=True, mode="pnx_fixed", roles=(1, 7), points={"R1": [(950.0, 750.0)]}),
        "B2_route_2027": BlindZoneConfig(enabled=True, mode="route_2027", roles=(1, 7), interior_routes={"R1": [rt]}),
    }
    res = {}
    for name, cfg in configs.items():
        cache = BlindZoneTrackCache()
        errs, covered = [], 0
        for t, g in zip(ts_list, gt):
            pred = predict_blind_zone("R1", "B", cfg, (500.0, 750.0), (150.0, 0.0), 0.0, t, 0.0, cache)
            if pred.point_cm is not None:
                covered += 1
                errs.append(math.dist(pred.point_cm, g))
        res[name] = {
            "covered": covered,
            "total": len(ts_list),
            "coverage_rate": covered / len(ts_list),
            "mean_err_cm": float(np.mean(errs)) if errs else None,
            "max_err_cm": float(np.max(errs)) if errs else None,
        }
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    data = {
        "schema": "rm27.m3_ablation.v1",
        "data_source": "synthetic_controlled",
        "position_filters": _eval_filters(),
        "blind_zone_modes": _eval_blind_zone(),
    }
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {p}")
    for k, v in data["position_filters"].items():
        print(f"  filter={k}: static={v['static_rmse_cm']:.2f} move={v['move_rmse_cm']:.2f} stop_lag={v['stop_lag_rmse_cm']:.2f} cm")
    for k, v in data["blind_zone_modes"].items():
        print(f"  blind={k}: cov={v['covered']}/{v['total']} mean={v['mean_err_cm']:.2f} max={v['max_err_cm']:.2f} cm")


if __name__ == "__main__":
    main()
