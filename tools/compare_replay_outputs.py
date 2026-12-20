#!/usr/bin/env python3
"""Frame-by-frame comparator for offline monocular replay JSONL outputs."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh, 1):
            text = line.strip()
            if not text:
                continue
            obj = json.loads(text)
            if not isinstance(obj, dict):
                raise ValueError(f"{path}:{idx}: expected JSON object")
            rows.append(obj)
    return rows


def _compare_xy(
    a: Any,
    b: Any,
    float_tol_cm: float,
    label: str,
) -> Optional[str]:
    if a is None and b is None:
        return None
    if a is None or b is None:
        return f"{label}: presence mismatch ({a!r} vs {b!r})"
    if not (isinstance(a, (list, tuple)) and len(a) == 2 and isinstance(b, (list, tuple)) and len(b) == 2):
        return f"{label}: invalid point shape ({a!r} vs {b!r})"
    ax, ay = float(a[0]), float(a[1])
    bx, by = float(b[0]), float(b[1])
    if not (math.isfinite(ax) and math.isfinite(ay) and math.isfinite(bx) and math.isfinite(by)):
        return f"{label}: non-finite coordinate ({a!r} vs {b!r})"
    dist = math.hypot(ax - bx, ay - by)
    if dist > float_tol_cm:
        return f"{label}: float delta {dist:.6f} cm > {float_tol_cm} ({a!r} vs {b!r})"
    ia = (int(round(ax)), int(round(ay)))
    ib = (int(round(bx)), int(round(by)))
    if ia != ib:
        return f"{label}: integer cm mismatch {ia} vs {ib} ({a!r} vs {b!r})"
    return None


def compare_replay_rows(
    rows_a: List[Dict[str, Any]],
    rows_b: List[Dict[str, Any]],
    *,
    float_tol_cm: float = 0.01,
) -> Tuple[bool, List[Dict[str, Any]]]:
    diffs: List[Dict[str, Any]] = []
    if len(rows_a) != len(rows_b):
        diffs.append({
            "frame_idx": None,
            "errors": [f"frame count mismatch: {len(rows_a)} vs {len(rows_b)}"],
        })
    n = min(len(rows_a), len(rows_b))
    for i in range(n):
        ra, rb = rows_a[i], rows_b[i]
        ferrs: List[str] = []
        fidx = ra.get("frame_idx", i)
        if ra.get("frame_idx") != rb.get("frame_idx"):
            ferrs.append(f"frame_idx: {ra.get('frame_idx')!r} vs {rb.get('frame_idx')!r}")
        if ra.get("clock_domain") != rb.get("clock_domain"):
            ferrs.append(f"clock_domain: {ra.get('clock_domain')!r} vs {rb.get('clock_domain')!r}")

        ta = ra.get("targets") or {}
        tb = rb.get("targets") or {}
        if set(ta.keys()) != set(tb.keys()):
            ferrs.append(f"target keys: {sorted(ta.keys())} vs {sorted(tb.keys())}")
        for name in sorted(set(ta.keys()) & set(tb.keys())):
            ea, eb = ta[name], tb[name]
            for key in ("state", "track_id", "layer", "valid", "reject_reason", "fallback_reason", "source_used"):
                if ea.get(key) != eb.get(key):
                    ferrs.append(f"{name}.{key}: {ea.get(key)!r} vs {eb.get(key)!r}")
            for pkey in ("raw_position_cm", "filtered_position_cm", "predicted_position_cm", "position_cm"):
                if pkey in ea or pkey in eb:
                    msg = _compare_xy(ea.get(pkey), eb.get(pkey), float_tol_cm, f"{name}.{pkey}")
                    if msg:
                        ferrs.append(msg)
        if ferrs:
            diffs.append({"frame_idx": fidx, "errors": ferrs})
    return (len(diffs) == 0), diffs


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("replay_a", type=Path)
    ap.add_argument("replay_b", type=Path)
    ap.add_argument("--float-tol-cm", type=float, default=0.01)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    rows_a = _load_jsonl(args.replay_a)
    rows_b = _load_jsonl(args.replay_b)
    ok, diffs = compare_replay_rows(rows_a, rows_b, float_tol_cm=args.float_tol_cm)
    if args.json:
        print(json.dumps({"ok": ok, "frames_a": len(rows_a), "frames_b": len(rows_b), "diffs": diffs}, indent=2, ensure_ascii=False))
    else:
        if ok:
            print(f"PARITY OK: {len(rows_a)} frames matched (tol={args.float_tol_cm} cm)")
        else:
            print(f"PARITY FAIL: {len(diffs)} differing frame(s) out of {max(len(rows_a), len(rows_b))}")
            for d in diffs:
                print(f"  frame={d['frame_idx']}:")
                for e in d["errors"]:
                    print(f"    - {e}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
