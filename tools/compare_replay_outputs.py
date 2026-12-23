#!/usr/bin/env python3
"""Frame-by-frame comparator for offline monocular replay JSONL outputs (hardened R0)."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REQUIRED_ROW_KEYS = ("frame_idx", "clock_domain", "targets")
REQUIRED_TARGET_KEYS = ("state", "valid", "track_id")
OPTIONAL_EXACT_ROW_KEYS = ("source_frame_idx", "start_frame", "video_sha256", "point_source")
DISCRETE_TARGET_KEYS = ("state", "track_id", "layer", "valid", "reject_reason", "fallback_reason", "source_used")
POINT_TARGET_KEYS = ("raw_position_cm", "filtered_position_cm", "predicted_position_cm", "position_cm")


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
    *,
    check_int_round: bool = True,
) -> Optional[str]:
    if a is None and b is None:
        return None
    if a is None or b is None:
        return f"{label}: presence mismatch ({a!r} vs {b!r})"
    if not (isinstance(a, (list, tuple)) and len(a) == 2 and isinstance(b, (list, tuple)) and len(b) == 2):
        return f"{label}: invalid point shape ({a!r} vs {b!r})"
    try:
        ax, ay = float(a[0]), float(a[1])
        bx, by = float(b[0]), float(b[1])
    except (TypeError, ValueError):
        return f"{label}: non-numeric coordinate ({a!r} vs {b!r})"
    if not (math.isfinite(ax) and math.isfinite(ay) and math.isfinite(bx) and math.isfinite(by)):
        return f"{label}: non-finite coordinate ({a!r} vs {b!r})"
    dist = math.hypot(ax - bx, ay - by)
    if dist > float_tol_cm:
        return f"{label}: float delta {dist:.6f} > {float_tol_cm} ({a!r} vs {b!r})"
    if check_int_round:
        ia = (int(round(ax)), int(round(ay)))
        ib = (int(round(bx)), int(round(by)))
        if ia != ib:
            return f"{label}: integer cm mismatch {ia} vs {ib} ({a!r} vs {b!r})"
    return None


def _validate_row_schema_and_monotonic(
    rows: List[Dict[str, Any]],
    side_label: str,
    errors: List[str],
) -> None:
    prev_fidx: Optional[int] = None
    prev_src: Optional[int] = None
    seen_fidx: set[int] = set()
    for i, r in enumerate(rows):
        if not isinstance(r, dict):
            errors.append(f"{side_label}[{i}]: row is not a dict")
            continue
        for rk in REQUIRED_ROW_KEYS:
            if rk not in r:
                errors.append(f"{side_label}[{i}]: missing required row key '{rk}'")
        fidx = r.get("frame_idx")
        if isinstance(fidx, int) and not isinstance(fidx, bool):
            if fidx in seen_fidx:
                errors.append(f"{side_label}[{i}]: duplicate frame_idx={fidx}")
            if prev_fidx is not None and fidx <= prev_fidx:
                errors.append(f"{side_label}[{i}]: non-monotonic frame_idx={fidx} <= {prev_fidx}")
            seen_fidx.add(fidx)
            prev_fidx = fidx
        elif "frame_idx" in r:
            errors.append(f"{side_label}[{i}]: invalid frame_idx={fidx!r}")

        if "source_frame_idx" in r and r["source_frame_idx"] is not None:
            sidx = r["source_frame_idx"]
            if not isinstance(sidx, int) or isinstance(sidx, bool):
                errors.append(f"{side_label}[{i}]: invalid source_frame_idx={sidx!r}")
            elif prev_src is not None and sidx <= prev_src:
                errors.append(f"{side_label}[{i}]: non-monotonic source_frame_idx={sidx} <= {prev_src}")
            else:
                prev_src = sidx

        targets = r.get("targets")
        if not isinstance(targets, dict):
            if "targets" in r:
                errors.append(f"{side_label}[{i}]: targets must be an object")
            continue
        for tname, entry in targets.items():
            if not isinstance(entry, dict):
                errors.append(f"{side_label}[{i}].targets.{tname}: entry must be an object")
                continue
            for tk in REQUIRED_TARGET_KEYS:
                if tk not in entry:
                    errors.append(f"{side_label}[{i}].targets.{tname}: missing required key '{tk}'")


def count_sample_slots(rows: List[Dict[str, Any]]) -> Tuple[int, int]:
    """Return historical non-missing count and valid measured positions separately."""
    positive = measured = 0
    for r in rows:
        targets = r.get("targets")
        if not isinstance(targets, dict):
            continue
        for entry in targets.values():
            if isinstance(entry, dict) and entry.get("state") in ("measured", "occlusion_hold", "blind_prediction"):
                positive += 1
                xy = entry.get("position_cm")
                if (entry["state"] == "measured" and entry.get("valid") is True
                        and isinstance(xy, (list, tuple)) and len(xy) == 2
                        and all(type(x) in (float, int) and math.isfinite(x) for x in xy)):
                    measured += 1
    return positive, measured


def count_positive_slots(rows: List[Dict[str, Any]]) -> int:
    return count_sample_slots(rows)[0]


def compare_replay_rows(
    rows_a: List[Dict[str, Any]],
    rows_b: List[Dict[str, Any]],
    *,
    float_tol_cm: float = 0.01,
    px_tol: float = 0.01,
    time_tol_ns: int = 0,
) -> Tuple[bool, List[Dict[str, Any]]]:
    diffs: List[Dict[str, Any]] = []
    if len(rows_a) == 0 or len(rows_b) == 0:
        diffs.append({
            "frame_idx": None,
            "errors": [f"empty replay stream: {len(rows_a)} vs {len(rows_b)}"],
        })
        return False, diffs

    schema_errs: List[str] = []
    _validate_row_schema_and_monotonic(rows_a, "A", schema_errs)
    _validate_row_schema_and_monotonic(rows_b, "B", schema_errs)
    if schema_errs:
        diffs.append({"frame_idx": None, "errors": schema_errs})
        return False, diffs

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
        for rkey in OPTIONAL_EXACT_ROW_KEYS:
            if rkey in ra or rkey in rb:
                if ra.get(rkey) != rb.get(rkey):
                    ferrs.append(f"{rkey}: {ra.get(rkey)!r} vs {rb.get(rkey)!r}")
        if "capture_time_ns" in ra or "capture_time_ns" in rb:
            ta_ns = ra.get("capture_time_ns")
            tb_ns = rb.get("capture_time_ns")
            if not isinstance(ta_ns, int) or not isinstance(tb_ns, int):
                ferrs.append(f"capture_time_ns: invalid ({ta_ns!r} vs {tb_ns!r})")
            elif abs(ta_ns - tb_ns) > time_tol_ns:
                ferrs.append(f"capture_time_ns: delta {abs(ta_ns - tb_ns)} ns > {time_tol_ns} ({ta_ns} vs {tb_ns})")

        ta = ra.get("targets") or {}
        tb = rb.get("targets") or {}
        if set(ta.keys()) != set(tb.keys()):
            ferrs.append(f"target keys: {sorted(ta.keys())} vs {sorted(tb.keys())}")
        for name in sorted(set(ta.keys()) & set(tb.keys())):
            ea, eb = ta[name], tb[name]
            for key in DISCRETE_TARGET_KEYS:
                if key in ea or key in eb:
                    if ea.get(key) != eb.get(key):
                        ferrs.append(f"{name}.{key}: {ea.get(key)!r} vs {eb.get(key)!r}")
            if "anchor_px" in ea or "anchor_px" in eb:
                msg = _compare_xy(
                    ea.get("anchor_px"), eb.get("anchor_px"), px_tol, f"{name}.anchor_px", check_int_round=False
                )
                if msg:
                    ferrs.append(msg)
            for pkey in POINT_TARGET_KEYS:
                if pkey in ea or pkey in eb:
                    msg = _compare_xy(ea.get(pkey), eb.get(pkey), float_tol_cm, f"{name}.{pkey}", check_int_round=True)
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
    ap.add_argument("--px-tol", type=float, default=0.01)
    ap.add_argument("--time-tol-ns", type=int, default=0)
    ap.add_argument("--require-positive", action="store_true", help="Fail if zero non-missing target slots exist")
    ap.add_argument("--require-measured", action="store_true",
                    help="Require a valid measured position_cm in each replay, excluding holds and predictions")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    rows_a = _load_jsonl(args.replay_a)
    rows_b = _load_jsonl(args.replay_b)
    ok, diffs = compare_replay_rows(
        rows_a, rows_b, float_tol_cm=args.float_tol_cm, px_tol=args.px_tol, time_tol_ns=args.time_tol_ns
    )
    pos_a, measured_a = count_sample_slots(rows_a)
    pos_b, measured_b = count_sample_slots(rows_b)
    has_pos = (pos_a > 0 and pos_b > 0)
    has_measured = measured_a > 0 and measured_b > 0
    status = "OK" if ok else "PARITY_FAIL"
    if ok and args.require_measured and not has_measured:
        ok = False
        status = "NO_MEASURED_SAMPLES"
        diffs.append({
            "frame_idx": None,
            "errors": [f"{status}: measured slots A={measured_a}, B={measured_b}"],
        })
    elif ok and args.require_positive and not has_pos:
        ok = False
        status = "NO_POSITIVE_SAMPLES"
        diffs.append({
            "frame_idx": None,
            "errors": [f"NO_POSITIVE_SAMPLES: positive slots A={pos_a}, B={pos_b}"],
        })

    if args.json:
        print(json.dumps({
            "ok": ok,
            "status": status,
            "frames_a": len(rows_a),
            "frames_b": len(rows_b),
            "positive_slots_a": pos_a,
            "positive_slots_b": pos_b,
            "has_positive_samples": has_pos,
            "measured_slots_a": measured_a,
            "measured_slots_b": measured_b,
            "has_measured_samples": has_measured,
            "diffs": diffs,
        }, indent=2, ensure_ascii=False))
    else:
        if ok:
            print(f"PARITY OK: {len(rows_a)} frames matched (tol={args.float_tol_cm} cm, "
                  f"positive_slots={pos_a}, measured_slots={measured_a})")
        else:
            print(f"PARITY FAIL ({status}): {len(diffs)} differing item(s) out of {max(len(rows_a), len(rows_b))}")
            for d in diffs:
                print(f"  frame={d['frame_idx']}:")
                for e in d["errors"]:
                    print(f"    - {e}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
