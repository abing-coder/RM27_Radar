#!/usr/bin/env python3
"""Collect armor ROI crops and write RMUC 2027 digit-verifier annotation manifests.

Separates simulation-rendered crops (``sim``) from real competition footage
(``real_match``) so synthetic Gazebo data is never silently conflated with
real-match domain generalization.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence


MANIFEST_COLUMNS = [
    "crop_path",
    "roi_crop_path",
    "source_domain",
    "scenario",
    "frame",
    "track_id",
    "raw_class",
    "raw_conf",
    "top2_class",
    "top2_conf",
    "light_color",
    "resolved_label",
    "suggested_true_label",
    "label_status",
]


def infer_expected_digit(scenario_name: str, diag_record: Dict[str, Any]) -> str:
    """Best-effort annotation hint for isolated 1-car E1a scenarios only."""
    only_map = {
        "blue_B1_only": "B1",
        "blue_B7_only": "B7",
        "blue_B3_only": "B3",
        "red_R1_only": "R1",
        "red_R7_only": "R7",
        "red_R3_only": "R3",
    }
    if scenario_name in only_map:
        return only_map[scenario_name]
    return ""


def collect_manifest_from_e1a_dir(
    e1a_root: Path,
    *,
    source_domain: str = "sim",
    out_csv: Optional[Path] = None,
    out_json: Optional[Path] = None,
) -> Dict[str, Any]:
    """Scan ``e1a_root/*/diag/diag_frames.jsonl`` and build crop manifest rows."""
    if source_domain not in ("sim", "real_match"):
        raise ValueError(f"source_domain must be 'sim' or 'real_match', got {source_domain!r}")

    rows: List[Dict[str, Any]] = []
    seen_crops: set[str] = set()
    by_scenario: Counter[str] = Counter()
    by_raw_class: Counter[str] = Counter()

    for diag_jsonl in sorted(e1a_root.glob("*/diag/diag_frames.jsonl")):
        diag_dir = diag_jsonl.parent
        scenario_name = diag_dir.parent.name
        with diag_jsonl.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                proc_seq = int(rec.get("proc_seq", 0))
                hint = infer_expected_digit(scenario_name, rec)
                for tr in rec.get("tracks") or []:
                    tid = int(tr.get("track_id", -1))
                    roi_rel = str(tr.get("roi_crop_file") or "")
                    roi_abs = str((diag_dir / roi_rel).resolve()) if roi_rel and (diag_dir / roi_rel).is_file() else ""
                    for arm in tr.get("armors") or []:
                        acrop_rel = str(arm.get("armor_crop_file") or "")
                        if not acrop_rel:
                            continue
                        acrop_path = diag_dir / acrop_rel
                        if not acrop_path.is_file():
                            continue
                        acrop_abs = str(acrop_path.resolve())
                        if acrop_abs in seen_crops:
                            continue
                        seen_crops.add(acrop_abs)
                        topk = arm.get("top_k") or []
                        top2_cls = str(topk[1].get("class_name", "")) if len(topk) >= 2 else ""
                        top2_conf = float(topk[1].get("score", 0.0)) if len(topk) >= 2 else 0.0
                        raw_cls = str(arm.get("raw_class_name") or "")
                        rows.append(
                            {
                                "crop_path": acrop_abs,
                                "roi_crop_path": roi_abs,
                                "source_domain": source_domain,
                                "scenario": scenario_name,
                                "frame": proc_seq,
                                "track_id": tid,
                                "raw_class": raw_cls,
                                "raw_conf": round(float(arm.get("confidence", 0.0)), 6),
                                "top2_class": top2_cls,
                                "top2_conf": round(top2_conf, 6),
                                "light_color": str(arm.get("light_color") or ""),
                                "resolved_label": str(arm.get("resolved_label") or ""),
                                "suggested_true_label": hint,
                                "label_status": "isolated_gt_hint" if hint else "needs_human_review",
                            }
                        )
                        by_scenario[scenario_name] += 1
                        by_raw_class[raw_cls] += 1

    if out_csv is not None:
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        with out_csv.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=MANIFEST_COLUMNS)
            writer.writeheader()
            for r in rows:
                writer.writerow(r)

    summary = {
        "schema": "uprising.radar.e3_crop_manifest.v1",
        "e1a_root": str(e1a_root),
        "source_domain": source_domain,
        "total_armor_crops": len(rows),
        "counts_by_scenario": dict(sorted(by_scenario.items())),
        "counts_by_raw_class": dict(sorted(by_raw_class.items())),
        "rows": rows,
    }
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Export armor crop manifest for E3 digit classifier")
    parser.add_argument(
        "--e1a-root",
        type=Path,
        default=Path("/home/abing/.gemini/antigravity/brain/e5bdb089-7557-4fba-a15c-fe723cc02851/scratch/stage_e1a_logs"),
    )
    parser.add_argument("--source-domain", choices=["sim", "real_match"], default="sim")
    parser.add_argument(
        "--out-csv",
        type=Path,
        default=Path("/home/abing/.gemini/antigravity/brain/e5bdb089-7557-4fba-a15c-fe723cc02851/scratch/stage_e3_logs/e1a_crop_manifest.csv"),
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=Path("/home/abing/.gemini/antigravity/brain/e5bdb089-7557-4fba-a15c-fe723cc02851/scratch/stage_e3_logs/e1a_crop_manifest.json"),
    )
    args = parser.parse_args(argv)
    summary = collect_manifest_from_e1a_dir(
        args.e1a_root,
        source_domain=args.source_domain,
        out_csv=args.out_csv,
        out_json=args.out_json,
    )
    print(
        f"[E3 Manifest] Wrote {summary['total_armor_crops']} rows (domain={args.source_domain}) -> {args.out_csv}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
