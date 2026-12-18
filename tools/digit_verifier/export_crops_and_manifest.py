#!/usr/bin/env python3
"""Collect armor ROI crops, deduplicate via content/pixel/dHash, enforce zero-leak splits, and audit dataset quality.

Separates simulation-rendered crops (``sim`` / ``sim_gazebo``) from real competition
footage (``real_match``) so synthetic Gazebo data is never silently conflated with
real-match generalization.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

# Backwards-compatible E1a columns + full Phase 4 dedup dataset columns
MANIFEST_COLUMNS = [
    "sample_id",
    "run_id",
    "split",
    "scenario",
    "camera_side",
    "capture_mode",
    "source_domain",
    "frame_idx",
    "track_id",
    "has_armor_candidate",
    "armor_crop_path",
    "roi_crop_path",
    "crop_w",
    "crop_h",
    "raw_class",
    "raw_conf",
    "light_color",
    "top1_class",
    "top1_score",
    "top2_class",
    "top2_score",
    "true_digit",
    "true_target",
    "suggested_true_label",
    "label_status",
    "label_source",
    "review_status",
    "license_info",
    "content_sha256",
    "pixel_sha256",
    "dhash64",
    "near_dup_cluster_id",
]

REQUIRED_CLASSIFIER_CLASSES = ("1", "3", "4", "7", "reject")

_ISOLATED_HINT_MAP = {
    "blue_B1_only": "B1",
    "blue_B3_only": "B3",
    "blue_B7_only": "B7",
    "red_R1_only": "R1",
    "red_R3_only": "R3",
    "red_R7_only": "R7",
}


def compute_image_hashes(img_path: Path) -> Dict[str, Any]:
    """Compute file content SHA-256, decoded pixel SHA-256, dimensions, and 64-bit dHash."""
    if not img_path.is_file():
        return {
            "content_sha256": "",
            "pixel_sha256": "",
            "dhash64": "",
            "crop_w": 0,
            "crop_h": 0,
        }
    raw_bytes = img_path.read_bytes()
    content_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    arr = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
    if arr is None or arr.size == 0:
        return {
            "content_sha256": content_sha256,
            "pixel_sha256": "",
            "dhash64": "",
            "crop_w": 0,
            "crop_h": 0,
        }
    h, w = arr.shape[:2]
    c = arr.shape[2] if arr.ndim == 3 else 1
    px_hasher = hashlib.sha256()
    px_hasher.update(f"{w}x{h}x{c}:".encode("ascii"))
    px_hasher.update(np.ascontiguousarray(arr).tobytes())
    pixel_sha256 = px_hasher.hexdigest()

    gray = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY) if arr.ndim == 3 else arr
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    diff = small[:, 1:] > small[:, :-1]
    bits = 0
    for b in diff.reshape(-1):
        bits = (bits << 1) | int(bool(b))
    dhash64 = f"{bits:016x}"
    return {
        "content_sha256": content_sha256,
        "pixel_sha256": pixel_sha256,
        "dhash64": dhash64,
        "crop_w": int(w),
        "crop_h": int(h),
    }


def assign_near_dup_clusters(rows: List[Dict[str, Any]], *, hamming_thresh: int = 2) -> None:
    """Group rows by exact content/pixel hash + anchor-bounded perceptual dHash-64 clusters.

    Exact ``content_sha256`` / ``pixel_sha256`` matches are linked first; perceptual ``dhash64``
    matching then attaches unlinked representatives to the closest cluster anchor with
    Hamming distance ``<= hamming_thresh`` (no unconstrained transitive chaining across trajectories).
    """
    if not rows:
        return

    rep_key_to_id: Dict[Tuple[str, str], int] = {}
    rep_dhash: List[Optional[int]] = []
    rep_px: List[str] = []
    rep_content: List[str] = []
    rep_prefix: List[str] = []
    rep_wh: List[Tuple[int, int]] = []
    row_to_rep: List[int] = []

    for r in rows:
        csha = str(r.get("content_sha256") or "")
        psha = str(r.get("pixel_sha256") or "")
        dhex = str(r.get("dhash64") or "")
        prefix = "crop" if r.get("has_armor_candidate", True) else "roi"
        key = (prefix, psha or csha or str(r.get("sample_id") or id(r)))
        if key not in rep_key_to_id:
            rid = len(rep_dhash)
            rep_key_to_id[key] = rid
            use_dhash = (prefix == "crop") and bool(dhex) and (dhex != "0000000000000000")
            rep_dhash.append(int(dhex, 16) if use_dhash else None)
            rep_px.append(psha)
            rep_content.append(csha)
            rep_prefix.append(prefix)
            rep_wh.append((int(r.get("crop_w") or 0), int(r.get("crop_h") or 0)))
        row_to_rep.append(rep_key_to_id[key])

    n_rep = len(rep_dhash)
    parent = list(range(n_rep))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    # Step 1: exact content or pixel hash links
    by_c: Dict[str, int] = {}
    by_p: Dict[str, int] = {}
    for rid in range(n_rep):
        if rep_content[rid]:
            if rep_content[rid] in by_c:
                union(rid, by_c[rep_content[rid]])
            else:
                by_c[rep_content[rid]] = rid
        if rep_px[rid]:
            if rep_px[rid] in by_p:
                union(rid, by_p[rep_px[rid]])
            else:
                by_p[rep_px[rid]] = rid

    # Step 2: anchor-bounded dHash-64 attachment (prevents transitive single-linkage chaining)
    if hamming_thresh >= 0:
        # Map each current exact-hash component root to its anchor (dhash, w, h)
        anchors: Dict[int, Tuple[int, int, int, str]] = {}
        anchor_list: List[int] = []
        dhash_roots: Dict[int, List[int]] = defaultdict(list)
        for rid in range(n_rep):
            dhash_roots[find(rid)].append(rid)

        for root, members in sorted(dhash_roots.items()):
            dv = rep_dhash[members[0]]
            if dv is None:
                continue
            w0, h0 = rep_wh[members[0]]
            pref0 = rep_prefix[members[0]]
            best_anchor = None
            best_dist = hamming_thresh + 1
            for a_root in anchor_list:
                adv, aw, ah, apref = anchors[a_root]
                if apref != pref0:
                    continue
                if abs(aw - w0) > 4 or abs(ah - h0) > 4:
                    continue
                dist = (dv ^ adv).bit_count()
                if dist < best_dist:
                    best_dist = dist
                    best_anchor = a_root
            if best_anchor is not None:
                union(root, best_anchor)
            else:
                anchors[root] = (dv, w0, h0, pref0)
                anchor_list.append(root)

    root_to_cid: Dict[int, str] = {}
    for idx, r in enumerate(rows):
        root = find(row_to_rep[idx])
        if root not in root_to_cid:
            root_to_cid[root] = f"cluster_{len(root_to_cid):06d}"
        r["near_dup_cluster_id"] = root_to_cid[root]


def _check_cross_split_leakage(rows: Sequence[Dict[str, Any]]) -> Dict[str, int]:
    fields = ("run_id", "near_dup_cluster_id", "content_sha256", "pixel_sha256")
    leakage: Dict[str, int] = {}
    for f in fields:
        seen: Dict[str, Set[str]] = defaultdict(set)
        for r in rows:
            sp = str(r.get("split") or "")
            val = str(r.get(f) or "")
            if sp and val:
                seen[val].add(sp)
        leakage[f] = sum(1 for sp_set in seen.values() if len(sp_set) > 1)
    return leakage


def _enrich_record_hashes(rec: Dict[str, Any], idx: int) -> Dict[str, Any]:
    row = {col: "" for col in MANIFEST_COLUMNS}
    row.update(rec)
    row["sample_id"] = str(rec.get("sample_id") or f"s_{idx:07d}")
    row["has_armor_candidate"] = bool(rec.get("has_armor_candidate", bool(rec.get("armor_crop_path"))))
    row["label_source"] = str(rec.get("label_source") or "unverified")
    row["review_status"] = str(rec.get("review_status") or "pending_human_or_gt_review")
    row["license_info"] = str(rec.get("license_info") or "internal_sim")

    crop_p = Path(str(row["armor_crop_path"])) if row["armor_crop_path"] else None
    roi_p = Path(str(row["roi_crop_path"])) if row["roi_crop_path"] else None
    hash_target = crop_p if (row["has_armor_candidate"] and crop_p is not None and crop_p.is_file()) else roi_p
    if hash_target is not None and hash_target.is_file():
        hmeta = compute_image_hashes(hash_target)
        row["content_sha256"] = hmeta["content_sha256"]
        row["pixel_sha256"] = hmeta["pixel_sha256"]
        row["dhash64"] = hmeta["dhash64"]
        row["crop_w"] = hmeta["crop_w"]
        row["crop_h"] = hmeta["crop_h"]
    else:
        row["crop_w"] = int(row.get("crop_w") or 0)
        row["crop_h"] = int(row.get("crop_h") or 0)
    return row


def build_dedup_dataset_manifest(
    raw_records: Sequence[Dict[str, Any]],
    *,
    out_csv: Optional[Path] = None,
    out_summary: Optional[Path] = None,
    out_quality_gate: Optional[Path] = None,
    hamming_thresh: int = 2,
    min_train_clusters: int = 20,
    min_val_clusters: int = 5,
    min_test_clusters: int = 5,
) -> Dict[str, Any]:
    """Deduplicate, cluster, enforce zero cross-split leakage, and emit quality-gate manifest."""
    rows = [_enrich_record_hashes(rec, i) for i, rec in enumerate(raw_records)]
    assign_near_dup_clusters(rows, hamming_thresh=hamming_thresh)

    # Quarantine any near-dup cluster, content hash, pixel hash, or run_id appearing in >1 split
    # Keep ONLY rows belonging to the earliest-priority split for each colliding entity
    # Priority: train -> val -> blind_test
    split_priority = {"train": 0, "val": 1, "blind_test": 2}
    key_to_best_split: Dict[Tuple[str, str], str] = {}
    for r in rows:
        sp = str(r.get("split") or "")
        if not sp:
            continue
        for kfield in ("run_id", "near_dup_cluster_id", "content_sha256", "pixel_sha256"):
            val = str(r.get(kfield) or "")
            if not val:
                continue
            k = (kfield, val)
            prev = key_to_best_split.get(k)
            if prev is None or split_priority.get(sp, 99) < split_priority.get(prev, 99):
                key_to_best_split[k] = sp

    kept_rows: List[Dict[str, Any]] = []
    quarantined_cross_split = 0
    for r in rows:
        sp = str(r.get("split") or "")
        collide = False
        if sp:
            for kfield in ("run_id", "near_dup_cluster_id", "content_sha256", "pixel_sha256"):
                val = str(r.get(kfield) or "")
                if val and key_to_best_split.get((kfield, val)) != sp:
                    collide = True
                    break
        if collide:
            quarantined_cross_split += 1
        else:
            kept_rows.append(r)

    leakage = _check_cross_split_leakage(kept_rows)

    unique_content = {r["content_sha256"] for r in kept_rows if r.get("content_sha256")}
    unique_pixel = {r["pixel_sha256"] for r in kept_rows if r.get("pixel_sha256")}
    unique_clusters = {r["near_dup_cluster_id"] for r in kept_rows if r.get("near_dup_cluster_id")}
    empty_armor_rows = sum(1 for r in kept_rows if not r.get("has_armor_candidate"))

    # Per-split, per-class unique clusters (usable image samples with has_armor_candidate=True)
    split_class_clusters: Dict[str, Dict[str, int]] = {}
    split_class_raw: Dict[str, Dict[str, int]] = {}
    for sp in ("train", "val", "blind_test"):
        cl_map: Dict[str, Set[str]] = defaultdict(set)
        raw_map: Counter[str] = Counter()
        for r in kept_rows:
            if r.get("split") != sp or not r.get("has_armor_candidate"):
                continue
            td = str(r.get("true_digit") or "")
            if td:
                raw_map[td] += 1
                cl_map[td].add(str(r.get("near_dup_cluster_id") or ""))
        split_class_clusters[sp] = {c: len(cl_map.get(c, set())) for c in REQUIRED_CLASSIFIER_CLASSES}
        split_class_raw[sp] = {c: int(raw_map.get(c, 0)) for c in REQUIRED_CLASSIFIER_CLASSES}

    gate_reasons: List[str] = []
    if any(v > 0 for v in leakage.values()):
        gate_reasons.append(f"cross_split_leakage_nonzero:{leakage}")
    for cls in REQUIRED_CLASSIFIER_CLASSES:
        tr_n = split_class_clusters["train"].get(cls, 0)
        va_n = split_class_clusters["val"].get(cls, 0)
        te_n = split_class_clusters["blind_test"].get(cls, 0)
        if tr_n < min_train_clusters:
            gate_reasons.append(f"train_{cls}_clusters:{tr_n}<{min_train_clusters}")
        if va_n < min_val_clusters:
            gate_reasons.append(f"val_{cls}_clusters:{va_n}<{min_val_clusters}")
        if te_n < min_test_clusters:
            gate_reasons.append(f"blind_test_{cls}_clusters:{te_n}<{min_test_clusters}")

    gate_report = {
        "schema": "uprising.radar.digit_dataset_quality_gate.v1",
        "raw_input_rows": len(raw_records),
        "kept_rows": len(kept_rows),
        "quarantined_cross_split_rows": quarantined_cross_split,
        "empty_armor_visible_entries": empty_armor_rows,
        "unique_content_sha256": len(unique_content),
        "unique_pixel_sha256": len(unique_pixel),
        "unique_near_dup_clusters": len(unique_clusters),
        "cross_split_leakage": leakage,
        "split_class_unique_clusters": split_class_clusters,
        "split_class_raw_rows": split_class_raw,
        "thresholds": {
            "min_train_clusters": min_train_clusters,
            "min_val_clusters": min_val_clusters,
            "min_test_clusters": min_test_clusters,
            "max_cross_split_leakage": 0,
        },
        "gate_passed": len(gate_reasons) == 0,
        "gate_failures": gate_reasons,
    }

    if out_csv is not None:
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        with out_csv.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=MANIFEST_COLUMNS)
            writer.writeheader()
            for r in kept_rows:
                writer.writerow({k: r.get(k, "") for k in MANIFEST_COLUMNS})

    summary = {
        **gate_report,
        "manifest_csv": str(out_csv) if out_csv is not None else "",
        "rows": kept_rows,
    }
    if out_summary is not None:
        out_summary.parent.mkdir(parents=True, exist_ok=True)
        out_summary.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if out_quality_gate is not None:
        out_quality_gate.parent.mkdir(parents=True, exist_ok=True)
        out_quality_gate.write_text(json.dumps(gate_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def collect_manifest_from_e1a_dir(
    e1a_root: Path,
    *,
    source_domain: str = "sim",
    out_csv: Optional[Path] = None,
    out_json: Optional[Path] = None,
    max_rows_per_scenario: int = 5000,
) -> Dict[str, Any]:
    """Scan E1a / patrol diagnostic directories, hash/cluster crops, and write manifest CSV + JSON."""
    if not e1a_root.is_dir():
        raise FileNotFoundError(f"E1a root directory does not exist: {e1a_root}")
    if source_domain not in ("sim", "real_match"):
        raise ValueError(f"source_domain must be 'sim' or 'real_match', got {source_domain!r}")

    rows: List[Dict[str, Any]] = []
    class_counts: Counter[str] = Counter()
    hint_counts: Counter[str] = Counter()

    for diag_file in sorted(e1a_root.rglob("diag_frames.jsonl")):
        diag_dir = diag_file.parent
        scenario_dir = diag_dir.parent
        scenario = scenario_dir.name
        if scenario == "diag":
            scenario = diag_dir.parent.name
        gt_hint = _ISOLATED_HINT_MAP.get(scenario, "")
        label_status = "isolated_gt_hint" if gt_hint else "pending_human_or_gt_review"

        scen_count = 0
        for line in diag_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            j = json.loads(line)
            proc_seq = int(j.get("proc_seq", 0))
            run_id = str(j.get("run_id") or scenario)
            cam_side = str(j.get("side") or "")
            for tr in j.get("tracks") or []:
                tid = int(tr.get("track_id", -1))
                roi_rel = tr.get("roi_crop_file") or ""
                roi_abs = str(diag_dir / roi_rel) if roi_rel and (diag_dir / roi_rel).is_file() else ""
                armors = tr.get("armors") or []
                for arm in armors:
                    crop_rel = arm.get("armor_crop_file") or ""
                    crop_abs = str(diag_dir / crop_rel) if crop_rel and (diag_dir / crop_rel).is_file() else ""
                    if not crop_abs:
                        continue
                    topk = arm.get("top_k") or []
                    t1c = str(topk[0].get("class_name", "")) if len(topk) >= 1 else ""
                    t1s = float(topk[0].get("score", 0.0)) if len(topk) >= 1 else 0.0
                    t2c = str(topk[1].get("class_name", "")) if len(topk) >= 2 else ""
                    t2s = float(topk[1].get("score", 0.0)) if len(topk) >= 2 else 0.0
                    raw_cls = str(arm.get("raw_class_name") or "")
                    hmeta = compute_image_hashes(Path(crop_abs))
                    row = {
                        "sample_id": f"{scenario}_f{proc_seq}_t{tid}_a{scen_count}",
                        "run_id": run_id,
                        "split": "unspecified",
                        "scenario": scenario,
                        "camera_side": cam_side,
                        "capture_mode": "isolated_static" if gt_hint else "patrol",
                        "source_domain": source_domain,
                        "frame_idx": proc_seq,
                        "track_id": tid,
                        "has_armor_candidate": True,
                        "armor_crop_path": crop_abs,
                        "roi_crop_path": roi_abs,
                        "crop_w": hmeta["crop_w"],
                        "crop_h": hmeta["crop_h"],
                        "raw_class": raw_cls,
                        "raw_conf": round(float(arm.get("confidence", 0.0)), 6),
                        "light_color": str(arm.get("light_color") or ""),
                        "top1_class": t1c,
                        "top1_score": round(t1s, 6),
                        "top2_class": t2c,
                        "top2_score": round(t2s, 6),
                        "true_digit": gt_hint[1:] if len(gt_hint) == 2 else "",
                        "true_target": gt_hint,
                        "suggested_true_label": gt_hint,
                        "label_status": label_status,
                        "label_source": "isolated_single_car_scene" if gt_hint else "unverified",
                        "review_status": "verified_single_car" if gt_hint else "pending_human_or_gt_review",
                        "license_info": "internal_sim" if source_domain == "sim" else "internal_real",
                        "content_sha256": hmeta["content_sha256"],
                        "pixel_sha256": hmeta["pixel_sha256"],
                        "dhash64": hmeta["dhash64"],
                        "near_dup_cluster_id": "",
                    }
                    rows.append(row)
                    class_counts[raw_cls] += 1
                    if gt_hint:
                        hint_counts[gt_hint] += 1
                    scen_count += 1
                    if scen_count >= max_rows_per_scenario:
                        break
            if scen_count >= max_rows_per_scenario:
                break

    assign_near_dup_clusters(rows)

    if out_csv is not None:
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        with out_csv.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=MANIFEST_COLUMNS)
            writer.writeheader()
            writer.writerows(rows)

    summary = {
        "schema": "uprising.radar.e3_crop_manifest.v2",
        "source_domain": source_domain,
        "e1a_root": str(e1a_root),
        "total_armor_crops": len(rows),
        "unique_crop_paths": len({r["armor_crop_path"] for r in rows}),
        "unique_content_sha256": len({r["content_sha256"] for r in rows if r["content_sha256"]}),
        "unique_pixel_sha256": len({r["pixel_sha256"] for r in rows if r["pixel_sha256"]}),
        "unique_near_dup_clusters": len({r["near_dup_cluster_id"] for r in rows if r["near_dup_cluster_id"]}),
        "raw_class_counts": dict(class_counts),
        "suggested_true_label_counts": dict(hint_counts),
        "training_ready": False,
        "rows": rows,
    }
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Export RM27 digit-verifier crop manifest & dedup quality gate")
    parser.add_argument("--e1a-root", type=Path, required=True)
    parser.add_argument("--source-domain", choices=("sim", "real_match"), default="sim")
    parser.add_argument("--out-csv", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args(argv)
    summary = collect_manifest_from_e1a_dir(
        args.e1a_root,
        source_domain=args.source_domain,
        out_csv=args.out_csv,
        out_json=args.out_json,
    )
    print(
        json.dumps(
            {
                k: v
                for k, v in summary.items()
                if k != "rows"
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
