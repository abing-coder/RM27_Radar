#!/usr/bin/env python3
"""Export blind human-review annotation packs for monocular video clips.

Produces:
- orig_seq_NNN.jpg: raw video keyframe (no overlays).
- blind_seq_NNN.jpg: anonymous track bounding boxes and T<id> labels ONLY.
  Model classes, colors, roles, and algorithm decisions are strictly hidden.
- crop_seq_NNN_tid_M.jpg: car/armor crops from the raw video frame (no labels).
- summary_strip_tid_M.jpg: contact sheet of keyframe crops per anonymous T<id>.
- track_trajectories.json: frame-by-frame anonymous track boxes (no role labels).
- annotation_clip<start>.csv: blank human annotation template (all human label
  columns strictly empty; NEVER populated from detector outputs).
- diagnostics_clip<start>.csv: SEPARATE algorithm diagnostics table comparing
  one or more replay arms (e.g. off, challenge, cA_H1) using diag_frames.jsonl
  and/or --diag-jsonl outputs.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _clamp_box(box: Sequence[float], w: int, h: int, pad_ratio: float = 0.0) -> Tuple[int, int, int, int]:
    x1, y1, x2, y2 = [float(v) for v in box]
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    px = bw * pad_ratio
    py = bh * pad_ratio
    ix1 = max(0, min(w - 1, int(round(x1 - px))))
    iy1 = max(0, min(h - 1, int(round(y1 - py))))
    ix2 = max(ix1 + 1, min(w, int(round(x2 + px))))
    iy2 = max(iy1 + 1, min(h, int(round(y2 + py))))
    return ix1, iy1, ix2, iy2


def _make_contact_strip(
    crops: List[Tuple[int, np.ndarray]],
    tile_h: int = 160,
    tile_w: int = 160,
    max_tiles: int = 16,
) -> Optional[np.ndarray]:
    if not crops:
        return None
    picked = crops[:max_tiles]
    tiles: List[np.ndarray] = []
    for seq, img in picked:
        if img.size == 0:
            continue
        ih, iw = img.shape[:2]
        scale = min((tile_w - 8) / max(1, iw), (tile_h - 28) / max(1, ih))
        nw = max(1, int(round(iw * scale)))
        nh = max(1, int(round(ih * scale)))
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR if scale < 1.0 else cv2.INTER_NEAREST)
        canvas = np.full((tile_h, tile_w, 3), 24, dtype=np.uint8)
        ox = (tile_w - nw) // 2
        oy = 22 + (tile_h - 24 - nh) // 2
        canvas[oy : oy + nh, ox : ox + nw] = resized
        # Strictly anonymous header: sequence number only, zero class/role hints.
        cv2.putText(canvas, f"seq {seq:03d}", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 235, 235), 1, cv2.LINE_AA)
        tiles.append(canvas)
    if not tiles:
        return None
    return np.hstack(tiles)


def _track_target_map_from_diag_row(row: Dict[str, Any]) -> Dict[int, Tuple[str, str]]:
    """Map track_id -> (label, state) from a standard --diag-jsonl row."""
    out: Dict[int, Tuple[str, str]] = {}
    targets = row.get("targets")
    if isinstance(targets, dict):
        for role, info in targets.items():
            if not isinstance(info, dict):
                continue
            tid = info.get("track_id")
            state = str(info.get("state") or "")
            if isinstance(tid, int) and tid >= 0:
                out[tid] = (str(role), state)
    return out


def _track_target_map_from_frames_row(row: Dict[str, Any]) -> Dict[int, Tuple[str, str]]:
    """Map track_id -> (label, state) from a diag_frames.jsonl row."""
    out: Dict[int, Tuple[str, str]] = {}
    for tr in row.get("tracks") or []:
        tid = tr.get("track_id")
        if not isinstance(tid, int):
            continue
        lbl = str(tr.get("final_target") or "")
        state = str(tr.get("final_state") or "")
        if lbl or state:
            out[tid] = (lbl, state)
    return out


def _color_for_tid(tid: int) -> Tuple[int, int, int]:
    # Deterministic neutral-bright palette independent of team/color identity.
    palette = [
        (0, 220, 180),
        (220, 220, 0),
        (200, 160, 255),
        (120, 255, 120),
        (255, 200, 120),
        (180, 220, 255),
        (220, 180, 220),
        (255, 255, 180),
    ]
    return palette[abs(int(tid)) % len(palette)]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--start-frame", type=int, required=True)
    ap.add_argument("--frames", type=int, default=150)
    ap.add_argument("--keyframes", type=str, required=True, help="Comma-separated 1-based sequence numbers.")
    ap.add_argument("--diag-frames-jsonl", type=Path, required=True, help="Primary diag_frames.jsonl (e.g. off arm) for boxes & armor crops.")
    ap.add_argument("--arm", action="append", default=[], help="name=path to --diag-jsonl (or diag_frames.jsonl) for diagnostics CSV.")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--clip-name", type=str, default=None)
    args = ap.parse_args()

    clip_name = args.clip_name or f"clip{args.start_frame}"
    keyframes = sorted({int(x.strip()) for x in args.keyframes.split(",") if x.strip()})
    kf_set = set(keyframes)

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    primary_rows = _load_jsonl(args.diag_frames_jsonl)
    if not primary_rows:
        raise SystemExit(f"Empty diag_frames_jsonl: {args.diag_frames_jsonl}")

    arm_data: List[Tuple[str, Dict[int, Dict[str, Any]], bool]] = []
    for spec in args.arm:
        if "=" not in spec:
            raise SystemExit(f"Invalid --arm spec (expected name=path): {spec}")
        arm_name, arm_path_s = spec.split("=", 1)
        arm_rows = _load_jsonl(Path(arm_path_s))
        by_seq: Dict[int, Dict[str, Any]] = {}
        is_frames_fmt = bool(arm_rows and "tracks" in arm_rows[0])
        for idx, r in enumerate(arm_rows, start=1):
            seq_val = r.get("seq") if isinstance(r.get("seq"), int) else idx
            by_seq[int(seq_val)] = r
        arm_data.append((arm_name, by_seq, is_frames_fmt))

    # Index primary rows by 1-based seq.
    prim_by_seq: Dict[int, Dict[str, Any]] = {}
    for idx, r in enumerate(primary_rows, start=1):
        seq_val = r.get("proc_seq") if isinstance(r.get("proc_seq"), int) and r.get("proc_seq") > 0 else idx
        prim_by_seq[int(seq_val)] = r

    # Open raw video at start_frame.
    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise SystemExit(f"Failed to open video: {args.video}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, args.start_frame))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)

    # First pass over keyframes for images, crops, and anonymous trajectories.
    trajectories: Dict[str, List[Dict[str, Any]]] = {}
    crops_by_tid: Dict[int, List[Tuple[int, np.ndarray]]] = {}
    ann_rows: List[Dict[str, Any]] = []
    diag_rows: List[Dict[str, Any]] = []

    for seq in range(1, args.frames + 1):
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        src_frame = args.start_frame + seq - 1
        cap_t_s = round((seq - 1) / fps, 4) if fps > 0.0 else ""
        h, w = frame.shape[:2]

        prim_row = prim_by_seq.get(seq)
        tracks = (prim_row.get("tracks") or []) if prim_row else []
        for tr in tracks:
            tid = tr.get("track_id")
            if not isinstance(tid, int):
                continue
            box = tr.get("car_box")
            if isinstance(box, list) and len(box) == 4:
                trajectories.setdefault(str(tid), []).append(
                    {
                        "seq": seq,
                        "source_frame": src_frame,
                        "capture_time_s": cap_t_s,
                        "observed": bool(tr.get("observed", False)),
                        "car_box": [round(float(v), 2) for v in box],
                        "has_armor_box": bool(tr.get("armors")),
                    }
                )

        if seq not in kf_set:
            continue

        orig_name = f"orig_seq_{seq:03d}.jpg"
        blind_name = f"blind_seq_{seq:03d}.jpg"
        cv2.imwrite(str(out_dir / orig_name), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])

        blind_img = frame.copy()
        arm_maps: Dict[str, Dict[int, Tuple[str, str]]] = {}
        for arm_name, by_seq, is_frames_fmt in arm_data:
            arow = by_seq.get(seq)
            if not arow:
                arm_maps[arm_name] = {}
            elif is_frames_fmt:
                arm_maps[arm_name] = _track_target_map_from_frames_row(arow)
            else:
                arm_maps[arm_name] = _track_target_map_from_diag_row(arow)

        for tr in tracks:
            tid = tr.get("track_id")
            if not isinstance(tid, int):
                continue
            car_box = tr.get("car_box")
            if not (isinstance(car_box, list) and len(car_box) == 4):
                continue
            obs = bool(tr.get("observed", False))
            if not obs:
                continue
            x1, y1, x2, y2 = _clamp_box(car_box, w, h)
            col = _color_for_tid(tid)
            cv2.rectangle(blind_img, (x1, y1), (x2, y2), col, 2)
            # STRICTLY anonymous label: track ID only (no class, role, team, or confidence!).
            cv2.putText(blind_img, f"T{tid}", (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.75, col, 2, cv2.LINE_AA)

            cx1, cy1, cx2, cy2 = _clamp_box(car_box, w, h, pad_ratio=0.18)
            car_crop = frame[cy1:cy2, cx1:cx2].copy()
            crop_name = f"crop_seq_{seq:03d}_tid_{tid}.jpg"
            cv2.imwrite(str(out_dir / crop_name), car_crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
            crops_by_tid.setdefault(tid, []).append((seq, car_crop))

            armors = tr.get("armors") or []
            armor_box_str = ""
            if armors and isinstance(armors[0].get("box"), list) and len(armors[0]["box"]) == 4:
                abox = armors[0]["box"]
                armor_box_str = json.dumps([round(float(v), 1) for v in abox])
                ax1, ay1, ax2, ay2 = _clamp_box(abox, w, h, pad_ratio=0.6)
                acrop = frame[ay1:ay2, ax1:ax2].copy()
                if acrop.size > 0:
                    cv2.imwrite(str(out_dir / f"crop_armor_seq_{seq:03d}_tid_{tid}.jpg"), acrop, [cv2.IMWRITE_JPEG_QUALITY, 95])

            # Strictly blank human-annotation fields!
            ann_rows.append(
                {
                    "clip": clip_name,
                    "seq": seq,
                    "source_frame": src_frame,
                    "capture_time_s": cap_t_s,
                    "track_id": tid,
                    "orig_image": orig_name,
                    "blind_image": blind_name,
                    "crop_image": crop_name,
                    "car_box": json.dumps([round(float(v), 1) for v in car_box]),
                    "armor_box": armor_box_str,
                    "identity_legible": "",
                    "color_legible": "",
                    "occluded": "",
                    "unjudgeable": "",
                    "human_gt_role": "",
                    "reviewer_notes": "",
                }
            )

            drow: Dict[str, Any] = {
                "clip": clip_name,
                "seq": seq,
                "source_frame": src_frame,
                "capture_time_s": cap_t_s,
                "track_id": tid,
                "raw_armor_classes": ";".join(str(a.get("raw_class_name") or "") for a in armors),
                "raw_armor_scores": ";".join(f"{float(a.get('confidence', 0.0)):.3f}" for a in armors),
                "light_colors": ";".join(str(a.get("light_color") or "") for a in armors),
                "color_committed": ";".join(str(bool(a.get("color_committed", False))) for a in armors),
                "in_roster": ";".join(str(bool(a.get("in_roster", False))) for a in armors),
                "resolved_labels": ";".join(str(a.get("resolved_label") or "") for a in armors),
                "primary_final_target": str(tr.get("final_target") or ""),
                "primary_final_state": str(tr.get("final_state") or ""),
                "identity_reject_reason": str(tr.get("identity_reject_reason") or ""),
                "last_evidence_frame": tr.get("last_evidence_frame", -1),
            }
            for arm_name, _, _ in arm_data:
                lbl, st = arm_maps[arm_name].get(tid, ("", ""))
                drow[f"{arm_name}_label"] = lbl
                drow[f"{arm_name}_state"] = st
            diag_rows.append(drow)

        cv2.imwrite(str(out_dir / blind_name), blind_img, [cv2.IMWRITE_JPEG_QUALITY, 92])

    cap.release()

    for tid, crops in sorted(crops_by_tid.items()):
        strip = _make_contact_strip(crops)
        if strip is not None:
            cv2.imwrite(str(out_dir / f"summary_strip_tid_{tid}.jpg"), strip, [cv2.IMWRITE_JPEG_QUALITY, 92])

    (out_dir / "track_trajectories.json").write_text(
        json.dumps(
            {
                "clip": clip_name,
                "video": str(args.video.name),
                "start_frame": args.start_frame,
                "frames": args.frames,
                "fps": round(fps, 4),
                "keyframes": keyframes,
                "anonymous_only": True,
                "trajectories": trajectories,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    ann_fields = [
        "clip",
        "seq",
        "source_frame",
        "capture_time_s",
        "track_id",
        "orig_image",
        "blind_image",
        "crop_image",
        "car_box",
        "armor_box",
        "identity_legible",
        "color_legible",
        "occluded",
        "unjudgeable",
        "human_gt_role",
        "reviewer_notes",
    ]
    ann_path = out_dir / f"annotation_{clip_name}.csv"
    with ann_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=ann_fields)
        w.writeheader()
        w.writerows(ann_rows)

    diag_fields = [
        "clip",
        "seq",
        "source_frame",
        "capture_time_s",
        "track_id",
        "raw_armor_classes",
        "raw_armor_scores",
        "light_colors",
        "color_committed",
        "in_roster",
        "resolved_labels",
        "primary_final_target",
        "primary_final_state",
        "identity_reject_reason",
        "last_evidence_frame",
    ]
    for arm_name, _, _ in arm_data:
        diag_fields.extend([f"{arm_name}_label", f"{arm_name}_state"])
    diag_path = out_dir / f"diagnostics_{clip_name}.csv"
    with diag_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=diag_fields)
        w.writeheader()
        w.writerows(diag_rows)

    print(
        f"Exported blind review pack '{clip_name}' to {out_dir}: "
        f"keyframes={len(keyframes)} ann_rows={len(ann_rows)} diag_rows={len(diag_rows)} "
        f"tracks={len(crops_by_tid)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
