#!/usr/bin/env python3
"""Train a sim-only 5-class MobileNetV2 digit verifier on deduplicated Gazebo dataset & evaluate D0/bypass/D1/D2.

Strictly trains and evaluates on ``sim_gazebo`` manifest splits (``train`` / ``val`` /
``blind_test``) with zero cross-split leakage and cluster-balanced sampling.
Never commits weights or flips production defaults away from ``off``; every reported
accuracy/metric is explicitly tagged ``sim_only_gazebo_not_real_match_validated``.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_DV = Path(__file__).resolve().parent
SIM_SCRIPTS = REPO_ROOT / "sim" / "scripts"
for p in (str(TOOLS_DV), str(SIM_SCRIPTS)):
    if p not in sys.path:
        sys.path.insert(0, p)

from export_mobilenetv2_ov import IMAGENET_MEAN, IMAGENET_STD, preprocess_roi_bgr_to_nchw  # noqa: E402

SIM_DIGIT_CLASSES: List[str] = ["1", "3", "4", "7", "reject"]
CLASS_TO_IDX: Dict[str, int] = {c: i for i, c in enumerate(SIM_DIGIT_CLASSES)}


def _load_manifest_rows(
    manifest_csv: Path,
) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, Any]]:
    if not manifest_csv.is_file():
        raise FileNotFoundError(f"Manifest CSV not found: {manifest_csv}")

    raw_rows = list(csv.DictReader(manifest_csv.open("r", encoding="utf-8")))
    pos_rows = [
        r
        for r in raw_rows
        if str(r.get("has_armor_candidate")).lower() == "true"
        and str(r.get("true_digit")) in CLASS_TO_IDX
        and r.get("armor_crop_path")
        and Path(r["armor_crop_path"]).is_file()
    ]

    # Identify any mixed-label clusters across kept rows & exclude from train cleanly
    cl_labels: Dict[str, set] = defaultdict(set)
    for r in pos_rows:
        cl_labels[str(r["near_dup_cluster_id"])].add(str(r["true_digit"]))
    mixed_clusters = {cid for cid, lbls in cl_labels.items() if len(lbls) > 1}

    by_split: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "blind_test": []}
    excluded_mixed_train = 0
    for r in pos_rows:
        sp = str(r.get("split") or "")
        if sp not in by_split:
            continue
        if sp == "train" and str(r["near_dup_cluster_id"]) in mixed_clusters:
            excluded_mixed_train += 1
            continue
        by_split[sp].append(r)

    meta = {
        "total_manifest_rows": len(raw_rows),
        "usable_image_rows": len(pos_rows),
        "mixed_label_clusters_detected": sorted(mixed_clusters),
        "excluded_mixed_train_rows": excluded_mixed_train,
        "split_counts": {sp: len(v) for sp, v in by_split.items()},
    }
    return by_split, meta


def _augment_train_bgr(bgr: np.ndarray, rng: random.Random, is_positive_digit: bool) -> np.ndarray:
    img = bgr.copy()
    # Swap B and R channels half the time for positive digits so model learns shape, not just Red/Blue dominance
    if is_positive_digit and rng.random() < 0.5:
        img = img[:, :, ::-1].copy()
    # Mild brightness/contrast jitter
    alpha = rng.uniform(0.80, 1.22)
    beta = rng.uniform(-16.0, 16.0)
    img = np.clip(img.astype(np.float32) * alpha + beta, 0.0, 255.0).astype(np.uint8)
    # Mild random border crop / jitter (up to 8%)
    h, w = img.shape[:2]
    if h >= 10 and w >= 10 and rng.random() < 0.7:
        dx = int(round(w * rng.uniform(0.0, 0.07)))
        dy = int(round(h * rng.uniform(0.0, 0.07)))
        x1 = rng.randint(0, dx) if dx > 0 else 0
        y1 = rng.randint(0, dy) if dy > 0 else 0
        x2 = w - (rng.randint(0, dx) if dx > 0 else 0)
        y2 = h - (rng.randint(0, dy) if dy > 0 else 0)
        if x2 > x1 + 4 and y2 > y1 + 4:
            img = img[y1:y2, x1:x2]
    return img


def _compute_metrics(y_true: Sequence[int], y_pred: Sequence[int], classes: Sequence[str]) -> Dict[str, Any]:
    k = len(classes)
    cm = [[0 for _ in range(k)] for _ in range(k)]
    for t, p in zip(y_true, y_pred):
        if 0 <= t < k and 0 <= p < k:
            cm[t][p] += 1
    total = len(y_true)
    correct = sum(cm[i][i] for i in range(k))
    acc = float(correct) / float(total) if total > 0 else None

    per_class: Dict[str, Any] = {}
    f1_vals: List[float] = []
    for i, cname in enumerate(classes):
        tp = cm[i][i]
        fp = sum(cm[r][i] for r in range(k) if r != i)
        fn = sum(cm[i][c] for c in range(k) if c != i)
        sup = sum(cm[i])
        prec = float(tp) / float(tp + fp) if (tp + fp) > 0 else 0.0
        rec = float(tp) / float(tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        if sup > 0:
            f1_vals.append(f1)
        per_class[cname] = {
            "support": sup,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        }
    macro_f1 = (sum(f1_vals) / len(f1_vals)) if f1_vals else 0.0
    rej_idx = classes.index("reject") if "reject" in classes else -1
    digit_false_reject = 0
    digit_total = 0
    bg_false_pos = 0
    bg_total = 0
    if rej_idx >= 0:
        for i in range(k):
            if i == rej_idx:
                bg_total = sum(cm[i])
                bg_false_pos = bg_total - cm[i][rej_idx]
            else:
                digit_total += sum(cm[i])
                digit_false_reject += cm[i][rej_idx]
    return {
        "total": total,
        "accuracy": round(acc, 4) if acc is not None else None,
        "macro_f1": round(macro_f1, 4),
        "per_class": per_class,
        "confusion_matrix": cm,
        "classes": list(classes),
        "digit_false_reject_rate": round(digit_false_reject / digit_total, 4) if digit_total > 0 else None,
        "reject_false_positive_rate": round(bg_false_pos / bg_total, 4) if bg_total > 0 else None,
    }


def _dedup_cluster_rep(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen = set()
    out = []
    for r in rows:
        cid = str(r.get("near_dup_cluster_id") or r.get("sample_id"))
        if cid not in seen:
            seen.add(cid)
            out.append(r)
    return out


def _ov_predict_batch(compiled_model, blobs: np.ndarray) -> np.ndarray:
    req = compiled_model.create_infer_request()
    logits_list = []
    for i in range(blobs.shape[0]):
        res = req.infer({0: blobs[i : i + 1]})
        logits_list.append(np.array(next(iter(res.values()))))
    return np.concatenate(logits_list, axis=0)


def _softmax(logits: np.ndarray) -> np.ndarray:
    x = logits - np.max(logits, axis=1, keepdims=True)
    ex = np.exp(x)
    return ex / np.sum(ex, axis=1, keepdims=True)


def _evaluate_ov_on_rows(
    compiled_model,
    rows: Sequence[Dict[str, Any]],
    input_size: int,
) -> Dict[str, Any]:
    if not rows:
        return {"total": 0}
    blobs = []
    y_true = []
    scales = []
    sides = []
    for r in rows:
        bgr = cv2.imread(r["armor_crop_path"])
        blobs.append(preprocess_roi_bgr_to_nchw(bgr, input_size=input_size))
        y_true.append(CLASS_TO_IDX[r["true_digit"]])
        scales.append(max(int(r.get("crop_w") or bgr.shape[1]), int(r.get("crop_h") or bgr.shape[0])))
        sides.append(str(r.get("camera_side") or ""))

    batch = np.concatenate(blobs, axis=0)
    logits = _ov_predict_batch(compiled_model, batch)
    probs = _softmax(logits)
    y_pred = np.argmax(probs, axis=1).tolist()

    overall = _compute_metrics(y_true, y_pred, SIM_DIGIT_CLASSES)
    by_scale: Dict[str, Any] = {}
    for bname, pred_fn in (
        ("lt_16px", lambda s: s < 16),
        ("16_to_24px", lambda s: 16 <= s < 24),
        ("ge_24px", lambda s: s >= 24),
    ):
        idxs = [i for i, sc in enumerate(scales) if pred_fn(sc)]
        if idxs:
            by_scale[bname] = _compute_metrics([y_true[i] for i in idxs], [y_pred[i] for i in idxs], SIM_DIGIT_CLASSES)

    by_side: Dict[str, Any] = {}
    for cam_s in ("B", "R"):
        idxs = [i for i, sd in enumerate(sides) if sd == cam_s]
        if idxs:
            by_side[cam_s] = _compute_metrics([y_true[i] for i in idxs], [y_pred[i] for i in idxs], SIM_DIGIT_CLASSES)

    return {"overall": overall, "by_scale": by_scale, "by_camera_side": by_side}


def _should_trigger_d1(
    raw_cls: str,
    raw_conf: float,
    top_k: Sequence[Dict[str, Any]],
    light_color: str,
    track_confirmed: bool,
    confirmed_label: str,
    *,
    top2_margin_trigger: float = 0.20,
) -> Tuple[bool, str]:
    if not track_confirmed:
        return True, "new_track_unconfirmed"
    dig = raw_cls[1:] if len(raw_cls) >= 2 else ""
    if dig in ("1", "7"):
        return True, "digit_1_7_ambiguity"
    runner_up = float(top_k[1].get("score", 0.0)) if len(top_k) >= 2 else 0.0
    if (raw_conf - runner_up) < top2_margin_trigger:
        return True, "low_top2_margin"
    lc = light_color.upper()
    rc = raw_cls[:1].upper()
    if lc in ("R", "B") and rc in ("R", "B") and lc != rc:
        return True, "color_model_conflict"
    if confirmed_label and raw_cls and raw_cls != confirmed_label:
        return True, "history_label_conflict"
    return False, ""


def _replay_offline_modes_on_blind_runs(
    compiled_fp16,
    dataset_root: Path,
    out_dir: Path,
    cpp_ablation_bin: Path,
    *,
    input_size: int = 64,
    min_conf: float = 0.65,
) -> Dict[str, Any]:
    """Run D0, bypass, D1, and D2 over blind_test diag frames and evaluate via C++ IdentityManager."""
    blind_runs = [("B", "ds_blue_test"), ("R", "ds_red_test")]
    req = compiled_fp16.create_infer_request()
    ablation_summary: Dict[str, Any] = {}

    for side, run_id in blind_runs:
        rdir = dataset_root / "runs" / run_id
        diag_path = rdir / "diag" / "diag_frames.jsonl"
        gt_path = rdir / "eval.gt.jsonl"
        labels_path = rdir / "labels.jsonl"
        if not (diag_path.is_file() and gt_path.is_file() and labels_path.is_file()):
            continue

        orig_rows = [json.loads(l) for l in diag_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        mode_results: Dict[str, Any] = {}

        for mode in ("D0", "bypass", "D1", "D2"):
            mod_rows = []
            trigger_cnt = 0
            override_cnt = 0
            suppress_cnt = 0
            bypass_cnt = 0
            infer_latencies_ms: List[float] = []

            for row in orig_rows:
                new_row = json.loads(json.dumps(row))
                for tr in new_row.get("tracks") or []:
                    armors = tr.get("armors") or []
                    if not armors:
                        continue
                    tconf = bool(tr.get("confirmed_before"))
                    clbl = str(tr.get("confirmed_before") or "")
                    kept_armors = []
                    for arm in armors:
                        raw_cls = str(arm.get("raw_class_name") or arm.get("resolved_label") or "")
                        raw_conf = float(arm.get("confidence", 0.0))
                        lc = str(arm.get("light_color") or "")
                        topk = arm.get("top_k") or []

                        if mode == "D0":
                            kept_armors.append(arm)
                            continue

                        if mode in ("bypass", "D2"):
                            trig, reason = True, "all_armors"
                        else:
                            trig, reason = _should_trigger_d1(raw_cls, raw_conf, topk, lc, tconf, clbl)

                        if not trig:
                            kept_armors.append(arm)
                            continue

                        trigger_cnt += 1
                        acrop = rdir / "diag" / str(arm.get("armor_crop_file") or "")
                        if not acrop.is_file():
                            kept_armors.append(arm)
                            continue
                        bgr = cv2.imread(str(acrop))
                        if bgr is None or bgr.size == 0:
                            kept_armors.append(arm)
                            continue
                        blob = preprocess_roi_bgr_to_nchw(bgr, input_size=input_size)
                        t0 = time.perf_counter()
                        logits = np.array(next(iter(req.infer({0: blob}).values())))
                        infer_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                        probs = _softmax(logits)[0]
                        pi = int(np.argmax(probs))
                        pred_dig = SIM_DIGIT_CLASSES[pi]
                        pred_conf = float(probs[pi])

                        arm["digit_verify_triggered"] = True
                        arm["digit_verify_reason"] = reason
                        arm["digit_verify_pred"] = pred_dig
                        arm["digit_verify_conf"] = round(pred_conf, 5)

                        if mode == "bypass":
                            arm["digit_verify_bypassed"] = True
                            arm["digit_verify_applied"] = False
                            bypass_cnt += 1
                            kept_armors.append(arm)
                            continue

                        # D1 / D2 override semantics matching C++ apply_digit_verifier_override
                        if pred_conf >= min_conf:
                            if pred_dig == "reject":
                                suppress_cnt += 1
                                continue
                            team = lc.upper() if lc.upper() in ("R", "B") else (raw_cls[:1].upper() if raw_cls[:1].upper() in ("R", "B") else "")
                            if team in ("R", "B") and pred_dig in ("1", "3", "4", "7"):
                                new_lbl = f"{team}{pred_dig}"
                                if new_lbl != str(arm.get("resolved_label") or ""):
                                    override_cnt += 1
                                arm["resolved_label"] = new_lbl
                                arm["confidence"] = max(raw_conf, pred_conf)
                                arm["digit_verify_applied"] = True
                        kept_armors.append(arm)
                    tr["armors"] = kept_armors
                mod_rows.append(new_row)

            # Assert bypass armor labels & confidences equal D0 100%
            if mode == "bypass":
                for r0, rb in zip(orig_rows, mod_rows):
                    t0s = r0.get("tracks") or []
                    tbs = rb.get("tracks") or []
                    assert len(t0s) == len(tbs)
                    for a0, ab in zip(t0s, tbs):
                        l0 = [(x.get("resolved_label"), x.get("confidence")) for x in (a0.get("armors") or [])]
                        lb = [(x.get("resolved_label"), x.get("confidence")) for x in (ab.get("armors") or [])]
                        assert l0 == lb, f"bypass mutated D0 labels on {run_id}"

            m_diag = out_dir / f"{run_id}_{mode}_diag.jsonl"
            m_json = out_dir / f"{run_id}_{mode}_ablation.json"
            m_md = out_dir / f"{run_id}_{mode}_ablation.md"
            m_diag.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in mod_rows) + "\n", encoding="utf-8")

            subprocess.run(
                [str(cpp_ablation_bin), "--replay-ablation", str(m_diag), str(gt_path), str(m_json), str(m_md), str(labels_path)],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            ab_rep = json.loads(m_json.read_text(encoding="utf-8"))
            real_seq = {item["variant"]: item for item in ab_rep["real_sequence"]}
            mode_results[mode] = {
                "verifier_stats": {
                    "triggers": trigger_cnt,
                    "overrides": override_cnt,
                    "suppressed_reject": suppress_cnt,
                    "bypassed": bypass_cnt,
                    "mean_infer_ms_per_roi": round(float(sum(infer_latencies_ms) / len(infer_latencies_ms)), 4)
                    if infer_latencies_ms
                    else 0.0,
                },
                "I0": real_seq["I0"],
                "I1+I2+I3a+I4": real_seq["I1+I2+I3a+I4"],
            }

        # Explicitly verify C++ IdentityManager output of bypass == D0 down to every metric
        assert mode_results["bypass"]["I0"]["true_identity_accuracy"] == mode_results["D0"]["I0"]["true_identity_accuracy"]
        assert mode_results["bypass"]["I1+I2+I3a+I4"]["true_identity_accuracy"] == mode_results["D0"]["I1+I2+I3a+I4"]["true_identity_accuracy"]
        assert mode_results["bypass"]["I1+I2+I3a+I4"]["coverage"] == mode_results["D0"]["I1+I2+I3a+I4"]["coverage"]
        ablation_summary[run_id] = mode_results

    return ablation_summary


def train_and_evaluate(
    dataset_root: Path,
    out_dir: Path,
    *,
    epochs: int = 30,
    input_size: int = 64,
    batch_size: int = 32,
    lr: float = 1e-3,
    seed: int = 42,
    cpp_ablation_bin: Optional[Path] = None,
) -> Dict[str, Any]:
    import onnx
    import openvino as ov
    import torch
    import torchvision.models as tv_models
    from torch.utils.data import DataLoader, TensorDataset

    gate_path = dataset_root / "quality_gate.json"
    if not gate_path.is_file():
        raise FileNotFoundError(f"Missing quality_gate.json in {dataset_root}")
    gate = json.loads(gate_path.read_text(encoding="utf-8"))
    if not gate.get("gate_passed"):
        raise RuntimeError(f"Refusing to train: dataset quality_gate failed: {gate.get('gate_failures')}")

    by_split, data_meta = _load_manifest_rows(dataset_root / "manifest.csv")
    out_dir.mkdir(parents=True, exist_ok=True)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    # Cluster-balanced sampling for train (cap at 3 rows per unique cluster so static frames do not dominate)
    rng = random.Random(seed)
    by_cl: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in by_split["train"]:
        by_cl[str(r["near_dup_cluster_id"])].append(r)

    train_balanced_rows: List[Dict[str, Any]] = []
    for cid in sorted(by_cl.keys()):
        items = list(by_cl[cid])
        rng.shuffle(items)
        train_balanced_rows.extend(items[:3])

    cls_counts = Counter(r["true_digit"] for r in train_balanced_rows)
    max_c = max(cls_counts.values())
    cls_weights = torch.tensor(
        [math.sqrt(float(max_c) / float(max(1, cls_counts.get(c, 1)))) for c in SIM_DIGIT_CLASSES],
        dtype=torch.float32,
    )

    val_imgs = [cv2.imread(r["armor_crop_path"]) for r in by_split["val"]]
    val_x = np.concatenate([preprocess_roi_bgr_to_nchw(im, input_size=input_size) for im in val_imgs], axis=0)
    val_y = np.array([CLASS_TO_IDX[r["true_digit"]] for r in by_split["val"]], dtype=np.int64)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = tv_models.mobilenet_v2(weights=None)
    model.classifier[1] = torch.nn.Linear(model.classifier[1].in_features, len(SIM_DIGIT_CLASSES))
    model = model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = torch.nn.CrossEntropyLoss(weight=cls_weights.to(device))

    best_score = -1.0
    best_state = None
    best_epoch = 0

    for ep in range(1, epochs + 1):
        model.train()
        ep_rows = list(train_balanced_rows)
        rng.shuffle(ep_rows)
        xs = []
        ys = []
        for r in ep_rows:
            bgr = cv2.imread(r["armor_crop_path"])
            aug = _augment_train_bgr(bgr, rng, r["true_digit"] != "reject")
            xs.append(preprocess_roi_bgr_to_nchw(aug, input_size=input_size))
            ys.append(CLASS_TO_IDX[r["true_digit"]])
        tx = torch.from_numpy(np.concatenate(xs, axis=0))
        ty = torch.from_numpy(np.array(ys, dtype=np.int64))
        loader = DataLoader(TensorDataset(tx, ty), batch_size=batch_size, shuffle=True)

        total_loss = 0.0
        for bx, by in loader:
            bx = bx.to(device)
            by = by.to(device)
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * bx.size(0)
        scheduler.step()

        model.eval()
        with torch.no_grad():
            vx = torch.from_numpy(val_x).to(device)
            vlogits = model(vx).cpu().numpy()
            vpred = np.argmax(vlogits, axis=1).tolist()
        vmet = _compute_metrics(val_y.tolist(), vpred, SIM_DIGIT_CLASSES)
        # Prefer cluster-balanced F1 on positive digits + overall macro F1
        if vmet["macro_f1"] >= best_score:
            best_score = vmet["macro_f1"]
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model = model.cpu()
    model.load_state_dict(best_state)
    model.eval()

    onnx_path = out_dir / "mobilenetv2_sim_5cls.onnx"
    dummy = torch.randn(1, 3, input_size, input_size, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=13,
    )
    onnx.checker.check_model(onnx.load(str(onnx_path)))

    ov_model = ov.convert_model(str(onnx_path))
    fp32_xml = out_dir / "mobilenetv2_sim_fp32.xml"
    fp16_xml = out_dir / "mobilenetv2_sim_fp16.xml"
    ov.save_model(ov_model, str(fp32_xml), compress_to_fp16=False)
    ov.save_model(ov_model, str(fp16_xml), compress_to_fp16=True)

    core = ov.Core()
    comp_fp32 = core.compile_model(str(fp32_xml), "CPU")
    comp_fp16 = core.compile_model(str(fp16_xml), "CPU")

    # Verify numerical consistency between PyTorch and OpenVINO FP32/FP16 on val sample
    with torch.no_grad():
        pt_vlogits = model(torch.from_numpy(val_x[:8])).numpy()
    ov_v32 = _ov_predict_batch(comp_fp32, val_x[:8])
    ov_v16 = _ov_predict_batch(comp_fp16, val_x[:8])
    fp32_max_diff = float(np.max(np.abs(pt_vlogits - ov_v32)))
    fp16_max_diff = float(np.max(np.abs(pt_vlogits - ov_v16)))

    # Benchmark CPU latency (b=1 and b=4)
    def bench_lat(comp, bs: int, iters: int = 100) -> float:
        req = comp.create_infer_request()
        b = np.repeat(val_x[:1], bs, axis=0)
        for _ in range(10):
            req.infer({0: b})
        t0 = time.perf_counter()
        for _ in range(iters):
            req.infer({0: b})
        return ((time.perf_counter() - t0) * 1000.0) / float(iters)

    latency = {
        "fp32_b1_ms": round(bench_lat(comp_fp32, 1), 4),
        "fp32_b4_total_ms": round(bench_lat(comp_fp32, 4), 4),
        "fp16_b1_ms": round(bench_lat(comp_fp16, 1), 4),
        "fp16_b4_total_ms": round(bench_lat(comp_fp16, 4), 4),
    }

    blind_full = by_split["blind_test"]
    blind_dedup = _dedup_cluster_rep(blind_full)
    val_dedup = _dedup_cluster_rep(by_split["val"])

    eval_report = {
        "val_full_fp32": _evaluate_ov_on_rows(comp_fp32, by_split["val"], input_size),
        "val_dedup_clusters_fp32": _evaluate_ov_on_rows(comp_fp32, val_dedup, input_size),
        "blind_test_full_fp32": _evaluate_ov_on_rows(comp_fp32, blind_full, input_size),
        "blind_test_full_fp16": _evaluate_ov_on_rows(comp_fp16, blind_full, input_size),
        "blind_test_dedup_clusters_fp16": _evaluate_ov_on_rows(comp_fp16, blind_dedup, input_size),
    }

    offline_ablation = None
    if cpp_ablation_bin is not None and cpp_ablation_bin.is_file():
        offline_ablation = _replay_offline_modes_on_blind_runs(
            comp_fp16, dataset_root, out_dir, cpp_ablation_bin, input_size=input_size, min_conf=0.65
        )

    report = {
        "schema": "uprising.radar.sim_digit_classifier_eval.v1",
        "domain_scope": "sim_only_gazebo_not_real_match_validated",
        "classes": SIM_DIGIT_CLASSES,
        "device_trained": str(device),
        "epochs": epochs,
        "best_epoch": best_epoch,
        "best_val_macro_f1": round(best_score, 4),
        "data_meta": data_meta,
        "train_cluster_balanced_rows": len(train_balanced_rows),
        "train_class_counts": dict(cls_counts),
        "onnx_vs_ov_max_abs_diff": {"fp32": round(fp32_max_diff, 6), "fp16": round(fp16_max_diff, 6)},
        "latency_cpu": latency,
        "classification_eval": eval_report,
        "offline_blind_patrol_ablation": offline_ablation,
        "model_artifacts": {
            "onnx": str(onnx_path),
            "fp32_xml": str(fp32_xml),
            "fp16_xml": str(fp16_xml),
        },
    }
    (out_dir / "sim_digit_eval_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Train & evaluate sim-only 5-class MobileNetV2 digit verifier")
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--cpp-ablation-bin", type=Path, default=REPO_ROOT / "cpp" / "build" / "test_e1b_identity_cpp")
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args(argv)

    rep = train_and_evaluate(
        args.dataset_dir,
        args.out_dir,
        epochs=args.epochs,
        cpp_ablation_bin=args.cpp_ablation_bin,
    )
    print(json.dumps({
        "domain_scope": rep["domain_scope"],
        "best_epoch": rep["best_epoch"],
        "best_val_macro_f1": rep["best_val_macro_f1"],
        "latency_cpu": rep["latency_cpu"],
        "blind_full_fp16_overall": rep["classification_eval"]["blind_test_full_fp16"]["overall"],
        "blind_dedup_fp16_overall": rep["classification_eval"]["blind_test_dedup_clusters_fp16"]["overall"],
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
