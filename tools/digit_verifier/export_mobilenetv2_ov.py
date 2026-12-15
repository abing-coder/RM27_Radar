#!/usr/bin/env python3
"""Export RMUC 2027 6-class MobileNetV2 to ONNX + OpenVINO FP16/FP32 IR and benchmark latency.

Explicitly constructs an untrained architecture benchmark (``pretrained=False``,
tagged ``untrained_benchmark_only``) for C++/OpenVINO pipeline verification and
NUC latency measurement; does NOT invent or claim trained digit accuracy without
labeled RMUC 2027 real+sim training datasets.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np


RM27_DIGIT_CLASSES: List[str] = ["1", "2", "3", "4", "7", "reject"]
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess_roi_bgr_to_nchw(roi_bgr: np.ndarray, input_size: int = 64) -> np.ndarray:
    """Match C++ ``preprocess_digit_roi_to_nchw`` & HKUST ``NormalTransform``:
    square zero-pad -> resize -> BGR->RGB -> [0,1] -> ImageNet normalize -> (1,3,S,S) NCHW float32.
    """
    if roi_bgr is None or roi_bgr.size == 0:
        raise ValueError("Empty ROI image")
    h, w = roi_bgr.shape[:2]
    side = max(w, h)
    pad_w = side - w
    pad_h = side - h
    left = pad_w // 2
    right = pad_w - left
    top = pad_h // 2
    bottom = pad_h - top
    square = cv2.copyMakeBorder(
        roi_bgr, top, bottom, left, right, borderType=cv2.BORDER_CONSTANT, value=(0, 0, 0)
    )
    resized = cv2.resize(square, (input_size, input_size), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    normed = (rgb - IMAGENET_MEAN) / IMAGENET_STD
    chw = np.transpose(normed, (2, 0, 1))
    return np.ascontiguousarray(chw[None, ...], dtype=np.float32)


def build_mobilenetv2_digit_model(num_classes: int = 6):
    """Build MobileNetV2 classifier with ``weights=None`` (untrained benchmark only)."""
    import torch
    import torchvision.models as tv_models

    model = tv_models.mobilenet_v2(weights=None)
    model.classifier[1] = torch.nn.Linear(model.classifier[1].in_features, num_classes)
    model.eval()
    return model


def _benchmark_ov_compiled(compiled_model, sample_batch: np.ndarray, warmup: int = 10, iters: int = 100) -> Tuple[float, np.ndarray]:
    req = compiled_model.create_infer_request()
    last_out = None
    for _ in range(warmup):
        res = req.infer({0: sample_batch})
        last_out = np.array(next(iter(res.values())))
    t0 = time.perf_counter()
    for _ in range(iters):
        res = req.infer({0: sample_batch})
        last_out = np.array(next(iter(res.values())))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return elapsed_ms / float(iters), last_out


def export_and_benchmark(
    out_dir: Path,
    *,
    input_size: int = 64,
    device: str = "CPU",
    sample_image: Optional[Path] = None,
    iters: int = 100,
) -> Dict[str, Any]:
    import onnx
    import openvino as ov
    import torch

    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    model = build_mobilenetv2_digit_model(num_classes=len(RM27_DIGIT_CLASSES))
    dummy = torch.randn(1, 3, input_size, input_size, dtype=torch.float32)

    onnx_path = out_dir / "mobilenetv2_rm27_6cls_untrained.onnx"
    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=13,
    )
    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)

    ov_model = ov.convert_model(str(onnx_path))
    fp32_xml = out_dir / "mobilenetv2_rm27_fp32.xml"
    fp16_xml = out_dir / "mobilenetv2_rm27_fp16.xml"
    ov.save_model(ov_model, str(fp32_xml), compress_to_fp16=False)
    ov.save_model(ov_model, str(fp16_xml), compress_to_fp16=True)

    if sample_image is not None and sample_image.is_file():
        bgr = cv2.imread(str(sample_image))
    else:
        bgr = np.full((32, 48, 3), 24, dtype=np.uint8)
    nchw1 = preprocess_roi_bgr_to_nchw(bgr, input_size=input_size)
    nchw4 = np.repeat(nchw1, 4, axis=0)

    core = ov.Core()
    avail_devices = list(core.available_devices)
    target_dev = device if device in avail_devices else "CPU"

    variants: Dict[str, Any] = {}
    for tag, xml_path in (("fp32", fp32_xml), ("fp16", fp16_xml)):
        bin_path = xml_path.with_suffix(".bin")
        comp1 = core.compile_model(str(xml_path), target_dev)
        b1_ms, b1_out = _benchmark_ov_compiled(comp1, nchw1, warmup=10, iters=iters)
        comp4 = core.compile_model(str(xml_path), target_dev)
        b4_ms, b4_out = _benchmark_ov_compiled(comp4, nchw4, warmup=10, iters=iters)
        if b1_out.shape != (1, len(RM27_DIGIT_CLASSES)):
            raise AssertionError(f"Unexpected batch=1 shape: {b1_out.shape}")
        if b4_out.shape != (4, len(RM27_DIGIT_CLASSES)):
            raise AssertionError(f"Unexpected batch=4 shape: {b4_out.shape}")
        variants[tag] = {
            "xml_path": str(xml_path),
            "xml_bytes": xml_path.stat().st_size,
            "bin_bytes": bin_path.stat().st_size if bin_path.is_file() else 0,
            "batch1_mean_ms": round(b1_ms, 4),
            "batch4_total_ms": round(b4_ms, 4),
            "batch4_per_roi_ms": round(b4_ms / 4.0, 4),
            "output_shape_b1": list(b1_out.shape),
            "output_shape_b4": list(b4_out.shape),
        }

    meta = {
        "schema": "uprising.radar.e3_mobilenetv2_benchmark.v1",
        "weight_status": "untrained_benchmark_only",
        "training_data_status": "missing_labeled_rm27_dataset_accuracy_not_evaluated",
        "source_reference": "HKUST ENTERPRIZE RM2025-Radar-Algorithm MobileNetV2 (MIT License), adapted to 6 RMUC 2027 classes",
        "classes": RM27_DIGIT_CLASSES,
        "input_shape": [1, 3, input_size, input_size],
        "normalization": {"mean": IMAGENET_MEAN.tolist(), "std": IMAGENET_STD.tolist()},
        "available_devices": avail_devices,
        "tested_device": target_dev,
        "onnx_path": str(onnx_path),
        "onnx_bytes": onnx_path.stat().st_size,
        "variants": variants,
    }
    meta_path = out_dir / "mobilenetv2_rm27_benchmark.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return meta


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Export and benchmark RM27 6-class MobileNetV2 OpenVINO IR")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/home/abing/.gemini/antigravity/brain/e5bdb089-7557-4fba-a15c-fe723cc02851/scratch/stage_e3_logs/ov_benchmark"),
    )
    parser.add_argument("--input-size", type=int, default=64)
    parser.add_argument("--device", default="CPU")
    parser.add_argument("--sample-image", type=Path, default=None)
    parser.add_argument("--iters", type=int, default=100)
    args = parser.parse_args(argv)
    meta = export_and_benchmark(
        args.out_dir,
        input_size=args.input_size,
        device=args.device,
        sample_image=args.sample_image,
        iters=args.iters,
    )
    print(json.dumps(meta, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
