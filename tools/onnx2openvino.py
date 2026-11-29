#!/usr/bin/env python3
"""Convert car/armor models to OpenVINO IR models for Intel NUC CPU/iGPU inference."""

from __future__ import annotations

import argparse
import inspect
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import openvino as ov
import torch
import yaml

from models.experimental import attempt_load
from models.yolo import Detect


def _load_yaml_metadata(yaml_path: Path) -> dict:
    with yaml_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    names = data["names"]
    if isinstance(names, (list, tuple)):
        names = dict(enumerate(names))
    return {"stride": 32, "names": names}


def _save_metadata_yaml(path: Path, metadata: dict) -> None:
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(metadata, handle, sort_keys=False, allow_unicode=True)


def convert_onnx_to_openvino(
    onnx_path: Path,
    output_dir: Path,
    metadata: dict,
    *,
    fp16: bool = True,
) -> Path:
    """Convert an ONNX model to OpenVINO IR (.xml/.bin) and save metadata YAML."""
    if not onnx_path.is_file():
        raise FileNotFoundError(f"未找到 ONNX 模型: {onnx_path}")
    output_dir.mkdir(parents=True, exist_ok=True)
    xml_path = output_dir / f"{onnx_path.stem}.xml"
    ov_model = ov.convert_model(str(onnx_path))
    ov.save_model(ov_model, str(xml_path), compress_to_fp16=fp16)
    _save_metadata_yaml(xml_path.with_suffix(".yaml"), metadata)
    print(f"OpenVINO IR 已生成: {output_dir} (fp16={fp16})")
    return xml_path


def build_dynamic_armor_openvino(
    weights_path: Path,
    output_dir: Path,
    metadata_yaml: Path,
    *,
    fp16: bool = True,
    img_size: int = 320,
) -> Path:
    """Export armor.pt to a dynamic-batch (batch x 3 x 320 x 320) OpenVINO IR model."""
    if not weights_path.is_file():
        raise FileNotFoundError(f"未找到 PyTorch 权重: {weights_path}")

    model = attempt_load(str(weights_path), device=torch.device("cpu"), inplace=True, fuse=True)
    for module in model.modules():
        if isinstance(module, Detect):
            module.inplace = False
            module.dynamic = True
            module.export = True

    dummy_input = torch.zeros(1, 3, img_size, img_size, dtype=torch.float32)
    for _ in range(2):
        _ = model(dummy_input)

    metadata = {
        "stride": int(max(model.stride)),
        "names": model.names if hasattr(model, "names") else _load_yaml_metadata(metadata_yaml)["names"],
    }

    with tempfile.TemporaryDirectory(prefix="armor-ov-batch-") as tmp_dir:
        tmp_onnx = Path(tmp_dir) / "armor_batch.onnx"
        export_kwargs = {
            "verbose": False,
            "opset_version": 12,
            "do_constant_folding": True,
            "input_names": ["images"],
            "output_names": ["output0"],
            "dynamic_axes": {
                "images": {0: "batch"},
                "output0": {0: "batch"},
            },
        }
        if "dynamo" in inspect.signature(torch.onnx.export).parameters:
            export_kwargs["dynamo"] = False

        torch.onnx.export(model.cpu(), dummy_input, str(tmp_onnx), **export_kwargs)
        return convert_onnx_to_openvino(tmp_onnx, output_dir, metadata, fp16=fp16)


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert radar detection models to OpenVINO IR.")
    parser.add_argument("--fp32", action="store_true", help="Save weights as FP32 instead of FP16.")
    parser.add_argument("--skip-batch", action="store_true", help="Skip dynamic-batch armor IR export.")
    args = parser.parse_args()

    fp16 = not args.fp32
    convert_onnx_to_openvino(
        PROJECT_ROOT / "models/car.onnx",
        PROJECT_ROOT / "models/car_openvino_model",
        _load_yaml_metadata(PROJECT_ROOT / "configs/car.yaml"),
        fp16=fp16,
    )
    convert_onnx_to_openvino(
        PROJECT_ROOT / "models/armor.onnx",
        PROJECT_ROOT / "models/armor_openvino_model",
        _load_yaml_metadata(PROJECT_ROOT / "configs/armor.yaml"),
        fp16=fp16,
    )
    if not args.skip_batch:
        build_dynamic_armor_openvino(
            PROJECT_ROOT / "models/armor.pt",
            PROJECT_ROOT / "models/armor_batch_openvino_model",
            PROJECT_ROOT / "configs/armor.yaml",
            fp16=fp16,
            img_size=320,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
