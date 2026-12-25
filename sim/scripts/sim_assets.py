#!/usr/bin/env python3
"""Shared high-fidelity Gazebo asset & detector validation (sim/gazebo only).

Used by both scripts/sim_radar.sh (CLI) and python/launcher.py (Qt console)
so both entry points enforce identical cache, mesh, and model checks.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

DEFAULT_CACHE_DIR = Path.home() / ".cache" / "rm27-radar-assets"
REQUIRED_SHARED_BUCKETS = ("dark", "rubber", "carbon", "aluminum", "shell")
EXPECTED_MODEL_SPECS: Tuple[Tuple[str, List[str]], ...] = (
    ("car", ["car"]),
    ("armor", [side + role for side in "BR" for role in "123457"]),
)
PREP_HINT = (
    "请按 sim/README.md 准备高真实度仿真资产："
    "运行 sim/scripts/convert_shared_robot.py 生成 shared_2026 CAD 网格，"
    "并运行 sim/scripts/collect_neural.py 与 sim/scripts/train_neural.py 生成仿真 OpenVINO 权重。"
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resolve_asset_paths(
    asset_cache_dir: Optional[Path | str] = None,
    neural_dir: Optional[Path | str] = None,
) -> Tuple[Path, Path]:
    if asset_cache_dir is not None and str(asset_cache_dir).strip():
        cache = Path(asset_cache_dir).expanduser()
    elif os.environ.get("RM27_ASSET_CACHE_DIR", "").strip():
        cache = Path(os.environ["RM27_ASSET_CACHE_DIR"]).expanduser()
    else:
        cache = DEFAULT_CACHE_DIR
    if neural_dir is not None and str(neural_dir).strip():
        models = Path(neural_dir).expanduser()
    else:
        models = cache / "neural_v1" / "models"
    return cache.resolve(), models.resolve()


def check_high_fidelity_assets(
    asset_cache_dir: Optional[Path | str] = None,
    neural_dir: Optional[Path | str] = None,
) -> Dict[str, Any]:
    cache, models = resolve_asset_paths(asset_cache_dir, neural_dir)
    missing: List[str] = []
    errors: List[str] = []

    shared_dir = cache / "shared_2026"
    shared_manifest = shared_dir / "manifest.json"
    if not shared_manifest.is_file():
        missing.append(str(shared_manifest))
    else:
        try:
            data = json.loads(shared_manifest.read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append(f"Invalid JSON in {shared_manifest}: {exc}")
            data = {}
        meshes = (data.get("roles") or {}).get("shared", {}).get("meshes") or {}
        if data.get("schema") != "shared_2026.v1" or set(meshes) != set(REQUIRED_SHARED_BUCKETS):
            errors.append(f"Incomplete shared_2026 manifest: {shared_manifest}")
        else:
            for bucket in REQUIRED_SHARED_BUCKETS:
                mesh_path = shared_dir / f"{bucket}.stl"
                entry = meshes.get(bucket) or {}
                if not mesh_path.is_file():
                    missing.append(str(mesh_path))
                elif entry.get("lod0_stl") != mesh_path.name or _sha256(mesh_path) != entry.get("sha256"):
                    errors.append(f"Shared robot mesh mismatch: {mesh_path}")

    neural_manifest = models / "manifest.json"
    if not neural_manifest.is_file():
        missing.append(str(neural_manifest))
    else:
        try:
            manifest = json.loads(neural_manifest.read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append(f"Invalid JSON in {neural_manifest}: {exc}")
            manifest = {}
        if manifest.get("car_hw") != [480, 768] or manifest.get("roi") != 160:
            errors.append(f"Unexpected model input dimensions in {neural_manifest}")
        hashes = manifest.get("hashes") or {}
        for name, expected_names in EXPECTED_MODEL_SPECS:
            for ext in ("xml", "bin", "yaml"):
                fpath = models / f"{name}.{ext}"
                if not fpath.is_file():
                    missing.append(str(fpath))
                    continue
                if hashes and hashes.get(fpath.name) != _sha256(fpath):
                    errors.append(f"Model checksum mismatch: {fpath}")
                elif not hashes:
                    errors.append(f"Missing hash entry for {fpath.name} in {neural_manifest}")
            yaml_path = models / f"{name}.yaml"
            if yaml_path.is_file():
                try:
                    loaded = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
                    if loaded.get("names") != expected_names:
                        errors.append(f"Unexpected class order in {yaml_path}")
                except Exception as exc:
                    errors.append(f"Invalid YAML in {yaml_path}: {exc}")

    return {
        "ok": not missing and not errors,
        "asset_cache_dir": str(cache),
        "neural_dir": str(models),
        "missing": missing,
        "errors": errors,
        "hint": PREP_HINT,
    }


def format_asset_failure(report: Dict[str, Any]) -> str:
    lines = ["缺少或损坏高真实度仿真资产，已拒绝启动（不再回退基础车模或旧标定）："]
    for item in report.get("missing") or []:
        lines.append(f"  - 缺失: {item}")
    for item in report.get("errors") or []:
        lines.append(f"  - 异常: {item}")
    lines.append(str(report.get("hint") or PREP_HINT))
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="Validate high-fidelity Gazebo CAD & OpenVINO model assets")
    ap.add_argument("--asset-cache-dir", default=None, help="External CAD cache dir (default: RM27_ASSET_CACHE_DIR or ~/.cache/rm27-radar-assets)")
    ap.add_argument("--neural-dir", default=None, help="Simulation OpenVINO model dir (default: <cache>/neural_v1/models)")
    ap.add_argument("--json", action="store_true", help="Print JSON report")
    args = ap.parse_args()
    rep = check_high_fidelity_assets(args.asset_cache_dir, args.neural_dir)
    if args.json:
        print(json.dumps(rep, indent=2, ensure_ascii=False))
    elif not rep["ok"]:
        import sys
        print(format_asset_failure(rep), file=sys.stderr)
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
