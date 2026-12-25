#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
OUT_DIR="$REPO_ROOT/.runtime/dist"
BIN_PATH="$REPO_ROOT/cpp/build/radar_vision_cpp"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --out-dir)
      OUT_DIR="${2:-}"
      shift 2
      ;;
    --bin)
      BIN_PATH="${2:-}"
      shift 2
      ;;
    -h|--help)
      echo "Usage: bash scripts/package_v1.sh [--out-dir DIR] [--bin PATH]"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 1
      ;;
  esac
done

if [[ ! -x "$BIN_PATH" ]]; then
  echo "ERROR: executable not found: $BIN_PATH (run bash scripts/build_v1.sh first)" >&2
  exit 1
fi

mkdir -p "$OUT_DIR"
STAMP=$(date +%Y%m%d_%H%M%S)
PKG_NAME="rm27_radar_v1_${STAMP}"
STAGE="$OUT_DIR/$PKG_NAME"
rm -rf "$STAGE"
mkdir -p "$STAGE/cpp/build" "$STAGE/configs" "$STAGE/python" "$STAGE/scripts" "$STAGE/tools" "$STAGE/docs" "$STAGE/assets/maps" "$STAGE/assets/calibration" "$STAGE/assets/test_images" "$STAGE/models"

cp -a "$BIN_PATH" "$STAGE/cpp/build/radar_vision_cpp"

# Shared runtime configs (never pack .runtime caches or secrets)
for f in config.yaml configs/offline_video_template.yaml configs/shared_monocular_manifest.json configs/car.yaml configs/armor.yaml; do
  if [[ -f "$REPO_ROOT/$f" ]]; then
    mkdir -p "$STAGE/$(dirname "$f")"
    cp -a "$REPO_ROOT/$f" "$STAGE/$f"
  fi
done
for opt_cfg in configs/competition.yaml configs/demo.yaml configs/sim.yaml; do
  if [[ -f "$REPO_ROOT/$opt_cfg" ]]; then
    cp -a "$REPO_ROOT/$opt_cfg" "$STAGE/$opt_cfg"
  fi
done

# Python runtime & scripts (exclude __pycache__)
rsync -a --exclude='__pycache__' --exclude='*.pyc' "$REPO_ROOT/python/" "$STAGE/python/" 2>/dev/null || {
  cp -a "$REPO_ROOT/python/." "$STAGE/python/"
  find "$STAGE/python" -name '__pycache__' -exec rm -rf {} +
}
for sf in start_launcher.sh build_v1.sh package_v1.sh; do
  if [[ -f "$REPO_ROOT/scripts/$sf" ]]; then
    cp -a "$REPO_ROOT/scripts/$sf" "$STAGE/scripts/$sf"
  fi
done
for tf in compare_replay_outputs.py dual_branch_sync_check.py nuc_benchmark.py offline_acceptance.py; do
  if [[ -f "$REPO_ROOT/tools/$tf" ]]; then
    cp -a "$REPO_ROOT/tools/$tf" "$STAGE/tools/$tf"
  fi
done

# Docs & key images
cp -a "$REPO_ROOT/README.offline.md" "$STAGE/README.md"
cp -a "$REPO_ROOT/LICENSE" "$REPO_ROOT/requirements-nuc.txt" "$STAGE/"
for df in docs/SETUP.md docs/OPENVINO_SCHEDULING_REPORT.md docs/ACKNOWLEDGMENTS.md docs/V1_OPERATOR_MANUAL.md docs/NUC_225H_OPERATOR_CARD.md docs/RM27_V1_DELIVERY_REPORT.md docs/MONOCULAR_OPERATOR_SOP.md; do
  if [[ -f "$REPO_ROOT/$df" ]]; then
    mkdir -p "$STAGE/$(dirname "$df")"
    cp -a "$REPO_ROOT/$df" "$STAGE/$df"
  fi
done
if [[ -d "$REPO_ROOT/docs/images" ]]; then
  mkdir -p "$STAGE/docs/images"
  for img in v1_console_view.png v1_video_session_view.jpg ultra2025_operator_view.jpg; do
    if [[ -f "$REPO_ROOT/docs/images/$img" ]]; then
      cp -a "$REPO_ROOT/docs/images/$img" "$STAGE/docs/images/$img"
    fi
  done
fi

# Minimal maps, calibration, test image, and OpenVINO IR models (exclude raw videos & CAD)
if [[ -d "$REPO_ROOT/assets/maps/2027" ]]; then
  cp -a "$REPO_ROOT/assets/maps/2027" "$STAGE/assets/maps/"
fi
if [[ -d "$REPO_ROOT/assets/calibration" ]]; then
  cp -a "$REPO_ROOT/assets/calibration/." "$STAGE/assets/calibration/"
fi
if [[ -f "$REPO_ROOT/assets/test_images/test_image.jpg" ]]; then
  cp -a "$REPO_ROOT/assets/test_images/test_image.jpg" "$STAGE/assets/test_images/"
fi
for md in car_openvino_model armor_batch_openvino_model; do
  if [[ -d "$REPO_ROOT/models/$md" ]]; then
    cp -a "$REPO_ROOT/models/$md" "$STAGE/models/"
  fi
done

# Generate MANIFEST.json with SHA-256 and ensure zero hardcoded home paths in configs/docs
python3 - "$STAGE" "$OUT_DIR/${PKG_NAME}.tar.gz" <<'PY'
import hashlib, json, subprocess, sys, tarfile
from pathlib import Path

stage = Path(sys.argv[1])
tar_path = Path(sys.argv[2])
files = []
leaks = []
needle = "/ho" + "me/"
for p in sorted(stage.rglob("*")):
    if not p.is_file():
        continue
    rel = p.relative_to(stage).as_posix()
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    files.append({"path": rel, "size": p.stat().st_size, "sha256": h})
    if p.suffix in (".yaml", ".yml", ".json", ".md", ".sh", ".py"):
        txt = p.read_text(encoding="utf-8", errors="ignore")
        if needle in txt and rel != "MANIFEST.json":
            leaks.append(rel)

git_sha = "unknown"
try:
    git_sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
except Exception:
    pass

manifest = {
    "schema": "rm27.package_manifest.v1",
    "package_name": stage.name,
    "git_sha": git_sha,
    "file_count": len(files),
    "home_path_leaks": leaks,
    "files": files,
}
(stage / "MANIFEST.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

with tarfile.open(tar_path, "w:gz") as tf:
    tf.add(stage, arcname=stage.name)

print(f"[package_v1] Wrote {tar_path} ({len(files)} files, home_path_leaks={leaks})")
if leaks:
    raise SystemExit(2)
PY
