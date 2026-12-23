#!/usr/bin/env bash
# Clean repo-relative Gazebo simulation matrix runner (sim/gazebo only).
# Usage: run_sim_matrix.sh --out-dir DIR --jobs-file JOBS.tsv
# Each TSV row:
#   name side mode loc cam robot scene frames dom port keep_jpg overlay_yaml
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT_DIR=""
JOBS_FILE=""
PARALLEL=1
export RM27_GZ_CLOCK_RATE="${RM27_GZ_CLOCK_RATE:-100.0}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --jobs-file) JOBS_FILE="$2"; shift 2 ;;
    --parallel) PARALLEL="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

if [[ -z "$OUT_DIR" || -z "$JOBS_FILE" || ! -f "$JOBS_FILE" ]]; then
  echo "Usage: $0 --out-dir DIR --jobs-file JOBS.tsv [--parallel 1|2]" >&2
  exit 2
fi
mkdir -p "$OUT_DIR"

run_one() {
  local name="$1" side="$2" mode="$3" loc="$4" cam="$5" robot="$6"
  local scene="$7" frames="$8" dom="$9" port="${10}" keep_jpg="${11}" overlay="${12}"
  local dir="$OUT_DIR/$name"
  if [[ -f "$dir/DONE_OK" ]]; then
    echo "[SKIP] $name"
    return 0
  fi
  rm -rf "$dir"
  mkdir -p "$dir/run" "$dir/diag"

  local args=(
    --headless
    --no-compare-map
    --side "$side"
    --gt-rate "$([[ "$mode" == freeze ]] && echo 20 || echo 40)"
    --frames "$frames"
    --run-id "rm27_${name}"
    --run-dir "$dir/run"
    --eval-jsonl "$dir/eval.jsonl"
    --sim-diag-dir "$dir/diag"
    --ros-domain-id "$dom"
    --gazebo-port "$port"
  )
  if [[ "$mode" == freeze ]]; then
    args+=(--freeze)
  fi
  if [[ -f "$scene" ]]; then
    args+=(--scene-file "$scene")
  else
    args+=(--scene "$scene")
  fi
  if [[ "$loc" == "repo_default" ]]; then
    args+=(--robot-profile "$robot" --camera-profile "$cam")
  else
    args+=(--shared-neural --sim-localization "$loc" --camera-profile "$cam")
  fi
  if [[ "$keep_jpg" != "1" ]]; then
    args+=(--sim-diag-no-jpg)
  fi
  if [[ "$overlay" != "-" && -n "$overlay" ]]; then
    args+=(--identity-overlay-yaml "$overlay")
  fi

  local t0 t1 rc=0
  t0=$(date +%s)
  echo "[START] $name side=$side mode=$mode loc=$loc cam=$cam robot=$robot scene=$scene frames=$frames dom=$dom port=$port"
  if ! /usr/bin/time -f "RSS_KB=%M USER_S=%U SYS_S=%S WALL_S=%e" -o "$dir/proc_stats.txt" \
       "$REPO_ROOT/scripts/sim_radar.sh" "${args[@]}" > "$OUT_DIR/${name}.log" 2>&1; then
    echo "[FAIL] $name (see $OUT_DIR/${name}.log)"
    return 1
  fi
  t1=$(date +%s)
  if [[ "$keep_jpg" != "1" ]]; then
    rm -f "$dir/diag"/frame_*.jpg
  fi

  python3 - "$name" "$mode" "$cam" "$OUT_DIR/${name}.log" "$dir/eval.jsonl" "$dir/eval.drops.jsonl" "$dir/run/sim.yaml" "$dir/meta.json" "$((t1 - t0))" <<'PY'
import hashlib, json, re, sys
from pathlib import Path
name, mode, want_cam, logp, ev, dr, syaml, meta_p, wall = sys.argv[1:]
log_txt = Path(logp).read_text(encoding="utf-8", errors="ignore")
m = re.search(r"Generated scene='[^']+' camera='([^']+)'", log_txt)
if not m or m.group(1) != want_cam:
    raise SystemExit(f"{name}: camera mismatch got {m.group(1) if m else None!r} != want {want_cam!r}")
rows = [json.loads(l) for l in Path(ev).read_text(encoding="utf-8").splitlines() if l.strip()]
drops = Path(dr).stat().st_size if Path(dr).exists() else -1
ts = [int(r["image_stamp_ns"]) for r in rows if r.get("image_stamp_ns") is not None]
span = (max(ts) - min(ts)) / 1e9 if len(ts) >= 2 else 0.0
eff_fps = (len(rows) - 1) / span if span > 0 else 0.0
cfg_sha = hashlib.sha256(Path(syaml).read_bytes()).hexdigest() if Path(syaml).exists() else None
meta = {
    "name": name, "mode": mode, "camera_profile": m.group(1),
    "rows": len(rows), "sim_span_s": round(span, 3), "effective_fps": round(eff_fps, 3),
    "wall_s": int(wall), "drops_bytes": drops, "sim_yaml_sha256": cfg_sha,
}
Path(meta_p).write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
print(f"[DONE] {name}: rows={len(rows)} span_s={span:.2f} eff_fps={eff_fps:.2f} wall_s={wall} drops={drops}")
if len(rows) == 0:
    raise SystemExit(f"{name}: zero eval rows")
if mode == "patrol" and span < 60.0:
    raise SystemExit(f"{name}: patrol sim_span_s={span:.2f} < 60.0")
PY
  touch "$dir/DONE_OK"
}

mapfile -t LINES < <(grep -v '^[[:space:]]*#' "$JOBS_FILE" | grep -v '^[[:space:]]*$')
idx=0
total=${#LINES[@]}
while [[ $idx -lt $total ]]; do
  pids=()
  for ((k=0; k<PARALLEL && idx<total; k++)); do
    read -r -a cols <<< "${LINES[$idx]}"
    run_one "${cols[@]}" &
    pids+=($!)
    idx=$((idx + 1))
  done
  rc=0
  for p in "${pids[@]}"; do
    wait "$p" || rc=1
  done
  if [[ $rc -ne 0 ]]; then
    exit 1
  fi
done
