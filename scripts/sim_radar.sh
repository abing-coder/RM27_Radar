#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

SIDE="B"
HEADLESS=false
NO_VISION=false
CALIBRATE=false
FREEZE=false
GUI_SOFTWARE=false
NO_GAZEBO_GUI=false
SHOW_CAMERA=false
RUN_ID=""
EVAL_JSONL=""
MOTION_MODE="discrete"
TIMING_TRACE_JSONL=""
IDENTITY_OVERLAY_YAML=""
GT_RATE=""
EVAL_TOPIC="/rm_radar_sim/eval_frame"
SCENE="rules_2027_8car"
SCENE_EXPLICIT=false
COMPARE_MAP=auto
SCENE_FILE=""
WORLD_FILE_OVERRIDE=""
CAMERA_PROFILE="legacy_4p3m"
LIGHTING_PROFILE="legacy"
ROBOT_PROFILE="basic"
ASSET_CACHE_DIR="${RM27_ASSET_CACHE_DIR:-$HOME/.cache/rm27-radar-assets}"
ARMOR_EMISSIVE=""
SIM_DIAG_DIR=""
SIM_DOTMATRIX=false
SIM_NEURAL=false
SIM_LOCALIZATION=""
NEURAL_DIR=""
SAVE_DIR=""
MAX_FRAMES=""
SIM_DIAG_SAVE_CROPS=false
SIM_DIAG_NO_JPG=false
SCHEDULE_MODE=""
TIMELINE_JSONL=""
OCCLUSION_FLAG=""
OCCLUSION_MODE=""
RUN_DIR=""
KEEP_RUN_DIR=false
ROS_DOMAIN_ID_OVERRIDE=""
GAZEBO_PORT_OVERRIDE=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --side)
      SIDE="$(echo "${2:-B}" | tr '[:lower:]' '[:upper:]')"
      shift 2
      ;;
    --headless)
      HEADLESS=true
      shift
      ;;
    --no-gazebo-gui)
      NO_GAZEBO_GUI=true
      shift
      ;;
    --show-camera)
      SHOW_CAMERA=true
      shift
      ;;
    --software-gui)
      GUI_SOFTWARE=true
      shift
      ;;
    --no-vision)
      NO_VISION=true
      shift
      ;;
    --calibrate)
      CALIBRATE=true
      FREEZE=true
      shift
      ;;
    --freeze)
      FREEZE=true
      shift
      ;;
    --run-id)
      RUN_ID="${2:-}"
      shift 2
      ;;
    --eval-jsonl)
      EVAL_JSONL="${2:-}"
      shift 2
      ;;
    --timing-trace-jsonl)
      TIMING_TRACE_JSONL="${2:-}"
      shift 2
      ;;
    --identity-overlay-yaml)
      IDENTITY_OVERLAY_YAML="${2:-}"
      shift 2
      ;;
    --motion-mode)
      MOTION_MODE="${2:-discrete}"
      shift 2
      ;;
    --gt-rate)
      GT_RATE="${2:-}"
      shift 2
      ;;
    --scene)
      SCENE="${2:-legacy}"
      SCENE_EXPLICIT=true
      shift 2
      ;;
    --compare-map)
      COMPARE_MAP=true
      shift
      ;;
    --no-compare-map)
      COMPARE_MAP=false
      shift
      ;;
    --scene-file)
      SCENE_FILE="${2:-}"
      shift 2
      ;;
    --world-file)
      WORLD_FILE_OVERRIDE="${2:-}"
      shift 2
      ;;
    --camera-profile)
      CAMERA_PROFILE="${2:-legacy_4p3m}"
      shift 2
      ;;
    --lighting-profile)
      LIGHTING_PROFILE="${2:-legacy}"
      shift 2
      ;;
    --robot-profile)
      ROBOT_PROFILE="${2:-basic}"
      shift 2
      ;;
    --asset-cache-dir)
      ASSET_CACHE_DIR="${2:-$HOME/.cache/rm27-radar-assets}"
      shift 2
      ;;
    --armor-emissive)
      ARMOR_EMISSIVE="${2:-}"
      shift 2
      ;;
    --save-dir)
      SAVE_DIR="${2:?expected output directory}"
      shift 2
      ;;
    --frames)
      MAX_FRAMES="${2:?expected frame count}"
      shift 2
      ;;
    --neural-dir)
      NEURAL_DIR="${2:?expected model directory}"
      shift 2
      ;;
    --sim-localization)
      SIM_LOCALIZATION="${2:?expected legacy, crown or fused}"
      shift 2
      ;;
    --shared-neural)
      ROBOT_PROFILE="shared_2026"
      CAMERA_PROFILE="rm27_s98_hd_offset"
      LIGHTING_PROFILE="realistic"
      SIM_NEURAL=true
      shift
      ;;
    --shared-demo)
      ROBOT_PROFILE="shared_2026"
      CAMERA_PROFILE="rm27_s98_hd_offset"
      LIGHTING_PROFILE="realistic"
      SIM_DOTMATRIX=true
      shift
      ;;
    --sim-diag-dir)
      SIM_DIAG_DIR="${2:-}"
      shift 2
      ;;
    --sim-diag-save-crops)
      SIM_DIAG_SAVE_CROPS=true
      shift
      ;;
    --sim-diag-no-jpg)
      SIM_DIAG_NO_JPG=true
      shift
      ;;
    --occlusion-aware)
      OCCLUSION_FLAG="on"
      shift
      ;;
    --no-occlusion-aware)
      OCCLUSION_FLAG="off"
      shift
      ;;
    --occlusion-mode)
      OCCLUSION_MODE="${2:-}"
      shift 2
      ;;
    --schedule)
      SCHEDULE_MODE="${2:-}"
      shift 2
      ;;
    --timeline-jsonl)
      TIMELINE_JSONL="${2:-}"
      shift 2
      ;;
    --run-dir)
      RUN_DIR="${2:-}"
      shift 2
      ;;
    --keep-run-dir)
      KEEP_RUN_DIR=true
      shift
      ;;
    --ros-domain-id)
      ROS_DOMAIN_ID_OVERRIDE="${2:-}"
      shift 2
      ;;
    --gazebo-port)
      GAZEBO_PORT_OVERRIDE="${2:-}"
      shift 2
      ;;
    -h|--help)
      cat <<'EOF'
Usage: ./scripts/sim_radar.sh [OPTIONS]

Options:
  --side B|R        Radar pedestal side: B (Blue, default) or R (Red)
  --headless        Run Gazebo without gzclient GUI and run C++ radar headless
  --no-gazebo-gui   Run gzserver in background without Gazebo 3D window (show only first-person camera img + 2D map)
  --show-camera     When used with --no-vision, open a standalone first-person ROS 2 camera viewer window
  --software-gui    Force software OpenGL (LIBGL_ALWAYS_SOFTWARE=1) for gzclient GUI
  --no-vision       Launch Gazebo + patrolling robots only (skip radar_vision_cpp)
  --calibrate       Launch Gazebo + frozen robots + python/calibration.py --config <run_dir>/sim.yaml
  --freeze          Keep simulated robots stationary
  --run-id ID       Shared run_id between sim_patrol_and_eval and radar_vision_cpp
  --eval-jsonl PATH Save Stage B per-frame pairing records to JSONL
  --timing-trace-jsonl PATH Optional opt-in timing trace JSONL for sim_patrol_and_eval
  --identity-overlay-yaml PATH Optional YAML fragment merged into runtime sim.yaml identity section
  --motion-mode M   Stage B GT pairing mode: discrete (default) or continuous
  --gt-rate HZ      GetEntityState readback rate in Hz (default: 40 patrol / 10 freeze)
  --scene NAME          Robot scene name: rules_2027_8car (default), match_2027, candidate_c2, or legacy
                        --shared-neural patrol defaults to match_2027 unless explicitly overridden
  --compare-map         Show time-aligned GT and vision, or save sim_compare.png with --save-dir
  --no-compare-map      Disable the automatic comparison for --shared-neural
  --scene-file PATH     Optional shared scene JSON overriding --scene
  --world-file PATH     Optional .world path overriding default side world
  --camera-profile P    Camera & pedestal profile: legacy_4p3m (default), rm27_s98, rm27_s98_hd, rm27_s98_hd_offset, rm27_s98_hd_blind
  --lighting-profile L  Arena lighting profile: legacy (default) or realistic
  --robot-profile R     Robot geometry/armor profile: basic (default), angle15, dotmatrix, cad, cad_mat, shared_2026
  --asset-cache-dir D   External CAD cache dir (default: ~/.cache/rm27-radar-assets)
  --armor-emissive F    Optional armor dot-matrix emissive scale override
  --save-dir DIR        Save the final annotated camera and map images
  --frames N            Exit after N vision frames
  --schedule MODE       serial (default) or pipeline
  --timeline-jsonl PATH Record per-frame monotonic stage times
  --sim-localization M  --shared-neural only: legacy, crown, or fused (default)
  --shared-neural       Shared 2026 CAD, S98 HD and two trained OpenVINO detectors (simulation only)
  --neural-dir DIR      Local model directory for --shared-neural (default: ASSET_CACHE_DIR/neural_v1/models)
  --shared-demo         Shared 2026 CAD, S98 HD and synthetic optical plate tracking (no neural inference)
  --sim-diag-dir D      Optional directory for C++ per-frame forensic JSONL & JPGs
  --sim-diag-save-crops Save lossless PNG ROI & armor crops for every diag frame
  --occlusion-aware     Enable opt-in occlusion-aware car-plate/layer/depth localization
  --no-occlusion-aware  Explicitly disable occlusion-aware localization (rollback)
  --occlusion-mode M    full (default), assoc_only, layer_only, or plate_depth_only
  --run-dir PATH    Isolated runtime directory for copied sim.yaml, generated worlds, and logs
  --keep-run-dir    Preserve temporary auto-created run directory on exit
  --ros-domain-id N Export isolated ROS_DOMAIN_ID for Gazebo and ROS 2 nodes
  --gazebo-port P   Export isolated GAZEBO_MASTER_URI=http://127.0.0.1:P
EOF
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 1
      ;;
  esac
done

if [[ -n "$SCHEDULE_MODE" && ! "$SCHEDULE_MODE" =~ ^(serial|pipeline)$ ]]; then
  echo "Error: --schedule expects serial or pipeline" >&2
  exit 1
fi
if [[ -n "${RM27_GZ_CLOCK_RATE:-}" ]]; then
  # gazebo_ros declares a double. YAML would otherwise parse 100 as an integer.
  if [[ ! "$RM27_GZ_CLOCK_RATE" =~ ^[0-9]+([.][0-9]+)?$ ]]; then
    echo "Error: RM27_GZ_CLOCK_RATE expects a non-negative decimal number" >&2
    exit 1
  fi
  if [[ "$RM27_GZ_CLOCK_RATE" != *.* ]]; then RM27_GZ_CLOCK_RATE+=".0"; fi
fi
if [[ -n "$MAX_FRAMES" && ! "$MAX_FRAMES" =~ ^[1-9][0-9]*$ ]]; then
  echo "Error: --frames expects a positive integer" >&2
  exit 1
fi
if [[ "$SIM_DOTMATRIX" == true && ( "$ROBOT_PROFILE" != shared_2026 || -n "$WORLD_FILE_OVERRIDE" ) ]]; then
  echo "Error: --shared-demo needs the generated shared_2026 world and glyphs" >&2
  exit 1
fi

if [[ -n "$SIM_LOCALIZATION" && ( "$SIM_NEURAL" != true || ! "$SIM_LOCALIZATION" =~ ^(legacy|crown|fused)$ ) ]]; then
  echo "Error: --sim-localization requires --shared-neural and legacy, crown or fused" >&2
  exit 1
fi
if [[ "$SIM_NEURAL" == true ]]; then
  SIM_LOCALIZATION="${SIM_LOCALIZATION:-fused}"
  if [[ "$SCENE_EXPLICIT" == false && "$FREEZE" == false && -z "$SCENE_FILE" ]]; then
    SCENE="match_2027"
  fi
  if [[ "$SIM_DOTMATRIX" == true || "$ROBOT_PROFILE" != shared_2026 || -n "$WORLD_FILE_OVERRIDE" ]]; then
    echo "Error: --shared-neural requires the shared CAD world and cannot use --shared-demo" >&2
    exit 1
  fi
  NEURAL_DIR="${NEURAL_DIR:-$ASSET_CACHE_DIR/neural_v1/models}"
  if [[ ! -f "$NEURAL_DIR/manifest.json" ]]; then
    echo "Missing model pair in $NEURAL_DIR. See sim/README.md for train_neural.py." >&2
    exit 1
  fi
elif [[ -n "$NEURAL_DIR" ]]; then
  echo "Error: --neural-dir requires --shared-neural" >&2
  exit 1
fi

AUTO_RUN_DIR=false
if [[ -z "$RUN_DIR" ]]; then
  RUN_DIR="$(mktemp -d /tmp/rm27_sim_run.XXXXXX)"
  AUTO_RUN_DIR=true
else
  mkdir -p "$RUN_DIR"
fi

# Keep the observer independent of vision. Reuse requested logs when possible.
if [[ "$COMPARE_MAP" == auto ]]; then COMPARE_MAP="$SIM_NEURAL"; fi
if [[ "$NO_VISION" == true || "$CALIBRATE" == true || ( "$HEADLESS" == true && -z "$SAVE_DIR" ) ]]; then
  COMPARE_MAP=false
fi
if [[ "$COMPARE_MAP" == true && -z "$EVAL_JSONL" ]]; then
  EVAL_JSONL="$(mktemp "$RUN_DIR/compare-XXXXXXXX.jsonl")"
fi

if [[ -n "$ROS_DOMAIN_ID_OVERRIDE" ]]; then
  export ROS_DOMAIN_ID="$ROS_DOMAIN_ID_OVERRIDE"
fi
if [[ -n "$GAZEBO_PORT_OVERRIDE" ]]; then
  export GAZEBO_MASTER_URI="http://127.0.0.1:${GAZEBO_PORT_OVERRIDE}"
fi

if [[ "$SIDE" != "R" && "$SIDE" != "B" ]]; then
  echo "Invalid --side '$SIDE' (must be B or R)" >&2
  exit 1
fi

if [[ -n "$WORLD_FILE_OVERRIDE" ]]; then
  WORLD_FILE="$WORLD_FILE_OVERRIDE"
elif [[ "$SCENE" != "legacy" || -n "$SCENE_FILE" || "$CAMERA_PROFILE" != "legacy_4p3m" || "$LIGHTING_PROFILE" != "legacy" || "$ROBOT_PROFILE" != "basic" ]]; then
  GEN_ARGS=(--scene "$SCENE" --worlds-only --output-dir "$RUN_DIR/worlds" --camera-profile "$CAMERA_PROFILE" --lighting-profile "$LIGHTING_PROFILE")
  if [[ -n "$SCENE_FILE" ]]; then
    GEN_ARGS+=(--scene-file "$SCENE_FILE")
  fi
  if [[ "$ROBOT_PROFILE" != "basic" ]]; then
    GEN_ARGS+=(--robot-profile "$ROBOT_PROFILE" --models-out-dir "$RUN_DIR/models" --asset-cache-dir "$ASSET_CACHE_DIR")
    if [[ -n "$ARMOR_EMISSIVE" ]]; then
      GEN_ARGS+=(--armor-emissive "$ARMOR_EMISSIVE")
    fi
  fi
  python3 "$REPO_ROOT/sim/scripts/generate_sim_assets.py" "${GEN_ARGS[@]}"
  if [[ "$SIDE" == "R" ]]; then
    WORLD_FILE="$RUN_DIR/worlds/rmuc2027_radar_red.world"
  else
    WORLD_FILE="$RUN_DIR/worlds/rmuc2027_radar_blue.world"
  fi
elif [[ "$SIDE" == "R" ]]; then
  WORLD_FILE="$REPO_ROOT/sim/gazebo/worlds/rmuc2027_radar_red.world"
else
  WORLD_FILE="$REPO_ROOT/sim/gazebo/worlds/rmuc2027_radar_blue.world"
fi

# Copy configs/sim.yaml into isolated RUN_DIR and sync global.state + isolated calibration paths there only
RUN_SIM_YAML="$RUN_DIR/sim.yaml"
cp "$REPO_ROOT/configs/sim.yaml" "$RUN_SIM_YAML"
python3 - "$RUN_SIM_YAML" "$SIDE" "$RUN_DIR/worlds" <<'PY'
import re, sys
from pathlib import Path
path, side, worlds_dir = sys.argv[1], sys.argv[2], Path(sys.argv[3])
with open(path, "r", encoding="utf-8") as f:
    text = f.read()
new_text = re.sub(r"(^\s*state:\s*)'[RB]'", rf"\1'{side}'", text, count=1, flags=re.MULTILINE)
cal_blue = worlds_dir / "arrays_sim_blue.npy"
cal_red = worlds_dir / "arrays_sim_red.npy"
if cal_blue.is_file() and cal_red.is_file():
    new_text = re.sub(
        r"(^\s*red:\s*)'[^']*arrays_sim_red\.npy'",
        rf"\1'{cal_red}'",
        new_text,
        count=1,
        flags=re.MULTILINE,
    )
    new_text = re.sub(
        r"(^\s*blue:\s*)'[^']*arrays_sim_blue\.npy'",
        rf"\1'{cal_blue}'",
        new_text,
        count=1,
        flags=re.MULTILINE,
    )
if new_text != text:
    with open(path, "w", encoding="utf-8") as f:
        f.write(new_text)
PY

if [[ "$SIM_NEURAL" == true ]]; then
  python3 "$REPO_ROOT/sim/scripts/neural_config.py" "$RUN_SIM_YAML" "$NEURAL_DIR" "$SIM_LOCALIZATION"
  echo "[SIM ONLY] Using trained OpenVINO detectors from $NEURAL_DIR (localization=$SIM_LOCALIZATION)"
fi

if [[ -n "$IDENTITY_OVERLAY_YAML" ]]; then
  if [[ ! -f "$IDENTITY_OVERLAY_YAML" ]]; then
    echo "Error: --identity-overlay-yaml not found: $IDENTITY_OVERLAY_YAML" >&2
    exit 1
  fi
  python3 - "$RUN_SIM_YAML" "$IDENTITY_OVERLAY_YAML" <<'PY'
import sys, yaml
dst_path, ov_path = sys.argv[1], sys.argv[2]
with open(dst_path, "r", encoding="utf-8") as fh:
    cfg = yaml.safe_load(fh) or {}
with open(ov_path, "r", encoding="utf-8") as fh:
    ov = yaml.safe_load(fh) or {}
alg = cfg.setdefault("algorithm", {})
id_cfg = alg.setdefault("identity", {})
if isinstance(ov.get("identity"), dict):
    id_cfg.update(ov["identity"])
    for sec in ("vehicle_tracker", "armor_roi"):
        if isinstance(ov.get(sec), dict):
            alg.setdefault(sec, {}).update(ov[sec])
elif isinstance(ov, dict):
    id_cfg.update(ov)
with open(dst_path, "w", encoding="utf-8") as fh:
    yaml.safe_dump(cfg, fh, sort_keys=False, allow_unicode=True)
PY
fi

if [[ "$CAMERA_PROFILE" != "legacy_4p3m" && -z "$WORLD_FILE_OVERRIDE" ]]; then
  if [[ ! -f "$RUN_DIR/worlds/arrays_sim_blue.npy" || ! -f "$RUN_DIR/worlds/arrays_sim_red.npy" ]]; then
    echo "Error: non-default --camera-profile '$CAMERA_PROFILE' requires isolated arrays_sim_{blue,red}.npy under $RUN_DIR/worlds (refusing fallback to legacy calibration)" >&2
    exit 1
  fi
fi

if [[ -f /opt/ros/humble/setup.bash ]]; then
  set +u
  source /opt/ros/humble/setup.bash
  set -u
fi
if [[ -f /usr/share/gazebo/setup.sh ]]; then
  set +u
  source /usr/share/gazebo/setup.sh
  set -u
fi
for ov_setup in /opt/intel/openvino*/setupvars.sh; do
  if [[ -f "$ov_setup" ]]; then
    set +u
    source "$ov_setup"
    set -u
    break
  fi
done

if [[ -d "$RUN_DIR/models" ]]; then
  export GAZEBO_MODEL_PATH="$RUN_DIR/models:$REPO_ROOT/sim/gazebo/models:${GAZEBO_MODEL_PATH:-}"
else
  export GAZEBO_MODEL_PATH="$REPO_ROOT/sim/gazebo/models:${GAZEBO_MODEL_PATH:-}"
fi
# Keep DDS discovery local to the machine for the high-resolution demo.
# Leave user-supplied transport settings untouched.
if [[ ( "$SIM_DOTMATRIX" == true || "$SIM_NEURAL" == true ) && -z "${FASTRTPS_DEFAULT_PROFILES_FILE:-}" && -z "${FASTDDS_DEFAULT_PROFILES_FILE:-}" ]]; then
  export FASTRTPS_DEFAULT_PROFILES_FILE="$REPO_ROOT/sim/fastdds_hd.xml"
fi
export GAZEBO_MODEL_DATABASE_URI=""
export GDK_BACKEND=x11
export DISPLAY="${DISPLAY:-:0}"
if [[ "$HEADLESS" == false ]]; then
  unset LIBGL_ALWAYS_SOFTWARE
fi

if python3 - <<'PYPORT'
import os, socket
from urllib.parse import urlparse
master = urlparse(os.environ.get("GAZEBO_MASTER_URI", "http://127.0.0.1:11345"))
try:
    with socket.create_connection((master.hostname or "127.0.0.1", master.port or 11345), timeout=0.3):
        pass
except OSError:
    raise SystemExit(1)
PYPORT
then
  echo "[sim_radar] Gazebo master port (${GAZEBO_MASTER_URI:-127.0.0.1:11345}) is already in use." >&2
  echo "[sim_radar] Please stop existing gzserver/gzclient processes first or set a distinct GAZEBO_MASTER_URI." >&2
  exit 2
fi

PIDS=()
cleanup() {
  trap - EXIT INT TERM
  echo "[sim_radar] Stopping simulation processes..."
  local all_pids=()
  local pid cpid
  for pid in "${PIDS[@]:-}"; do
    all_pids+=("$pid")
    while read -r cpid; do
      [[ -n "$cpid" ]] && all_pids+=("$cpid")
    done < <(pgrep -P "$pid" 2>/dev/null || true)
  done
  for pid in "${all_pids[@]:-}"; do
    kill -TERM "$pid" 2>/dev/null || true
  done
  for _ in 1 2 3 4 5 6; do
    local any_alive=false
    for pid in "${all_pids[@]:-}"; do
      if kill -0 "$pid" 2>/dev/null; then
        any_alive=true
        break
      fi
    done
    if [[ "$any_alive" == false ]]; then
      break
    fi
    sleep 0.3
  done
  for pid in "${all_pids[@]:-}"; do
    if kill -0 "$pid" 2>/dev/null; then
      kill -KILL "$pid" 2>/dev/null || true
    fi
  done
  wait 2>/dev/null || true
  if [[ "$AUTO_RUN_DIR" == true && "$KEEP_RUN_DIR" == false && -n "$RUN_DIR" && -d "$RUN_DIR" ]]; then
    rm -rf "$RUN_DIR"
  fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

GZSERVER_LOG="$RUN_DIR/gzserver.log"
GZCLIENT_LOG="$RUN_DIR/gzclient.log"

echo "[sim_radar] Starting gzserver: $WORLD_FILE (log: $GZSERVER_LOG)"
GZ_CMD=(gzserver "$WORLD_FILE" --verbose -s libgazebo_ros_init.so -s libgazebo_ros_factory.so)
if [[ -n "${RM27_GZ_CLOCK_RATE:-}" ]]; then
  GZ_PARAMS_FILE="$RUN_DIR/gz_ros_params.yaml"
  cat > "$GZ_PARAMS_FILE" <<YAML
gazebo:
  ros__parameters:
    publish_rate: ${RM27_GZ_CLOCK_RATE}
YAML
  GZ_CMD+=(--ros-args --params-file "$GZ_PARAMS_FILE" --)
fi
if [[ "$HEADLESS" == true ]]; then
  if [[ "${RM27_HEADLESS_NATIVE_GL:-0}" == "1" ]]; then
    unset LIBGL_ALWAYS_SOFTWARE
  else
    export LIBGL_ALWAYS_SOFTWARE="${LIBGL_ALWAYS_SOFTWARE:-1}"
    if command -v xvfb-run >/dev/null 2>&1; then
      GZ_CMD=(xvfb-run -a -s "-screen 0 1280x720x24" "${GZ_CMD[@]}")
    fi
  fi
fi
"${GZ_CMD[@]}" >"$GZSERVER_LOG" 2>&1 &
GZ_PID=$!
PIDS+=("$GZ_PID")

# Wait for /radar/camera/image_raw topic to appear before starting gzclient GUI / patrol
echo "[sim_radar] Waiting for Gazebo camera topic /radar/camera/image_raw..."
TOPIC_READY=false
for _ in $(seq 1 40); do
  if ! kill -0 "$GZ_PID" 2>/dev/null; then
    echo "[sim_radar] gzserver exited unexpectedly. Log tail ($GZSERVER_LOG):" >&2
    tail -n 30 "$GZSERVER_LOG" >&2 || true
    exit 1
  fi
  # Inspect this domain directly even if an old CLI daemon has lost its ROS context.
  if ros2 topic list --no-daemon --spin-time 0.5 2>/dev/null | grep -qx "/radar/camera/image_raw"; then
    TOPIC_READY=true
    break
  fi
  sleep 0.5
done
if [[ "$TOPIC_READY" != true ]]; then
  echo "[sim_radar] Timed out waiting for /radar/camera/image_raw. Log tail ($GZSERVER_LOG):" >&2
  tail -n 30 "$GZSERVER_LOG" >&2 || true
  exit 1
fi

if [[ "$HEADLESS" == false && "$NO_GAZEBO_GUI" == false ]]; then
  GUI_SW_VAL=0
  if [[ "$GUI_SOFTWARE" == true ]]; then
    GUI_SW_VAL=1
  fi
  echo "[sim_radar] Starting gzclient GUI (DISPLAY=$DISPLAY, software_gl=$GUI_SW_VAL)..."
  QT_QPA_PLATFORM=xcb \
  QT_X11_NO_MITSHM=1 \
  LIBGL_ALWAYS_SOFTWARE="$GUI_SW_VAL" \
  gzclient --verbose >"$GZCLIENT_LOG" 2>&1 &
  GZCLIENT_PID=$!
  PIDS+=("$GZCLIENT_PID")
  sleep 3.0
  if ! kill -0 "$GZCLIENT_PID" 2>/dev/null; then
    echo "[sim_radar] Warning: gzclient exited early! Log ($GZCLIENT_LOG):" >&2
    tail -n 25 "$GZCLIENT_LOG" >&2 || true
  fi
fi

if [[ -z "$RUN_ID" ]]; then
  RUN_ID="sim-$(date +%s)-$$"
  if [[ "$SIM_NEURAL" == true ]]; then RUN_ID="neural-$RUN_ID"; fi
  if [[ "$SIM_DOTMATRIX" == true ]]; then RUN_ID="dotmatrix-$RUN_ID"; fi
fi
if [[ -z "$GT_RATE" ]]; then
  if [[ "$FREEZE" == true ]]; then
    GT_RATE="10.0"
  else
    GT_RATE="40.0"
  fi
fi

PATROL_ARGS=(--rate 20.0 --gt-rate "$GT_RATE" --side "$SIDE" --run-id "$RUN_ID" --motion-mode "$MOTION_MODE" --scene "$SCENE")
if [[ -n "$SCENE_FILE" ]]; then
  PATROL_ARGS+=(--scene-file "$SCENE_FILE")
fi
if [[ "$FREEZE" == true ]]; then
  PATROL_ARGS+=(--freeze)
fi
if [[ "$NO_VISION" == false && "$CALIBRATE" == false ]]; then
  PATROL_ARGS+=(--eval-topic "$EVAL_TOPIC")
  if [[ -n "$EVAL_JSONL" ]]; then
    PATROL_ARGS+=(--eval-jsonl "$EVAL_JSONL")
  fi
  if [[ -n "$TIMING_TRACE_JSONL" ]]; then
    PATROL_ARGS+=(--timing-trace-jsonl "$TIMING_TRACE_JSONL")
  fi
fi
python3 "$REPO_ROOT/sim/scripts/sim_patrol_and_eval.py" "${PATROL_ARGS[@]}" &
PIDS+=($!)
if [[ "$COMPARE_MAP" == true && "$HEADLESS" == false ]]; then
  echo "[sim_radar] sim_compare shows image-time Gazebo positions and measured positions"
  python3 "$REPO_ROOT/sim/scripts/sim_compare_map.py" "$EVAL_JSONL" &
  PIDS+=($!)
fi

if [[ "$CALIBRATE" == true ]]; then
  echo "[sim_radar] Launching interactive calibration on sim camera..."
  python3 "$REPO_ROOT/python/calibration.py" --config "$RUN_SIM_YAML"
elif [[ "$NO_VISION" == true ]]; then
  if [[ "$SHOW_CAMERA" == true && "$HEADLESS" == false ]]; then
    echo "[sim_radar] Launching standalone first-person camera viewer (/radar/camera/image_raw)..."
    python3 "$REPO_ROOT/sim/scripts/sim_camera_viewer.py"
  else
    echo "[sim_radar] Gazebo + patrol running (--no-vision). Press Ctrl+C to stop."
    wait
  fi
else
  BIN="${RM27_RADAR_CPP_BIN:-$REPO_ROOT/cpp/build/radar_vision_cpp}"
  if [[ ! -x "$BIN" ]]; then
    echo "C++ binary not found at $BIN. Build with -DRADAR_ENABLE_ROS2=ON first." >&2
    exit 1
  fi
  VISION_ARGS=(--config "$RUN_SIM_YAML" --sim-eval-topic "$EVAL_TOPIC" --sim-run-id "$RUN_ID")
  if [[ "$SIM_DOTMATRIX" == true ]]; then
    VISION_ARGS+=(--sim-dotmatrix-dir "$RUN_DIR/models/rm27_armor_assets/materials/textures")
  fi
  if [[ -n "$SAVE_DIR" ]]; then VISION_ARGS+=(--save-dir "$SAVE_DIR"); fi
  if [[ -n "$MAX_FRAMES" ]]; then VISION_ARGS+=(--frames "$MAX_FRAMES"); fi
  if [[ -n "$SCHEDULE_MODE" ]]; then VISION_ARGS+=(--schedule "$SCHEDULE_MODE"); fi
  if [[ -n "$TIMELINE_JSONL" ]]; then VISION_ARGS+=(--timeline-jsonl "$TIMELINE_JSONL"); fi
  if [[ "$OCCLUSION_FLAG" == "on" ]]; then VISION_ARGS+=(--occlusion-aware); fi
  if [[ "$OCCLUSION_FLAG" == "off" ]]; then VISION_ARGS+=(--no-occlusion-aware); fi
  if [[ -n "$OCCLUSION_MODE" ]]; then VISION_ARGS+=(--occlusion-mode "$OCCLUSION_MODE"); fi
  if [[ -n "$SIM_DIAG_DIR" ]]; then
    VISION_ARGS+=(--sim-diag-dir "$SIM_DIAG_DIR")
    if [[ "$SIM_DIAG_SAVE_CROPS" == true ]]; then
      VISION_ARGS+=(--sim-diag-save-crops)
    fi
    if [[ "$SIM_DIAG_NO_JPG" == true ]]; then
      VISION_ARGS+=(--sim-diag-no-jpg)
    fi
  fi
  if [[ "$HEADLESS" == true ]]; then
    VISION_ARGS+=(--headless)
  else
    echo "[sim_radar] Windows: 'img' (雷达相机第一视角) + 'map_main' (2D 战术地图)"
  fi
  echo "[sim_radar] Starting radar_vision_cpp ${VISION_ARGS[*]}"
  # Bash can dispatch TERM during wait. Keep the vision child in this run's cleanup list.
  "$BIN" "${VISION_ARGS[@]}" &
  VISION_PID=$!
  PIDS+=("$VISION_PID")
  wait "$VISION_PID"
  unset 'PIDS[-1]'
  if [[ "$COMPARE_MAP" == true && -n "$SAVE_DIR" ]]; then
    # Allow a pending GT bracket to settle before taking the observer snapshot.
    sleep 0.7
    python3 "$REPO_ROOT/sim/scripts/sim_compare_map.py" "$EVAL_JSONL" --save "$SAVE_DIR/sim_compare.png"
  fi
fi
