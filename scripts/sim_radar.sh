#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

SIDE="B"
HEADLESS=false
NO_VISION=false
CALIBRATE=false
FREEZE=false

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
    -h|--help)
      cat <<'EOF'
Usage: ./scripts/sim_radar.sh [OPTIONS]

Options:
  --side B|R      Radar pedestal side: B (Blue, default) or R (Red)
  --headless      Run Gazebo without gzclient GUI and run C++ radar headless
  --no-vision     Launch Gazebo + patrolling robots only (skip radar_vision_cpp)
  --calibrate     Launch Gazebo + frozen robots + python/calibration.py --config configs/sim.yaml
  --freeze        Keep simulated robots stationary
EOF
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 1
      ;;
  esac
done

if [[ "$SIDE" == "R" ]]; then
  WORLD_FILE="$REPO_ROOT/sim/gazebo/worlds/rmuc2027_radar_red.world"
elif [[ "$SIDE" == "B" ]]; then
  WORLD_FILE="$REPO_ROOT/sim/gazebo/worlds/rmuc2027_radar_blue.world"
else
  echo "Invalid --side '$SIDE' (must be B or R)" >&2
  exit 1
fi

# Sync configs/sim.yaml global.state when requested
python3 - "$REPO_ROOT/configs/sim.yaml" "$SIDE" <<'PY'
import re, sys
path, side = sys.argv[1], sys.argv[2]
with open(path, "r", encoding="utf-8") as f:
    text = f.read()
new_text = re.sub(r"(^\s*state:\s*)'[RB]'", rf"\1'{side}'", text, count=1, flags=re.MULTILINE)
if new_text != text:
    with open(path, "w", encoding="utf-8") as f:
        f.write(new_text)
PY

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

export GAZEBO_MODEL_PATH="$REPO_ROOT/sim/gazebo/models:${GAZEBO_MODEL_PATH:-}"
export GAZEBO_MODEL_DATABASE_URI=""
export GDK_BACKEND=x11
export DISPLAY="${DISPLAY:-:0}"

PIDS=()
cleanup() {
  echo "[sim_radar] Stopping simulation processes..."
  for pid in "${PIDS[@]:-}"; do
    kill "$pid" 2>/dev/null || true
  done
  wait 2>/dev/null || true
}
trap cleanup EXIT INT TERM

echo "[sim_radar] Starting gzserver: $WORLD_FILE"
GZ_CMD=(gzserver --verbose -s libgazebo_ros_init.so -s libgazebo_ros_factory.so "$WORLD_FILE")
if [[ "$HEADLESS" == true ]]; then
  export LIBGL_ALWAYS_SOFTWARE="${LIBGL_ALWAYS_SOFTWARE:-1}"
  if command -v xvfb-run >/dev/null 2>&1; then
    GZ_CMD=(xvfb-run -a -s "-screen 0 1280x720x24" "${GZ_CMD[@]}")
  fi
fi
"${GZ_CMD[@]}" >/tmp/rm27_gzserver.log 2>&1 &
GZ_PID=$!
PIDS+=("$GZ_PID")

if [[ "$HEADLESS" == false ]]; then
  gzclient >/tmp/rm27_gzclient.log 2>&1 &
  PIDS+=($!)
fi

# Wait for /radar/camera/image_raw topic to appear
echo "[sim_radar] Waiting for Gazebo camera topic /radar/camera/image_raw..."
TOPIC_READY=false
for _ in $(seq 1 40); do
  if ! kill -0 "$GZ_PID" 2>/dev/null; then
    echo "[sim_radar] gzserver exited unexpectedly. Log tail:" >&2
    tail -n 30 /tmp/rm27_gzserver.log >&2 || true
    exit 1
  fi
  if ros2 topic list 2>/dev/null | grep -qx "/radar/camera/image_raw"; then
    TOPIC_READY=true
    break
  fi
  sleep 0.5
done
if [[ "$TOPIC_READY" != true ]]; then
  echo "[sim_radar] Timed out waiting for /radar/camera/image_raw. Log tail:" >&2
  tail -n 30 /tmp/rm27_gzserver.log >&2 || true
  exit 1
fi

PATROL_ARGS=(--rate 20.0)
if [[ "$FREEZE" == true ]]; then
  PATROL_ARGS+=(--freeze)
fi
python3 "$REPO_ROOT/sim/scripts/sim_patrol_and_eval.py" "${PATROL_ARGS[@]}" &
PIDS+=($!)

if [[ "$CALIBRATE" == true ]]; then
  echo "[sim_radar] Launching interactive calibration on sim camera..."
  python3 "$REPO_ROOT/python/calibration.py" --config "$REPO_ROOT/configs/sim.yaml"
elif [[ "$NO_VISION" == true ]]; then
  echo "[sim_radar] Gazebo + patrol running (--no-vision). Press Ctrl+C to stop."
  wait
else
  BIN="$REPO_ROOT/cpp/build/radar_vision_cpp"
  if [[ ! -x "$BIN" ]]; then
    echo "C++ binary not found at $BIN. Build with -DRADAR_ENABLE_ROS2=ON first." >&2
    exit 1
  fi
  VISION_ARGS=(--config "$REPO_ROOT/configs/sim.yaml")
  if [[ "$HEADLESS" == true ]]; then
    VISION_ARGS+=(--headless)
  fi
  echo "[sim_radar] Starting radar_vision_cpp ${VISION_ARGS[*]}"
  "$BIN" "${VISION_ARGS[@]}"
fi
