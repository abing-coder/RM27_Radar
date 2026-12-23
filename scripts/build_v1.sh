#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
ROS2_OPT="off"
BUILD_DIR="$REPO_ROOT/cpp/build"
CLEAN=false
RUN_TEST=false

while [[ $# -gt 0 ]]; do
  case "$1" in
    --ros2)
      ROS2_OPT="${2:-off}"
      shift 2
      ;;
    --build-dir)
      BUILD_DIR="${2:-}"
      shift 2
      ;;
    --clean)
      CLEAN=true
      shift
      ;;
    --test)
      RUN_TEST=true
      shift
      ;;
    -h|--help)
      echo "Usage: bash scripts/build_v1.sh [--ros2 on|off] [--build-dir DIR] [--clean] [--test]"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 1
      ;;
  esac
done

ROS2_LOWER=$(echo "$ROS2_OPT" | tr '[:upper:]' '[:lower:]')
if [[ "$ROS2_LOWER" == "on" || "$ROS2_LOWER" == "1" || "$ROS2_LOWER" == "true" ]]; then
  RADAR_ROS2="ON"
  if [[ -r /opt/ros/humble/setup.bash ]]; then
    set +u
    # shellcheck disable=SC1091
    source /opt/ros/humble/setup.bash
    set -u
  else
    echo "ERROR: --ros2 on requested but /opt/ros/humble/setup.bash not found" >&2
    exit 1
  fi
else
  RADAR_ROS2="OFF"
fi

if [[ "$CLEAN" == true && -d "$BUILD_DIR" ]]; then
  rm -rf "$BUILD_DIR"
fi

echo "[build_v1] Configuring: build_dir=$BUILD_DIR | Release | RADAR_ENABLE_ROS2=$RADAR_ROS2"
if [[ -f /opt/MVS/lib/64/libMvCameraControl.so ]]; then
  echo "[build_v1] Hikvision MVS SDK: detected"
else
  echo "[build_v1] Hikvision MVS SDK: not found (offline/video mode available)"
fi

cmake -S "$REPO_ROOT/cpp" -B "$BUILD_DIR" \
  -DCMAKE_BUILD_TYPE=Release \
  -DRADAR_ENABLE_ROS2="$RADAR_ROS2"

JOBS=$(nproc 2>/dev/null || echo 4)
cmake --build "$BUILD_DIR" -j"$JOBS"

if [[ "$RUN_TEST" == true ]]; then
  echo "[build_v1] Running CTest in $BUILD_DIR..."
  ctest --test-dir "$BUILD_DIR" --output-on-failure
fi

echo "[build_v1] Done: $BUILD_DIR/radar_vision_cpp"
