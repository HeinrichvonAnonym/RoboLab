#!/usr/bin/env bash
# Launch the dedicated RealSense/hand stack from any directory.
set -eu
cd "$(dirname "$0")"
export ROBOLAB_WAVE_SIDE=right ROBOLAB_WAVE_DRY_RUN=true
tracker_args=()
while (($#)); do
  case "$1" in
    --live) export ROBOLAB_WAVE_DRY_RUN=false ;;
    --dry-run) export ROBOLAB_WAVE_DRY_RUN=true ;;
    --headless|--start-guide) tracker_args+=("$1") ;;
    --side) export ROBOLAB_WAVE_SIDE="${2:?missing left or right}"; shift ;;
    --serial) export ROBOLAB_WAVE_SERIAL="${2:?missing device serial}"; shift ;;
    --model) export ROBOLAB_WAVE_MODEL="${2:?missing W01 or W02}"; shift ;;
    -h|--help) echo "Usage: $0 [--side left|right] [--dry-run|--live] [--model W01|W02] [--serial SN] [--headless] [--start-guide]"; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
  shift
done
case "$ROBOLAB_WAVE_SIDE" in left|right) ;; *) echo "Expected --side left or right" >&2; exit 2 ;; esac
python_bin="${WAVE_PYTHON:-build/wave-venv/bin/python}"
if [[ ! -x "$python_bin" && -z "${WAVE_PYTHON:-}" ]]; then python_bin=python3; fi
pids=()
cleanup() {
  trap - EXIT INT TERM
  for pid in "${pids[@]}"; do kill -TERM "$pid" 2>/dev/null || true; done
  for pid in "${pids[@]}"; do wait "$pid" 2>/dev/null || true; done
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
./build/apps/robo_lab_main config/bringup_wave_teleop.yaml &
pids+=("$!")
"$python_bin" src/plugins/python/hand_tracker_plugin.py --config config/plugins/python/wave_tracker.yaml "${tracker_args[@]}" &
pids+=("$!")
wait -n "${pids[@]}"
