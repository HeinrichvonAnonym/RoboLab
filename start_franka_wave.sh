#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python_bin=${WAVE_PYTHON:-build/wave-venv/bin/python}
[[ -x $python_bin ]] || { echo "Set WAVE_PYTHON to a Python with scripts/requirements-wave.txt installed." >&2; exit 1; }
case ${1:-} in
  --build) exec scripts/build_franka_wave.sh "${@:2}" ;;
  --check) exec "$python_bin" scripts/franka_wave_preflight.py ;;
  --help|-h)
    echo "Usage: $0 [--check | --build [--test]]"
    echo "Default: preflight, record validation telemetry, then foreground keyboard control."
    echo "F2 enables/pauses; w/s x, a/d y, o/l z, q/e roll, t/g pitch, c/v yaw. Ctrl-C exits."
    exit 0 ;;
  '') ;;
  *) echo "Unknown argument: $1" >&2; exit 2 ;;
esac
mkdir -p build/franka_wave
exec 9>build/franka_wave/control.lock
flock -n 9 || { echo "A Franka/Wave launch already holds the control lock." >&2; exit 1; }
"$python_bin" scripts/franka_wave_preflight.py --require-tty
session_base="build/franka_wave/session-$(date +%Y%m%d-%H%M%S)-$$"
# Archive every line; keep SDK polling chatter away from keyboard status.
# The console helper ignores Ctrl-C until the plugins finish cleanup.
exec > >("$python_bin" -u scripts/franka_wave_console.py --log "$session_base.console.log") 2>&1
echo "Console recording: $session_base.console.log"
monitor_ready=$(mktemp build/franka_wave/monitor-ready.XXXXXX)
"$python_bin" scripts/franka_wave_monitor.py --output "$session_base.jsonl" --ready-file "$monitor_ready" &
monitor_pid=$!
cleanup() {
  kill -TERM "$monitor_pid" 2>/dev/null || true
  wait "$monitor_pid" 2>/dev/null || true
  rm -f "$monitor_ready"
  if [[ -s $session_base.jsonl ]]; then
    "$python_bin" scripts/franka_wave_monitor.py --analyze "$session_base.jsonl" --output "$session_base.summary.json" || \
      echo "Could not summarize telemetry; keep the JSONL for review." >&2
  fi
}
trap cleanup EXIT
for ((attempt=0; attempt<100; ++attempt)); do
  [[ ! -s $monitor_ready ]] || break
  kill -0 "$monitor_pid" 2>/dev/null || { echo "Telemetry recorder failed to start." >&2; exit 1; }
  sleep 0.05
done
[[ -s $monitor_ready ]] || { echo "Telemetry recorder startup timed out." >&2; exit 1; }
stdbuf -oL -eL ./build/apps/robo_lab_main config/bringup_franka_wave.yaml
