#!/usr/bin/env bash
# Launch robo_lab_main from the repository root so bringup YAML paths resolve.
# Opens a separate terminal for scripts/keyboard_teleop_pynput.py after conda activate roboLab.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

# Override if your env name differs: ROBOLAB_CONDA_ENV=myenv ./start_sim.sh
ROBOLAB_CONDA_ENV="${ROBOLAB_CONDA_ENV:-roboLab}"

_conda_base=""
if command -v conda &>/dev/null; then
  _conda_base="$(conda info --base 2>/dev/null || true)"
fi

_launch_keyboard_terminal() {
  local root_q hook_q env_q cmd
  root_q=$(printf '%q' "$ROOT")
  env_q=$(printf '%q' "$ROBOLAB_CONDA_ENV")

  if [[ -z "${_conda_base}" || ! -f "${_conda_base}/etc/profile.d/conda.sh" ]]; then
    echo "start_sim: conda base not found (is 'conda' on PATH?). In another terminal run:" >&2
    echo "  conda activate ${ROBOLAB_CONDA_ENV} && cd ${root_q} && python scripts/keyboard_teleop_pynput.py" >&2
    return 1
  fi

  hook_q=$(printf '%q' "${_conda_base}/etc/profile.d/conda.sh")
  cmd="cd ${root_q} && source ${hook_q} && conda activate ${env_q} && python scripts/keyboard_teleop_pynput.py; exec bash"

  if command -v gnome-terminal &>/dev/null; then
    gnome-terminal --working-directory="$ROOT" -- bash -lc "$cmd" &
  elif command -v konsole &>/dev/null; then
    konsole --workdir "$ROOT" -e bash -lc "$cmd" &
  elif command -v xterm &>/dev/null; then
    xterm -e bash -lc "$cmd" &
  else
    echo "start_sim: no terminal emulator found; run keyboard teleop in another shell:" >&2
    echo "  conda activate ${ROBOLAB_CONDA_ENV} && cd ${root_q} && python scripts/keyboard_teleop_pynput.py" >&2
    return 1
  fi
}

_launch_keyboard_terminal || true

exec ./build/apps/robo_lab_main "config/bringup_franka_sim_config.yaml" "$@"
