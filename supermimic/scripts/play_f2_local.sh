#!/usr/bin/env bash
# Open the native F2 viewer, using Xephyr when X11 has no active monitor.
set -euo pipefail

export MUJOCO_GL=glfw WANDB_MODE=disabled
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python="$script_dir/../.venv/bin/python"
monitors="$(xrandr --listmonitors 2>/dev/null | awk 'NR == 1 { print $2 }' || true)"
if [[ "$monitors" != 0 ]]; then
  exec "$python" "$script_dir/play_f2.py" "$@"
fi

umask 077
scratch="$(mktemp -d)"
cleanup() {
  if [[ -n "${xephyr_pid:-}" ]]; then
    kill "$xephyr_pid" 2>/dev/null || true
    wait "$xephyr_pid" 2>/dev/null || true
  fi
  rm -rf -- "$scratch"
}
trap cleanup EXIT

cookie="$(mcookie)"
touch "$scratch/auth"
xauth -f "$scratch/auth" add :0 MIT-MAGIC-COOKIE-1 "$cookie"
setsid Xephyr -screen 1280x800 -nolisten tcp -auth "$scratch/auth" -displayfd 3 \
  3>"$scratch/display" >"$scratch/xephyr.log" 2>&1 &
xephyr_pid=$!
for _ in {1..50}; do
  if [[ -s "$scratch/display" ]]; then
    break
  fi
  kill -0 "$xephyr_pid" 2>/dev/null || break
  sleep 0.1
done
if ! read -r display_number < "$scratch/display"; then
  cat "$scratch/xephyr.log" >&2
  exit 1
fi
display=":$display_number"
xauth -f "$scratch/auth" add "$display" MIT-MAGIC-COOKIE-1 "$cookie"
DISPLAY="$display" XAUTHORITY="$scratch/auth" "$python" "$script_dir/play_f2.py" "$@"
