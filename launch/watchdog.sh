#!/usr/bin/env bash
# Exit 0: complete.
# Exit 3: wall budget reached; leave that run paused.
# Exit 2: invalid CLI/config arguments; do not restart.
# Exit 4 or FloatingPointError / nonfinite run_status: numerical divergence; do not restart.
set -uo pipefail

out_dir=""
prev=""
for arg in "$@"; do
  if [[ "$prev" == "--output" ]]; then
    out_dir="$arg"
    prev=""
    continue
  fi
  case "$arg" in
    --output=*) out_dir="${arg#--output=}" ;;
    --output) prev="--output" ;;
  esac
done

_is_nonfinite_failure() {
  local dir="$1"
  local err_file="$2"
  if [[ -s "$err_file" ]] && grep -qE "FloatingPointError|Non-finite training loss" "$err_file"; then
    return 0
  fi
  if [[ -n "$dir" ]]; then
    local status_file
    for status_file in "${dir}/run_status.json" "${dir}/rank-0/run_status.json"; do
      if [[ -f "$status_file" ]]; then
        if python3 - "$status_file" <<'PY'
import json, sys
try:
    data = json.loads(open(sys.argv[1], encoding="utf-8").read())
except Exception:
    sys.exit(1)
nonfinite = bool(data.get("nonfinite")) or data.get("error_type") == "FloatingPointError"
sys.exit(0 if nonfinite else 1)
PY
        then
          return 0
        fi
      fi
    done
  fi
  return 1
}

tmp_err="$(mktemp)"
trap 'rm -f "$tmp_err"' EXIT

retries=0
while true; do
  : > "$tmp_err"
  python3 -m lmhub train "$@" --resume auto 2> >(tee "$tmp_err" >&2)
  code=$?
  if [[ "$code" == 0 || "$code" == 2 || "$code" == 3 || "$code" == 4 ]]; then
    exit "$code"
  fi
  sleep 0.05
  if _is_nonfinite_failure "$out_dir" "$tmp_err"; then
    echo "[watchdog] Halting on non-finite numerical failure (exit ${code}); not restarting." >&2
    exit "$code"
  fi
  retries=$((retries + 1))
  if (( retries > ${MAX_RESTARTS:-5} )); then exit "$code"; fi
  sleep "${RESTART_DELAY_SECONDS:-5}"
done
