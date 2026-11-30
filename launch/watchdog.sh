#!/usr/bin/env bash
# Exit 3 means the requested wall budget was reached; leave that run paused.
set -uo pipefail
retries=0
while true; do
  python3 -m lmhub train "$@" --resume auto
  code=$?
  if [[ "$code" == 0 || "$code" == 3 ]]; then exit "$code"; fi
  retries=$((retries + 1))
  if (( retries > ${MAX_RESTARTS:-5} )); then exit "$code"; fi
  sleep "${RESTART_DELAY_SECONDS:-5}"
done
