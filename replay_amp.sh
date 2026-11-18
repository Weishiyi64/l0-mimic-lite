#!/usr/bin/env bash
set -euo pipefail
REPLAY_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPLAY_ROOT"
"${MJLAB_PYTHON:-python}" -u scripts/replay_motion.py "$@" &
REPLAY_PID=$!

stop_replay() {
  trap - INT TERM HUP
  kill -TERM "$REPLAY_PID" 2>/dev/null || true
  wait "$REPLAY_PID" 2>/dev/null || true
  exit 130
}

trap stop_replay INT TERM HUP
wait "$REPLAY_PID"
REPLAY_STATUS=$?
trap - INT TERM HUP
exit "$REPLAY_STATUS"
