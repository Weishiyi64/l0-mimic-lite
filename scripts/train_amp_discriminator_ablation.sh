#!/usr/bin/env bash
set -euo pipefail

MODE="${1:?usage: $0 single|dual_turn [run_name]}"
case "$MODE" in
  single|dual_turn) ;;
  *) echo "invalid discriminator mode: $MODE" >&2; exit 2 ;;
esac

RUN_NAME="${2:-turnstop_${MODE}_fresh}"
cd "$(dirname "${BASH_SOURCE[0]}")/.."

exec python -u scripts/train.py l0_flat_amp \
  --agent.amp-discriminator-mode "$MODE" \
  --agent.run-name "$RUN_NAME"
