#!/usr/bin/env bash
set -euo pipefail

export ACCEPT_EULA="${ACCEPT_EULA:-Y}"
export PRIVACY_CONSENT="${PRIVACY_CONSENT:-Y}"
export PATH="/opt/mjlab-env/bin:${PATH}"
export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-/opt/mjlab-env}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export HF_HUB_DISABLE_TELEMETRY="${HF_HUB_DISABLE_TELEMETRY:-1}"
export MIMIC_LITE_LOCAL_ASSETS_ONLY="${MIMIC_LITE_LOCAL_ASSETS_ONLY:-1}"

unalias python 2>/dev/null || true
unalias python3 2>/dev/null || true

cd /workspace/l0_mimic-lite

if [[ ! -f /workspace/l0_mimic-lite/.cache/projects.json ]] && command -v aa-discover-projects >/dev/null 2>&1; then
  aa-discover-projects || true
fi

if [[ $# -eq 0 ]]; then
  exec bash
fi
exec "$@"
