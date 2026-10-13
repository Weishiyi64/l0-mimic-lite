#!/usr/bin/env bash
set -euo pipefail
export PATH="/opt/active_adaption/bin:${PATH}"
export MIMIC_LITE_LOCAL_ASSETS_ONLY=1
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export HF_HUB_DISABLE_TELEMETRY="${HF_HUB_DISABLE_TELEMETRY:-1}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
cd /workspace/l0_mimic-lite
# Since no source tree is bind-mounted by default, .cache is container-private.
# Always discover and enable inside each newly created container.
aa-discover-projects >/dev/null
aa-project enable mimic_lite >/dev/null
if [[ "$#" -eq 0 ]]; then
    exec bash
fi
exec "$@"
