#!/usr/bin/env bash
set -euo pipefail

IMAGE_NAME="${IMAGE_NAME:-l0-mimic-lite-mjlab:2.3.2}"
GPU="${GPU:-3}"
REPO="${REPO:-/data/home/zsj/l0_mimic-lite}"
REPO_COMPAT="${REPO_COMPAT:-}"
MOTIONS="${MOTIONS:-/data/home/zsj/motions}"
WARP_CACHE="${WARP_CACHE:-/data/home/zsj/.cache/warp}"

device_args=()
IFS=',' read -r -a gpu_ids <<< "${GPU}"
for id in "${gpu_ids[@]}"; do
  device_args+=(--device "nvidia.com/gpu=${id}")
done

tty_args=()
if [[ -t 0 && -t 1 ]]; then
  tty_args+=(-it)
fi

repo_compat_args=()
if [[ -n "${REPO_COMPAT}" && "${REPO_COMPAT}" != "${REPO}" ]]; then
  repo_compat_args+=(-v "${REPO}:${REPO_COMPAT}:ro")
fi

exec docker run --rm "${tty_args[@]}" \
  "${device_args[@]}" \
  --network=host \
  --ipc=host \
  -e ACCEPT_EULA=Y \
  -e PRIVACY_CONSENT=Y \
  -e HF_HUB_OFFLINE=1 \
  -e HF_HUB_DISABLE_TELEMETRY=1 \
  -e MIMIC_LITE_LOCAL_ASSETS_ONLY=1 \
  -v "${REPO}:/workspace/l0_mimic-lite" \
  -v "${REPO}:${REPO}" \
  "${repo_compat_args[@]}" \
  -v "${MOTIONS}:${MOTIONS}" \
  -v "${WARP_CACHE}:/root/.cache/warp" \
  "${IMAGE_NAME}" \
  "$@"
