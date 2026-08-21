#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
IMAGE_NAME="${IMAGE_NAME:-l0-mimic-lite-mjlab:2.3.2}"
BASE_IMAGE="${BASE_IMAGE:-isaaclab:2.3.2}"
TAR_PATH="${TAR_PATH:-/data/home/zsj/images/isaaclab-2.3.2.tar}"

if ! docker image inspect "${BASE_IMAGE}" >/dev/null 2>&1; then
  echo "Base image ${BASE_IMAGE} missing; loading ${TAR_PATH}"
  docker load -i "${TAR_PATH}"
  docker tag 127.0.0.1:5000/nvidia/isaac-lab:2.3.2 "${BASE_IMAGE}"
fi

if [[ ! -f "${ROOT}/docker/mjlab/vendor/mjhub/pyproject.toml" ]] || [[ ! -f "${ROOT}/docker/mjlab/vendor/any4hdmi/pyproject.toml" ]]; then
  echo "Missing vendored mjhub/any4hdmi under docker/mjlab/vendor/" >&2
  exit 1
fi

cd "${ROOT}"
docker build \
  --network=host \
  --progress=plain \
  -f docker/mjlab/Dockerfile \
  -t "${IMAGE_NAME}" \
  .
echo "Built ${IMAGE_NAME}"
docker images "${IMAGE_NAME}"
