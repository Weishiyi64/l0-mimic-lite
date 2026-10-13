#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
IMAGE_NAME="${IMAGE_NAME:-l0-mimic-lite:local-cu128}"
CUDA_BASE="${CUDA_BASE:-nvidia/cuda:12.8.1-devel-ubuntu24.04}"
cd "$ROOT"
# Check vendor sources early instead of spending time on a failing Docker build.
for dir in docker/mjlab/vendor/mjhub docker/mjlab/vendor/any4hdmi; do
  [[ -f "$dir/pyproject.toml" ]] || { echo "Missing $dir/pyproject.toml" >&2; exit 2; }
done
docker build \
  --progress=plain \
  --build-arg "CUDA_BASE=${CUDA_BASE}" \
  -f deployment/local_mjlab/Dockerfile \
  -t "$IMAGE_NAME" \
  .
echo "Built image: $IMAGE_NAME"
docker image inspect "$IMAGE_NAME" --format '{{.Id}} {{.Size}}'
