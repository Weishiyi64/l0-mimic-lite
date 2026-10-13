#!/usr/bin/env bash
# Install into the *active* Python environment (Conda or the Docker virtualenv).
# Run from any working directory. It never needs the server's Docker image.
set -euo pipefail

THIS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${THIS_DIR}/../.." && pwd)"
PYTHON="${PYTHON:-$(command -v python)}"

if [[ -z "${PYTHON}" ]] || [[ ! -x "${PYTHON}" ]]; then
  echo "ERROR: Python executable not found: ${PYTHON:-<empty>}" >&2
  exit 2
fi

"${PYTHON}" - <<'PY'
import sys
if sys.version_info[:2] != (3, 12):
    raise SystemExit(
        f"ERROR: Python 3.12 required for the MJLab deployment; got {sys.version.split()[0]}"
    )
if not sys.platform.startswith("linux"):
    raise SystemExit("ERROR: This installation profile is for Linux x86_64.")
# Avoid mutating system Python / the Conda base environment by accident.
import os
is_venv = sys.prefix != sys.base_prefix
is_named_conda = os.environ.get('CONDA_DEFAULT_ENV') not in (None, '', 'base')
if not (is_venv or is_named_conda or os.environ.get('ALLOW_SYSTEM_PYTHON') == '1'):
    raise SystemExit('ERROR: Activate your dedicated Conda environment (not base) or a Python venv first.')
PY

for f in \
  "${ROOT}/pyproject.toml" \
  "${ROOT}/projects/mimic-lite/pyproject.toml" \
  "${ROOT}/docker/mjlab/vendor/mjhub/pyproject.toml" \
  "${ROOT}/docker/mjlab/vendor/any4hdmi/pyproject.toml"; do
  [[ -f "${f}" ]] || { echo "ERROR: Missing project source: ${f}" >&2; exit 2; }
done

"${PYTHON}" -m pip install --upgrade 'uv>=0.8,<1.0'
UV="$(dirname "${PYTHON}")/uv"
if [[ ! -x "${UV}" ]]; then
  UV="$(command -v uv)"
fi
[[ -x "${UV}" ]] || { echo 'ERROR: uv unavailable' >&2; exit 2; }

# First install the official cu128 build; avoid accidentally obtaining a CPU wheel.
"${UV}" pip install --python "${PYTHON}" \
  --index-url https://download.pytorch.org/whl/cu128 \
  'torch==2.10.0'

# The full project and mjlab dependencies, plus the vendored mjhub package.
# Root extra [mjlab] is necessary; the root project alone omits the backend.
"${UV}" pip install --python "${PYTHON}" --constraint "${THIS_DIR}/constraints.txt" \
  -e "${ROOT}[mjlab]" \
  -e "${ROOT}/docker/mjlab/vendor/mjhub" \
  'mujoco==3.7.0' 'mujoco-warp==3.7.0.1' \
  'torchrl==0.11.1' 'tensordict==0.11.0' \
  'numpy' 'pandas' 'matplotlib' 'scikit-learn' \
  'pytest' 'tensorboard' 'pyyaml' 'onnx'

# The two upstream project metadata files contain direct git@main requirements.
# Their sources are already bundled, so install the exact supplied source trees
# without initiating another resolution against the remote GitHub main branch.
"${UV}" pip install --python "${PYTHON}" --no-deps \
  -e "${ROOT}/docker/mjlab/vendor/any4hdmi" \
  -e "${ROOT}/projects/mimic-lite"

"${PYTHON}" -m pip check
"${PYTHON}" - <<'PY'
import importlib.metadata as m
import torch
required = {
    'torch': '2.10.0',
    'mjlab': '1.3.0',
    'warp-lang': '1.12.0',
    'mujoco': '3.7.0',
    'mujoco-warp': '3.7.0.1',
    'torchrl': '0.11.1',
    'tensordict': '0.11.0',
    'active-adaptation': '0.5.0',
    'mimic-lite': '0.1.0',
}
for name, expected in required.items():
    actual = m.version(name)
    if name == 'torch':
        actual = actual.split('+')[0]
    print(f'{name:20s} {m.version(name)}')
    if actual != expected:
        raise SystemExit(f'ERROR: {name} expected {expected}, got {actual}')
if torch.version.cuda != '12.8':
    raise SystemExit(f'ERROR: Expected CUDA 12.8 PyTorch wheel, got {torch.version.cuda!r}')
print('Dependency metadata and CUDA wheel validated (GPU execution not yet tested).')
PY

echo 'Installation complete. Next: bash deployment/local_mjlab/register_project.sh'
