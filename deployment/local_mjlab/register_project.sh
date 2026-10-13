#!/usr/bin/env bash
# IMPORTANT: registration cache embeds *absolute* Python package paths.
# Native Conda and a bind-mounted container sharing this cache will conflict.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
mkdir -p .cache
# Avoid stale absolute paths from other machines/environment roots.
if [[ -f .cache/projects.json ]]; then
  cp .cache/projects.json ".cache/projects.json.backup.$(date +%Y%m%d_%H%M%S)"
  rm -f .cache/projects.json
fi
aa-discover-projects
aa-project enable mimic_lite
aa-list-tasks | grep -E 'tracking-base-l0|tracking-pace-star-l0' || true
