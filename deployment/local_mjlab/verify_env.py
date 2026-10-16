#!/usr/bin/env python3
"""Lightweight install validation; optionally verify host GPU and the L0 MJCF.

Does NOT claim full training pipeline coverage. No reference dataset is required.
"""
from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import json
import os
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / 'l0_v5_description/mjcf/l0.xml'
MODULES = [
    'numpy', 'torch', 'torchrl', 'tensordict', 'warp', 'mujoco', 'mujoco_warp',
    'mjlab', 'hydra', 'omegaconf', 'active_adaptation', 'mimic_lite',
    'mimic_lite_learning', 'mjhub', 'any4hdmi', 'onnx', 'onnxruntime',
    'pandas', 'matplotlib', 'wandb',
]

def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--require-gpu', action='store_true', help='fail if CUDA is unavailable')
    parser.add_argument('--check-model', action='store_true', help='load the local MuJoCo XML')
    parser.add_argument('--strict', action='store_true', help='fail if imports or registry fail')
    args = parser.parse_args()
    os.environ.setdefault('MIMIC_LITE_LOCAL_ASSETS_ONLY', '1')
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    result: dict[str, object] = {
        'python': sys.version.split()[0],
        'platform': platform.platform(),
        'project_root': str(ROOT),
    }
    errors: list[str] = []
    for name in MODULES:
        try:
            module = importlib.import_module(name)
            # mimic_lite modules resolve backend-specific assets at import
            # time.  This validator is specifically for the local MJLab
            # profile, so initialize that backend before importing them.
            if name == 'active_adaptation':
                module.set_backend('mjlab')
        except Exception as exc:
            errors.append(f'import {name}: {type(exc).__name__}: {exc}')
    for name in ('torch', 'mjlab', 'warp-lang', 'mujoco', 'mujoco-warp',
                 'torchrl', 'tensordict', 'active-adaptation', 'mimic-lite'):
        try:
            result[name] = importlib.metadata.version(name)
        except Exception as exc:
            errors.append(f'package {name}: {exc}')
    try:
        import torch
        result['torch_cuda_build'] = torch.version.cuda
        result['cuda_available'] = torch.cuda.is_available()
        result['gpu_names'] = [torch.cuda.get_device_name(i)
                               for i in range(torch.cuda.device_count())]
        if args.require_gpu and not result['cuda_available']:
            errors.append('CUDA GPU requested but torch.cuda.is_available() is False')
        if torch.version.cuda != '12.8':
            errors.append(f'Expected PyTorch built for CUDA 12.8; got {torch.version.cuda!r}')
    except Exception as exc:
        errors.append(f'CUDA probe: {type(exc).__name__}: {exc}')
    reg_file = ROOT / '.cache/projects.json'
    if reg_file.exists():
        try:
            registry = json.loads(reg_file.read_text())
            for cat in ('environment', 'learning'):
                item = registry.get(cat, {}).get('mimic_lite')
                if not item or not item.get('enabled'):
                    errors.append(f'{cat}: mimic_lite not registered/enabled')
                else:
                    reg_path = Path(item['path'])
                    if not reg_path.is_dir():
                        errors.append(f'{cat}: stale registered path: {reg_path}')
        except Exception as exc:
            errors.append(f'registry: {exc}')
    else:
        errors.append('registry is missing: run register_project.sh')
    if args.check_model:
        try:
            import mujoco
            m = mujoco.MjModel.from_xml_path(str(MODEL))
            result['model_nq_nv'] = [m.nq, m.nv]
            if (m.nq, m.nv) != (28, 27):
                errors.append(f'unexpected L0 model dims: {(m.nq, m.nv)}')
        except Exception as exc:
            errors.append(f'MuJoCo XML: {type(exc).__name__}: {exc}')
    result['errors'] = errors
    print(json.dumps(result, ensure_ascii=False, indent=2))
    # --strict is kept for ad-hoc nonfatal diagnostics; --require-gpu must be fatal.
    return 1 if errors and (args.strict or args.require_gpu) else 0

if __name__ == '__main__':
    raise SystemExit(main())
