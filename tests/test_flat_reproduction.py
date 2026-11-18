"""Freeze the retained recipe against the actual 16:03 training parameters.

This guards configuration, arithmetic and input assets, not bitwise determinism
of a long GPU simulation. No training log directory is required to run it.
"""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import src.tasks
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from mjlab.utils.os import dump_yaml

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = json.loads((ROOT / 'tests/fixtures/l0_flat_amp_160345.json').read_text())


class FlatReproductionTest(unittest.TestCase):
    def test_complete_parameters_match_saved_experiment(self):
        env = load_env_cfg('l0_flat_amp')
        self.assertEqual(list(env.events), REFERENCE['event_order'])
        configs = {'env': asdict(env), 'agent': asdict(load_rl_cfg('l0_flat_amp'))}
        # Scene construction populates this derived terrain field before the
        # training run saves env.yaml. It is not an independent CLI parameter.
        configs['env']['scene']['terrain']['num_envs'] = env.scene.num_envs
        with tempfile.TemporaryDirectory() as tmp:
            for kind, config in configs.items():
                path = Path(tmp) / (kind + '.yaml')
                dump_yaml(path, config)
                portable = path.read_bytes().replace(str(ROOT).encode(), b'$REPO')
                self.assertEqual(hashlib.sha256(portable).hexdigest(), REFERENCE['config_sha256'][kind], kind)

    def test_numerical_code_and_assets_unchanged(self):
        for name, expected in REFERENCE['numerical_assets_and_code_sha256'].items():
            with self.subTest(file=name):
                self.assertEqual(hashlib.sha256((ROOT / name).read_bytes()).hexdigest(), expected)


if __name__ == '__main__': unittest.main()
