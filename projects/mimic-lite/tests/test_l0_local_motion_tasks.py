"""CPU config contracts for per-action tasks; no simulator or checkpoint load."""

from __future__ import annotations

import ast
import json
import os
import unittest
from pathlib import Path
from unittest.mock import patch

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf


PROJECT_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_DIR.parents[1]
TASK_MOTIONS = {
    "tracking-act-0002-l0": ("ACT-0002", "L0_hello1.npz"),
    "tracking-act-0003-l0": ("ACT-0003", "L0_hello2.npz"),
    "tracking-act-0004-respect-l0": ("ACT-0004", "L0_RespectHolle.npz"),
    "tracking-act-0004-standup-l0": ("ACT-0004", "L0_standup_fromsquatting.npz"),
    "tracking-act-0010-l0": ("ACT-0010", "L0_jump_holle.npz"),
    "tracking-act-0015-l0": ("ACT-0015", "L0_BowHolle.npz"),
    "tracking-act-0023-l0": ("ACT-0023", "L0_holle_excited.npz"),
}


def resolve_task(name):
    with patch.dict(os.environ, {"L0_DATASET_ROOT": str(REPO_ROOT / "dataset")}):
        # Per-action tasks must not depend on the generic environment dataset.
        os.environ.pop("L0_TRAIN_DATASET", None)
        with initialize_config_dir(config_dir=str(PROJECT_DIR / "cfg"), version_base=None):
            cfg = compose(config_name=None, overrides=[f"+task={name}"])
        return OmegaConf.to_container(cfg.task, resolve=True)


class LocalMotionTaskTests(unittest.TestCase):
    def test_all_tasks_select_exactly_one_motion_without_g1_datasets(self):
        for name, (action_id, filename) in TASK_MOTIONS.items():
            with self.subTest(task=name):
                task = resolve_task(name)
                datasets = task["command"]["motion_cfgs"]
                self.assertEqual(len(datasets), 1)
                motion = next(iter(datasets.values()))
                self.assertEqual(Path(motion["path"]), REPO_ROOT / "dataset" / action_id)
                self.assertEqual(motion["filenames"], [filename])
                self.assertTrue(motion["full_motion"])
                self.assertEqual(motion["weight"], 1.0)

    def test_motion_mode_preserves_policy_and_control_contract(self):
        base = resolve_task("tracking-base-l0")
        self.assertFalse(base["command"]["use_motion_upper_body"])
        for name in TASK_MOTIONS:
            with self.subTest(task=name):
                task = resolve_task(name)
                self.assertTrue(task["command"]["use_motion_upper_body"])
                self.assertEqual(task["command"]["upper_motion_probability"], 1.0)
                self.assertFalse(task["command"]["require_reference_contact_mask"])
                self.assertEqual(task["observation"], base["observation"])
                self.assertEqual(task["input"], base["input"])
                self.assertEqual(task["sim"], base["sim"])
                self.assertEqual(task["reward"], base["reward"])
                self.assertEqual(task["termination"], base["termination"])
                self.assertEqual(task["robot"], base["robot"])

    def test_dataset_manifests_use_asset_joint_order_and_local_model(self):
        tree = ast.parse((PROJECT_DIR / "mimic_lite/assets/l0_v2.py").read_text())
        joints = next(ast.literal_eval(node.value) for node in tree.body
                      if isinstance(node, ast.Assign) and any(
                          isinstance(t, ast.Name) and t.id == "L0_V2_JOINT_NAMES"
                          for t in node.targets))
        for action_id in {value[0] for value in TASK_MOTIONS.values()}:
            with self.subTest(action=action_id):
                folder = REPO_ROOT / "dataset" / action_id
                if not (folder / "manifest.json").is_file():
                    self.skipTest(f"Local dataset is supplied separately: {folder}")
                manifest = json.loads((folder / "manifest.json").read_text())
                self.assertEqual(manifest["qpos_names"][7:], joints)
                self.assertEqual(manifest["qpos_dim"], 28)
                self.assertEqual(manifest["timestep"], 0.02)
                self.assertEqual(manifest["num_motions"], len(list(folder.glob("*.npz"))))
                self.assertEqual(manifest["motions_subdir"], ".")
                self.assertTrue((folder / manifest["mjcf"]).is_file())


if __name__ == "__main__":
    unittest.main()
