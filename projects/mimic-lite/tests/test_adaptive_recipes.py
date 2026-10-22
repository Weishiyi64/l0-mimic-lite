"""Adaptive recipes must compose from delivered files without local run archives."""

import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf


RECIPES = Path(__file__).resolve().parents[1] / "cfg/recipes"


class AdaptiveRecipeTests(unittest.TestCase):
    def test_clean_checkout_needs_no_archived_configuration(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            configs = root / "cfg"
            configs.mkdir()
            for name in ("l0_act0002_recovery_source", "l0_act0002_adaptive_continue",
                         "l0_act0002_adaptive_from_base"):
                shutil.copy2(RECIPES / f"{name}.yaml", configs)
            with patch.dict(os.environ, {"L0_REPO_ROOT": str(root),
                                        "L0_BASE_EXP": str(root / "base"),
                                        "L0_CONTINUE_EXP": str(root / "continue")}):
                with initialize_config_dir(config_dir=str(configs), version_base=None):
                    base = compose(config_name="l0_act0002_adaptive_from_base")
                    continued = compose(config_name="l0_act0002_adaptive_continue")
                for cfg in (base, continued):
                    OmegaConf.resolve(cfg)
                    self.assertEqual(cfg.backend, "mjlab")
                    self.assertEqual(cfg.task.robot.name, "l0_v5_wbc_pd")
                    self.assertEqual(cfg.checkpoint_load_mode, "transfer")
                    self.assertFalse(cfg.training_control.stop_on_target)
                    self.assertFalse(cfg.training_control.stop_on_score_regression)
                    self.assertTrue(cfg.training_control.early_stop)
                    self.assertTrue(cfg.training_control.select_best)
                    self.assertEqual(cfg.training_control.eval_every_iters, 50)
                    self.assertNotIn("eval_checkpoint_interval", cfg.training_control)
                    self.assertNotIn("eval_seed_workers", cfg.training_control)
                    self.assertEqual(cfg.task.command.motion_cfgs.act_0002.path,
                                     str(root / "dataset/ACT-0002"))
                    self.assertNotIn("/home/luvbot", OmegaConf.to_yaml(cfg))
                self.assertEqual(base.task, continued.task)
                self.assertEqual(base.total_iters, 5000)
                self.assertEqual(base.training_control.min_iters, 2000)
                self.assertEqual(continued.total_iters, 3500)
                self.assertEqual(continued.training_control.min_iters, 1200)
                self.assertEqual(base.algo.policy_lr, base.algo.adaptive_lr_max)
                self.assertEqual(continued.algo.policy_lr, 5e-6)


if __name__ == "__main__":
    unittest.main()
