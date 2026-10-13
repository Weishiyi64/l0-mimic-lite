"""CPU resource-lifetime regressions without creating a simulator or GL context."""

import ast
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import active_adaptation as aa
from omegaconf import OmegaConf
from torchrl.data import Composite, Unbounded

# Importing the backend classes requires a configured backend; no aa.init is run.
if not aa._BACKEND_SET:
    aa.set_backend("mjlab")
from active_adaptation.envs.env_base import _EnvBase


class CpuCloseProbe(_EnvBase):
    def _setup_simulation(self):
        self.scene = SimpleNamespace(num_envs=1)
        self.sim = Mock()
        self.sim.has_gui.return_value = False

    def _setup_mdp_managers(self):
        pass

    def _build_tensor_specs(self):
        stats = Composite(value=Unbounded(shape=(1, 1)), shape=(1,))
        self.reward_spec = Composite(stats=stats, shape=(1,))


class EnvironmentCleanupTests(unittest.TestCase):
    def test_successfully_initialized_environment_closes_once(self):
        with patch.object(aa, "get_backend", return_value="mjlab"):
            env = CpuCloseProbe(SimpleNamespace(num_envs=1), "cpu")
        self.assertFalse(env.is_closed)
        env.close()
        env.close()
        env.sim.close.assert_called_once()
        self.assertTrue(env.is_closed)

    def test_viewer_closes_before_simulation(self):
        with patch.object(aa, "get_backend", return_value="mjlab"):
            env = CpuCloseProbe(SimpleNamespace(num_envs=1), "cpu")
        env.sim.has_gui.return_value = True
        calls = Mock()
        calls.attach_mock(env.sim.viewer.close, "viewer")
        calls.attach_mock(env.sim.close, "simulation")
        env.close()
        self.assertEqual([call[0] for call in calls.mock_calls], ["viewer", "simulation"])

    def play_main(self, export):
        # Exercise the real entry-point control flow without Hydra or GPU setup.
        path = Path(__file__).resolve().parents[1] / "scripts/play.py"
        tree = ast.parse(path.read_text())
        main = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                    and node.name == "main")
        main.decorator_list = []
        namespace = {"DictConfig": object, "OmegaConf": OmegaConf,
                     "aa": Mock(), "parse_checkpoint_path": Mock(return_value=None),
                     "export_policy": export, "EpisodeStats": Mock()}
        exec(compile(ast.Module(body=[main], type_ignores=[]), str(path), "exec"), namespace)
        return namespace["main"]

    def run_play(self, env, export, cfg):
        main = self.play_main(export)
        policy = Mock()
        policy.get_rollout_policy.side_effect = RuntimeError("rollout setup failed")
        with patch("active_adaptation.helpers.make_env_policy", return_value=(env, policy)):
            main(OmegaConf.create(cfg))

    def test_export_only_closes_environment(self):
        env, export = Mock(), Mock()
        self.run_play(env, export, {"export_policy": True, "export_only": True})
        export.assert_called_once()
        env.close.assert_called_once()

    def test_rollout_setup_failure_closes_environment(self):
        env = Mock()
        env.reward_spec.keys.return_value = []
        with self.assertRaisesRegex(RuntimeError, "rollout setup failed"):
            self.run_play(env, Mock(), {"export_policy": False})
        env.close.assert_called_once()

    def test_interrupt_closes_environment(self):
        env = Mock()
        with self.assertRaises(KeyboardInterrupt):
            self.run_play(env, Mock(side_effect=KeyboardInterrupt), {"export_policy": True})
        env.close.assert_called_once()

    def test_export_failure_closes_environment(self):
        env = Mock()
        export = Mock(side_effect=RuntimeError("export failed"))
        with self.assertRaisesRegex(RuntimeError, "export failed"):
            self.run_play(env, export, {"export_policy": True})
        env.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
