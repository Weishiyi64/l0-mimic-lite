"""PD/TN equivalence, live randomization, and opt-in graph fusion contracts.

Set MIMIC_LITE_TEST_CUDA=1 to also run the compiled CUDA acceptance cases.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import torch

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT), str(PROJECT.parents[1])]

import active_adaptation as aa

if not aa._BACKEND_SET:
    aa.set_backend("mjlab")

from mjlab.actuator import ActuatorCmd
from mimic_lite.assets.l0_v5 import L0_V5_WBC_PD_CFG, MOTOR_TABLES
from mimic_lite.assets.tn_actuator import (
    TnMotorActuator,
    compiled_pd_tn_effort,
    pd_tn_effort,
    tn_graph_data,
)


def actuator_fixture(table, shape, device="cpu"):
    """Use the installed MJLab PD implementation as the independent reference."""
    act = object.__new__(TnMotorActuator)
    act.cfg = SimpleNamespace(tn_table=table, tn_torque_scale_range=None)
    act._compute_pd_tn = None
    act._tn_graph_data = tn_graph_data(table, device)
    act._joint_vel = torch.zeros(shape, device=device)
    act._tn_torque_scale = torch.rand(shape, device=device) * 0.6 + 0.7
    act.stiffness = torch.rand(shape, device=device) * 200
    act.damping = torch.rand(shape, device=device) * 10
    act.force_limit = torch.rand(shape, device=device) * 100
    cmd = ActuatorCmd(
        position_target=torch.randn(shape, device=device),
        velocity_target=torch.randn(shape, device=device),
        effort_target=torch.randn(shape, device=device) * 20,
        pos=torch.randn(shape, device=device),
        vel=torch.randn(shape, device=device) * table.max_speed,
    )
    return act, cmd


def graph_args(act, cmd):
    return (
        cmd.position_target, cmd.velocity_target, cmd.effort_target, cmd.pos,
        cmd.vel, act.stiffness, act.damping, act.force_limit,
        act._tn_torque_scale, act._tn_graph_data,
    )


def boundary_velocities(table, device="cpu"):
    knots = torch.tensor(table.speed, dtype=torch.float32, device=device)
    below = torch.nextafter(knots, torch.full_like(knots, -torch.inf))
    above = torch.nextafter(knots, torch.full_like(knots, torch.inf))
    samples = torch.cat((below, knots, above))
    return torch.cat((samples, -samples)).reshape(-1, 1)


class PdTnTests(unittest.TestCase):
    def test_all_tables_match_installed_pd_with_feedforward(self):
        torch.manual_seed(42)
        for name, table in MOTOR_TABLES.items():
            with self.subTest(motor=name):
                act, cmd = actuator_fixture(table, (1024, 4))
                expected = act.compute(cmd)
                actual = pd_tn_effort(*graph_args(act, cmd))
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_every_tn_knot_and_cutoff_in_both_directions(self):
        for name, table in MOTOR_TABLES.items():
            with self.subTest(motor=name):
                velocities = boundary_velocities(table)
                act, cmd = actuator_fixture(table, velocities.shape)
                cmd.vel = velocities
                actual = pd_tn_effort(*graph_args(act, cmd))
                torch.testing.assert_close(actual, act.compute(cmd), rtol=0, atol=0)
                cutoff = velocities.abs() >= table.max_speed
                self.assertEqual(torch.count_nonzero(actual[cutoff]).item(), 0)

    def test_live_gains_limits_and_scale_are_not_frozen(self):
        act, cmd = actuator_fixture(next(iter(MOTOR_TABLES.values())), (32, 3))
        first = pd_tn_effort(*graph_args(act, cmd)).clone()
        act.set_gains(slice(0, 16), kp=torch.full((16, 3), 2.0),
                      kd=torch.full((16, 3), 0.5))
        act.set_effort_limit(slice(0, 16), torch.full((16, 3), 0.1))
        act._tn_torque_scale[:16] = 0.5
        actual = pd_tn_effort(*graph_args(act, cmd))
        torch.testing.assert_close(actual, act.compute(cmd), rtol=0, atol=0)
        self.assertFalse(torch.equal(actual[:16], first[:16]))
        torch.testing.assert_close(actual[16:], first[16:], rtol=0, atol=0)

    def test_partial_tn_reset_does_not_accumulate(self):
        act, _ = actuator_fixture(next(iter(MOTOR_TABLES.values())), (8, 2))
        act.cfg.tn_torque_scale_range = (0.8, 1.2)
        # Actuator.reset only handles command-delay buffers, which this fixture
        # does not create. Exercise it with delay disabled, as in the L0 asset.
        act._delay_buffer = None
        before = act._tn_torque_scale.clone()
        for _ in range(3):
            act.reset(slice(0, 4))
            self.assertTrue(((act._tn_torque_scale[:4] >= 0.8) &
                             (act._tn_torque_scale[:4] <= 1.2)).all())
            torch.testing.assert_close(act._tn_torque_scale[4:], before[4:])
        act.cfg.tn_torque_scale_range = None
        act.reset(slice(0, 4))
        torch.testing.assert_close(act._tn_torque_scale[:4], torch.ones((4, 2)))

    def test_asset_and_task_default_to_original_path(self):
        from omegaconf import OmegaConf
        for cfg in L0_V5_WBC_PD_CFG.actuators.values():
            self.assertFalse(cfg.mjlab().fuse_pd_tn)
        cfg = OmegaConf.load(PROJECT / "cfg/task/tracking-base-l0.yaml")
        self.assertFalse(cfg.sim.fuse_pd_tn)

    def test_backend_opt_in_and_unsupported_asset(self):
        from active_adaptation.envs.backends.mjlab.env import MjlabBackendEnv
        from omegaconf import OmegaConf
        backend = SimpleNamespace(cfg=OmegaConf.create({"sim": {"fuse_pd_tn": True}}))
        cfgs = tuple(cfg.mjlab() for cfg in L0_V5_WBC_PD_CFG.actuators.values())
        asset = SimpleNamespace(articulation=SimpleNamespace(actuators=cfgs))
        MjlabBackendEnv._configure_pd_tn_fusion(backend, asset)
        self.assertTrue(all(cfg.fuse_pd_tn for cfg in cfgs))
        with self.assertRaisesRegex(ValueError, "requires PD/TN"):
            MjlabBackendEnv._configure_pd_tn_fusion(
                backend, SimpleNamespace(articulation=None)
            )


@unittest.skipUnless(os.environ.get("MIMIC_LITE_TEST_CUDA") == "1", "CUDA opt-in")
class CompiledPdTnTests(unittest.TestCase):
    @torch.inference_mode()
    def test_compiled_all_tables_boundaries_and_environment_counts(self):
        self.assertTrue(torch.cuda.is_available())
        graph = compiled_pd_tn_effort()
        torch.manual_seed(42)
        for name, table in MOTOR_TABLES.items():
            for shape in ((16, 2), (4096, 4), (16, 3)):
                with self.subTest(motor=name, shape=shape):
                    act, cmd = actuator_fixture(table, shape, "cuda")
                    expected = act.compute(cmd)
                    act._compute_pd_tn = graph
                    actual = act.compute(cmd)
                    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-5)
                    # In-place randomization after compilation must stay live.
                    act.set_gains(slice(None), kp=act.stiffness * 0.8,
                                  kd=act.damping * 1.2)
                    act.set_effort_limit(slice(None), act.force_limit * 0.7)
                    act._tn_torque_scale.mul_(0.9)
                    actual = act.compute(cmd)
                    act._compute_pd_tn = None
                    torch.testing.assert_close(actual, act.compute(cmd), rtol=1e-6, atol=1e-5)
            velocity = boundary_velocities(table, "cuda")
            act, cmd = actuator_fixture(table, velocity.shape, "cuda")
            cmd.vel = velocity
            torch.testing.assert_close(graph(*graph_args(act, cmd)), act.compute(cmd),
                                       rtol=1e-6, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
