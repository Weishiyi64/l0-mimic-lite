"""User-run regression gates for heterogeneous batching and live parameters."""
from pathlib import Path
import os
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT), str(PROJECT.parents[1])]
os.environ.setdefault("MIMIC_LITE_LOCAL_ASSETS_ONLY", "1")
import active_adaptation as aa
if not aa._BACKEND_SET:
    aa.set_backend("mjlab")

from mjlab.actuator import ActuatorCmd, IdealPdActuator
from active_adaptation.assets.asset_cfg import EntityCfg
from mimic_lite.assets.actuator_submit import (
    PARAMETERS, batched_effort, bind_parameters, configure_entity, partition_groups,
)
from mimic_lite.assets.l0_v5 import MOTOR_TABLES
from mimic_lite.assets.tn_actuator import TnMotorActuator, tn_graph_data


def fixture(num_envs=32, device="cpu"):
    widths = [2, 2, 2, 2, 2, 2, 4, 2, 3]
    tables = list(MOTOR_TABLES.values())
    acts = []
    offset = 0
    for i, width in enumerate(widths):
        act = object.__new__(TnMotorActuator)
        act.cfg = SimpleNamespace(tn_table=tables[i % len(tables)],
                                  tn_torque_scale_range=(.7, 1.3))
        act._target_names = [f"j{j}" for j in range(offset, offset + width)]
        act._delay_buffer = None
        act._compute_pd_tn = None
        shape = (num_envs, width)
        act._joint_vel = torch.zeros(shape, device=device)
        for key in PARAMETERS:
            setattr(act, key, torch.rand(shape, device=device) + .1)
        act.stiffness *= 200
        act.damping *= 10
        act.force_limit *= 100
        acts.append(act)
        offset += width
    return acts


class ActuatorSubmitTests(unittest.TestCase):
    def test_partition_keeps_groups_whole_and_balances_l0(self):
        self.assertEqual(partition_groups([2, 2, 2, 2, 2, 2, 4, 2, 3]), (5, 10))
        for widths in ([], [2], [2, 0], [-1, 2]):
            with self.assertRaises(ValueError):
                partition_groups(widths)

    def test_disabled_path_returns_original_configuration(self):
        cfg = EntityCfg()
        self.assertIs(configure_entity(cfg, {}), cfg)
        self.assertIs(configure_entity(cfg, {"actuator_submit_mode": "groups"}), cfg)
        for options in ({"actuator_submit_mode": "typo"},
                        {"actuator_cpu_ids": [0, 1]},
                        {"actuator_submit_mode": "two_group_dual", "actuator_cpu_ids": [1, 1]}):
            with self.assertRaises(ValueError):
                configure_entity(cfg, options)

    def test_enabled_mode_preflights_native_build_before_entity_allocation(self):
        cfg = EntityCfg()
        with patch("mimic_lite.assets.native_submit.load_submit_extension") as preflight:
            selected = configure_entity(cfg, {"actuator_submit_mode": "two_group_serial"})
            preflight.assert_called_once_with()
            self.assertEqual(selected.submit_mode, "two_group_serial")
            self.assertIs(selected.articulation, cfg.articulation)
        with patch("mimic_lite.assets.native_submit.load_submit_extension",
                   side_effect=RuntimeError("C++ compiler failed")):
            with self.assertRaisesRegex(RuntimeError, r"C\+\+ compiler failed"):
                configure_entity(cfg, {"actuator_submit_mode": "two_group_dual"})

    def test_existing_parameter_setters_and_reset_update_packed_storage(self):
        acts = fixture()
        packed = bind_parameters(acts)
        before = {key: value.clone() for key, value in packed.items()}
        acts[3].set_gains(slice(0, 4), kp=torch.full((4, 2), 7.),
                          kd=torch.full((4, 2), .25))
        acts[3].set_effort_limit(slice(0, 4), torch.full((4, 2), .5))
        torch.manual_seed(123)
        acts[3].reset(slice(0, 4))
        for key in PARAMETERS:
            torch.testing.assert_close(packed[key][:, :6], before[key][:, :6], rtol=0, atol=0)
            torch.testing.assert_close(packed[key][:, 8:], before[key][:, 8:], rtol=0, atol=0)
            torch.testing.assert_close(packed[key][4:], before[key][4:], rtol=0, atol=0)
        self.assertTrue((packed["stiffness"][:4, 6:8] == 7.).all())
        self.assertTrue((packed["damping"][:4, 6:8] == .25).all())
        self.assertTrue((packed["force_limit"][:4, 6:8] == .5).all())
        self.assertTrue(((packed["_tn_torque_scale"][:4, 6:8] >= .7) &
                         (packed["_tn_torque_scale"][:4, 6:8] <= 1.3)).all())
        packed["stiffness"][:, 6:8] = 19.
        self.assertTrue((acts[3].stiffness == 19.).all())

    def compare_heterogeneous(self, num_envs, device, compiled=False, boundaries=False):
        torch.manual_seed(73)
        acts = fixture(num_envs, device)
        params = bind_parameters(acts)
        joint_ids = torch.randperm(21, device=device)
        q_ids = torch.randperm(28, device=device)[:21]
        v_ids = torch.randperm(27, device=device)[:21]
        qpos = torch.randn(num_envs, 28, device=device)
        qvel = torch.randn(num_envs, 27, device=device) * 80
        if boundaries:
            offset = 0
            for act in acts:
                knots = torch.tensor(act.cfg.tn_table.speed, dtype=torch.float32, device=device)
                knots = torch.cat((torch.nextafter(knots, torch.full_like(knots, -torch.inf)),
                                   knots, torch.nextafter(knots, torch.full_like(knots, torch.inf))))
                knots = torch.cat((knots, -knots))
                samples = knots.repeat((num_envs + len(knots) - 1) // len(knots))[:num_envs]
                for _ in act.target_names:
                    qvel[:, v_ids[offset]] = samples
                    offset += 1
        targets = [torch.randn(num_envs, 21, device=device) for _ in range(3)]
        tables = [tn_graph_data(act.cfg.tn_table, device) for act in acts]
        segments = torch.cat([table.segments[:, None].expand(-1, len(act.target_names), -1)
                              for act, table in zip(acts, tables)], dim=1)
        maximum = torch.cat([table.max_speed.expand(len(act.target_names))
                             for act, table in zip(acts, tables)])
        function = batched_effort
        if compiled:
            function = torch.compile(function, fullgraph=True, dynamic=False,
                                     options={"emulate_precision_casts": True,
                                              "emulate_divison_rounding": True})
        for changed in (False, True):
            if changed:
                acts[0].set_gains(slice(None), kp=torch.full_like(acts[0].stiffness, 17.))
                acts[-1].set_effort_limit(slice(None), torch.full_like(acts[-1].force_limit, .2))
                acts[4]._tn_torque_scale[:] = .37
            outputs = []
            for lanes in (slice(0, 10), slice(10, 21)):
                outputs.append(function(qpos, qvel, *targets,
                    *(params[key][:, lanes] for key in PARAMETERS),
                    joint_ids[lanes], q_ids[lanes], v_ids[lanes], segments[:, lanes], maximum[lanes]))
            actual = torch.cat(outputs, dim=1)
            expected, offset = [], 0
            for act in acts:
                lanes = slice(offset, offset + len(act.target_names))
                cmd = ActuatorCmd(*(target[:, joint_ids[lanes]] for target in targets),
                                  qpos[:, q_ids[lanes]], qvel[:, v_ids[lanes]])
                act._joint_vel.copy_(cmd.vel)
                expected.append(IdealPdActuator.compute(act, cmd))
                offset += len(act.target_names)
            torch.testing.assert_close(actual, torch.cat(expected, dim=1),
                                       rtol=1e-6 if compiled else 0,
                                       atol=1e-5 if compiled else 0)

    def test_noncanonical_state_and_control_order_matches_original_motors(self):
        self.compare_heterogeneous(32, "cpu")

    def test_heterogeneous_tn_knots_cutoffs_and_both_directions(self):
        self.compare_heterogeneous(256, "cpu", boundaries=True)

    @unittest.skipUnless(os.environ.get("MIMIC_LITE_TEST_CUDA") == "1", "Explicit CUDA gate")
    def test_compiled_two_batch_gains_remain_live_at_both_environment_counts(self):
        for num_envs in (16, 4096):
            with self.subTest(num_envs=num_envs):
                self.compare_heterogeneous(num_envs, "cuda", compiled=True, boundaries=True)


if __name__ == "__main__":
    unittest.main()
