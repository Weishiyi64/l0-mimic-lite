"""Reference geometry, support gates and opt-in Stage3 behavior."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT.parent.parent)]

import active_adaptation as aa
aa.set_backend("mjlab")
import mujoco
import numpy as np
import torch
import yaml

from mimic_lite.tasks.rewards import reference_com
from mimic_lite.tasks.rewards.reference_fk import ReferenceFK, rotate, shaped_reward
from mimic_lite_learning.ppo import PPOConfig, PPOPolicy


class ReferenceCoMTests(unittest.TestCase):
    def test_reference_allowance_and_wrong_support(self):
        actual = torch.tensor([[0.0], [0.03], [0.08], [0.15], [0.08]])
        reference = torch.tensor([[0.0], [0.0], [0.08], [0.08], [0.08]])
        same = torch.tensor([[True], [True], [True], [True], [False]])
        result = shaped_reward(actual, reference, same, 0.08, 0.01)
        self.assertEqual(result[0].item(), 1)
        self.assertEqual(result[2].item(), 1)
        self.assertEqual(result[4].item(), 0)
        self.assertTrue(0 < result[1].item() < 1)
        self.assertTrue(0 < result[3].item() < 1)
        torch.testing.assert_close(
            shaped_reward(actual, torch.zeros_like(reference), torch.ones_like(same), 0.08, 0.01),
            torch.exp(-(actual - 0.01).clamp_min(0).square() / 0.08**2),
        )

    def test_contact_gate_requires_reference_side(self):
        reference = torch.tensor([[True, False]] * 4 + [[True, True]])
        actual = torch.tensor([[True, False], [False, True], [True, True], [False, False], [True, True]])
        command = SimpleNamespace(ref_body_lin_vel_w=torch.zeros(5, 2, 3))
        fixture = SimpleNamespace(
            command_manager=command, body_indices_tracking=[0, 1], body_names=['left', 'right'],
            env=SimpleNamespace(scene=SimpleNamespace(env_origins=torch.zeros(5, 3))),
            capsule_segments=None, reference_contact_height=0.015, reference_contact_speed=0.25,
            contact_sensor=None, sensor_body_ids=[0, 1],
        )
        with patch.object(reference_com, '_foot_clearance_heights', return_value=(torch.zeros(5, 2), None)), \
             patch.object(reference_com, '_reference_foot_contact_mask', return_value=reference), \
             patch.object(reference_com, '_current_in_contact', return_value=actual):
            _, active, same = reference_com.matched_polygon_com_exp._contacts(fixture)
        self.assertEqual(active.flatten().tolist(), [True, True, True, True, False])
        self.assertEqual(same.flatten().tolist(), [True, False, False, False, False])

    def test_fk_matches_mujoco_with_rotated_root_and_joint_poses(self):
        model = mujoco.MjModel.from_xml_path(
            str(ROOT.parents[1] / 'l0_v5_description/mjcf/l0.xml')
        )
        rng = np.random.default_rng(42)
        qpos = np.tile(model.qpos0, (20, 1)).astype(np.float32)
        for joint in range(model.njnt):
            adr = model.jnt_qposadr[joint]
            if model.jnt_type[joint] == mujoco.mjtJoint.mjJNT_FREE:
                qpos[:, adr:adr+3] += rng.normal(0, 0.2, (20, 3))
                quat = rng.normal(size=(20, 4)); quat /= np.linalg.norm(quat, axis=1, keepdims=True)
                qpos[:, adr+3:adr+7] = quat
            elif model.jnt_type[joint] == mujoco.mjtJoint.mjJNT_HINGE:
                qpos[:, adr] += rng.uniform(-0.5, 0.5, 20)
        positions, quats = ReferenceFK(model, 'cpu')(torch.from_numpy(qpos))
        ipos = torch.tensor(model.body_ipos, dtype=torch.float32)[None].expand(20, -1, -1)
        inertial = positions + rotate(quats, ipos)
        data = mujoco.MjData(model)
        for i, pose in enumerate(qpos):
            data.qpos[:] = pose
            mujoco.mj_kinematics(model, data)
            mujoco.mj_comPos(model, data)
            np.testing.assert_allclose(positions[i].numpy(), data.xpos, atol=2e-6)
            np.testing.assert_allclose(inertial[i].numpy(), data.xipos, atol=2e-6)

    def test_standalone_stage3_configuration(self):
        cfg = yaml.safe_load((ROOT / 'cfg/stage3_blender.yaml').read_text())
        self.assertTrue(cfg['task']['command']['use_motion_upper_body'])
        self.assertFalse(cfg['algo']['pace_enabled'])
        self.assertFalse(cfg['algo']['star_enabled'])
        self.assertTrue(cfg['algo']['freeze_rollout_vecnorm'])
        self.assertEqual(cfg['task']['reward']['loco']['swing_foot_height']['weight'], 4.0)
        self.assertEqual(cfg['task']['reward']['loco']['swing_foot_contact']['weight'], 2.0)
        self.assertEqual(cfg['total_iters'], 500)
        self.assertEqual(cfg['algo']['entropy_decay_end'], 1000)
        self.assertFalse(PPOConfig().freeze_rollout_vecnorm)

    def test_rollout_freeze_is_opt_in_without_pace(self):
        import mimic_lite_learning.ppo as module
        for enabled in [False, True]:
            cfg = PPOConfig(freeze_rollout_vecnorm=enabled, pace_enabled=False, compile=False, compile_rollout=False)
            fixture = SimpleNamespace(
                cfg=cfg, actor=object(), vecnorm=object(), dist_keys=[],
                _unwrap_ddp=lambda actor: actor,
            )
            policy = SimpleNamespace(forward=lambda: None)
            wrapped = lambda: 'frozen'
            with patch.object(module, 'Seq', return_value=policy), \
                 patch.object(module.VecNorm, 'freeze', return_value=lambda fn: wrapped) as freeze:
                result = PPOPolicy.get_rollout_policy(fixture)
            self.assertEqual(freeze.call_count, int(enabled))
            if enabled:
                self.assertEqual(result.forward(), 'frozen')

    def test_corrected_stage2_keeps_other_curriculum_schedules(self):
        folder = ROOT / 'cfg/exp/ppo'
        original = yaml.safe_load((folder / 'pace_star_roa_jump_dynamics_curriculum.yaml').read_text())
        corrected = yaml.safe_load((folder / 'pace_star_roa_mirror_heighttracking.yaml').read_text())
        old_schedule = {item['term']: item for item in original['task']['reward_weight_schedule']}
        new_schedule = {item['term']: item for item in corrected['task']['reward_weight_schedule']}
        self.assertEqual(old_schedule.keys(), new_schedule.keys())
        for name in old_schedule:
            if name != 'swing_foot_contact':
                self.assertEqual(old_schedule[name], new_schedule[name])
        self.assertTrue(all(weight == 2.0 for _, weight in new_schedule['swing_foot_contact']['points']))
        self.assertEqual(corrected['defaults'][0], '/exp/ppo/pace_star_roa_jump_dynamics_curriculum_mirror')


if __name__ == '__main__':
    unittest.main()
