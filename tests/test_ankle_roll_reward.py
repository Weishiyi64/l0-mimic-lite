"""Contact-weighted ankle-link world-roll parity with LeggedLab."""
import unittest
from types import SimpleNamespace

import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg
from src.tasks.amp_loco.mdp.rewards import ankle_roll_link_world_roll, ankle_roll_link_world_pitch


class AnkleRollRewardTest(unittest.TestCase):
    quaternion_axis = 1
    reward_func = staticmethod(ankle_roll_link_world_roll)
    def setUp(self):
        self.angles = torch.tensor([[0.2, -0.4], [-0.3, 0.5]])
        quat = torch.zeros(2, 2, 4)
        quat[..., 0] = torch.cos(self.angles / 2)
        quat[..., self.quaternion_axis] = torch.sin(self.angles / 2)
        self.force = torch.zeros(2, 2, 3)
        self.history = torch.zeros(2, 2, 3, 3)
        data = SimpleNamespace(force=self.force, force_history=self.history)
        self.env = SimpleNamespace(scene={
            'robot': SimpleNamespace(data=SimpleNamespace(body_link_quat_w=quat)),
            'contact': SimpleNamespace(data=data),
        })
        self.asset = SceneEntityCfg('robot', body_ids=[0, 1])

    def reward(self, **kwargs):
        return self.reward_func(
            self.env, self.asset, sensor_name='contact', **kwargs)

    def test_contact_history_threshold_and_air_scale(self):
        self.history[0, 0, 2, 2] = 2.0  # Earlier substep still counts.
        self.history[0, 1, 0, 2] = 1.0  # Exactly threshold is airborne.
        self.history[1, 0, 0, 2] = 0.5
        self.history[1, 1, 0, 2] = 2.0
        cost = self.reward(contact_scale=1., air_scale=.02)
        torch.testing.assert_close(-10 * cost, torch.tensor([-2.08, -5.06]))

    def test_contact_only_and_uniform_cost(self):
        self.history[0, 0, 1, 2] = 2.
        torch.testing.assert_close(self.reward(only_in_contact=True), torch.tensor([.2, 0.]))
        torch.testing.assert_close(self.reward(), self.angles.abs().sum(dim=1))

    def test_current_force_fallback_uses_force_norm(self):
        self.env.scene['contact'].data.force_history = None
        self.force[0, 0] = torch.tensor([.8, .8, 0.])
        expected = torch.tensor([.2 + .4 * .02, (.3 + .5) * .02])
        torch.testing.assert_close(self.reward(air_scale=.02), expected)


class AnklePitchRewardTest(AnkleRollRewardTest):
    quaternion_axis = 2
    reward_func = staticmethod(ankle_roll_link_world_pitch)

    def setUp(self):
        super().setUp()
        self.command = torch.tensor([[0., 0., 1.], [0., 0., -1.]])
        self.env.command_manager = SimpleNamespace(get_command=lambda _: self.command)

    def test_pitch_only_applies_to_in_place_turning_commands(self):
        for command in [[0., 0., 0.], [.5, 0., 1.], [0., .2, 1.],
                        [.1, 0., 1.], [0., 0., .3]]:
            self.command[:] = torch.tensor(command)
            torch.testing.assert_close(self.reward(), torch.zeros(2))
        for yaw_rate in [-1., 1.]:
            self.command[:] = torch.tensor([.02, .02, yaw_rate])
            torch.testing.assert_close(self.reward(), self.angles.abs().sum(dim=1))

    def test_pure_roll_does_not_produce_pitch_penalty(self):
        quat = self.env.scene['robot'].data.body_link_quat_w
        quat[..., 1] = quat[..., 2].clone()
        quat[..., 2] = 0.
        torch.testing.assert_close(self.reward(), torch.zeros(2))

    def test_swapping_feet_and_mirroring_preserves_pitch_cost(self):
        self.history[0, 0, 0, 2] = 2.
        expected = self.reward(air_scale=.02)
        data = self.env.scene['robot'].data
        quat = data.body_link_quat_w.flip(1).clone()
        quat[..., 1] *= -1
        quat[..., 3] *= -1
        data.body_link_quat_w = quat
        self.env.scene['contact'].data.force_history = self.history.flip(1)
        torch.testing.assert_close(self.reward(air_scale=.02), expected)


if __name__ == '__main__':
    unittest.main()
