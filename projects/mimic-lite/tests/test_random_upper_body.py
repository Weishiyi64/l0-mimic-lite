"""Actual hybrid-command methods on CPU, with only parent simulator hooks stubbed."""

from contextlib import redirect_stdout
import io
from pathlib import Path
import re
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
import active_adaptation as aa

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
if not aa._BACKEND_SET:
    aa.set_backend("mjlab")

from mimic_lite.assets.l0_v5 import L0_V2_JOINT_NAMES, L0_V5_MJCF
from mimic_lite.tasks import command as module
from mimic_lite.tasks.command import HybridRandomJointTracking as Hybrid, RobotTracking
from mimic_lite.tasks.rewards.track import L0_HYBRID_ARM_JOINT_NAMES, L0_HYBRID_NECK_JOINT_NAMES
from mimic_lite.tasks.rewards.upper_body_fk import UpperBodyFK
from mimic_lite_learning.training_control import uses_random_upper

JOINTS = list(L0_V2_JOINT_NAMES)
UPPER = [name for name in JOINTS if name in (*L0_HYBRID_ARM_JOINT_NAMES, *L0_HYBRID_NECK_JOINT_NAMES)]
LOWER = [name for name in JOINTS if name not in UPPER]
CASES = [(None, False, True), (None, True, False), (0., True, True), (.5, True, True),
         (.9979, True, True), (.998, True, True), (.9981, False, False),
         (.999, False, False), (1., False, False), (1., True, False)]
RANDOM_FIELDS = ("_random_prev_goal", "_random_start", "_random_goal", "_random_next_goal",
                 "_random_prev_duration", "_random_duration", "_random_next_duration", "_random_elapsed")
REFRESH_UPPER_OBSERVATIONS = Hybrid._refresh_hybrid_upper_body_obs


def parent_init(self, env, **kwargs):
    self.env, self.asset = env, env.asset
    self.replay_motion, self.record_motion = False, False
    self.tracking_joint_names, self.tracking_body_names = JOINTS, ["base_link"]
    self.root_body_name = "base_link"
    self.all_env_ids = torch.arange(env.num_envs)
    self.future_steps = torch.tensor([-8, -4, -2, 0, 1, 2, 3, 4])
    self.parent_steps, self.parent_resets = 0, []
    reference = torch.arange(8 * 21).reshape(1, 8, 21).float() * .001
    self.motion_position = reference.expand(env.num_envs, -1, -1).clone()
    self.motion_velocity = torch.full_like(self.motion_position, .05)


def parent_refresh(self):
    self.ref_joint_pos_future_ = self.motion_position.clone()
    self.ref_joint_vel_future_ = self.motion_velocity.clone()


def parent_reset(self, env_ids, reset_td=None):
    self.parent_resets.append(env_ids.clone())


def parent_step(self):
    self.parent_steps += 1


def find_joints(asset, patterns):
    names = [name for name in JOINTS if any(re.fullmatch(pattern, name) for pattern in patterns)]
    return [JOINTS.index(name) for name in names], names


class RandomUpperBodyTests(unittest.TestCase):
    def setUp(self):
        for owner, name, value in (
            (RobotTracking, "__init__", parent_init),
            (RobotTracking, "_refresh_future_buffers", parent_refresh),
            (RobotTracking, "sample_init", parent_reset),
            (RobotTracking, "step", parent_step),
            (Hybrid, "_setup_hybrid_upper_bodies", lambda c: setattr(c, "diff_body_names", ["base_link"])),
            (module, "find_joints", find_joints),
        ):
            patcher = patch.object(owner, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.obs = patch.object(Hybrid, "_refresh_hybrid_upper_body_obs", autospec=True).start()
        self.addCleanup(patch.stopall)

    def make(self, probability, motion, n=16, call_update=False):
        limits = torch.tensor([-3., 3.]).expand(1, 21, 2).clone()
        asset = SimpleNamespace(data=SimpleNamespace(joint_pos_limits=limits), write_joint_state_to_sim=Mock())
        env = SimpleNamespace(num_envs=n, device="cpu", step_dt=.02, training=True, current_iter=0, asset=asset)
        with redirect_stdout(io.StringIO()):
            return Hybrid(env, random_joint_names=UPPER, lower_joint_names=LOWER,
                          arm_joint_names=list(L0_HYBRID_ARM_JOINT_NAMES),
                          neck_joint_names=list(L0_HYBRID_NECK_JOINT_NAMES),
                          random_joint_ranges={name: (-1., 1.) for name in UPPER},
                          upper_motion_probability=probability, use_motion_upper_body=motion,
                          curriculum_success_windows=1, call_update=call_update)

    def test_pure_motion_constructor_still_initializes_reference_and_update(self):
        with patch.object(Hybrid, "_reset_random_trajectory", side_effect=AssertionError("random init")), \
                patch.object(Hybrid, "_read_current_robot_state") as read, patch.object(Hybrid, "update") as update:
            command = self.make(1., False, call_update=True)
        read.assert_called_once()
        update.assert_called_once()
        torch.testing.assert_close(command.ref_joint_pos_future_, command.motion_position)

    def test_thresholds_and_training_control_match_actual_constructor_and_reset(self):
        reset_method = Hybrid._reset_random_trajectory
        for probability, motion, random_upper in CASES:
            with self.subTest(probability=probability, motion=motion):
                with patch.object(Hybrid, "_reset_random_trajectory", autospec=True, side_effect=reset_method) as reset:
                    command = self.make(probability, motion)
                    self.assertEqual(reset.called, random_upper)
                cfg = {"upper_motion_probability": probability, "use_motion_upper_body": motion}
                self.assertEqual(uses_random_upper(cfg), random_upper)
                command.sample_init(torch.arange(command.num_envs))
                if not random_upper:
                    self.assertIsNone(command.upper_motion_probability)
                    self.assertTrue(command.use_motion_upper_body)
                    self.assertTrue(command.upper_motion_mask.all())
                    command.asset.write_joint_state_to_sim.assert_not_called()
                else:
                    self.assertEqual(command.upper_motion_probability, probability)

    def test_illegal_probabilities_are_rejected_before_normalization(self):
        for probability in (-.1, 1.0001, float("nan"), float("inf"), -float("inf")):
            with self.subTest(probability=probability), self.assertRaisesRegex(ValueError, "probability"):
                self.make(probability, False)

    def test_pure_motion_skips_all_random_work_but_runs_parent_and_observation_hooks(self):
        forbidden = ("_reset_random_trajectory", "_sample_random_targets", "_evaluate_random_trajectory",
                     "_advance_random_trajectory")
        for probability, motion in ((None, True), (.9981, False), (.999, False), (1., False)):
            with self.subTest(probability=probability):
                patches = [patch.object(Hybrid, name, side_effect=AssertionError(name)) for name in forbidden]
                for patcher in patches:
                    patcher.start()
                try:
                    command = self.make(probability, motion)
                    before = {name: getattr(command, name).clone() for name in RANDOM_FIELDS}
                    for _ in range(3):
                        command.step()
                        command._refresh_future_buffers()
                    command.sample_init(torch.tensor([1, 5]), {"terminated": torch.tensor([True, False])})
                    command._resample_next_targets_after_promotion()
                    command.env.current_iter = 32
                    command._curriculum_window[:] = torch.tensor([16., 16., 16., 16., 16., 0., 16.])
                    with redirect_stdout(io.StringIO()):
                        command._maybe_advance_curriculum()
                    self.assertEqual(command.position_scale, .15)
                    command.env.training = False
                    with redirect_stdout(io.StringIO()):
                        command._ensure_evaluation_curriculum()
                    self.assertEqual(command.position_scale, 1.)
                    self.assertEqual(command.parent_steps, 3)
                    self.assertTrue(torch.equal(command.parent_resets[-1], torch.tensor([1, 5])))
                    command.asset.write_joint_state_to_sim.assert_not_called()
                    self.obs.assert_called()
                    for name, value in before.items():
                        self.assertTrue(torch.equal(getattr(command, name), value), name)
                    self.assertTrue(torch.equal(command.ref_joint_pos_future_, command.motion_position))
                    self.assertTrue(torch.equal(command.ref_joint_vel_future_, command.motion_velocity))
                finally:
                    for patcher in reversed(patches):
                        patcher.stop()

    def test_mixed_mode_preserves_episode_modes_partial_reset_and_random_references(self):
        torch.manual_seed(42)
        command = self.make(.5, True, n=512)
        command.sample_init(torch.arange(512))
        mask = command.upper_motion_mask.clone()
        self.assertTrue(.4 < mask.float().mean() < .6)
        self.assertTrue(torch.equal(command.asset.write_joint_state_to_sim.call_args.kwargs["env_ids"],
                                    torch.where(~mask)[0]))
        for _ in range(3):
            command.step()
        random_pos, random_vel = command._evaluate_random_trajectory()
        command._refresh_future_buffers()
        self.assertTrue(torch.equal(command.upper_motion_mask, mask))
        lower, upper = command.lower_joint_indices_tracking, command.random_joint_indices_tracking
        torch.testing.assert_close(command.ref_joint_pos_future_[..., lower], command.motion_position[..., lower])
        torch.testing.assert_close(command.ref_joint_vel_future_[..., lower], command.motion_velocity[..., lower])
        torch.testing.assert_close(command.ref_joint_pos_future_[mask], command.motion_position[mask])
        torch.testing.assert_close(command.ref_joint_pos_future_[~mask][..., upper], random_pos[~mask])
        torch.testing.assert_close(command.ref_joint_vel_future_[~mask][..., upper], random_vel[~mask])
        previous = {name: getattr(command, name)[16:].clone() for name in RANDOM_FIELDS}
        command.sample_init(torch.arange(16))
        self.assertTrue(torch.equal(command.upper_motion_mask[16:], mask[16:]))
        for name, value in previous.items():
            self.assertTrue(torch.equal(getattr(command, name)[16:], value), name)

    def test_p1_fixed_reference_matches_old_masked_path_and_real_upper_fk_is_finite(self):
        command = self.make(1., False)
        command._refresh_future_buffers()
        position, velocity = command.ref_joint_pos_future_.clone(), command.ref_joint_vel_future_.clone()
        command.upper_motion_probability = 1.  # Exercise the old masked path on identical buffers/state.
        command._refresh_future_buffers()
        torch.testing.assert_close(command.ref_joint_pos_future_, position)
        torch.testing.assert_close(command.ref_joint_vel_future_, velocity)
        fk = UpperBodyFK(L0_V5_MJCF, "cpu")
        root = torch.zeros(16, 8, 3)
        quat = torch.zeros(16, 8, 4)
        quat[..., 0] = 1
        arms = torch.tensor([JOINTS.index(name) for name in L0_HYBRID_ARM_JOINT_NAMES])
        neck = torch.tensor([JOINTS.index(name) for name in L0_HYBRID_NECK_JOINT_NAMES])
        reference, orientation = fk(root, quat, position[..., arms].reshape(16, 8, 2, 3), position[..., neck])
        self.assertEqual(tuple(position.shape), (16, 8, 21))
        self.assertEqual(tuple(reference.shape), (16, 8, 3, 3))
        self.assertTrue(torch.isfinite(reference).all() and torch.isfinite(orientation).all())
        command.upper_body_fk = Mock(wraps=fk)
        command.hybrid_arm_joint_indices_tracking, command.hybrid_neck_joint_indices_tracking = arms, neck
        command.ref_root_pos_future_w, command.ref_root_quat_future_w = root, quat
        command.ref_anchor_pos_future_w, command.ref_anchor_quat_future_w = root, quat
        command.robot_anchor_pos_w, command.robot_anchor_quat_w = root[:, 3], quat[:, 3]
        command.robot_hybrid_upper_body_pos_w = reference[:, 3]
        command.robot_hybrid_upper_body_quat_w = orientation[:, 3]
        command.robot_hybrid_upper_body_lin_vel_w = torch.zeros(16, 3, 3)
        command.robot_hybrid_upper_body_ang_vel_w = torch.zeros(16, 3, 3)
        command.obs_current_step_index, command.diff_future_step_indices = 3, torch.arange(8)
        command.diff_body_pos_future_local = torch.zeros(16, 8, 1, 3)
        command.diff_body_ori_future_local_matrix = torch.zeros(16, 8, 1, 3, 3)
        command.diff_body_lin_vel_future = torch.zeros(16, 8, 1, 3)
        command.diff_body_ang_vel_future = torch.zeros(16, 8, 1, 3)
        # Run the real observation math eagerly; compilation is outside this CPU branch test.
        eager = module._compute_body_diff_obs._torchdynamo_orig_callable
        with patch.object(module, "_compute_body_diff_obs", eager):
            REFRESH_UPPER_OBSERVATIONS(command)
        command.upper_body_fk.assert_called_once()
        self.assertEqual(tuple(command.diff_body_pos_future_local.shape), (16, 8, 4, 3))
        for value in (command.diff_body_pos_future_local, command.diff_body_ori_future_local_matrix,
                      command.diff_body_lin_vel_future, command.diff_body_ang_vel_future):
            self.assertTrue(torch.isfinite(value).all())


if __name__ == "__main__":
    unittest.main()
