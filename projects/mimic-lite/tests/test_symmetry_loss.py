from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
import yaml
from tensordict import TensorDict

MIMIC_LITE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = MIMIC_LITE_ROOT.parent.parent
for path in (REPO_ROOT, MIMIC_LITE_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from active_adaptation.utils.symmetry import SymmetryTransform
from mimic_lite.assets.l0_v2 import L0_V2_CFG, L0_V2_JOINT_NAMES
from mimic_lite.tasks.symmetry_loss import (
    lower_body_symmetry_loss,
    sagittal_6d_row_body_transform,
    sagittal_6d_row_transform,
    select_joint_indices,
)
from mimic_lite_learning.ppo import PPOConfig, PPOPolicy


LOWER_PATTERNS = (
    ".*_hip_.*_joint",
    ".*_knee_joint",
    ".*_ankle_.*_joint",
)
STAGE2_EXP = MIMIC_LITE_ROOT / "cfg" / "exp" / "ppo" / "pace_star_roa.yaml"
STAGE2_MIRROR_EXP = (
    MIMIC_LITE_ROOT / "cfg" / "exp" / "ppo" / "pace_star_roa_jump_dynamics_curriculum_mirror.yaml"
)


def _action_transform() -> SymmetryTransform:
    mapping = L0_V2_CFG.joint_symmetry_mapping
    ids = [L0_V2_JOINT_NAMES.index(mapping[name][1]) for name in L0_V2_JOINT_NAMES]
    signs = [mapping[name][0] for name in L0_V2_JOINT_NAMES]
    return SymmetryTransform(ids, signs)


class SymmetryLossTests(unittest.TestCase):
    def test_joint_patterns_select_the_twelve_lower_l0_joints(self):
        indices = select_joint_indices(L0_V2_JOINT_NAMES, LOWER_PATTERNS)
        names = [L0_V2_JOINT_NAMES[i] for i in indices]
        self.assertEqual(len(names), 12)
        self.assertTrue(all("hip" in n or "knee" in n or "ankle" in n for n in names))
        self.assertFalse(any("shoulder" in n or "elbow" in n or "neck" in n for n in names))

    def test_unmatched_joint_pattern_raises(self):
        with self.assertRaisesRegex(ValueError, "matched no action joints"):
            select_joint_indices(L0_V2_JOINT_NAMES, ["missing_joint"])

    def test_double_mirror_is_identity_for_action_and_6d_rows(self):
        act = _action_transform()
        loc = torch.randn(4, len(L0_V2_JOINT_NAMES))
        torch.testing.assert_close(act(act(loc)), loc)

        ori = torch.randn(3, 12)
        row_tf = sagittal_6d_row_transform(2)
        torch.testing.assert_close(row_tf(row_tf(ori)), ori)

        bodies = ["left_knee_link", "base_link", "right_knee_link"]
        body_tf = sagittal_6d_row_body_transform(
            bodies, L0_V2_CFG.spatial_symmetry_mapping
        )
        body_ori = torch.randn(2, 18)
        torch.testing.assert_close(body_tf(body_tf(body_ori)), body_ori)

    def test_loss_is_zero_when_lower_body_matches_even_if_arms_differ(self):
        act = _action_transform()
        loc = torch.randn(5, len(L0_V2_JOINT_NAMES))
        loc_mirrored = act(loc).clone()
        loc_mirrored[:, 12:] = torch.randn(5, 9)
        indices = torch.tensor(
            select_joint_indices(L0_V2_JOINT_NAMES, LOWER_PATTERNS),
            dtype=torch.long,
        )
        loss = lower_body_symmetry_loss(loc, loc_mirrored, act, indices)
        self.assertLess(float(loss), 1e-6)

    def test_loss_is_positive_when_a_lower_joint_breaks_symmetry(self):
        act = _action_transform()
        loc = torch.randn(5, len(L0_V2_JOINT_NAMES))
        loc_mirrored = act(loc).clone()
        loc_mirrored[:, L0_V2_JOINT_NAMES.index("left_knee_joint")] += 1.0
        indices = torch.tensor(
            select_joint_indices(L0_V2_JOINT_NAMES, LOWER_PATTERNS),
            dtype=torch.long,
        )
        loss = lower_body_symmetry_loss(loc, loc_mirrored, act, indices)
        self.assertGreater(float(loss), 1e-3)

    def test_empty_mask_returns_zero(self):
        act = _action_transform()
        loc = torch.randn(3, len(L0_V2_JOINT_NAMES))
        indices = torch.tensor([0, 1], dtype=torch.long)
        mask = torch.zeros(3, dtype=torch.bool)
        loss = lower_body_symmetry_loss(loc, loc, act, indices, mask)
        self.assertEqual(float(loss), 0.0)

    def test_ppo_config_defaults_disable_the_loss(self):
        cfg = PPOConfig()
        self.assertEqual(cfg.sym_loss_coef, 0.0)
        self.assertIsNone(cfg.sym_loss_joint_names)

    def test_ppo_config_accepts_hydra_list_and_cli_string_joint_names(self):
        from_list = PPOConfig(
            sym_loss_coef=4.0,
            sym_loss_joint_names=list(LOWER_PATTERNS),
        )
        from_string = PPOConfig(
            sym_loss_coef=2.0,
            sym_loss_joint_names=".*_knee_joint",
        )
        self.assertEqual(from_list.sym_loss_joint_names, LOWER_PATTERNS)
        self.assertEqual(from_string.sym_loss_joint_names, (".*_knee_joint",))
        with self.assertRaisesRegex(ValueError, ">= 0"):
            PPOConfig(sym_loss_coef=-1.0)

    def test_stage2_yaml_exposes_the_hydra_knobs(self):
        config = yaml.safe_load(STAGE2_EXP.read_text(encoding="utf-8"))
        self.assertEqual(config["algo"]["sym_loss_coef"], 0.0)
        self.assertEqual(config["algo"]["sym_loss_joint_names"], list(LOWER_PATTERNS))
        mirror = yaml.safe_load(STAGE2_MIRROR_EXP.read_text(encoding="utf-8"))
        self.assertTrue(mirror["task"]["command"]["reference_mirror_augmentation"])
        self.assertEqual(mirror["algo"]["sym_loss_coef"], 0.0)

    def test_zero_coef_skips_the_stacked_actor_forward(self):
        policy = PPOPolicy.__new__(PPOPolicy)
        policy.cfg = PPOConfig(sym_loss_coef=0.0)
        calls = []

        def fake_dist(tensordict):
            calls.append(int(tensordict.batch_size[0]))
            return SimpleNamespace(batch=int(tensordict.batch_size[0]))

        policy._actor_training_dist = fake_dist
        tensordict = TensorDict(
            {"policy": torch.zeros(3, 4)},
            batch_size=[3],
        )
        dist, loc_mirrored = PPOPolicy._actor_dist_and_mirror_loc(policy, tensordict)
        self.assertIsNone(loc_mirrored)
        self.assertEqual(calls, [3])
        self.assertEqual(dist.batch, 3)

    def test_nonzero_coef_stacks_original_and_mirrored_obs(self):
        policy = PPOPolicy.__new__(PPOPolicy)
        policy.cfg = PPOConfig(sym_loss_coef=4.0)
        policy._sym_obs_keys = ["policy"]
        policy._obs_transforms = {"policy": lambda x: -x}
        policy.dist_cls = lambda loc, scale: SimpleNamespace(loc=loc, scale=scale)
        calls = []

        def fake_dist(tensordict):
            calls.append(int(tensordict.batch_size[0]))
            tensordict["loc"] = tensordict["policy"][..., :2]
            tensordict["scale"] = torch.ones_like(tensordict["loc"])
            return SimpleNamespace()

        policy._actor_training_dist = fake_dist
        tensordict = TensorDict(
            {"policy": torch.arange(6, dtype=torch.float32).reshape(3, 2)},
            batch_size=[3],
        )
        dist, loc_mirrored = PPOPolicy._actor_dist_and_mirror_loc(policy, tensordict)
        self.assertEqual(calls, [6])
        torch.testing.assert_close(tensordict["loc"], tensordict["policy"])
        torch.testing.assert_close(loc_mirrored, -tensordict["policy"])
        torch.testing.assert_close(dist.loc, tensordict["loc"])


if __name__ == "__main__":
    unittest.main()
