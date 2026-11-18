"""Check real solver contacts against native condim=3/4, including CUDA graphs."""

import unittest

import mujoco
import numpy as np
import torch
import tyro

import src.tasks
import mjlab
from mjlab.sim import SimulationCfg
from mjlab.sim.sim import Simulation
from mjlab.tasks.registry import load_env_cfg
from scripts.train import TrainConfig
from src.tasks.amp_loco.config.l0.env_cfgs import _l0_amp_flat_base_env_cfg
from src.tasks.amp_loco.config.l0.rl_cfg import l0_amp_ppo_runner_cfg
from src.tasks.amp_loco.mdp.mixed_contacts import (
  configure_foot_contact_training,
  install_mixed_foot_contacts,
)


class MixedContactsTest(unittest.TestCase):
  def test_uniform_foot_condim_compiles_to_three(self):
    from src.assets.robots.luvbotic_l0.l0_constants import get_symmetric_spec

    cfg = tyro.cli(
      TrainConfig, default=TrainConfig(env=_l0_amp_flat_base_env_cfg(), agent=l0_amp_ppo_runner_cfg("original")),
      config=mjlab.TYRO_FLAGS,
      args=["--env.scene.num-envs=4096", "--symmetric-robot=True", "--foot-condim=3",
            "--foot-sliding-friction-range=(0.2,1.2)"],
    )
    configure_foot_contact_training(
      cfg.env, sliding_friction_range=cfg.foot_sliding_friction_range,
      fixed_foot_condim=cfg.foot_condim,
    )
    self.assertTrue(cfg.symmetric_robot)
    self.assertEqual(cfg.agent.amp_training_variant, "original")
    self.assertFalse(cfg.agent.resume)
    spec = get_symmetric_spec()
    for collision in cfg.env.scene.entities["robot"].collisions:
      collision.edit_spec(spec)
    model = spec.compile()
    foot_names = cfg.env.events["foot_friction"].params["asset_cfg"].geom_names
    for name in foot_names:
      self.assertEqual(model.geom(name).condim, 3)
    self.assertEqual(model.geom('base_link_collision_0').condim, 1)
    self.assertNotIn("mixed_foot_contact_dimensions", cfg.env.events)
    with self.assertRaises(ValueError):
      configure_foot_contact_training(cfg.env, mixed_foot_condim=True, fixed_foot_condim=3)

  def test_cli_and_only_requested_config_changes(self):
    cfg = tyro.cli(
      TrainConfig, default=TrainConfig(env=_l0_amp_flat_base_env_cfg(), agent=l0_amp_ppo_runner_cfg("c2")),
      config=mjlab.TYRO_FLAGS,
      args=["--env.scene.num-envs=4096", "--foot-sliding-friction-range=(0.2,1.2)",
            "--foot-torsional-friction-range=(0,0.1)", "--mixed-foot-condim=True"],
    )
    configure_foot_contact_training(
      cfg.env, cfg.foot_sliding_friction_range, cfg.mixed_foot_condim,
      cfg.foot_torsional_friction_range,
    )
    self.assertEqual(cfg.env.events["foot_friction"].params["ranges"], {0: (0.2, 1.2), 1: (0, 0.1)})
    self.assertEqual(cfg.env.events["mixed_foot_contact_dimensions"].mode, "startup")
    self.assertFalse(cfg.symmetric_robot)
    self.assertFalse(cfg.agent.resume)
    self.assertEqual(cfg.agent.amp_training_variant, "c2")
    # Registry defaults must remain the historical recipe.
    original = _l0_amp_flat_base_env_cfg()
    self.assertEqual(original.events["foot_friction"].params["ranges"], {0: (0.4, 1.6), 1: (0.001, 0.1)})
    self.assertNotIn("mixed_foot_contact_dimensions", original.events)
    original.scene.num_envs = 3
    with self.assertRaises(ValueError):
      configure_foot_contact_training(original, mixed_foot_condim=True)

  @unittest.skipUnless(torch.cuda.is_available(), "MJWarp CUDA validation needs a GPU")
  def test_actual_dimensions_and_physics_match_native_models(self):
    # A sphere's single contact isolates torsional friction from the yaw moment
    # of distributed tangential forces. The second sphere checks non-foot scope.
    def make_sim(foot_dim, cone):
      model = mujoco.MjModel.from_xml_string(f'''<mujoco>
        <worldbody>
          <geom name="floor" type="plane" size="2 2 .1"/>
          <body pos="0 0 .099"><freejoint/>
            <geom name="foot" type="sphere" size=".1" mass="1"
              priority="1" condim="{foot_dim}" friction=".6 .1 .01"/>
          </body>
          <body pos="1 0 .099"><freejoint/>
            <geom name="other" type="sphere" size=".1" mass="1"
              priority="1" condim="4" friction=".6 .1 .01"/>
          </body>
        </worldbody></mujoco>''')
      cfg = SimulationCfg(nconmax=8, njmax=64)
      cfg.mujoco.cone = cone
      return Simulation(4, cfg, model, "cuda:0")

    for cone in ("pyramidal", "elliptic"):
      with self.subTest(cone=cone):
        mixed, native3, native4 = [make_sim(dim, cone) for dim in (4, 3, 4)]
        foot_id = mujoco.mj_name2id(mixed.mj_model, mujoco.mjtObj.mjOBJ_GEOM, "foot")
        install_mixed_foot_contacts(mixed, [foot_id])
        self.assertIsNotNone(mixed.step_graph)
        for sim in (mixed, native3, native4):
          sim.reset()
          sim.data.qvel[:, 5] = 1.0
          sim.data.qvel[:, 11] = 1.0
          sim.forward()
        for step in range(41):
          ncon = int(mixed.wp_data.nacon.numpy()[0])
          geoms = mixed.wp_data.contact.geom.numpy()[:ncon]
          worlds = mixed.wp_data.contact.worldid.numpy()[:ncon]
          dims = mixed.wp_data.contact.dim.numpy()[:ncon]
          foot_contacts = (geoms == foot_id).any(axis=1)
          np.testing.assert_array_equal(dims[foot_contacts], 3 + worlds[foot_contacts] % 2)
          self.assertEqual(set(worlds[foot_contacts]), {0, 1, 2, 3})
          np.testing.assert_array_equal(dims[~foot_contacts], 4)
          for field in ("qpos", "qvel", "qacc", "qfrc_constraint"):
            actual = getattr(mixed.data, field)
            torch.testing.assert_close(actual[::2], getattr(native3.data, field)[::2], atol=2e-5, rtol=2e-5)
            torch.testing.assert_close(actual[1::2], getattr(native4.data, field)[1::2], atol=2e-5, rtol=2e-5)
          for sim in (mixed, native3, native4):
            sim.step()
        self.assertGreater(float(mixed.data.qvel[0, 5]), 0.9)
        self.assertLess(abs(float(mixed.data.qvel[1, 5])), 0.01)
        # Reset and graph re-capture must retain the split.
        mixed.create_graph()
        mixed.reset()
        mixed.forward()
        ncon = int(mixed.wp_data.nacon.numpy()[0])
        geoms = mixed.wp_data.contact.geom.numpy()[:ncon]
        worlds = mixed.wp_data.contact.worldid.numpy()[:ncon]
        dims = mixed.wp_data.contact.dim.numpy()[:ncon]
        selected = (geoms == foot_id).any(axis=1)
        np.testing.assert_array_equal(dims[selected], 3 + worlds[selected] % 2)


if __name__ == "__main__":
  torch.set_num_threads(1)
  unittest.main()
