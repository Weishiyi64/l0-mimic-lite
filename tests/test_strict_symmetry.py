"""Numerical symmetry regressions for the opt-in C2 experiment."""
import unittest
import numpy as np
import torch
import mujoco
from scipy.spatial import cKDTree
from pathlib import Path
from rsl_rl.modules.discriminator import AMPDiscriminator
from src.assets.robots.luvbotic_l0.l0_constants import get_symmetric_spec

ROOT = Path(__file__).resolve().parents[1]

class StrictSymmetryTest(unittest.TestCase):
    def test_discriminator_reward_normalization_and_gradient(self):
        torch.manual_seed(42)
        torch.set_num_threads(1)
        d = AMPDiscriminator(48, 3, .01, [32, 16], 'cpu', mirror_invariant=True)
        x = torch.randn(32, 144) + torch.arange(144) * .02
        torch.testing.assert_close(d.mirror(d.mirror(x)), x, rtol=0, atol=0)
        for legacy in (False, True):
            d.update_normalization_flat(x, legacy=legacy)
            n = d.normalize_disc_obs_flat(x)
            mn = d.normalize_disc_obs_flat(d.mirror(x))
            torch.testing.assert_close(mn, d.mirror(n), rtol=1e-6, atol=1e-6)
            torch.testing.assert_close(d(n), d(mn), rtol=1e-6, atol=1e-7)
            torch.testing.assert_close(d.predict_amp_reward(x, torch.zeros(32))[0],
                                       d.predict_amp_reward(d.mirror(x), torch.zeros(32))[0], rtol=1e-6, atol=1e-7)
            torch.testing.assert_close(d.compute_grad_pen(n), d.compute_grad_pen(mn), rtol=1e-6, atol=1e-7)
        d.compute_grad_pen(n).backward()
        self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in d.parameters()))

    def test_compiled_geometry_inertias_and_joint_ranges(self):
        m = get_symmetric_spec().compile()
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        reflection = np.diag([1., -1., 1.])
        def opposite(name):
            if 'left_' in name: return name.replace('left_', 'right_')
            if 'right_' in name: return name.replace('right_', 'left_')
            return name
        for i in range(1, m.nbody):
            name = m.body(i).name
            j = m.body(opposite(name)).id
            np.testing.assert_allclose(d.xpos[j], reflection @ d.xpos[i], atol=2e-7)
            np.testing.assert_allclose(d.xipos[j], reflection @ d.xipos[i], atol=2e-7)
            np.testing.assert_allclose(m.body_mass[j], m.body_mass[i], atol=1e-12)
            r1, r2 = d.ximat[i].reshape(3,3), d.ximat[j].reshape(3,3)
            np.testing.assert_allclose(r2 @ np.diag(m.body_inertia[j]) @ r2.T,
                reflection @ r1 @ np.diag(m.body_inertia[i]) @ r1.T @ reflection, atol=2e-9)
        # Compare collision surface vertices in world coordinates, including
        # MuJoCo's mesh recentering/principal-axis rotations after compilation.
        clouds = {}
        for i in range(m.ngeom):
            if not (m.geom_contype[i] or m.geom_conaffinity[i]): continue
            name = m.body(int(m.geom_bodyid[i])).name
            r = d.geom_xmat[i].reshape(3, 3)
            if m.geom_type[i] == mujoco.mjtGeom.mjGEOM_MESH:
                mesh = m.geom_dataid[i]
                adr, n = m.mesh_vertadr[mesh], m.mesh_vertnum[mesh]
                points = m.mesh_vert[adr:adr+n] @ r.T + d.geom_xpos[i]
            elif m.geom_type[i] == mujoco.mjtGeom.mjGEOM_CAPSULE:
                points = d.geom_xpos[i] + np.array([-1., 1.])[:, None] * m.geom_size[i,1] * r[:,2]
                points = np.concatenate([points + delta for delta in np.eye(3)*m.geom_size[i,0]] + [points - delta for delta in np.eye(3)*m.geom_size[i,0]])
            elif m.geom_type[i] == mujoco.mjtGeom.mjGEOM_CYLINDER:
                theta = np.arange(128) * (2*np.pi/128)
                circle = np.c_[m.geom_size[i,0]*np.cos(theta), m.geom_size[i,0]*np.sin(theta)]
                points = np.concatenate([np.c_[circle, np.full(128,z)] for z in (-m.geom_size[i,1],m.geom_size[i,1])])
                points = points @ r.T + d.geom_xpos[i]
            elif m.geom_type[i] == mujoco.mjtGeom.mjGEOM_SPHERE:
                points = np.concatenate([d.geom_xpos[i][None,:] + np.eye(3)*m.geom_size[i,0],
                                         d.geom_xpos[i][None,:] - np.eye(3)*m.geom_size[i,0]])
            elif m.geom_type[i] == mujoco.mjtGeom.mjGEOM_BOX:
                from itertools import product
                points = np.array(list(product((-1., 1.), repeat=3))) * m.geom_size[i]
                points = points @ r.T + d.geom_xpos[i]
            else:
                raise AssertionError(f'Unhandled collision geom {m.geom(i).name}')
            clouds.setdefault(name, []).append(points)
        for name, arrays in clouds.items():
            a, b = np.concatenate(arrays), np.concatenate(clouds[opposite(name)])
            a[:,1] *= -1
            self.assertLess(cKDTree(b).query(a)[0].max(), 3e-6, name)
        for i in range(m.njnt):
            name = m.joint(i).name
            if 'left_' not in name: continue
            j = m.joint(opposite(name)).id
            sign = -1 if 'roll' in name or 'yaw' in name else 1
            np.testing.assert_allclose(m.jnt_range[j], np.sort(sign*m.jnt_range[i]), atol=1e-12)

if __name__ == '__main__': unittest.main()
