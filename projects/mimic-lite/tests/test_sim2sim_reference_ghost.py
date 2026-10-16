from __future__ import annotations

import sys
from pathlib import Path
import unittest

import mujoco
import numpy as np


DEPLOY_SCRIPTS = Path(__file__).resolve().parents[1] / "scripts" / "deploy"
sys.path.insert(0, str(DEPLOY_SCRIPTS))

from run_l0_v2_mimic_lite_onnx_mujoco import (
    _append_reference_ghost as _append_native_reference_ghost,
)
from validate_monolithic_sim2sim import (
    _append_reference_ghost as _append_deploy_reference_ghost,
)


class Sim2SimReferenceGhostTests(unittest.TestCase):
    def test_adds_translucent_reference_geoms_to_user_scene(self):
        model = mujoco.MjModel.from_xml_string(
            "<mujoco><worldbody><body><freejoint/>"
            "<geom type='sphere' size='.1'/></body></worldbody></mujoco>"
        )
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        option = mujoco.MjvOption()
        perturb = mujoco.MjvPerturb()
        mujoco.mjv_defaultOption(option)
        mujoco.mjv_defaultPerturb(perturb)
        scene = mujoco.MjvScene(model, maxgeom=16)
        color = [0.15, 0.75, 1.0, 0.35]

        for append_reference_ghost in (
            _append_native_reference_ghost,
            _append_deploy_reference_ghost,
        ):
            with self.subTest(append_reference_ghost=append_reference_ghost.__module__):
                scene.ngeom = 0
                append_reference_ghost(
                    model, data, option, perturb, scene, color
                )

                self.assertGreater(scene.ngeom, 0)
                for index in range(scene.ngeom):
                    np.testing.assert_allclose(scene.geoms[index].rgba, color)


if __name__ == "__main__":
    unittest.main()
