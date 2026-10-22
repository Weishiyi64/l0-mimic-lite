import math
import mujoco
import re
from typing import cast

from active_adaptation.assets import AssetCfg
from active_adaptation.envs.backends.mjlab.adapter import (
    MjlabSceneAdapter,
    MjlabSimAdapter,
)
from active_adaptation.envs.env_base import _EnvBase
from active_adaptation.registry import Registry


class MjlabBackendEnv(_EnvBase):
    """MjLab backend env: scene/sim construction and viewer glue."""

    def __init__(self, cfg, device: str, headless: bool = True):
        super().__init__(cfg, device, headless)
        self.robot = self.scene.articulations["robot"]
        if self.sim.has_gui():
            self.sim.viewer.setup()
            self.sim.viewer.update()

    def setup_scene(self):
        from mjlab.sim import MujocoCfg, Simulation, SimulationCfg
        from mjlab.scene import Scene, SceneCfg
        import mjlab.terrains as terrain_gen
        from mjlab.terrains import TerrainEntityCfg
        from mjlab.terrains.terrain_generator import TerrainGeneratorCfg
        from mjlab.viewer import ViewerConfig
        from mjlab.utils.spec_config import CollisionCfg, _GEOM_ATTR_DEFAULTS

        def edit_spec(self: CollisionCfg, spec: mujoco.MjSpec):
            from mjlab.utils.spec import disable_collision
            from mjlab.utils.string import filter_exp, resolve_field

            self.validate()

            all_geoms: list[mujoco.MjsGeom] = spec.geoms
            all_geom_names = tuple(g.name for g in all_geoms)
            geom_subset = filter_exp(self.geom_names_expr, all_geom_names)

            resolved_fields = {
                name: resolve_field(getattr(self, name), geom_subset, default)
                for name, default in _GEOM_ATTR_DEFAULTS.items()
            }

            # raise error if any of the resolved fields are None
            if any(not len(field) for field in resolved_fields.values()):
                raise ValueError("Resolved fields cannot be empty")

            for i, geom_name in enumerate(geom_subset):
                geom = spec.geom(geom_name)

                geom.condim = resolved_fields["condim"][i]
                geom.contype = resolved_fields["contype"][i]
                geom.conaffinity = resolved_fields["conaffinity"][i]
                geom.priority = resolved_fields["priority"][i]

                CollisionCfg.set_array_field(geom.friction, resolved_fields["friction"][i])
                CollisionCfg.set_array_field(geom.solref, resolved_fields["solref"][i])
                CollisionCfg.set_array_field(geom.solimp, resolved_fields["solimp"][i])

                if resolved_fields["margin"][i] is not None:
                    geom.margin = resolved_fields["margin"][i]
                if resolved_fields["gap"][i] is not None:
                    geom.gap = resolved_fields["gap"][i]
                if resolved_fields["solmix"][i] is not None:
                    geom.solmix = resolved_fields["solmix"][i]

            other_geoms = ()
            if self.disable_other_geoms:
                other_geoms = set(all_geom_names).difference(geom_subset)
                for geom_name in other_geoms:
                    geom = spec.geom(geom_name)
                    disable_collision(geom)
        
        # replace the edit_spec method of CollisionCfg with our own
        CollisionCfg.edit_spec = edit_spec

        from active_adaptation.envs.backends.mjlab.viewer import MjLabViewer

        registry = Registry.instance()
        asset_cfg = cast(AssetCfg, registry.get("asset", self.cfg.robot.name))
        if callable(asset_cfg):
            asset_cfg, sensors = asset_cfg(backend="mjlab")
        elif isinstance(asset_cfg, AssetCfg):
            sensors = tuple(sensor.mjlab() for sensor in asset_cfg.sensors_mjlab)
            asset_cfg = asset_cfg.mjlab()
        else:
            raise ValueError(
                "Asset configuration must be an instance of AssetCfg or callable, "
                f"got {type(asset_cfg)}"
            )
        self._configure_pd_tn_fusion(asset_cfg)
        if (self.cfg.sim.get("actuator_submit_mode", "groups") != "groups" or
                self.cfg.sim.get("actuator_timing", False) or
                self.cfg.sim.get("actuator_check_outputs", False) or
                self.cfg.sim.get("actuator_cpu_ids", ())):
            from mimic_lite.assets.actuator_submit import configure_entity
            asset_cfg = configure_entity(asset_cfg, self.cfg.sim)
        terrain = self.cfg.get("terrain", "plane")
        self.terrain_type = terrain

        env_spacing = 2.5
        if terrain == "plane":
            terrain_cfg = TerrainEntityCfg(terrain_type="plane")
        elif terrain == "rough":
            terrain_cfg = TerrainEntityCfg(
                terrain_type="generator",
                terrain_generator=TerrainGeneratorCfg(
                    size=(5.0, 5.0),
                    border_width=20.0,
                    num_rows=8,
                    num_cols=8,
                    sub_terrains={
                        "boxes": terrain_gen.BoxRandomGridTerrainCfg(
                            proportion=1.0,
                            grid_width=0.5,
                            grid_height_range=(0.001, 0.005),
                            platform_width=0.5,
                        )
                    },
                    add_lights=False,
                ),
                env_spacing=env_spacing,
                num_envs=self.cfg.num_envs,
            )
        else:
            raise ValueError(
                f"Unsupported terrain `{terrain}`. Expected one of: `plane`, `rough`."
            )

        scene_cfg = SceneCfg(
            num_envs=self.cfg.num_envs,
            env_spacing=env_spacing,
            entities={"robot": asset_cfg},
            sensors=sensors,
            terrain=terrain_cfg,
        )
        scene = Scene(scene_cfg, device=str(self.device))
        mj_model = scene.compile()
        self._apply_terrain_only_collision_masks(mj_model)
        sim = Simulation(
            num_envs=scene.num_envs,
            cfg=SimulationCfg(
                nconmax=200,
                njmax=1000,
                contact_sensor_maxmatch=80,
                mujoco=MujocoCfg(
                    timestep=0.005,
                    iterations=10,
                    ls_iterations=20,
                ),
            ),
            model=mj_model,
            device=str(self.device),
        )

        scene.initialize(sim.mj_model, sim.model, sim.data)
        sim.create_graph()

        self.scene = MjlabSceneAdapter(scene, sim)
        viewer_cfg = self._make_viewer_cfg(ViewerConfig)
        viewer = MjLabViewer(self, sim) if not self.headless else None
        self.sim = MjlabSimAdapter(sim, viewer, viewer_cfg=viewer_cfg, scene=scene)

    def _configure_pd_tn_fusion(self, asset_cfg) -> None:
        if not self.cfg.sim.get("fuse_pd_tn", False):
            return
        actuators = asset_cfg.articulation.actuators if asset_cfg.articulation else ()
        tn_actuators = [act for act in actuators if hasattr(act, "fuse_pd_tn")]
        if not tn_actuators:
            raise ValueError("sim.fuse_pd_tn requires PD/TN actuators")
        for actuator in tn_actuators:
            actuator.fuse_pd_tn = True

    def _apply_terrain_only_collision_masks(self, model: mujoco.MjModel) -> None:
        """Restrict configured geoms to terrain contacts without changing others."""
        mask_cfg = self.cfg.sim.get("terrain_only_collision", None)
        if not mask_cfg or not bool(mask_cfg.get("enabled", False)):
            return

        geom_exprs = tuple(mask_cfg.get("geom_names_expr", ()))
        terrain_exprs = tuple(mask_cfg.get("terrain_geom_names_expr", ("terrain.*",)))
        if not geom_exprs:
            raise ValueError("terrain_only_collision.geom_names_expr cannot be empty")

        geom_names = [
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or ""
            for geom_id in range(model.ngeom)
        ]
        arm_ids = [
            geom_id
            for geom_id, name in enumerate(geom_names)
            if any(re.fullmatch(expr, name) for expr in geom_exprs)
        ]
        terrain_ids = [
            geom_id
            for geom_id, name in enumerate(geom_names)
            if any(re.fullmatch(expr, name) for expr in terrain_exprs)
        ]
        if not arm_ids:
            raise ValueError(
                "terrain_only_collision matched no robot geoms; "
                f"expressions={geom_exprs}"
            )
        if not terrain_ids:
            raise ValueError(
                "terrain_only_collision matched no terrain geoms; "
                f"expressions={terrain_exprs}"
            )

        arm_bit = int(mask_cfg.get("arm_bit", 2))
        terrain_bit = int(mask_cfg.get("terrain_bit", 4))
        if arm_bit <= 0 or terrain_bit <= 0 or arm_bit & terrain_bit:
            raise ValueError("arm_bit and terrain_bit must be distinct positive bit masks")

        # MuJoCo enables a pair if either geom's type intersects the other's
        # affinity. The arm's private pair of bits therefore admits terrain only.
        model.geom_contype[arm_ids] = arm_bit
        model.geom_conaffinity[arm_ids] = terrain_bit
        model.geom_contype[terrain_ids] |= terrain_bit
        model.geom_conaffinity[terrain_ids] |= arm_bit

        print(
            "[active_adaptation][collision] terrain-only"
            f" geoms={[geom_names[i] for i in arm_ids]}"
            f" terrain_geoms={len(terrain_ids)}"
        )

    def _make_viewer_cfg(self, viewer_config_cls):
        lookat = tuple(float(v) for v in self.cfg.viewer.lookat)
        eye = tuple(float(v) for v in self.cfg.viewer.eye)
        resolution = tuple(int(v) for v in self.cfg.viewer.resolution)

        delta = [eye_i - lookat_i for eye_i, lookat_i in zip(eye, lookat)]
        distance = math.sqrt(sum(v * v for v in delta))
        if distance <= 1e-8:
            distance = 5.0
            azimuth = 90.0
            elevation = -45.0
        else:
            planar = math.hypot(delta[0], delta[1])
            azimuth = math.degrees(math.atan2(delta[1], delta[0]))
            elevation = -math.degrees(math.atan2(delta[2], planar))

        return viewer_config_cls(
            lookat=lookat,
            distance=distance,
            azimuth=azimuth,
            elevation=elevation,
            width=resolution[0],
            height=resolution[1],
            env_idx=0,
            max_extra_envs=max(0, self.cfg.num_envs - 1),
        )


__all__ = ["MjlabBackendEnv"]
