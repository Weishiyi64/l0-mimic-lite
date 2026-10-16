"""Keep URDF mesh collision APIs on geometry across Isaac Sim importer versions."""
from dataclasses import fields


def repair_mesh_collision_containers(stage):
    """Repair the importer form CollisionAPI(Xform)->Mesh before PhysX starts.

    Only an unambiguous single-mesh container is accepted. Geometry, transforms,
    convex approximation and enabled state are preserved; no collider is skipped.
    """
    from pxr import Usd, UsdGeom, UsdPhysics
    paths = [p.GetPath() for p in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies())
             if p.GetTypeName() == 'Xform' and p.HasAPI(UsdPhysics.CollisionAPI)]
    repaired = 0
    for path in paths:
        prim = stage.GetPrimAtPath(path)
        if not prim.HasAPI(UsdPhysics.MeshCollisionAPI):
            raise ValueError(f'Non-geometric collider without a mesh approximation: {path}')
        descendants = [p for p in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()) if p.IsA(UsdGeom.Gprim)]
        if len(descendants) != 1 or not descendants[0].IsA(UsdGeom.Mesh):
            raise ValueError(f'Ambiguous imported collider container: {path}')
        mesh_path = descendants[0].GetPath()
        enabled = UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()
        approximation = UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get()
        # Instance proxies cannot receive overrides; de-instance only the enclosing
        # source subtree when required, before cloning the articulation into envs.
        for target_path in (path, mesh_path):
            target = stage.GetPrimAtPath(target_path)
            while target.IsInstanceProxy():
                parent = target.GetParent()
                while parent and not parent.IsInstance():
                    parent = parent.GetParent()
                if not parent:
                    raise ValueError(f'Cannot author imported collider: {target_path}')
                parent.SetInstanceable(False)
                target = stage.GetPrimAtPath(target_path)
        prim, mesh = stage.GetPrimAtPath(path), stage.GetPrimAtPath(mesh_path)
        UsdPhysics.CollisionAPI.Apply(mesh).CreateCollisionEnabledAttr(enabled)
        UsdPhysics.MeshCollisionAPI.Apply(mesh).CreateApproximationAttr(approximation)
        prim.RemoveAPI(UsdPhysics.CollisionAPI)
        prim.RemoveAPI(UsdPhysics.MeshCollisionAPI)
        repaired += 1
    return repaired


def spawn_l0_urdf(prim_path, cfg, translation=None, orientation=None, **kwargs):
    import isaaclab.sim as sim_utils
    from isaaclab.sim.converters import UrdfConverter
    from pxr import Usd
    converter = UrdfConverter(cfg)
    stage = Usd.Stage.Open(converter.usd_path)
    count = repair_mesh_collision_containers(stage)
    if count:
        stage.GetRootLayer().Save()
        print(f'[URDF COLLISION] Moved {count} mesh collider APIs from importer containers to their geometry.', flush=True)
    usd_cfg = sim_utils.UsdFileCfg(usd_path=converter.usd_path)
    for field in fields(usd_cfg):
        if field.name not in ('usd_path', 'func') and hasattr(cfg, field.name):
            setattr(usd_cfg, field.name, getattr(cfg, field.name))
    return sim_utils.spawn_from_usd(prim_path, usd_cfg, translation=translation, orientation=orientation, **kwargs)
