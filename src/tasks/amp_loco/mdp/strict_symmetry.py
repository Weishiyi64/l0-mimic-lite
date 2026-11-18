"""Opt-in per-world bilateral physical symmetry for the L0 C2 experiment.

Perturbations and initial states retain mirror-invariant distributions; they are
not forced into identical left/right poses (which would suppress walking).
"""
import torch
import mujoco
from pathlib import Path
from mjlab.managers.event_manager import EventTermCfg, RecomputeLevel, requires_model_fields


_GAP_DELTAS = None


def _load_gap_deltas():
    """Measure original-vs-symmetric model fields once, in the symmetric frame."""
    global _GAP_DELTAS
    if _GAP_DELTAS is not None:
        return _GAP_DELTAS
    from src.assets.robots.luvbotic_l0.l0_constants import L0_XML

    original = mujoco.MjModel.from_xml_path(str(L0_XML))
    symmetric = mujoco.MjModel.from_xml_path(str(Path(L0_XML).with_name("l0_symmetric.xml")))
    body = {}
    for i in range(symmetric.nbody):
        name = symmetric.body(i).name
        oi = original.body(name).id
        body[name] = {
            "pos": torch.as_tensor(original.body_pos[oi] - symmetric.body_pos[i], dtype=torch.float32),
            "ipos": torch.as_tensor(original.body_ipos[oi] - symmetric.body_ipos[i], dtype=torch.float32),
        }
    geom = {}
    for i in range(symmetric.ngeom):
        name = symmetric.geom(i).name
        if not name:
            continue
        oi = original.geom(name).id
        geom[name] = torch.as_tensor(original.geom_pos[oi] - symmetric.geom_pos[i], dtype=torch.float32)
    _GAP_DELTAS = {"body": body, "geom": geom}
    return _GAP_DELTAS


@requires_model_fields(
    "body_pos", "body_ipos", "geom_pos", recompute=RecomputeLevel.set_const
)
def randomize_symmetric_model_gap(env, env_ids):
    """Randomize around the symmetric model with 2x measured asymmetry bounds.

    Each bilateral pair receives one sampled perturbation and its exact lateral
    reflection, so every sampled model remains physically left-right symmetric.
    The interval is ``[-2*abs(original-symmetric), +2*abs(...)]`` per component.
    """
    deltas = _load_gap_deltas()
    robot = env.scene["robot"]
    ids = torch.arange(env.num_envs, device=env.device) if env_ids is None else env_ids
    if len(ids) == 0:
        return

    body_names = list(robot.body_names)
    body_ids = {name: int(robot.data.indexing.body_ids[i]) for i, name in enumerate(body_names)}
    left_names = [name for name in body_names if name.startswith("left_")]
    done = set()

    def sample(delta, shape):
        delta = delta.to(device=env.device)
        return (torch.rand((*shape, 3), device=env.device) * 2.0 - 1.0) * (2.0 * delta.abs())

    for name in body_names:
        if name in done:
            continue
        if name.startswith("left_"):
            right = name.replace("left_", "right_", 1)
            if right in body_ids:
                perturb = sample(
                    torch.maximum(deltas["body"][name]["pos"].abs(), deltas["body"][right]["pos"].abs()),
                    (len(ids),),
                )
                mirrored = perturb.clone(); mirrored[:, 1] *= -1.0
                body_pos = env.sim.model.body_pos
                body_pos[ids, body_ids[name]] += perturb
                body_pos[ids, body_ids[right]] += mirrored
                perturb = sample(
                    torch.maximum(deltas["body"][name]["ipos"].abs(), deltas["body"][right]["ipos"].abs()),
                    (len(ids),),
                )
                mirrored = perturb.clone(); mirrored[:, 1] *= -1.0
                body_ipos = env.sim.model.body_ipos
                body_ipos[ids, body_ids[name]] += perturb
                body_ipos[ids, body_ids[right]] += mirrored
                done.update((name, right))
                continue
        # Central/unpaired bodies: preserve the sagittal plane exactly.
        for field in ("pos", "ipos"):
            delta = deltas["body"].get(name, {}).get(field, torch.zeros(3))
            delta = delta.clone(); delta[1] = 0.0
            perturb = sample(delta, (len(ids),))
            perturb[:, 1] = 0.0
            target = "body_pos" if field == "pos" else "body_ipos"
            values = getattr(env.sim.model, target)
            values[ids, body_ids[name]] += perturb
        done.add(name)

    geom_names = list(robot.geom_names)
    geom_ids = {name: int(robot.data.indexing.geom_ids[i]) for i, name in enumerate(geom_names)}
    for name in geom_names:
        delta = deltas["geom"].get(name)
        if delta is None:
            continue
        if name.startswith("left_"):
            right = name.replace("left_", "right_", 1)
            if right in geom_ids:
                amp = torch.maximum(delta.abs(), deltas["geom"].get(right, delta).abs())
                perturb = sample(amp, (len(ids),)); mirrored = perturb.clone(); mirrored[:, 1] *= -1.0
                geom_pos = env.sim.model.geom_pos
                geom_pos[ids, geom_ids[name]] += perturb
                geom_pos[ids, geom_ids[right]] += mirrored
                continue
        delta = delta.clone(); delta[1] = 0.0
        perturb = sample(delta, (len(ids),)); perturb[:, 1] = 0.0
        geom_pos = env.sim.model.geom_pos
        geom_pos[ids, geom_ids[name]] += perturb


def _pairs(robot):
    names = list(robot.joint_names)
    left = [i for i, name in enumerate(names) if name.startswith("left_")]
    right = [names.index(names[i].replace("left_", "right_", 1)) for i in left]
    signs = [-1. if ("roll" in names[i] or "yaw" in names[i]) else 1. for i in left]
    return left, right, torch.tensor(signs, device=robot.data.joint_pos.device)


@requires_model_fields("dof_armature", "dof_frictionloss", "qpos0", recompute=RecomputeLevel.set_const_0)
def pair_physics(env, env_ids):
    robot = env.scene["robot"]
    left, right, sign = _pairs(robot)
    ids = torch.arange(env.num_envs, device=env.device) if env_ids is None else env_ids
    for field in ("dof_armature", "dof_frictionloss"):
        values = getattr(env.sim.model, field)
        adr = robot.data.indexing.joint_v_adr
        values[ids[:, None], adr[right]] = values[ids[:, None], adr[left]]
    adr = robot.data.indexing.joint_q_adr
    env.sim.model.qpos0[ids[:, None], adr[right]] = env.sim.model.qpos0[ids[:, None], adr[left]] * sign
    robot.data.encoder_bias[ids[:, None], right] = robot.data.encoder_bias[ids[:, None], left] * sign


def pair_motors(env, env_ids):
    robot = env.scene["robot"]
    ids = torch.arange(env.num_envs, device=env.device) if env_ids is None else env_ids
    for wrapper in robot.actuators:
        actuator = getattr(wrapper, "base_actuator", wrapper)
        names = actuator.target_names
        for left, name in enumerate(names):
            if not name.startswith("left_"):
                continue
            right = names.index(name.replace("left_", "right_", 1))
            for field in (
                "stiffness", "damping", "_tn_torque_scale",
                "_tn_speed_scale", "_motor_strength",
            ):
                value = getattr(actuator, field)
                value[ids, right] = value[ids, left]


def configure_strict_symmetry(cfg):
    # A lateral COM offset has a symmetric *distribution*, but breaks symmetry
    # of each sampled robot. Keep the central body's COM on the sagittal plane.
    cfg.events["base_com"].params["ranges"][1] = (0., 0.)
    cfg.events["pair_physics"] = EventTermCfg(mode="startup", func=pair_physics)
    cfg.events["pair_motors"] = EventTermCfg(mode="reset", func=pair_motors)


def configure_symmetric_gap_randomization(cfg):
    """Enable mirrored 2x original-vs-symmetric structural-gap randomization."""
    cfg.events["symmetric_model_gap"] = EventTermCfg(
        mode="startup", func=randomize_symmetric_model_gap
    )
