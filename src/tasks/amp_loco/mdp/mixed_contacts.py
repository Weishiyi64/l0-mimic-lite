"""Per-environment foot contact dimensions using MJWarp's contact callback.

``geom_condim`` is shared across worlds in MJWarp. Keep its compiled maximum at
four, then select the actual contact dimension before constraint construction.
This removes the torsional constraint in condim=3 worlds, rather than merely
setting its friction coefficient to zero in a four-dimensional contact.
"""

from copy import deepcopy
import math
import re

import warp as wp

from mjlab.managers.event_manager import EventTermCfg


@wp.kernel
def _set_foot_contact_dimensions(
  nacon: wp.array[int],
  contact_geoms: wp.array[wp.vec2i],
  contact_worlds: wp.array[int],
  foot_mask: wp.array[int],
  world_dimensions: wp.array[int],
  contact_dimensions: wp.array[int],
):
  contact_id = wp.tid()
  if contact_id < nacon[0]:
    geoms = contact_geoms[contact_id]
    is_foot = False
    if geoms[0] >= 0:
      is_foot = foot_mask[geoms[0]] != 0
    if geoms[1] >= 0:
      is_foot = is_foot or foot_mask[geoms[1]] != 0
    if is_foot and contact_dimensions[contact_id] == 4:
      contact_dimensions[contact_id] = world_dimensions[contact_worlds[contact_id]]


def install_mixed_foot_contacts(sim, foot_geom_ids):
  """Use 3D contacts in even worlds and 4D contacts in odd worlds, permanently.

  Both feet in one world share the same contact model. Alternating world IDs
  give exactly equal groups without drawing from the training RNG. The model's
  callback runs after narrowphase and before constraints, including every
  substep and graph replay. Non-foot contacts retain their original dimensions.
  """
  if sim.num_envs < 2 or sim.num_envs % 2:
    raise ValueError("A 50/50 contact split requires an even number of environments.")
  if hasattr(sim, "foot_contact_dimensions"):
    raise RuntimeError("Mixed foot contacts are a startup-only configuration.")
  foot_geom_ids = list(foot_geom_ids)
  if not foot_geom_ids or any(sim.mj_model.geom_condim[i] != 4 for i in foot_geom_ids):
    raise ValueError("Mixed foot contacts require foot geoms compiled with condim=4.")
  mask = [int(i in foot_geom_ids) for i in range(sim.mj_model.ngeom)]
  foot_mask = wp.array(mask, dtype=int, device=sim.wp_device)
  dimensions = wp.array(
    [3 + (i % 2) for i in range(sim.num_envs)], dtype=int, device=sim.wp_device
  )
  previous_callback = sim.wp_model.callback.contactfilter

  def contact_filter(model, data):
    if previous_callback is not None:
      previous_callback(model, data)
    wp.launch(
      _set_foot_contact_dimensions,
      dim=data.naconmax,
      inputs=[data.nacon, data.contact.geom, data.contact.worldid, foot_mask, dimensions],
      outputs=[data.contact.dim],
      device=sim.wp_device,
    )

  sim.foot_contact_dimensions = dimensions
  sim.wp_model.callback.contactfilter = contact_filter
  # Existing CUDA graphs do not include callbacks added after construction.
  sim.create_graph()


def mixed_foot_contact_dimensions(env, env_ids, asset_cfg):
  """Startup event, persisted in env.yaml alongside the friction ranges."""
  if env_ids is not None:
    raise ValueError("Mixed contact dimensions must be installed for all worlds at startup.")
  entity = env.scene[asset_cfg.name]
  geom_ids = entity.indexing.geom_ids[asset_cfg.geom_ids].cpu().tolist()
  install_mixed_foot_contacts(env.sim, geom_ids)
  count = env.num_envs // 2
  print(f"[INFO] Foot contact dimensions: {count} envs condim=3, {count} envs condim=4.")


def configure_foot_contact_training(
  env_cfg, sliding_friction_range=None, mixed_foot_condim=False,
  torsional_friction_range=None, fixed_foot_condim=None,
):
  """Optional overrides; leave historical task defaults unchanged."""
  if mixed_foot_condim and fixed_foot_condim is not None:
    raise ValueError("Choose either mixed or uniform foot contact dimensions.")
  if fixed_foot_condim is not None and fixed_foot_condim not in (3, 4):
    raise ValueError("Uniform foot contact dimension must be 3 or 4.")
  if (sliding_friction_range is None and torsional_friction_range is None
      and not mixed_foot_condim and fixed_foot_condim is None):
    return
  friction = env_cfg.events["foot_friction"]
  if sliding_friction_range is not None:
    low, high = sliding_friction_range
    if not (math.isfinite(low) and math.isfinite(high) and 0 < low <= high):
      raise ValueError("Sliding friction needs finite 0 < low <= high.")
    friction.params["ranges"][0] = (low, high)
  if torsional_friction_range is not None:
    low, high = torsional_friction_range
    if not (math.isfinite(low) and math.isfinite(high) and 0 <= low <= high):
      raise ValueError("Torsional friction needs finite 0 <= low <= high.")
    friction.params["ranges"][1] = (low, high)
  if fixed_foot_condim is not None:
    target = friction.params["asset_cfg"]
    robot = env_cfg.scene.entities[target.name]
    # CollisionCfg uses first-match regex resolution. Put exact foot names
    # first, preserving every non-foot collision property and dimension.
    matched = set()
    for collision in robot.collisions:
      names = [name for name in target.geom_names
               if any(re.fullmatch(pattern, name) for pattern in collision.geom_names_expr)]
      if names:
        existing = collision.condim
        fallback = existing if isinstance(existing, dict) else {".*": existing}
        collision.condim = {**{re.escape(name): fixed_foot_condim for name in names}, **fallback}
        # An earlier exact entry must also take the new value.
        for name in names:
          collision.condim[re.escape(name)] = fixed_foot_condim
        matched.update(names)
    if matched != set(target.geom_names):
      raise ValueError("Foot contact override did not match all configured foot geoms.")
  if mixed_foot_condim:
    if env_cfg.scene.num_envs < 2 or env_cfg.scene.num_envs % 2:
      raise ValueError("A 50/50 contact split requires an even number of environments.")
    env_cfg.events["mixed_foot_contact_dimensions"] = EventTermCfg(
      mode="startup", func=mixed_foot_contact_dimensions,
      params={"asset_cfg": deepcopy(friction.params["asset_cfg"])},
    )
