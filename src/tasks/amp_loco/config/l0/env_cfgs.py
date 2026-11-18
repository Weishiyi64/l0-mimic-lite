"""Luvbotic L0 AMP locomotion environment configs (12-DoF legs, LeggedLab-parity)."""

from src.assets.robots import (
  L0_ACTION_SCALE,
  get_l0_robot_cfg,
)
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg, RayCastSensorCfg
from src.tasks.amp_loco.amp_env_cfg import make_amp_env_cfg
import src.tasks.amp_loco.mdp as mdp

# L0 body / geom / site groups.
_ANKLE_ROLL_BODIES = ("left_ankle_roll_link", "right_ankle_roll_link")
_TERMINATION_BODIES = (
  "base_link",
  "left_hip_pitch_link", "left_hip_roll_link", "left_hip_yaw_link",
  "right_hip_pitch_link", "right_hip_roll_link", "right_hip_yaw_link",
)
_FOOT_GEOMS = tuple(
  f"{side}_foot{i}_collision" for side in ("left", "right") for i in range(1, 5)
)
_FOOT_SITES = ("left_foot", "right_foot")
_ROOT_BODY = "base_link"


def l0_amp_rough_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """L0 AMP rough-terrain locomotion configuration (LeggedLab-parity)."""
  cfg = make_amp_env_cfg()

  # MuJoCo engine config (rough terrain) — restored to the committed values.
  cfg.sim.mujoco.ccd_iterations = 128
  cfg.sim.contact_sensor_maxmatch = 128
  cfg.sim.nconmax = 48

  cfg.scene.entities = {"robot": get_l0_robot_cfg()}

  # Terrain scan anchored to the base.
  for sensor in cfg.scene.sensors or ():
    if sensor.name == "terrain_scan":
      assert isinstance(sensor, RayCastSensorCfg)
      sensor.frame.name = _ROOT_BODY

  # Contact sensors: feet-vs-ground (slip/contact obs) and base+hip-vs-ground
  # (termination). Both report per-slot found/force against the terrain.
  feet_ground_cfg = ContactSensorCfg(
    name="feet_ground_contact",
    primary=ContactMatch(
      mode="subtree",
      pattern=r"^(left_ankle_roll_link|right_ankle_roll_link)$",
      entity="robot",
    ),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
    track_air_time=True,
    history_length=3,  # Match LeggedLab's ankle-roll contact-force history.
  )
  termination_contact_cfg = ContactSensorCfg(
    name="termination_contact",
    # IMPORTANT: mode="body" (not "subtree"). base_link's subtree is the whole
    # robot incl. the feet, which are always on the ground — that would terminate
    # every env on spawn. "body" matches only the base/hip links' own collision
    # geoms, which touch the ground only when the robot has fallen.
    primary=ContactMatch(
      mode="body",
      pattern=r"^(base_link|.*_hip_pitch_link|.*_hip_roll_link|.*_hip_yaw_link)$",
      entity="robot",
    ),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
    history_length=3,
  )
  foot_self_contact_cfg = ContactSensorCfg(
    name="foot_self_contact",
    primary=ContactMatch(
      # One foot-vs-foot pair. Counting individual left geoms would give a
      # different cost after reflection when two left geoms touch one right.
      mode="subtree",
      pattern="left_ankle_roll_link",
      entity="robot",
    ),
    secondary=ContactMatch(
      mode="subtree",
      pattern="right_ankle_roll_link",
      entity="robot",
    ),
    fields=("found", "force"),
    reduce="maxforce",
    num_slots=1,
    history_length=3,
  )
  cfg.scene.sensors = (
    (cfg.scene.sensors or ())
    + (feet_ground_cfg, termination_contact_cfg, foot_self_contact_cfg)
  )

  if cfg.scene.terrain is not None and cfg.scene.terrain.terrain_generator is not None:
    cfg.scene.terrain.terrain_generator.curriculum = True

  # Per-joint action scale.
  joint_pos_action = cfg.actions["joint_pos"]
  assert isinstance(joint_pos_action, JointPositionActionCfg)
  joint_pos_action.scale = L0_ACTION_SCALE

  cfg.viewer.body_name = _ROOT_BODY

  twist_cmd = cfg.commands["twist"]
  assert isinstance(twist_cmd, mdp.IndependentUniformVelocityCommandCfg)
  twist_cmd.viz.z_offset = 0.5

  # Domain-randomization body/geom targets.
  cfg.events["foot_friction"].params["asset_cfg"].geom_names = _FOOT_GEOMS
  cfg.events["base_mass"].params["asset_cfg"].body_names = (_ROOT_BODY,)
  cfg.events["base_com"].params["asset_cfg"].body_names = (_ROOT_BODY,)

  # Reward body targets.
  cfg.rewards["feet_slide"].params["asset_cfg"].body_names = _ANKLE_ROLL_BODIES
  cfg.rewards["ankle_roll_link_world_roll"].params["asset_cfg"].body_names = _ANKLE_ROLL_BODIES

  if play:
    cfg.episode_length_s = int(1e9)
    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("push_robot", None)
    cfg.curriculum = {}
    twist_cmd.ranges.lin_vel_x = (0.0, 1.0)

  return cfg


def _l0_amp_flat_base_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """L0 AMP flat-terrain locomotion configuration (LeggedLab-parity)."""
  cfg = l0_amp_rough_env_cfg(play=play)

  # MuJoCo engine config (flat terrain) — restored to the committed values.
  cfg.sim.njmax = 640
  cfg.sim.mujoco.ccd_iterations = 50
  cfg.sim.contact_sensor_maxmatch = 256
  cfg.sim.nconmax = None

  assert cfg.scene.terrain is not None
  cfg.scene.terrain.terrain_type = "plane"
  cfg.scene.terrain.terrain_generator = None

  cfg.scene.sensors = tuple(
    s for s in (cfg.scene.sensors or ()) if s.name != "terrain_scan"
  )

  if play:
    twist_cmd = cfg.commands["twist"]
    assert isinstance(twist_cmd, mdp.IndependentUniformVelocityCommandCfg)
    twist_cmd.ranges.lin_vel_x = (-1.0, 1.2)
    twist_cmd.ranges.lin_vel_y = (0.0, 0.0)
    twist_cmd.ranges.ang_vel_z = (-3.14, 3.14)

  return cfg


def l0_amp_flat_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Strict-symmetric C2 training with turning and stop/go specialist groups."""
  from src.assets.robots.luvbotic_l0.l0_constants import get_symmetric_spec
  from src.tasks.amp_loco.mdp.mixed_contacts import configure_foot_contact_training
  from src.tasks.amp_loco.mdp.refinement import configure_specialist_training
  from src.tasks.amp_loco.mdp.strict_symmetry import configure_strict_symmetry

  cfg = _l0_amp_flat_base_env_cfg(play=play)
  cfg.scene.num_envs = 4096
  cfg.seed = 42
  configure_foot_contact_training(
    cfg, sliding_friction_range=(0.2, 1.2), fixed_foot_condim=3,
  )
  cfg.scene.entities["robot"].spec_fn = get_symmetric_spec
  configure_strict_symmetry(cfg)
  configure_specialist_training(cfg, play=play)
  return cfg


def l0_amp_flat_gap_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Strict-symmetric task with 2x original-vs-symmetric structural-gap DR."""
  from src.assets.robots.luvbotic_l0.l0_constants import get_symmetric_spec
  from src.tasks.amp_loco.mdp.mixed_contacts import configure_foot_contact_training
  from src.tasks.amp_loco.mdp.strict_symmetry import (
    configure_symmetric_gap_randomization,
    configure_strict_symmetry,
  )

  cfg = _l0_amp_flat_base_env_cfg(play=play)
  cfg.scene.num_envs = 4096
  cfg.seed = 42
  configure_foot_contact_training(cfg, sliding_friction_range=(0.2, 1.2), fixed_foot_condim=3)
  cfg.scene.entities["robot"].spec_fn = get_symmetric_spec
  configure_strict_symmetry(cfg)
  configure_symmetric_gap_randomization(cfg)
  return cfg
