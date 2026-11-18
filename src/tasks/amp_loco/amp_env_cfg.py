"""AMP locomotion task config — LeggedLab-parity (12-DoF legs, no recovery).

`make_amp_env_cfg()` builds the robot-agnostic structure (observations, rewards,
terminations, domain randomization, commands, curriculum) mirroring
LeggedLab_AMP. Robot-specific body/geom/site names are filled by the per-robot
config. The AMP observation group reproduces the AMPLoader 48-d per-step layout
(joint+foot-anchor) over 3 history frames.
"""

import math
from dataclasses import replace

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.action_manager import ActionTermCfg
from mjlab.managers.command_manager import CommandTermCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import GridPatternCfg, ObjRef, RayCastSensorCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.terrains.config import ROUGH_TERRAINS_CFG
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.viewer import ViewerConfig

import src.tasks.amp_loco.mdp as mdp

# Canonical 12 leg joints / 2 foot anchors (must match the AMPLoader ordering).
_AMP_JOINT_NAMES = (
  "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
  "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
  "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
  "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
)
_AMP_ANCHOR_NAMES = ("left_ankle_roll_link", "right_ankle_roll_link")
_AMP_FOOT_SITES = ("left_foot", "right_foot")
_AMP_ANKLE_ROLL_BODIES = ("left_ankle_roll_link", "right_ankle_roll_link")
_FEET_GROUND_SENSOR = "feet_ground_contact"
_FOOT_SELF_CONTACT_SENSOR = "foot_self_contact"

# Joint groups for split action-rate / torque penalties (LeggedLab parity).
_ACT_RATE_DEFAULT = (".*_hip_pitch_joint", ".*_hip_yaw_joint", ".*_knee_joint")
_ACT_RATE_SPECIFIC = (".*_hip_roll_joint", ".*_ankle_pitch_joint", ".*_ankle_roll_joint")
_TORQUE_HIP_YAW_ANKLE_PITCH = (".*_hip_yaw_joint", ".*_ankle_pitch_joint")
_TORQUE_ANKLE_ROLL = (".*_ankle_roll_joint",)
_TORQUE_4340P = (".*_hip_roll_joint",)


def make_amp_env_cfg() -> ManagerBasedRlEnvCfg:
  """Create the LeggedLab-parity AMP locomotion task configuration."""

  ##
  # Sensors
  ##
  terrain_scan = RayCastSensorCfg(
    name="terrain_scan",
    frame=ObjRef(type="body", name="", entity="robot"),  # Set per-robot.
    ray_alignment="yaw",
    pattern=GridPatternCfg(size=(1.6, 1.0), resolution=0.1),
    max_distance=5.0,
    exclude_parent_body=True,
    debug_vis=True,
    viz=RayCastSensorCfg.VizCfg(show_normals=True),
  )

  ##
  # Observations (obs_scales all 1.0; LeggedLab noise scales)
  ##
  actor_terms = {
    "base_ang_vel": ObservationTermCfg(
      func=mdp.builtin_sensor,
      params={"sensor_name": "robot/imu_ang_vel"},
      noise=Unoise(n_min=-0.3, n_max=0.3),
    ),
    "projected_gravity": ObservationTermCfg(
      func=mdp.projected_gravity,
      noise=Unoise(n_min=-0.05, n_max=0.05),
    ),
    "command": ObservationTermCfg(
      func=mdp.generated_commands,
      params={"command_name": "twist"},
    ),
    "joint_pos": ObservationTermCfg(
      func=mdp.joint_pos_rel,
      noise=Unoise(n_min=-0.03, n_max=0.03),
      params={"biased": True},
    ),
    "joint_vel": ObservationTermCfg(
      func=mdp.joint_vel_rel,
      noise=Unoise(n_min=-1.5, n_max=1.5),
    ),
    "actions": ObservationTermCfg(func=mdp.last_action),
  }

  critic_terms = {
    **actor_terms,
    "base_lin_vel": ObservationTermCfg(
      func=mdp.builtin_sensor,
      params={"sensor_name": "robot/imu_lin_vel"},
    ),
    "feet_contact": ObservationTermCfg(
      func=mdp.feet_contact,
      params={"sensor_name": _FEET_GROUND_SENSOR},
    ),
  }

  amp_terms = {
    "joint_pos": ObservationTermCfg(
      func=mdp.amp_joint_pos,
      params={"asset_cfg": SceneEntityCfg("robot", joint_names=_AMP_JOINT_NAMES, preserve_order=True)},
    ),
    "anchor_posture": ObservationTermCfg(
      func=mdp.amp_anchor_posture_b,
      params={"anchor_cfg": SceneEntityCfg("robot", body_names=_AMP_ANCHOR_NAMES, preserve_order=True)},
    ),
    "root_lin_vel": ObservationTermCfg(func=mdp.amp_root_lin_vel_b),
    "root_ang_vel": ObservationTermCfg(func=mdp.amp_root_ang_vel_b),
    "joint_vel": ObservationTermCfg(
      func=mdp.amp_joint_vel,
      params={"asset_cfg": SceneEntityCfg("robot", joint_names=_AMP_JOINT_NAMES, preserve_order=True)},
    ),
    "projected_gravity": ObservationTermCfg(func=mdp.projected_gravity),
    "base_height": ObservationTermCfg(func=mdp.amp_base_height),
  }

  # LeggedLab parity: clip actor + critic observations to ±100. Elementwise clip
  # commutes with concatenation, so per-term clip == clipping the full vector.
  # actor term cfgs are shared into critic_terms; amp obs is left unclipped.
  for _term in (*actor_terms.values(), critic_terms["base_lin_vel"], critic_terms["feet_contact"]):
    _term.clip = (-100.0, 100.0)

  observations = {
    "actor": ObservationGroupCfg(
      terms=actor_terms,
      concatenate_terms=True,
      enable_corruption=True,
      history_length=5,
      history_ordering="time",
    ),
    "critic": ObservationGroupCfg(
      terms=critic_terms,
      concatenate_terms=True,
      enable_corruption=False,
      history_length=5,
      history_ordering="time",
    ),
    "amp": ObservationGroupCfg(
      terms=amp_terms,
      concatenate_terms=True,
      enable_corruption=False,
      history_length=3,
      history_ordering="time",
    ),
  }

  ##
  # Metrics
  ##
  metrics = {
    "mean_action_acc": MetricsTermCfg(func=mdp.mean_action_acc),
  }

  ##
  # Actions
  ##
  actions: dict[str, ActionTermCfg] = {
    "joint_pos": JointPositionActionCfg(
      entity_name="robot",
      actuator_names=(".*",),
      scale=0.25,  # Override per-robot with L0_ACTION_SCALE.
      use_default_offset=True,
    )
  }

  ##
  # Commands (initial ranges; widened by curriculum). heading_command off.
  ##
  commands: dict[str, CommandTermCfg] = {
    "twist": mdp.IndependentUniformVelocityCommandCfg(
      entity_name="robot",
      resampling_time_range=(5.0, 10.0),
      rel_standing_envs=0.0,
      rel_heading_envs=0.0,
      heading_command=False,
      heading_control_stiffness=0.5,
      debug_vis=True,
      ranges=mdp.IndependentUniformVelocityCommandCfg.Ranges(
        lin_vel_x=(-0.6, 0.6),
        lin_vel_y=(0.0, 0.0),
        ang_vel_z=(-3.14, 3.14),
        heading=None,
      ),
    )
  }

  ##
  # Events (reset + domain randomization, LeggedLab parity)
  ##
  events = {
    "reset_robot_mixed": EventTermCfg(
      func=mdp.reset_robot_mixed,
      mode="reset",
      params={
        "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-3.14, 3.14)},
        "velocity_range": {
          "x": (-0.5, 0.5), "y": (-0.5, 0.5), "z": (-0.5, 0.5),
          "roll": (-0.5, 0.5), "pitch": (-0.8, 0.5), "yaw": (-0.5, 0.5),
        },
        "position_range": (-0.5, 0.5),
        "default_ratio": 0.2,
      },
    ),
    "push_robot": EventTermCfg(
      func=envs_mdp.push_by_setting_velocity,
      mode="interval",
      interval_range_s=(10.0, 15.0),
      params={
        "velocity_range": {"x": (-1.0, 0.5), "y": (-0.5, 0.5), "pitch": (-0.52, 0.0)},
      },
    ),
    "foot_friction": EventTermCfg(
      mode="startup",
      func=dr.geom_friction,
      params={
        "asset_cfg": SceneEntityCfg("robot", geom_names=()),  # Set per-robot.
        "operation": "abs",
        "ranges": {0: (0.4, 1.6), 1: (0.001, 0.1)},
        "axes": [0, 1],
        "shared_random": True,
      },
    ),
    "base_mass": EventTermCfg(
      mode="startup",
      func=dr.body_mass,
      params={
        "asset_cfg": SceneEntityCfg("robot", body_names=()),  # Set per-robot.
        "operation": "add",
        "ranges": (-1.0, 2.0),
      },
    ),
    "base_com": EventTermCfg(
      mode="startup",
      func=dr.body_com_offset,
      params={
        "asset_cfg": SceneEntityCfg("robot", body_names=()),  # Set per-robot.
        "operation": "add",
        "ranges": {0: (-0.03, 0.01), 1: (-0.02, 0.02), 2: (-0.02, 0.02)},
      },
    ),
    "joint_armature": EventTermCfg(
      mode="startup",
      func=dr.joint_armature,
      params={
        "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
        "operation": "scale",
        "ranges": (0.8, 1.2),
      },
    ),
    "joint_friction": EventTermCfg(
      mode="startup",
      func=dr.joint_friction,
      params={
        "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
        "operation": "add",
        "ranges": (0.05, 0.3),
      },
    ),
    "joint_default_pos": EventTermCfg(
      mode="startup",
      func=dr.joint_default_pos,
      params={
        "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
        "operation": "add",
        "ranges": (-0.05, 0.05),
      },
    ),
    "encoder_bias": EventTermCfg(
      mode="startup",
      func=dr.encoder_bias,
      params={
        "asset_cfg": SceneEntityCfg("robot"),
        "bias_range": (-0.01, 0.01),
      },
    ),
    # LeggedLab randomizes actuator gains per-episode (mode="reset"); scale is
    # applied to the *default* gains each time, so it does not compound.
    "pd_gains": EventTermCfg(
      mode="reset",
      func=dr.pd_gains,
      params={
        "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
        "kp_range": (0.8, 1.2),
        "kd_range": (0.8, 1.2),
        "operation": "scale",
      },
    ),
    # Per-env fixed actuator latency, resampled per episode.
    "action_delay": EventTermCfg(
      mode="reset",
      func=dr.sync_actuator_delays,
      params={"lag_range": (2, 8)},
    ),
  }

  ##
  # Rewards (LeggedLab L0 set)
  ##
  rewards = {
    "tracking_lin_vel": RewardTermCfg(
      func=mdp.track_lin_vel_xy_yaw_frame_exp,
      weight=1.0,
      params={
        "command_name": "twist",
        "std": 0.5,
        "std_slow": 0.4,
        "slow_threshold": 0.6,
        "x_weight": 0.5,
        "y_weight": 0.5,
      },
    ),
    "lin_vel_below_command": RewardTermCfg(
      func=mdp.lin_vel_below_command_l2,
      weight=-1.0,
      params={
        "command_name": "twist",
        "command_threshold": 0.2,
        "min_command_ratio": 0.5,
      },
    ),
    "tracking_ang_vel": RewardTermCfg(
      func=mdp.track_ang_vel_z_world_exp,
      weight=1.0,
      params={"command_name": "twist", "std": 0.55},
    ),
    "yaw_rate_opposite": RewardTermCfg(
      func=mdp.yaw_rate_opposite_direction_l2,
      weight=-1.0,
      params={"command_name": "twist", "command_threshold": 0.39},
    ),
    "ang_vel_xy": RewardTermCfg(func=mdp.ang_vel_xy_l2, weight=-0.1),
    "dof_acc_l2": RewardTermCfg(func=mdp.joint_acc_l2, weight=-2.5e-7),
    "flat_orientation_l2": RewardTermCfg(
      func=mdp.flat_orientation_y_l2,
      weight=-10.0,
      params={"command_name": "twist", "disable_command_threshold": 1.57},
    ),
    "feet_slide": RewardTermCfg(
      func=mdp.feet_slide,
      weight=-0.01,
      params={
        "sensor_name": _FEET_GROUND_SENSOR,
        "asset_cfg": SceneEntityCfg("robot", body_names=()),  # Set per-robot (ankle_roll links).
      },
    ),
    "feet_air_time_excess": RewardTermCfg(
      func=mdp.feet_air_time_excess,
      weight=-1.0,
      params={
        "sensor_name": _FEET_GROUND_SENSOR,
        "max_air_time": 0.26,
      },
    ),
    "feet_clearance": RewardTermCfg(
      func=mdp.feet_clearance,
      weight=-0.1,
      params={
        "command_name": "twist",
        "command_vx_range": (0.2, 0.8),
        "target_height": 0.08,
        "asset_cfg": SceneEntityCfg("robot", site_names=_AMP_FOOT_SITES),
      },
    ),
    "feet_swing_vel_z": RewardTermCfg(
      func=mdp.feet_swing_vel_z,
      weight=0.05,
      params={
        "command_name": "twist",
        "command_vx_range": (0.2, 0.8),
        "sensor_name": _FEET_GROUND_SENSOR,
        "asset_cfg": SceneEntityCfg("robot", body_names=_AMP_ANKLE_ROLL_BODIES),
        "max_vel": 0.5,
      },
    ),
    "foot_self_collision_penalty": RewardTermCfg(
      func=mdp.contact_collision_cost,
      weight=-10.0,
      params={"sensor_name": _FOOT_SELF_CONTACT_SENSOR, "force_threshold": 1.0},
    ),
    "action_rate_default": RewardTermCfg(
      func=mdp.action_rate_joint_l2,
      weight=-0.02,
      params={"asset_cfg": SceneEntityCfg("robot", joint_names=_ACT_RATE_DEFAULT)},
    ),
    "action_rate_specific": RewardTermCfg(
      func=mdp.action_rate_joint_l2,
      weight=-0.01,
      params={"asset_cfg": SceneEntityCfg("robot", joint_names=_ACT_RATE_SPECIFIC)},
    ),
    "torque_l2_1": RewardTermCfg(
      func=mdp.torque_l2,
      weight=-5e-4,
      params={"asset_cfg": SceneEntityCfg("robot", joint_names=_TORQUE_HIP_YAW_ANKLE_PITCH)},
    ),
    "torque_l2_2": RewardTermCfg(
      func=mdp.torque_l2,
      weight=-1e-3,
      params={"asset_cfg": SceneEntityCfg("robot", joint_names=_TORQUE_ANKLE_ROLL)},
    ),
    "torque_l2_3": RewardTermCfg(
      func=mdp.torque_l2,
      weight=-5e-5,
      params={"asset_cfg": SceneEntityCfg("robot", joint_names=_TORQUE_4340P)},
    ),
    "action_smoothness": RewardTermCfg(func=mdp.action_smoothness_l2, weight=-0.01),
    "joint_pos_limits": RewardTermCfg(
      func=mdp.joint_pos_limits,
      weight=-10.0,
    ),
    "foot_distance": RewardTermCfg(
      func=mdp.foot_distance,
      weight=-10.0,
      params={
        "asset_cfg": SceneEntityCfg(
          "robot",
          body_names=["left_ankle_roll_link", "right_ankle_roll_link"],
        ),
        "threshold": 0.16,
      },
    ),
    "ankle_roll_link_world_roll": RewardTermCfg(
      func=mdp.ankle_roll_link_world_roll,
      weight=-10.0,
      params={
        "asset_cfg": SceneEntityCfg("robot", body_names=()),  # Set per-robot (ankle_roll links).
        "sensor_name": _FEET_GROUND_SENSOR,
        "threshold": 1.0,
        "only_in_contact": False,
        "contact_scale": 1.0,
        "air_scale": 0.02,
      },
    ),
  }

  ##
  # Terminations (contact-force on base + hip; no orientation/height)
  ##
  terminations = {
    "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
    "illegal_contact": TerminationTermCfg(
      func=mdp.illegal_contact,
      params={"sensor_name": "termination_contact", "threshold": 1.0},
    ),
  }

  ##
  # Curriculum (grow penalties + widen command ranges on good tracking)
  ##
  def _penalty_curr(penalty_term: str, weight_min: float) -> CurriculumTermCfg:
    return CurriculumTermCfg(
      func=mdp.modify_penalty_weight_through_tracking_reward,
      params={
        "penalty_term_name": penalty_term,
        "tracking_term_name": "tracking_lin_vel",
        "episode_sums_threshold": 0.8,
        "soft_curriculum_degree": 0.0000025,
        "weight_min": weight_min,
      },
    )

  curriculum = {
    # "default_action_rate_curriculum": _penalty_curr("action_rate_default", -0.1),
    # "specific_action_rate_curriculum": _penalty_curr("action_rate_specific", -0.2),
    # "torque_1_curriculum": _penalty_curr("torque_l2_1", -5e-3),
    # "torque_2_curriculum": _penalty_curr("torque_l2_2", -1e-2),
    # "torque_3_curriculum": _penalty_curr("torque_l2_3", -5e-4),
    # "action_smoothness_curriculum": _penalty_curr("action_smoothness", -0.1),
    "orientation_curriculum": _penalty_curr("flat_orientation_l2", -50.0),
    "command_lin_vel_x_curriculum": CurriculumTermCfg(
      func=mdp.modify_command_lin_vel_x_range,
      params={
        "tracking_term_name": "tracking_lin_vel",
        "command_name": "twist",
        "episode_sums_threshold": 0.85,
        "step": 0.05,
        "max_neg": -1.0,
        "max_pos": 1.6,
      },
    ),
    # "command_lin_vel_xy_std_curriculum": CurriculumTermCfg(
    #   func=mdp.modify_reward_std_through_tracking_reward,
    #   params={
    #     "reward_term_name": "tracking_lin_vel",
    #     "tracking_term_name": "tracking_lin_vel",
    #     "episode_sums_threshold": 0.9,
    #     "step": 0.005,
    #     "std_min": 0.25,
    #     "std_slow_min": 0.25,
    #   },
    # ),
    # "command_ang_vel_z_curriculum": CurriculumTermCfg(
    #   func=mdp.modify_reward_std_through_tracking_reward,
    #   params={
    #     "reward_term_name": "tracking_ang_vel",
    #     "tracking_term_name": "tracking_ang_vel",
    #     "episode_sums_threshold": 0.75,
    #     "step": 0.005,
    #     "std_min": 0.25,
    #   },
    # ),
  }

  ##
  # Assemble and return
  ##
  return ManagerBasedRlEnvCfg(
    scene=SceneCfg(
      terrain=TerrainEntityCfg(
        terrain_type="generator",
        terrain_generator=replace(ROUGH_TERRAINS_CFG),
        max_init_terrain_level=5,
      ),
      sensors=(terrain_scan,),
      num_envs=1,
      extent=2.0,
    ),
    observations=observations,
    actions=actions,
    commands=commands,
    events=events,
    rewards=rewards,
    terminations=terminations,
    curriculum=curriculum,
    metrics=metrics,
    viewer=ViewerConfig(
      origin_type=ViewerConfig.OriginType.ASSET_BODY,
      entity_name="robot",
      body_name="",  # Set per-robot.
      distance=3.0,
      elevation=-5.0,
      azimuth=90.0,
    ),
    sim=SimulationCfg(
      nconmax=35,
      njmax=1500,
      mujoco=MujocoCfg(timestep=0.005, iterations=10, ls_iterations=20),
    ),
    decimation=4,
    episode_length_s=20.0,
  )
