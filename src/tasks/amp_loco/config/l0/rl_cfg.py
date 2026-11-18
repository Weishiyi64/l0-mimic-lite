"""RL configurations for the retained flat and rough L0 tasks."""

import os
from dataclasses import dataclass, field
from typing import List, Literal

from rsl_rl.runners.amp_variants import AmpVariant, amp_training_semantics

from mjlab.rl import (
  RslRlModelCfg,
  RslRlOnPolicyRunnerCfg,
  RslRlPpoAlgorithmCfg,
)


@dataclass
class RslRlAmpRunnerCfg(RslRlOnPolicyRunnerCfg):
  """Extended runner config with AMP-specific parameters (LeggedLab-parity).

  AMP expert data are simulator-independent TXT motions loaded by the
  ported AMPLoader; the discriminator owns its own optimizer and obs
  normalization (LeggedLab semantics). See Phase B/K of the parity port.
  """

  # Structural C2 actor / invariant critic, same architecture as Isaac Lab L0.
  policy_class_name: str = "L0EquivariantActorCritic"
  amp_training_variant: AmpVariant = "c2_amp_fixed"

  # --- AMP data / loader ---
  amp_motion_files: str | tuple[str, ...] = ""  # one or more TXT files/directories
  amp_discriminator_mode: Literal["single", "dual_turn"] = "single"
  amp_base_motion_files: str | tuple[str, ...] = ""
  amp_turn_motion_files: str | tuple[str, ...] = ""
  amp_turn_linear_command_tolerance: float = 1.0e-6
  amp_turn_angular_command_tolerance: float = 1.0e-6
  amp_turn_stop_routing: bool = False
  amp_turn_stop_contact_time_s: float = 0.10
  amp_turn_stop_linear_speed_threshold: float = 0.10
  amp_turn_stop_angular_speed_threshold: float = 0.20
  amp_num_preload_transitions: int = 2_000_000
  amp_preload_transitions: bool = True
  num_amp_history_steps: int = 3
  amp_joint_names: tuple = ()  # 12 leg joints in active (find_joints) order
  amp_anchor_names: tuple = ()  # (left_ankle_roll_link, right_ankle_roll_link)

  # --- discriminator / AMP loss ---
  amp_reward_coef: float = 0.01
  amp_task_reward_lerp: float = 0.3
  amp_discr_hidden_dims: List[int] = field(default_factory=lambda: [1024, 512])
  amp_loss_function: str = "LSGAN"
  amp_discr_learning_rate: float = 1.0e-4
  amp_discr_weight_decay_trunk: float = 1.0e-4
  amp_discr_weight_decay_linear: float = 1.0e-2
  disc_max_grad_norm: float = 1.0
  grad_penalty_scale: float = 10.0
  amp_obs_weights: list | None = None
  amp_mirror_invariant: bool = False

  # --- policy std floor / symmetry ---
  min_normalized_std: List[float] = field(default_factory=lambda: [0.05] * 12)
  symmetry_cfg: dict[str, bool | str | float] | None = None

# LeggedLab AMP expert motions are simulator-independent TXT files.
_MOTION_DATA_DIR = os.path.join(
  os.path.dirname(os.path.abspath(__file__)),
  os.pardir, os.pardir, os.pardir, os.pardir, os.pardir,
  "src", "assets", "motions", "luvbotic_l0", "amp_txt",
)

# 12 leg joints in the canonical (LeggedLab MUJOCO) order. The env AMP obs and
# the AMPLoader both reorder to this list so policy/expert columns align.
_L0_AMP_JOINT_NAMES = (
  "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
  "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
  "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
  "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
)


def l0_amp_ppo_runner_cfg(variant: AmpVariant = "c2_amp_fixed") -> RslRlAmpRunnerCfg:
  """RL runner config for L0 AMP locomotion — LeggedLab-parity."""
  amp_training_semantics(variant)  # Reject misspelled variants before training.
  original = variant == "original"
  hidden_dims = (512, 256, 128) if original else (784, 392, 196)
  return RslRlAmpRunnerCfg(
    amp_training_variant=variant,
    policy_class_name="ActorCritic" if original else "L0EquivariantActorCritic",
    actor=RslRlModelCfg(
      hidden_dims=hidden_dims,
      activation="elu",
      obs_normalization=True,  # empirical (running mean/std) obs normalization
      distribution_cfg={
        "class_name": "GaussianDistribution",
        "init_std": 1.0,
        "std_type": "scalar",
      },
    ),
    critic=RslRlModelCfg(
      hidden_dims=hidden_dims,
      activation="elu",
      obs_normalization=True,
    ),
    algorithm=RslRlPpoAlgorithmCfg(
      value_loss_coef=1.0,
      use_clipped_value_loss=True,
      clip_param=0.2,
      entropy_coef=0.01,
      num_learning_epochs=5,
      num_mini_batches=4,
      learning_rate=1.0e-4,
      schedule="adaptive",
      gamma=0.99,
      lam=0.95,
      desired_kl=0.01,
      max_grad_norm=1.0,
      class_name="AMPPPO",
    ),
    experiment_name="l0_flat_amp",
    logger="tensorboard",
    save_interval=100,
    num_steps_per_env=24,
    max_iterations=100000,
    clip_actions=100.0,  # LeggedLab parity.
    # --- AMP data / loader ---
    amp_motion_files=os.path.normpath(_MOTION_DATA_DIR),
    amp_num_preload_transitions=2_000_000,
    amp_preload_transitions=True,
    num_amp_history_steps=3,
    amp_joint_names=_L0_AMP_JOINT_NAMES,
    amp_anchor_names=("left_ankle_roll_link", "right_ankle_roll_link"),
    # --- discriminator / AMP loss ---
    amp_reward_coef=0.01,
    amp_task_reward_lerp=0.3,
    amp_discr_hidden_dims=[1024, 512],
    amp_loss_function="LSGAN",
    amp_discr_learning_rate=1.0e-4,
    amp_discr_weight_decay_trunk=1.0e-4,
    amp_discr_weight_decay_linear=1.0e-2,
    disc_max_grad_norm=1.0,
    grad_penalty_scale=10.0,
    amp_obs_weights=None,
    # --- policy std floor / symmetry ---
    min_normalized_std=[0.05] * 12,
    symmetry_cfg={
      "use_data_augmentation": True,
      "use_mirror_loss": True,
      "data_augmentation_func": "src.tasks.amp_loco.mdp.l0_symmetry:l0_data_augmentation",
      "mirror_loss_coeff": 0.2,
    } if original else None,
  )


def l0_flat_amp_runner_cfg() -> RslRlAmpRunnerCfg:
  """Train L0 flat locomotion from scratch with C2 AMP semantics."""
  cfg = l0_amp_ppo_runner_cfg("c2")
  cfg.seed = 42
  cfg.resume = False
  cfg.amp_mirror_invariant = True
  motion_root = os.path.dirname(_MOTION_DATA_DIR)
  cfg.amp_motion_files = (
    os.path.normpath(os.path.join(motion_root, "amp_symmetric_turn")),
    os.path.normpath(os.path.join(motion_root, "amp_turn_stop_policy6200_v2")),
  )
  cfg.amp_base_motion_files = os.path.normpath(os.path.join(motion_root, "amp_symmetric_turn"))
  cfg.amp_turn_motion_files = os.path.normpath(
    os.path.join(motion_root, "amp_turn_stop_policy6200_v2")
  )
  cfg.run_name = "v5_c2_reference_stance_yaw5_fresh"
  return cfg


def l0_flat_amp_gap_runner_cfg() -> RslRlAmpRunnerCfg:
  """Runner for symmetric model-gap randomization experiment."""
  cfg = l0_flat_amp_runner_cfg()
  cfg.run_name = "v5_c2_symmetric_gap2x_condim3_turn"
  return cfg
