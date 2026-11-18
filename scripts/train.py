"""Script to train RL agent with RSL-RL."""

import logging
import os
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Literal, cast

REPO_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT_STR = str(REPO_ROOT)
if REPO_ROOT_STR in sys.path:
  sys.path.remove(REPO_ROOT_STR)
sys.path.insert(0, REPO_ROOT_STR)

import tyro

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.rl import MjlabOnPolicyRunner, RslRlBaseRunnerCfg, RslRlVecEnvWrapper
from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.tasks.tracking.mdp import MotionCommandCfg
from mjlab.utils.gpu import select_gpus
from mjlab.utils.os import dump_yaml, get_checkpoint_path
from mjlab.utils.torch import configure_torch_backends
from mjlab.utils.wrappers import VideoRecorder
from src.tasks.amp_loco.amp_env import amp_env_class
from src.tasks.amp_loco.mdp.stationary_pose_ablation import (
  StationaryPoseExperiment, configure_stationary_pose_experiment, configure_turn_stop_experiment,
)


@dataclass(frozen=True)
class TrainConfig:
  env: ManagerBasedRlEnvCfg
  agent: RslRlBaseRunnerCfg
  stationary_pose_experiment: StationaryPoseExperiment = "baseline"
  stationary_pose_delay_s: float | None = None
  stationary_reward_recipe: Literal[
    "reference", "legacy-four", "remove-four", "contact6-body-yaw",
    "contact6-body-yaw-tuned", "contact6-body-yaw-only-w10",
    "contact6-body-yaw-only-w20", "contact6-yaw-foreaft-only-w10",
    "contact6-stop-align-stable-w10",
    "contact6-universal-stop-align-w10",
    "latch-w1", "latch-w005", "latch-w005-yaw-delay1", "latch-linear",
  ] = "reference"
  hip_roll_yaw_kd: float | None = None
  turn_stop_training_recipe: Literal[
    "baseline", "high-risk-phase-touchdown", "high-risk-universal-stop-touchdown",
  ] = "baseline"
  extra_touchdown_weight: float = 2.0
  disable_turn_stop_group: bool = False
  amp_data_recipe: Literal["configured", "base-only", "dual-base-turn"] = "configured"
  amp_turn_stop_routing: bool = False
  turn_stop_experiment: Literal[
    "none", "delay05", "turn-foot-yaw", "reference-pose", "support-anchor",
    "support-anchor-pitch", "support-anchor-smooth", "support-anchor-both",
    "support-anchor-both-reference", "support-anchor-pitch-pos10-deadzone10",
    "support-anchor-pitch-pos10-deadzone10-smooth-no-turn-push",
    "support-anchor-pitch-pos10-deadzone10-smooth-no-turn-push-refpose-immediate",
    "support-anchor-pitch-pos10-deadzone10-smooth-no-turn-push-refpose-immediate-continuous-yaw",
    "support-anchor-pitch-pos10-deadzone10-smooth-no-turn-push-hip-yaw-smooth",
  ] = "none"
  symmetric_robot: bool = False
  strict_symmetry: bool = False
  max_foot_air_time: float | None = None
  action_rate_default_weight: float | None = None
  foot_sliding_friction_range: tuple[float, float] | None = None
  foot_torsional_friction_range: tuple[float, float] | None = None
  mixed_foot_condim: bool = False
  foot_condim: Literal[3, 4] | None = None
  motion_file: str | None = None
  video: bool = False
  video_length: int = 200
  video_interval: int = 2000
  enable_nan_guard: bool = False
  torchrunx_log_dir: str | None = None
  gpu_ids: list[int] | Literal["all"] | None = field(default_factory=lambda: [0])

  @staticmethod
  def from_task(task_id: str) -> "TrainConfig":
    env_cfg = load_env_cfg(task_id)
    agent_cfg = load_rl_cfg(task_id)
    return TrainConfig(env=env_cfg, agent=agent_cfg)


def configure_stationary_pose_delay(env_cfg: ManagerBasedRlEnvCfg, delay_s: float | None) -> None:
  """Override only the reference-pose activation delay for timing ablations."""
  if delay_s is None:
    return
  if delay_s < 0.0:
    raise ValueError("Stationary reference-pose delay must be nonnegative")
  reward = env_cfg.rewards.get("stationary_reference_pose")
  if reward is None:
    raise ValueError("Stationary reference-pose delay requires a stationary_reference_pose reward")
  reward.params["activation_delay_s"] = float(delay_s)


def configure_hip_roll_yaw_kd(env_cfg: ManagerBasedRlEnvCfg, kd: float | None) -> None:
  """Override only the nominal hip-roll and hip-yaw actuator damping."""
  if kd is None:
    return
  if not 0.0 <= kd < float("inf"):
    raise ValueError("hip-roll/yaw Kd must be finite and nonnegative")
  from mjlab.actuator import DelayedActuatorCfg

  robot = env_cfg.scene.entities["robot"]
  matched = []
  for wrapped in robot.articulation.actuators:
    actuator = wrapped.base_cfg if isinstance(wrapped, DelayedActuatorCfg) else wrapped
    names = tuple(actuator.target_names_expr)
    if names in ((".*_hip_roll_joint",), (".*_hip_yaw_joint",)):
      actuator.damping = float(kd)
      matched.extend(names)
  if len(matched) != 2:
    raise ValueError(f"Expected hip-roll and hip-yaw actuators, matched {matched}")


def run_train(task_id: str, cfg: TrainConfig, log_dir: Path) -> None:
  cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
  if cuda_visible == "":
    device = "cpu"
    seed = cfg.agent.seed
    rank = 0
  else:
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    # Set EGL device to match the CUDA device.
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(local_rank)
    device = f"cuda:{local_rank}"
    # Set seed to have diversity in different processes.
    seed = cfg.agent.seed + local_rank

  configure_torch_backends()

  cfg.agent.seed = seed
  cfg.env.seed = seed
  configure_hip_roll_yaw_kd(cfg.env, cfg.hip_roll_yaw_kd)
  if cfg.hip_roll_yaw_kd is not None:
    print(f"[INFO] Nominal hip-roll/hip-yaw Kd: {cfg.hip_roll_yaw_kd:g}")

  if cfg.amp_data_recipe == "base-only":
    cfg.agent.amp_discriminator_mode = "single"
    cfg.agent.amp_motion_files = cfg.agent.amp_base_motion_files
    print(f"[INFO] AMP data recipe: single/base-only ({cfg.agent.amp_motion_files})")
  elif cfg.amp_data_recipe == "dual-base-turn":
    cfg.agent.amp_discriminator_mode = "dual_turn"
    if not cfg.agent.amp_base_motion_files or not cfg.agent.amp_turn_motion_files:
      raise ValueError("Dual AMP requires both base and turn motion sources")
    print(
      "[INFO] AMP data recipe: dual base/turn "
      f"({cfg.agent.amp_base_motion_files}; {cfg.agent.amp_turn_motion_files})"
    )

  cfg.agent.amp_turn_stop_routing = cfg.amp_turn_stop_routing
  if cfg.amp_turn_stop_routing:
    if cfg.agent.amp_discriminator_mode != "dual_turn":
      raise ValueError("Turn-stop AMP routing requires the dual discriminator")
    print("[INFO] AMP routing: keep turn style after zero command until settled double support")

  if cfg.stationary_reward_recipe == "legacy-four":
    if task_id != "l0_flat_amp":
      raise ValueError("Legacy stationary rewards require l0_flat_amp")
    from src.tasks.amp_loco.mdp.legacy_stationary import configure_legacy_stationary_rewards

    configure_legacy_stationary_rewards(cfg.env)
    print("[INFO] Stationary reward recipe: archived 2026-11-02 four-term recipe")
  elif cfg.stationary_reward_recipe == "remove-four":
    from src.tasks.amp_loco.mdp.legacy_stationary import remove_legacy_stationary_rewards

    remove_legacy_stationary_rewards(cfg.env)
    print("[INFO] Stationary reward recipe: all four archived terms removed")
  elif cfg.stationary_reward_recipe in ("contact6-body-yaw", "contact6-body-yaw-tuned"):
    from src.tasks.amp_loco.mdp.legacy_stationary import configure_contact_gated_stationary_rewards

    tuned = cfg.stationary_reward_recipe.endswith("-tuned")
    configure_contact_gated_stationary_rewards(
      cfg.env,
      joint_velocity_weight=-2.0 if tuned else -1.0,
      fore_aft_weight=-5.0 if tuned else -10.0,
      yaw_alignment_weight=-5.0 if tuned else -10.0,
    )
    print(f"[INFO] Stationary reward recipe: {cfg.stationary_reward_recipe}")
  elif cfg.stationary_reward_recipe in (
    "contact6-body-yaw-only-w10", "contact6-body-yaw-only-w20",
  ):
    from src.tasks.amp_loco.mdp.legacy_stationary import (
      configure_contact_gated_body_yaw_only_reward,
    )

    weight = -20.0 if cfg.stationary_reward_recipe.endswith("w20") else -10.0
    configure_contact_gated_body_yaw_only_reward(
      cfg.env, yaw_alignment_weight=weight,
    )
    print(
      "[INFO] Stationary reward recipe: contact-gated body/feet yaw only "
      f"(weight={weight:g})"
    )
  elif cfg.stationary_reward_recipe == "contact6-yaw-foreaft-only-w10":
    from src.tasks.amp_loco.mdp.legacy_stationary import (
      configure_contact_gated_yaw_fore_aft_only_rewards,
    )

    configure_contact_gated_yaw_fore_aft_only_rewards(cfg.env)
    print(
      "[INFO] Stationary reward recipe: contact6 body/feet yaw plus fore/aft "
      "alignment w10, shared zero/contact gate, 8 mm fore/aft deadzone; "
      "no stationary joint/base damping"
    )
  elif cfg.stationary_reward_recipe == "contact6-stop-align-stable-w10":
    from src.tasks.amp_loco.mdp.legacy_stationary import (
      configure_contact_gated_stop_alignment_rewards,
    )

    configure_contact_gated_stop_alignment_rewards(cfg.env)
    print(
      "[INFO] Stationary reward recipe: preserve contact6 body-yaw w10; "
      "add fore/aft w10 plus contact-gated joint/base damping"
    )
  elif cfg.stationary_reward_recipe == "contact6-universal-stop-align-w10":
    from src.tasks.amp_loco.mdp.stop_latch import (
      configure_universal_stop_alignment_rewards,
    )

    configure_universal_stop_alignment_rewards(cfg.env)
    print(
      "[INFO] Stationary reward recipe: universal stop fore/aft deadzone w10; "
      "no stationary joint/base damping; preserve contact6 yaw w10"
    )

  if cfg.stationary_reward_recipe.startswith("latch-"):
    from src.tasks.amp_loco.mdp.stop_latch import configure_stop_latch_experiment

    configure_stop_latch_experiment(cfg.env, cfg.stationary_reward_recipe)
    print(f"[INFO] Stationary reward recipe: {cfg.stationary_reward_recipe}")

  if cfg.turn_stop_training_recipe == "high-risk-phase-touchdown":
    if task_id != "l0_flat_amp":
      raise ValueError("Targeted turn-stop training requires l0_flat_amp")
    from src.tasks.amp_loco.mdp.refinement import (
      configure_high_risk_phase_touchdown_training,
    )

    configure_high_risk_phase_touchdown_training(
      cfg.env, extra_touchdown_weight=cfg.extra_touchdown_weight,
    )
    print(
      "[INFO] Turn-stop training: 30% specialist group, 75% |yaw|>=2 rad/s, "
      "balanced contact phases, landing-event reward"
    )
    print(f"[INFO] Extra touchdown event penalty: {cfg.extra_touchdown_weight:g}")
  elif cfg.turn_stop_training_recipe == "high-risk-universal-stop-touchdown":
    if task_id != "l0_flat_amp":
      raise ValueError("Universal stop touchdown training requires l0_flat_amp")
    from src.tasks.amp_loco.mdp.refinement import (
      configure_universal_stop_touchdown_training,
    )

    configure_universal_stop_touchdown_training(
      cfg.env, extra_touchdown_weight=cfg.extra_touchdown_weight,
    )
    print(
      "[INFO] Stop training: high-risk turn phase sampling plus universal "
      "forward/backward/turn touchdown fore/aft alignment"
    )
    print(f"[INFO] Extra touchdown event penalty: {cfg.extra_touchdown_weight:g}")

  if cfg.disable_turn_stop_group:
    if task_id != "l0_flat_amp":
      raise ValueError("Turn-stop group override requires l0_flat_amp")
    command = cfg.env.commands.get("twist")
    if command is None or not hasattr(command, "turn_stop_fraction"):
      raise ValueError("The twist command does not expose turn_stop_fraction")
    command.turn_stop_fraction = 0.0
    print("[INFO] Dedicated turn-stop environment group disabled")

  if cfg.turn_stop_experiment != "none":
    if task_id != "l0_flat_amp" or cfg.stationary_pose_experiment != "baseline":
      raise ValueError("Turn-stop experiments require l0_flat_amp and baseline stationary pose option")
    if cfg.turn_stop_experiment.startswith("support-anchor"):
      from src.tasks.amp_loco.mdp.support_anchor import configure_support_anchor_training
      refinement = cfg.turn_stop_experiment.removeprefix("support-anchor").lstrip("-") or "baseline"
      configure_support_anchor_training(cfg.env, refinement=refinement)
    else:
      configure_turn_stop_experiment(cfg.env, cfg.turn_stop_experiment)
    print(f"[INFO] Turn-stop experiment: {cfg.turn_stop_experiment}")

  if cfg.stationary_pose_experiment != "baseline":
    if task_id != "l0_flat_amp":
      raise ValueError("Stationary pose experiments require l0_flat_amp")
    configure_stationary_pose_experiment(cfg.env, cfg.stationary_pose_experiment)
    print(f"[INFO] Stationary pose experiment: {cfg.stationary_pose_experiment}")

  if cfg.stationary_pose_delay_s is not None and cfg.stationary_reward_recipe != "reference":
    raise ValueError("--stationary-pose-delay-s applies only to the reference recipe")
  configure_stationary_pose_delay(cfg.env, cfg.stationary_pose_delay_s)
  if cfg.stationary_pose_delay_s is not None:
    print(f"[INFO] Stationary reference-pose delay: {cfg.stationary_pose_delay_s:g} s")

  if cfg.max_foot_air_time is not None:
    if cfg.max_foot_air_time <= 0.0:
      raise ValueError("max_foot_air_time must be positive")
    cfg.env.rewards["feet_air_time_excess"].params["max_air_time"] = (
      cfg.max_foot_air_time
    )
  if cfg.action_rate_default_weight is not None:
    if cfg.action_rate_default_weight > 0.0:
      raise ValueError("action_rate_default_weight must be nonpositive")
    cfg.env.rewards["action_rate_default"].weight = cfg.action_rate_default_weight

  from src.tasks.amp_loco.mdp.mixed_contacts import configure_foot_contact_training

  configure_foot_contact_training(
    cfg.env,
    sliding_friction_range=cfg.foot_sliding_friction_range,
    torsional_friction_range=cfg.foot_torsional_friction_range,
    mixed_foot_condim=cfg.mixed_foot_condim,
    fixed_foot_condim=cfg.foot_condim,
  )

  if cfg.symmetric_robot:
    from src.assets.robots.luvbotic_l0.l0_constants import get_symmetric_spec

    cfg.env.scene.entities["robot"].spec_fn = get_symmetric_spec
    print("[INFO] Using symmetric L0 geometry/inertia; task randomization unchanged.")

  if cfg.strict_symmetry:
    from src.tasks.amp_loco.mdp.strict_symmetry import configure_strict_symmetry
    if not cfg.symmetric_robot or cfg.agent.policy_class_name != "L0EquivariantActorCritic":
      raise ValueError("Strict symmetry requires symmetric XML and the C2 policy")
    configure_strict_symmetry(cfg.env)
    cfg.agent.amp_mirror_invariant = True
    print("[INFO] Strict symmetry: paired physics, invariant AMP, mirror-paired experts.")

  print(f"[INFO] Training with: device={device}, seed={seed}, rank={rank}")

  # Check if this is a tracking task by checking for motion command.
  is_tracking_task = "motion" in cfg.env.commands and isinstance(
    cfg.env.commands["motion"], MotionCommandCfg
  )

  if is_tracking_task:
    if not cfg.motion_file:
      raise ValueError("For tracking tasks, --motion-file must be set ...")
    motion_path = Path(cfg.motion_file).expanduser().resolve()
    if not motion_path.exists():
      raise FileNotFoundError(f"Motion file not found: {motion_path}")
    motion_cmd = cfg.env.commands["motion"]
    assert isinstance(motion_cmd, MotionCommandCfg)
    motion_cmd.motion_file = str(motion_path)
    print(f"[INFO] Using motion file: {motion_cmd.motion_file}")

    # Check if motion_file is already set (e.g., via CLI --env.commands.motion.motion-file).
    if motion_cmd.motion_file and Path(motion_cmd.motion_file).exists():
      print(f"[INFO] Using local motion file: {motion_cmd.motion_file}")

  # Enable NaN guard if requested.
  if cfg.enable_nan_guard:
    cfg.env.sim.nan_guard.enabled = True
    print(f"[INFO] NaN guard enabled, output dir: {cfg.env.sim.nan_guard.output_dir}")

  if rank == 0:
    print(f"[INFO] Logging experiment in directory: {log_dir}")

  env_cls = amp_env_class(cfg.env, cfg.agent)
  env = env_cls(
    cfg=cfg.env, device=device, render_mode="rgb_array" if cfg.video else None
  )

  log_root_path = log_dir.parent  # Go up from specific run dir to experiment dir.

  resume_path: Path | None = None
  if cfg.agent.resume:
    # Load checkpoint from local filesystem.
    resume_path = get_checkpoint_path(
      log_root_path, cfg.agent.load_run, cfg.agent.load_checkpoint
    )

  # Only record videos on rank 0 to avoid multiple workers writing to the same files.
  if cfg.video and rank == 0:
    env = VideoRecorder(  # 写一个自己的包装器，用于motion tracking
      env,
      video_folder=Path(log_dir) / "videos" / "train",
      step_trigger=lambda step: step % cfg.video_interval == 0,
      video_length=cfg.video_length,
      disable_logger=True,
    )
    print("[INFO] Recording videos during training.")

  env = RslRlVecEnvWrapper(env, clip_actions=cfg.agent.clip_actions) # 因为我要接上自己的rsl_rl，所以要重新写一个包装器

  agent_cfg = asdict(cfg.agent)
  env_cfg = asdict(cfg.env)

  runner_cls = load_runner_cls(task_id)
  if runner_cls is None:
    runner_cls = MjlabOnPolicyRunner   # 

  runner_kwargs = {}
  runner = runner_cls(env, agent_cfg, str(log_dir), device, **runner_kwargs)

  runner.add_git_repo_to_log(__file__)
  if resume_path is not None:
    print(f"[INFO]: Loading model checkpoint from: {resume_path}")
    runner.load(str(resume_path))

  # Only write config files from rank 0 to avoid race conditions.
  if rank == 0:
    dump_yaml(log_dir / "params" / "env.yaml", env_cfg)
    dump_yaml(log_dir / "params" / "agent.yaml", agent_cfg)

  runner.learn(
    num_learning_iterations=cfg.agent.max_iterations, init_at_random_ep_len=True
  )

  env.close()


def launch_training(task_id: str, args: TrainConfig | None = None):
  args = args or TrainConfig.from_task(task_id)

  # Create log directory once before launching workers.
  log_root_path = Path("logs") / "rsl_rl" / args.agent.experiment_name
  log_root_path.resolve()
  log_dir_name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
  if args.agent.run_name:
    log_dir_name += f"_{args.agent.run_name}"
  log_dir = log_root_path / log_dir_name

  # Select GPUs based on CUDA_VISIBLE_DEVICES and user specification.
  selected_gpus, num_gpus = select_gpus(args.gpu_ids)

  # Set environment variables for all modes.
  if selected_gpus is None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
  else:
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, selected_gpus))
  os.environ["MUJOCO_GL"] = "egl"

  if num_gpus <= 1:
    # CPU or single GPU: run directly without torchrunx.
    run_train(task_id, args, log_dir)
  else:
    # Multi-GPU: use torchrunx.
    import torchrunx

    # torchrunx redirects stdout to logging.
    logging.basicConfig(level=logging.INFO)

    # Configure torchrunx logging directory.
    # Priority: 1) existing env var, 2) user flag, 3) default to {log_dir}/torchrunx.
    if "TORCHRUNX_LOG_DIR" not in os.environ:
      if args.torchrunx_log_dir is not None:
        # User specified a value via flag (could be "" to disable).
        os.environ["TORCHRUNX_LOG_DIR"] = args.torchrunx_log_dir
      else:
        # Default: put logs in training directory.
        os.environ["TORCHRUNX_LOG_DIR"] = str(log_dir / "torchrunx")

    print(f"[INFO] Launching training with {num_gpus} GPUs", flush=True)
    torchrunx.Launcher(
      hostnames=["localhost"],
      workers_per_host=num_gpus,
      backend=None,  # Let rsl_rl handle process group initialization.
      copy_env_vars=torchrunx.DEFAULT_ENV_VARS_FOR_COPY + ("MUJOCO*",),
    ).run(run_train, task_id, args, log_dir)


def main():
  # Parse first argument to choose the task.
  # Import tasks to populate the registry.
  import mjlab.tasks  # noqa: F401
  import src.tasks

  all_tasks = list_tasks()
  chosen_task, remaining_args = tyro.cli(
    tyro.extras.literal_type_from_choices(all_tasks),
    add_help=False,
    return_unknown_args=True,
    config=mjlab.TYRO_FLAGS,
  )

  args = tyro.cli(
    TrainConfig,
    args=remaining_args,
    default=TrainConfig.from_task(chosen_task),
    prog=sys.argv[0] + f" {chosen_task}",
    config=mjlab.TYRO_FLAGS,
  )
  del remaining_args

  launch_training(task_id=chosen_task, args=args)


if __name__ == "__main__":
  main()
