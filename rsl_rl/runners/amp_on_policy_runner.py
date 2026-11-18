# Copyright (c) 2021-2024, The RSL-RL Project Developers.
# All rights reserved.
# Original code is licensed under the BSD-3-Clause license.
#
# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# Copyright (c) 2025-2026, The Legged Lab Project Developers.
# All rights reserved.
#
# Copyright (c) 2025-2026, The TienKung-Lab Project Developers.
# All rights reserved.
# Modifications are licensed under the BSD-3-Clause license.
#
# This file contains code derived from the RSL-RL, Isaac Lab, and Legged Lab Projects,
# with additional modifications by the TienKung-Lab Project,
# and is distributed under the BSD-3-Clause license.

from __future__ import annotations

import copy
import glob
import os
import statistics
import time
from collections import deque

import torch
from torch import nn

import rsl_rl
from rsl_rl.algorithms import AMPPPO
from rsl_rl.env import VecEnv
from rsl_rl.runners.amp_variants import amp_training_semantics
from rsl_rl.modules import (
    ActorCritic,
    ActorCriticRecurrent,
    AMPDiscriminator,
    EmpiricalNormalization,
    SymmetricEmpiricalNormalization,
    L0EquivariantActorCritic,
    StudentTeacher,
    StudentTeacherRecurrent,
)
from rsl_rl.utils import AMPLoader, store_code_state


def _migrate_train_cfg(train_cfg: dict) -> None:
    """Convert mjlab v5 actor/critic config format to legacy policy format."""
    if "policy" not in train_cfg and "actor" in train_cfg:
        actor_cfg = train_cfg.pop("actor")
        critic_cfg = train_cfg.pop("critic", {})
        # Remove the runner-level class_name (e.g. "OnPolicyRunner"); not used here.
        train_cfg.pop("class_name", None)
        policy_cfg: dict = {
            "class_name": train_cfg.get("policy_class_name", "ActorCritic"),
            "actor_hidden_dims": list(actor_cfg.get("hidden_dims", [256, 256, 256])),
            "critic_hidden_dims": list(critic_cfg.get("hidden_dims", [256, 256, 256])),
            "activation": actor_cfg.get("activation", "elu"),
        }
        dist_cfg = actor_cfg.get("distribution_cfg") or {}
        if dist_cfg:
            policy_cfg["init_noise_std"] = dist_cfg.get("init_std", 1.0)
            policy_cfg["noise_std_type"] = dist_cfg.get("std_type", "scalar")
        train_cfg["policy"] = policy_cfg
        train_cfg.setdefault("empirical_normalization", actor_cfg.get("obs_normalization", False))
    if "empirical_normalization" not in train_cfg:
        train_cfg["empirical_normalization"] = False


def _unpack_obs(result):
    """Adapt TensorDict observations to the legacy ``(obs, extras)`` format."""
    if isinstance(result, tuple):
        obs, extras = result
    else:
        obs, extras = result, {}
    if hasattr(obs, "keys"):
        actor_key = "actor" if "actor" in obs.keys() else "policy"
        plain_obs = obs[actor_key]
        extras.setdefault("observations", {})
        for k in obs.keys():
            if k != actor_key:
                extras["observations"][k] = obs[k]
        return plain_obs, extras
    return obs, extras


def _unpack_step(obs, rew, dones, infos):
    """Adapt TensorDict step output to the legacy format."""
    if hasattr(obs, "keys"):
        actor_key = "actor" if "actor" in obs.keys() else "policy"
        plain_obs = obs[actor_key]
        infos.setdefault("observations", {})
        for k in obs.keys():
            if k != actor_key:
                infos["observations"][k] = obs[k]
        return plain_obs, rew, dones, infos
    return obs, rew, dones, infos


def _expand_motion_sources(sources) -> list[str]:
    """Expand one or more motion files/directories without mixing style groups."""
    if isinstance(sources, str):
        sources = [sources]
    motion_files = []
    for source in sources:
        if os.path.isdir(source):
            motion_files.extend(sorted(glob.glob(os.path.join(source, "*.txt"))))
        else:
            motion_files.append(source)
    return motion_files


class AmpOnPolicyRunner:
    """On-policy runner for training and evaluation."""

    def __init__(self, env: VecEnv, train_cfg: dict, log_dir: str | None = None, device="cpu"):
        train_cfg = copy.deepcopy(train_cfg)
        _migrate_train_cfg(train_cfg)
        self.cfg = train_cfg
        self.amp_training_variant = train_cfg.get("amp_training_variant", "c2_amp_fixed")
        self.amp_semantics = amp_training_semantics(self.amp_training_variant)
        print(f"[AMP] Training variant: {self.amp_training_variant}")
        self.alg_cfg = train_cfg["algorithm"]
        self.policy_cfg = train_cfg["policy"]
        self.device = device
        self.env = env

        # check if multi-gpu is enabled
        self._configure_multi_gpu()

        # resolve training type depending on the algorithm
        if self.alg_cfg["class_name"] in ["PPO", "AMPPPO"]:
            self.training_type = "rl"
        elif self.alg_cfg["class_name"] == "Distillation":
            self.training_type = "distillation"
        else:
            raise ValueError(f"Training type not found for algorithm {self.alg_cfg['class_name']}.")

        # resolve dimensions of observations
        obs, extras = _unpack_obs(self.env.get_observations())
        num_obs = obs.shape[1]

        # resolve type of privileged observations
        if self.training_type == "rl":
            if "critic" in extras["observations"]:
                self.privileged_obs_type = "critic"  # actor-critic reinforcement learnig, e.g., PPO
            else:
                self.privileged_obs_type = None
        if self.training_type == "distillation":
            if "teacher" in extras["observations"]:
                self.privileged_obs_type = "teacher"  # policy distillation
            else:
                self.privileged_obs_type = None

        # resolve dimensions of privileged observations
        if self.privileged_obs_type is not None:
            num_privileged_obs = extras["observations"][self.privileged_obs_type].shape[1]
        else:
            num_privileged_obs = num_obs

        # evaluate the policy class
        policy_kwargs = self.policy_cfg.copy()
        policy_class = eval(policy_kwargs.pop("class_name"))
        policy: ActorCritic | ActorCriticRecurrent | StudentTeacher | StudentTeacherRecurrent = policy_class(
            num_obs, num_privileged_obs, self.env.num_actions, **policy_kwargs
        ).to(self.device)
        if isinstance(policy, L0EquivariantActorCritic):
            expected = tuple(f"{side}_{joint}_joint" for side in ("left", "right")
                             for joint in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll"))
            unwrapped = getattr(self.env, "unwrapped", self.env)
            robot = unwrapped.scene["robot"]
            action = unwrapped.action_manager.get_term("joint_pos")
            if tuple(robot.joint_names) != expected or tuple(action.target_names) != expected:
                raise ValueError("L0 C2 network requires side-major leg joint/action order.")
            for group in ("actor", "critic"):
                if unwrapped.cfg.observations[group].history_ordering != "time":
                    raise ValueError("L0 C2 network requires time-major observation history.")

        # resolve dimension of rnd gated state
        if "rnd_cfg" in self.alg_cfg and self.alg_cfg["rnd_cfg"] is not None:
            # check if rnd gated state is present
            rnd_state = extras["observations"].get("rnd_state")
            if rnd_state is None:
                raise ValueError("Observations for the key 'rnd_state' not found in infos['observations'].")
            # get dimension of rnd gated state
            num_rnd_state = rnd_state.shape[1]
            # add rnd gated state to config
            self.alg_cfg["rnd_cfg"]["num_states"] = num_rnd_state
            # scale down the rnd weight with timestep (similar to how rewards are scaled down in legged_gym envs)
            self.alg_cfg["rnd_cfg"]["weight"] *= env.unwrapped.step_dt

        # if using symmetry then pass the environment config object. For the
        # LeggedLab-parity AMP stack symmetry_cfg lives at the top-level runner
        # cfg, not inside the PPO algorithm cfg.
        symmetry_cfg = train_cfg.get("symmetry_cfg", None)
        if symmetry_cfg is None and "symmetry_cfg" in self.alg_cfg:
            symmetry_cfg = self.alg_cfg.get("symmetry_cfg", None)
        if symmetry_cfg is not None:
            # Copy before injecting the env so we don't mutate (and break the
            # YAML/serialization of) the runner cfg that train.py logs.
            symmetry_cfg = dict(symmetry_cfg)
            symmetry_cfg["_env"] = env

        # ── AMP expert data loader (simulator-independent TXT motions) ──
        amp_mode = train_cfg.get("amp_discriminator_mode", "single")
        if amp_mode not in ("single", "dual_turn"):
            raise ValueError(f"Unknown AMP discriminator mode: {amp_mode!r}")
        motion_groups = (
            {"default": train_cfg["amp_motion_files"]}
            if amp_mode == "single"
            else {
                "base": train_cfg["amp_base_motion_files"],
                "turn": train_cfg["amp_turn_motion_files"],
            }
        )
        num_amp_history_steps = train_cfg["num_amp_history_steps"]
        preload_budget, preload_remainder = divmod(
            train_cfg["amp_num_preload_transitions"], len(motion_groups)
        )
        self.amp_loaders = {}
        for group_index, (style, sources) in enumerate(motion_groups.items()):
            motion_files = _expand_motion_sources(sources)
            if not motion_files:
                raise ValueError(f"No AMP motion .txt files found for style {style!r}: {sources}")
            self.amp_loaders[style] = AMPLoader(
                self.device,
                num_amp_history_steps,
                time_between_frames=env.unwrapped.step_dt,
                joint_names=tuple(train_cfg["amp_joint_names"]),
                anchor_names=tuple(train_cfg["amp_anchor_names"]),
                preload_transitions=train_cfg.get("amp_preload_transitions", True),
                num_preload_transitions=preload_budget + int(group_index < preload_remainder),
                motion_files=motion_files,
            )
        self.amp_loader = next(iter(self.amp_loaders.values()))
        amp_obs_step_dim = self.amp_loader.observation_dim
        # the env "amp" observation group must encode the same stacked layout.
        env_amp_dim = extras["observations"]["amp"].shape[1]
        if env_amp_dim != amp_obs_step_dim * num_amp_history_steps:
            raise ValueError(
                f"AMP obs mismatch: env 'amp' group is {env_amp_dim}-d but the loader builds "
                f"{amp_obs_step_dim} x {num_amp_history_steps} = {amp_obs_step_dim * num_amp_history_steps}. "
                "Align the env amp observation terms with the AMPLoader layout."
            )

        if any(loader.observation_dim != amp_obs_step_dim for loader in self.amp_loaders.values()):
            raise ValueError("All AMP style loaders must use the same observation layout")

        def make_discriminator():
            return AMPDiscriminator(
                amp_obs_step_dim,
                num_amp_history_steps,
                train_cfg["amp_reward_coef"],
                train_cfg["amp_discr_hidden_dims"],
                self.device,
                train_cfg.get("amp_task_reward_lerp", 0.0),
                loss_function=train_cfg.get("amp_loss_function", "LSGAN"),
                obs_weights=train_cfg.get("amp_obs_weights"),
                mirror_invariant=train_cfg.get("amp_mirror_invariant", False),
            ).to(self.device)

        discriminator = (
            make_discriminator()
            if amp_mode == "single"
            else nn.ModuleDict({style: make_discriminator() for style in motion_groups})
        )
        self.amp_discriminator_mode = amp_mode
        self.amp_style_keys = list(motion_groups)

        # resolve per-action min_std floor (must be 1 == num_actions length)
        min_std_values = list(train_cfg["min_normalized_std"])
        num_actions = self.env.num_actions
        if len(min_std_values) == 0:
            min_std_values = [0.0] * num_actions
        elif len(min_std_values) == 1:
            min_std_values = min_std_values * num_actions
        elif len(min_std_values) < num_actions:
            min_std_values = min_std_values + [min_std_values[-1]] * (num_actions - len(min_std_values))
        elif len(min_std_values) > num_actions:
            min_std_values = min_std_values[:num_actions]
        min_std = torch.tensor(min_std_values, device=self.device, requires_grad=False)
        # LeggedLab parity: min_normalized_std is a *normalized* std floor — scale
        # by each joint's position range so min_std = min_normalized_std * |hi - lo|.
        # Action order == joint definition order, so columns align with policy std.
        robot = self.env.unwrapped.scene["robot"]
        soft_limits = getattr(robot.data, "soft_joint_pos_limits", None)
        if soft_limits is not None:
            limits = soft_limits[0] if soft_limits.dim() == 3 else soft_limits  # [num_joints, 2]
            joint_range = torch.abs(limits[:, 1] - limits[:, 0]).to(self.device)
            if joint_range.numel() == min_std.numel():
                min_std = min_std * joint_range
            else:
                print(
                    f"[AMPPPO] min_std joint-range scaling skipped: {joint_range.numel()} ranges "
                    f"!= {min_std.numel()} actions."
                )

        # initialize algorithm
        alg_class = eval(self.alg_cfg.pop("class_name"))
        self.alg_cfg.pop("rnd_cfg", None)
        self.alg_cfg.pop("symmetry_cfg", None)
        # PPO cfg fields not consumed by the LeggedLab-parity AMPPPO.
        self.alg_cfg.pop("optimizer", None)
        self.alg_cfg.pop("share_cnn_encoders", None)
        self.alg: AMPPPO = alg_class(
            policy,
            discriminator,
            **self.alg_cfg,
            device=self.device,
            amp_loss_function=train_cfg.get("amp_loss_function", "LSGAN"),
            amp_discr_learning_rate=train_cfg["amp_discr_learning_rate"],
            amp_discr_weight_decay_trunk=train_cfg["amp_discr_weight_decay_trunk"],
            amp_discr_weight_decay_linear=train_cfg["amp_discr_weight_decay_linear"],
            min_std=min_std,
            disc_max_grad_norm=train_cfg["disc_max_grad_norm"],
            grad_penalty_scale=train_cfg["grad_penalty_scale"],
            amp_policy_minibatch_normalization=self.amp_semantics.policy_minibatch_normalization,
            symmetry_cfg=symmetry_cfg,
            multi_gpu_cfg=self.multi_gpu_cfg,
        )

        # store training configuration
        self.num_steps_per_env = self.cfg["num_steps_per_env"]
        self.save_interval = self.cfg["save_interval"]
        self.empirical_normalization = self.cfg["empirical_normalization"]
        self.obs_normalizer = self._make_obs_normalizer(policy, num_obs, critic=False)
        self.privileged_obs_normalizer = self._make_obs_normalizer(policy, num_privileged_obs, critic=True)

        # init storage and model
        self.alg.init_storage(
            self.training_type,
            self.env.num_envs,
            self.num_steps_per_env,
            [num_obs],
            [num_privileged_obs],
            [self.env.num_actions],
        )

        # Decide whether to disable logging
        # We only log from the process with rank 0 (main process)
        self.disable_logs = self.is_distributed and self.gpu_global_rank != 0
        # Logging
        self.log_dir = log_dir
        self.writer = None
        self.tot_timesteps = 0
        self.tot_time = 0
        self.current_learning_iteration = 0
        self.git_status_repos = [rsl_rl.__file__]

    def _make_obs_normalizer(self, policy, size, *, critic):
        if not self.empirical_normalization:
            return torch.nn.Identity().to(self.device)
        if isinstance(policy, L0EquivariantActorCritic):
            index = policy.critic_obs_mirror_index if critic else policy.actor_obs_mirror_index
            sign = policy.critic_obs_mirror_sign if critic else policy.actor_obs_mirror_sign
            return SymmetricEmpiricalNormalization(size, index, sign, until=1.0e8).to(self.device)
        return EmpiricalNormalization(size, until=1.0e8).to(self.device)

    def _turn_style_ids(self) -> torch.Tensor:
        """Route turns, optionally latching turn style through a zero-command stop."""
        command = self.env.unwrapped.command_manager.get_command("twist").to(self.device)
        linear_tolerance = float(self.cfg["amp_turn_linear_command_tolerance"])
        angular_tolerance = float(self.cfg["amp_turn_angular_command_tolerance"])
        turn = (
            torch.linalg.vector_norm(command[:, :2], dim=1) <= linear_tolerance
        ) & (command[:, 2].abs() > angular_tolerance)
        if not self.cfg.get("amp_turn_stop_routing", False):
            return turn.to(dtype=torch.long)

        zero = (
            torch.linalg.vector_norm(command[:, :2], dim=1) <= linear_tolerance
        ) & (command[:, 2].abs() <= angular_tolerance)
        latch = getattr(self, "_turn_stop_style_latch", None)
        if latch is None or latch.shape != turn.shape:
            latch = torch.zeros_like(turn)
        latch |= turn

        scene = self.env.unwrapped.scene
        contact_time = scene["feet_ground_contact"].data.current_contact_time.to(self.device)
        robot = scene["robot"].data
        both_feet_stable = torch.all(
            contact_time >= float(self.cfg["amp_turn_stop_contact_time_s"]), dim=1,
        )
        linear_still = torch.linalg.vector_norm(
            robot.root_link_lin_vel_b.to(self.device), dim=1,
        ) <= float(self.cfg["amp_turn_stop_linear_speed_threshold"])
        angular_still = torch.linalg.vector_norm(
            robot.root_link_ang_vel_b.to(self.device), dim=1,
        ) <= float(self.cfg["amp_turn_stop_angular_speed_threshold"])
        settled = both_feet_stable & linear_still & angular_still

        # A new non-turn movement command cancels the old turn episode. At zero
        # command, retain the turn discriminator until the stop is truly settled.
        latch &= turn | (zero & ~settled)
        self._turn_stop_style_latch = latch
        return (turn | (zero & latch)).to(dtype=torch.long)

    def _clear_turn_style_latch(self, dones: torch.Tensor) -> None:
        """Prevent a completed episode's routing state leaking into its reset."""
        latch = getattr(self, "_turn_stop_style_latch", None)
        if latch is not None:
            latch[dones > 0] = False

    def _sample_experts(self, style_ids: torch.Tensor | None = None) -> torch.Tensor:
        count = self.env.num_envs
        if self.amp_discriminator_mode == "single":
            disc = self.alg.discriminator
            if disc.mirror_invariant:
                if count % 2:
                    raise ValueError("Mirror-paired experts require an even environment count")
                half = self.amp_loader.sample(count // 2).to(self.device)
                return torch.cat((half, disc.mirror(half)), dim=0)
            return self.amp_loader.sample(count).to(self.device)

        if style_ids is None or style_ids.shape != (count,):
            raise ValueError("Dual AMP requires one style ID per environment")
        expert = torch.empty(
            (count, self.amp_loader.observation_dim * self.cfg["num_amp_history_steps"]),
            device=self.device,
        )
        for style_id, style in enumerate(self.amp_style_keys):
            indices = (style_ids == style_id).nonzero(as_tuple=True)[0]
            if not len(indices):
                continue
            disc = self.alg.discriminator[style]
            loader = self.amp_loaders[style]
            if disc.mirror_invariant:
                first = loader.sample((len(indices) + 1) // 2).to(self.device)
                samples = torch.cat((first, disc.mirror(first)[:len(indices) // 2]), dim=0)
            else:
                samples = loader.sample(len(indices)).to(self.device)
            expert[indices] = samples
        return expert

    def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False):  # noqa: C901
        # initialize writer
        if self.log_dir is not None and self.writer is None and not self.disable_logs:
            # Launch either Tensorboard or Neptune & Tensorboard summary writer(s), default: Tensorboard.
            self.logger_type = self.cfg.get("logger", "tensorboard")
            self.logger_type = self.logger_type.lower()

            if self.logger_type == "neptune":
                from rsl_rl.utils.neptune_utils import NeptuneSummaryWriter

                self.writer = NeptuneSummaryWriter(log_dir=self.log_dir, flush_secs=10, cfg=self.cfg)
                self.writer.log_config(self.env.cfg, self.cfg, self.alg_cfg, self.policy_cfg)
            elif self.logger_type == "wandb":
                from rsl_rl.utils.wandb_utils import WandbSummaryWriter

                self.writer = WandbSummaryWriter(log_dir=self.log_dir, flush_secs=10, cfg=self.cfg)
                self.writer.log_config(self.env.cfg, self.cfg, self.alg_cfg, self.policy_cfg)
            elif self.logger_type == "tensorboard":
                from torch.utils.tensorboard import SummaryWriter

                self.writer = SummaryWriter(log_dir=self.log_dir, flush_secs=10)
            else:
                raise ValueError("Logger type not found. Please choose 'neptune', 'wandb' or 'tensorboard'.")

        # check if teacher is loaded
        if self.training_type == "distillation" and not self.alg.policy.loaded_teacher:
            raise ValueError("Teacher model parameters not loaded. Please load a teacher model to distill.")

        # randomize initial episode lengths (for exploration)
        if init_at_random_ep_len:
            self.env.episode_length_buf = torch.randint_like(
                self.env.episode_length_buf, high=int(self.env.max_episode_length)
            )

        # start learning
        obs, extras = _unpack_obs(self.env.get_observations())
        privileged_obs = extras["observations"].get(self.privileged_obs_type, obs)
        obs, privileged_obs = obs.to(self.device), privileged_obs.to(self.device)
        self.train_mode()  # switch to train mode (for dropout for example)
        # The first action must use the same normalized observation contract as
        # every subsequent action (especially important when resuming).
        if self.amp_semantics.normalize_initial_observations:
            obs = self.obs_normalizer(obs)
            privileged_obs = self.privileged_obs_normalizer(privileged_obs)

        # Book keeping
        ep_infos = []
        rewbuffer = deque(maxlen=100)
        lenbuffer = deque(maxlen=100)
        cur_reward_sum = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)
        cur_episode_length = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)

        # create buffers for logging extrinsic and intrinsic rewards
        if self.alg.rnd:
            erewbuffer = deque(maxlen=100)
            irewbuffer = deque(maxlen=100)
            cur_ereward_sum = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)
            cur_ireward_sum = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)

        # Ensure all parameters are in-synced
        if self.is_distributed:
            print(f"Synchronizing parameters for rank {self.gpu_global_rank}...")
            self.alg.broadcast_parameters()
            # TODO: Do we need to synchronize empirical normalizers?
            #   Right now: No, because they all should converge to the same values "asymptotically".

        # Start training
        start_iter = getattr(self, "_next_learning_iteration", self.current_learning_iteration)
        start_tot_time = self.tot_time
        tot_iter = start_iter + num_learning_iterations
        for it in range(start_iter, tot_iter):
            start = time.time()
            # Rollout
            with torch.inference_mode():
                for _ in range(self.num_steps_per_env):
                    # Sample actions
                    actions = self.alg.act(obs, privileged_obs)
                    # Commands can be resampled during env.step; capture the command
                    # that actually generated this transition before stepping.
                    amp_style_ids = (
                        self._turn_style_ids()
                        if self.amp_discriminator_mode == "dual_turn" else None
                    )
                    # Step the environment
                    obs, rewards, dones, infos = _unpack_step(*self.env.step(actions.to(self.env.device)))
                    # Move to device
                    obs, rewards, dones = obs.to(self.device), rewards.to(self.device), dones.to(self.device)
                    # perform normalization
                    obs = self.obs_normalizer(obs)
                    if self.privileged_obs_type is not None:
                        privileged_obs = self.privileged_obs_normalizer(
                            infos["observations"][self.privileged_obs_type].to(self.device)
                        )
                    else:
                        privileged_obs = obs

                    # AMP observations: policy (from env) + expert (sampled from dataset)
                    if self.amp_semantics.pre_reset_transitions:
                        if "amp_transition_obs" not in infos:
                            raise RuntimeError(
                                "AMP training requires AmpManagerBasedRlEnv to preserve pre-reset transitions."
                            )
                        amp_obs = infos["amp_transition_obs"].to(self.device)
                    else:
                        amp_obs = infos["observations"]["amp"].to(self.device)
                    amp_expert_obs = self._sample_experts(amp_style_ids)
                    if amp_style_ids is not None:
                        rewards, _, mean_rew_generation = self.alg.predict_amp_reward(
                            amp_obs, rewards, amp_style_ids,
                        )
                    else:
                        rewards, _, mean_rew_generation = self.alg.discriminator.predict_amp_reward(
                            amp_obs, rewards,
                        )
                    # process the step
                    self.alg.process_env_step(
                        rewards, dones, infos, amp_obs, amp_expert_obs, amp_style_ids,
                    )
                    if amp_style_ids is not None:
                        self._clear_turn_style_latch(dones)

                    # Extract intrinsic rewards (only for logging)
                    intrinsic_rewards = self.alg.intrinsic_rewards if self.alg.rnd else None

                    # book keeping
                    if self.log_dir is not None:
                        # log the AMP style reward as Episode_Reward/generation (LeggedLab parity)
                        if "episode" in infos:
                            infos["episode"]["Episode_Reward/generation"] = mean_rew_generation
                            ep_infos.append(infos["episode"])
                        elif "log" in infos:
                            infos["log"]["Episode_Reward/generation"] = mean_rew_generation
                            ep_infos.append(infos["log"])
                        # Update rewards
                        if self.alg.rnd:
                            cur_ereward_sum += rewards
                            cur_ireward_sum += intrinsic_rewards  # type: ignore
                            cur_reward_sum += rewards + intrinsic_rewards
                        else:
                            cur_reward_sum += rewards
                        # Update episode length
                        cur_episode_length += 1
                        # Clear data for completed episodes
                        # -- common
                        new_ids = (dones > 0).nonzero(as_tuple=False)
                        rewbuffer.extend(cur_reward_sum[new_ids][:, 0].cpu().numpy().tolist())
                        lenbuffer.extend(cur_episode_length[new_ids][:, 0].cpu().numpy().tolist())
                        cur_reward_sum[new_ids] = 0
                        cur_episode_length[new_ids] = 0
                        # -- intrinsic and extrinsic rewards
                        if self.alg.rnd:
                            erewbuffer.extend(cur_ereward_sum[new_ids][:, 0].cpu().numpy().tolist())
                            irewbuffer.extend(cur_ireward_sum[new_ids][:, 0].cpu().numpy().tolist())
                            cur_ereward_sum[new_ids] = 0
                            cur_ireward_sum[new_ids] = 0

                stop = time.time()
                collection_time = stop - start
                start = stop

                # compute returns
                if self.training_type == "rl":
                    self.alg.compute_returns(privileged_obs)

            # update policy
            loss_dict = self.alg.update()

            stop = time.time()
            learn_time = stop - start
            self.current_learning_iteration = it
            self._next_learning_iteration = it + 1
            # log info
            if self.log_dir is not None and not self.disable_logs:
                # Log information
                self.log(locals())
                # Save model
                if it % self.save_interval == 0:
                    self.save(os.path.join(self.log_dir, f"model_{it}.pt"))

            # Clear episode infos
            ep_infos.clear()
            # Save code state
            if it == start_iter and not self.disable_logs:
                # obtain all the diff files
                git_file_paths = store_code_state(self.log_dir, self.git_status_repos)
                # if possible store them to wandb
                if self.logger_type in ["wandb", "neptune"] and git_file_paths:
                    for path in git_file_paths:
                        self.writer.save_file(path)

        # Save the final model after training
        if self.log_dir is not None and not self.disable_logs:
            self.save(os.path.join(self.log_dir, f"model_{self.current_learning_iteration}.pt"))

    def log(self, locs: dict, width: int = 80, pad: int = 35):
        # Compute the collection size
        collection_size = self.num_steps_per_env * self.env.num_envs * self.gpu_world_size
        # Update total time-steps and time
        self.tot_timesteps += collection_size
        self.tot_time += locs["collection_time"] + locs["learn_time"]
        iteration_time = locs["collection_time"] + locs["learn_time"]

        # -- Episode info
        ep_string = ""
        if locs["ep_infos"]:
            for key in locs["ep_infos"][0]:
                infotensor = torch.tensor([], device=self.device)
                for ep_info in locs["ep_infos"]:
                    # handle scalar and zero dimensional tensor infos
                    if key not in ep_info:
                        continue
                    if not isinstance(ep_info[key], torch.Tensor):
                        ep_info[key] = torch.Tensor([ep_info[key]])
                    if len(ep_info[key].shape) == 0:
                        ep_info[key] = ep_info[key].unsqueeze(0)
                    infotensor = torch.cat((infotensor, ep_info[key].to(self.device)))
                value = torch.mean(infotensor)
                # log to logger and terminal
                if "/" in key:
                    self.writer.add_scalar(key, value, locs["it"])
                    ep_string += f"""{f'{key}:':>{pad}} {value:.4f}\n"""
                else:
                    self.writer.add_scalar("Episode/" + key, value, locs["it"])
                    ep_string += f"""{f'Mean episode {key}:':>{pad}} {value:.4f}\n"""

        mean_std = self.alg.policy.action_std.mean()
        fps = int(collection_size / (locs["collection_time"] + locs["learn_time"]))

        # -- Losses
        for key, value in locs["loss_dict"].items():
            self.writer.add_scalar(f"Loss/{key}", value, locs["it"])
        self.writer.add_scalar("Loss/learning_rate", self.alg.learning_rate, locs["it"])

        # -- Policy
        self.writer.add_scalar("Policy/mean_noise_std", mean_std.item(), locs["it"])

        # -- Performance
        self.writer.add_scalar("Perf/total_fps", fps, locs["it"])
        self.writer.add_scalar("Perf/collection time", locs["collection_time"], locs["it"])
        self.writer.add_scalar("Perf/learning_time", locs["learn_time"], locs["it"])

        # -- Training
        if len(locs["rewbuffer"]) > 0:
            # separate logging for intrinsic and extrinsic rewards
            if self.alg.rnd:
                self.writer.add_scalar("Rnd/mean_extrinsic_reward", statistics.mean(locs["erewbuffer"]), locs["it"])
                self.writer.add_scalar("Rnd/mean_intrinsic_reward", statistics.mean(locs["irewbuffer"]), locs["it"])
                self.writer.add_scalar("Rnd/weight", self.alg.rnd.weight, locs["it"])
            # everything else
            self.writer.add_scalar("Train/mean_reward", statistics.mean(locs["rewbuffer"]), locs["it"])
            self.writer.add_scalar("Train/mean_episode_length", statistics.mean(locs["lenbuffer"]), locs["it"])
            if self.logger_type != "wandb":  # wandb does not support non-integer x-axis logging
                self.writer.add_scalar("Train/mean_reward/time", statistics.mean(locs["rewbuffer"]), self.tot_time)
                self.writer.add_scalar(
                    "Train/mean_episode_length/time", statistics.mean(locs["lenbuffer"]), self.tot_time
                )

        str = f" \033[1m Learning iteration {locs['it']}/{locs['tot_iter']} \033[0m "

        if len(locs["rewbuffer"]) > 0:
            log_string = (
                f"""{'#' * width}\n"""
                f"""{str.center(width, ' ')}\n\n"""
                f"""{'Computation:':>{pad}} {fps:.0f} steps/s (collection: {locs[
                    'collection_time']:.3f}s, learning {locs['learn_time']:.3f}s)\n"""
                f"""{'Mean action noise std:':>{pad}} {mean_std.item():.2f}\n"""
            )
            # -- Losses
            for key, value in locs["loss_dict"].items():
                log_string += f"""{f'Mean {key} loss:':>{pad}} {value:.4f}\n"""
            # -- Rewards
            if self.alg.rnd:
                log_string += (
                    f"""{'Mean extrinsic reward:':>{pad}} {statistics.mean(locs['erewbuffer']):.2f}\n"""
                    f"""{'Mean intrinsic reward:':>{pad}} {statistics.mean(locs['irewbuffer']):.2f}\n"""
                )
            log_string += f"""{'Mean reward:':>{pad}} {statistics.mean(locs['rewbuffer']):.2f}\n"""
            # -- episode info
            log_string += f"""{'Mean episode length:':>{pad}} {statistics.mean(locs['lenbuffer']):.2f}\n"""
        else:
            log_string = (
                f"""{'#' * width}\n"""
                f"""{str.center(width, ' ')}\n\n"""
                f"""{'Computation:':>{pad}} {fps:.0f} steps/s (collection: {locs[
                    'collection_time']:.3f}s, learning {locs['learn_time']:.3f}s)\n"""
                f"""{'Mean action noise std:':>{pad}} {mean_std.item():.2f}\n"""
            )
            for key, value in locs["loss_dict"].items():
                log_string += f"""{f'{key}:':>{pad}} {value:.4f}\n"""

        log_string += ep_string
        log_string += (
            f"""{'-' * width}\n"""
            f"""{'Total timesteps:':>{pad}} {self.tot_timesteps}\n"""
            f"""{'Iteration time:':>{pad}} {iteration_time:.2f}s\n"""
            f"""{'Time elapsed:':>{pad}} {time.strftime("%H:%M:%S", time.gmtime(self.tot_time))}\n"""
            f"""{'ETA:':>{pad}} {time.strftime("%H:%M:%S", time.gmtime((self.tot_time - locs['start_tot_time']) / (locs['it'] - locs['start_iter'] + 1) * (
                               locs['start_iter'] + locs['num_learning_iterations'] - locs['it'])))}\n"""
        )
        print(log_string)

    def save(self, path: str, infos=None):
        # -- Save model
        saved_dict = {
            "model_state_dict": self.alg.policy.state_dict(),
            "optimizer_state_dict": self.alg.optimizer.state_dict(),
            "discriminator_state_dict": self.alg.discriminator.state_dict(),
            "discriminator_optimizer_state_dict": self.alg.discriminator_optimizer.state_dict(),
            "iter": self.current_learning_iteration,
            "next_iter": getattr(self, "_next_learning_iteration", self.current_learning_iteration),
            "tot_timesteps": self.tot_timesteps,
            "tot_time": self.tot_time,
            "infos": infos,
            "amp_training_variant": self.amp_training_variant,
        }
        saved_dict.update(self._extra_checkpoint_state())
        if hasattr(self.alg.policy, "checkpoint_metadata"):
            saved_dict["policy_metadata"] = self.alg.policy.checkpoint_metadata()
        # -- Save RND model if used
        if self.alg.rnd:
            saved_dict["rnd_state_dict"] = self.alg.rnd.state_dict()
            saved_dict["rnd_optimizer_state_dict"] = self.alg.rnd_optimizer.state_dict()
        # -- Save observation normalizer if used
        if self.empirical_normalization:
            saved_dict["obs_norm_state_dict"] = self.obs_normalizer.state_dict()
            saved_dict["privileged_obs_norm_state_dict"] = self.privileged_obs_normalizer.state_dict()

        # Publish only complete checkpoints to concurrent latest-checkpoint readers.
        temporary_path = f"{path}.tmp.{os.getpid()}"
        try:
            torch.save(saved_dict, temporary_path)
            os.replace(temporary_path, path)
        finally:
            if os.path.exists(temporary_path):
                os.remove(temporary_path)

        # upload model to external logging service
        if self.logger_type in ["neptune", "wandb"] and not self.disable_logs:
            self.writer.save_model(path, self.current_learning_iteration)

    def load(self, path: str, load_optimizer: bool = True):
        loaded_dict = torch.load(path, map_location=self.device, weights_only=False)
        state = loaded_dict.get("model_state_dict", {})
        checkpoint_equivariant = "actor.input_layer.constant_weight" in state
        if state and checkpoint_equivariant != isinstance(self.alg.policy, L0EquivariantActorCritic):
            raise ValueError(
                "Checkpoint architecture differs from the configured policy. An old MLP cannot "
                "resume into the structural equivariant network; start a fresh run. "
                "Use scripts/play.py or export_onnx.py for architecture-aware legacy inference."
            )

        # -- Load model (support both native and mjlab v5 checkpoint formats)
        if "model_state_dict" in loaded_dict:
            # Native rsl_rl format: single combined state dict
            resumed_training = self.alg.policy.load_state_dict(loaded_dict["model_state_dict"])
        elif "actor_state_dict" in loaded_dict:
            # mjlab v5 format: separate actor/critic dicts with mlp.* keys
            from collections import OrderedDict
            merged = OrderedDict()
            for k, v in loaded_dict["actor_state_dict"].items():
                new_key = k.replace("mlp.", "actor.", 1) if k.startswith("mlp.") else k
                merged[new_key] = v
            if "critic_state_dict" in loaded_dict:
                for k, v in loaded_dict["critic_state_dict"].items():
                    new_key = k.replace("mlp.", "critic.", 1) if k.startswith("mlp.") else k
                    merged[new_key] = v
            # map distribution.std_param -> std
            if "distribution.std_param" in merged:
                merged["std"] = merged.pop("distribution.std_param")
            resumed_training = self.alg.policy.load_state_dict(merged, strict=False)
        else:
            raise KeyError(f"Checkpoint has no recognized model keys. Found: {list(loaded_dict.keys())}")

        # -- Load discriminator if present
        if "discriminator_state_dict" in loaded_dict:
            self.alg.discriminator.load_state_dict(loaded_dict["discriminator_state_dict"])
        # -- Load RND model if used
        if self.alg.rnd:
            self.alg.rnd.load_state_dict(loaded_dict["rnd_state_dict"])
        # -- Load observation normalizer if used
        if self.empirical_normalization:
            if resumed_training:
                # if a previous training is resumed, the actor/student normalizer is loaded for the actor/student
                # and the critic/teacher normalizer is loaded for the critic/teacher
                self.obs_normalizer.load_state_dict(loaded_dict["obs_norm_state_dict"])
                self.privileged_obs_normalizer.load_state_dict(loaded_dict["privileged_obs_norm_state_dict"])
            else:
                # if the training is not resumed but a model is loaded, this run must be distillation training following
                # an rl training. Thus the actor normalizer is loaded for the teacher model. The student's normalizer
                # is not loaded, as the observation space could differ from the previous rl training.
                self.privileged_obs_normalizer.load_state_dict(loaded_dict["obs_norm_state_dict"])
        # -- load optimizer if used
        if load_optimizer and resumed_training:
            # -- algorithm optimizer
            self.alg.optimizer.load_state_dict(loaded_dict["optimizer_state_dict"])
            # Adaptive KL scheduling uses this scalar, not the optimizer's LR.
            # Restore both so the first resumed update cannot reset the LR.
            self.alg.learning_rate = float(self.alg.optimizer.param_groups[0]["lr"])
            # -- discriminator optimizer
            if "discriminator_optimizer_state_dict" in loaded_dict:
                self.alg.discriminator_optimizer.load_state_dict(loaded_dict["discriminator_optimizer_state_dict"])
            # -- RND optimizer if used
            if self.alg.rnd:
                self.alg.rnd_optimizer.load_state_dict(loaded_dict["rnd_optimizer_state_dict"])
        # -- load current learning iteration
        if resumed_training:
            self.current_learning_iteration = loaded_dict["iter"]
            # Legacy checkpoints were saved after completing the indexed update.
            self._next_learning_iteration = loaded_dict.get("next_iter", loaded_dict["iter"] + 1)
            self.tot_timesteps = loaded_dict.get("tot_timesteps", 0)
            self.tot_time = loaded_dict.get("tot_time", 0.0)
        self._load_extra_checkpoint_state(loaded_dict, load_optimizer=load_optimizer)
        return loaded_dict["infos"]

    def _extra_checkpoint_state(self):
        return {}

    def _load_extra_checkpoint_state(self, checkpoint, *, load_optimizer):
        pass

    def get_inference_policy(self, device=None):
        self.eval_mode()  # switch to evaluation mode (dropout for example)
        if device is not None:
            self.alg.policy.to(device)
        policy = self.alg.policy.act_inference
        if self.cfg["empirical_normalization"]:
            if device is not None:
                self.obs_normalizer.to(device)

            def _normed_inference(x):
                if hasattr(x, "keys"):
                    actor_key = "actor" if "actor" in x.keys() else "policy"
                    x = x[actor_key]
                return self.alg.policy.act_inference(self.obs_normalizer(x))

            policy = _normed_inference
        else:

            def _plain_inference(x):
                if hasattr(x, "keys"):
                    actor_key = "actor" if "actor" in x.keys() else "policy"
                    x = x[actor_key]
                return self.alg.policy.act_inference(x)

            policy = _plain_inference
        return policy

    def train_mode(self):
        # -- PPO
        self.alg.policy.train()
        self.alg.discriminator.train()
        # -- RND
        if self.alg.rnd:
            self.alg.rnd.train()
        # -- Normalization
        if self.empirical_normalization:
            self.obs_normalizer.train()
            self.privileged_obs_normalizer.train()

    def eval_mode(self):
        # -- PPO
        self.alg.policy.eval()
        self.alg.discriminator.eval()
        # -- RND
        if self.alg.rnd:
            self.alg.rnd.eval()
        # -- Normalization
        if self.empirical_normalization:
            self.obs_normalizer.eval()
            self.privileged_obs_normalizer.eval()

    def add_git_repo_to_log(self, repo_file_path):
        self.git_status_repos.append(repo_file_path)

    """
    Helper functions.
    """

    def _configure_multi_gpu(self):
        """Configure multi-gpu training."""
        # check if distributed training is enabled
        self.gpu_world_size = int(os.getenv("WORLD_SIZE", "1"))
        self.is_distributed = self.gpu_world_size > 1

        # if not distributed training, set local and global rank to 0 and return
        if not self.is_distributed:
            self.gpu_local_rank = 0
            self.gpu_global_rank = 0
            self.multi_gpu_cfg = None
            return

        # get rank and world size
        self.gpu_local_rank = int(os.getenv("LOCAL_RANK", "0"))
        self.gpu_global_rank = int(os.getenv("RANK", "0"))

        # make a configuration dictionary
        self.multi_gpu_cfg = {
            "global_rank": self.gpu_global_rank,  # rank of the main process
            "local_rank": self.gpu_local_rank,  # rank of the current process
            "world_size": self.gpu_world_size,  # total number of processes
        }

        # check if user has device specified for local rank
        if self.device != f"cuda:{self.gpu_local_rank}":
            raise ValueError(
                f"Device '{self.device}' does not match expected device for local rank '{self.gpu_local_rank}'."
            )
        # validate multi-gpu configuration
        if self.gpu_local_rank >= self.gpu_world_size:
            raise ValueError(
                f"Local rank '{self.gpu_local_rank}' is greater than or equal to world size '{self.gpu_world_size}'."
            )
        if self.gpu_global_rank >= self.gpu_world_size:
            raise ValueError(
                f"Global rank '{self.gpu_global_rank}' is greater than or equal to world size '{self.gpu_world_size}'."
            )

        # initialize torch distributed
        torch.distributed.init_process_group(backend="nccl", rank=self.gpu_global_rank, world_size=self.gpu_world_size)
        # set device to the local rank
        torch.cuda.set_device(self.gpu_local_rank)
