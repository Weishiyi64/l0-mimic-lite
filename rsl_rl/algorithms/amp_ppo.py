# Copyright (c) 2025-2026, The Legged Lab / AMP_mjlab Project Developers.
# All rights reserved. BSD-3-Clause.
#
# AMP-PPO (LeggedLab-parity port).
#
# Semantics matched to LeggedLab_AMP:
#  - AMP policy/expert observations are taken from the *current* rollout only
#    (no persistent replay buffer); expert obs are sampled by the env/runner and
#    passed in via process_env_step.
#  - the discriminator owns its own Adam optimizer + obs normalization, with
#    selectable LSGAN/GAN/WGAN loss and a zero-centered gradient penalty.
#  - symmetry data-augmentation + mirror loss supported.
# mjlab-side enhancements kept: non-finite mini-batch skipping and a robust
# per-dim ``min_std`` floor that supports scalar/log noise_std_type.

from __future__ import annotations

from itertools import chain

import torch
import torch.nn as nn
import torch.optim as optim

from rsl_rl.modules import ActorCritic
from rsl_rl.modules.rnd import RandomNetworkDistillation
from rsl_rl.storage import RolloutStorage
from rsl_rl.utils import string_to_callable


class AMPPPO:
    """PPO with an AMP discriminator (LeggedLab semantics)."""

    policy: ActorCritic

    def __init__(
        self,
        policy,
        discriminator,
        num_learning_epochs=1,
        num_mini_batches=1,
        clip_param=0.2,
        gamma=0.998,
        lam=0.95,
        value_loss_coef=1.0,
        entropy_coef=0.0,
        learning_rate=1e-3,
        max_grad_norm=1.0,
        use_clipped_value_loss=True,
        schedule="fixed",
        desired_kl=0.01,
        device="cpu",
        normalize_advantage_per_mini_batch=False,
        # AMP / discriminator parameters
        amp_loss_function="LSGAN",
        amp_discr_learning_rate=1e-4,
        amp_discr_weight_decay_trunk=1e-4,
        amp_discr_weight_decay_linear=1e-2,
        min_std=None,
        disc_max_grad_norm=1.0,
        grad_penalty_scale=10.0,
        amp_policy_minibatch_normalization=False,
        # RND parameters
        rnd_cfg: dict | None = None,
        # Symmetry parameters
        symmetry_cfg: dict | None = None,
        # Distributed training parameters
        multi_gpu_cfg: dict | None = None,
    ):
        self.device = device
        self.is_multi_gpu = multi_gpu_cfg is not None
        if multi_gpu_cfg is not None:
            self.gpu_global_rank = multi_gpu_cfg["global_rank"]
            self.gpu_world_size = multi_gpu_cfg["world_size"]
        else:
            self.gpu_global_rank = 0
            self.gpu_world_size = 1

        # RND components
        if rnd_cfg is not None:
            self.rnd = RandomNetworkDistillation(device=self.device, **rnd_cfg)
            params = self.rnd.predictor.parameters()
            self.rnd_optimizer = optim.Adam(params, lr=rnd_cfg.get("learning_rate", 1e-3))
        else:
            self.rnd = None
            self.rnd_optimizer = None

        # Symmetry components
        if symmetry_cfg is not None:
            use_symmetry = symmetry_cfg["use_data_augmentation"] or symmetry_cfg["use_mirror_loss"]
            if not use_symmetry:
                print("Symmetry not used for learning. We will use it for logging instead.")
            if isinstance(symmetry_cfg["data_augmentation_func"], str):
                symmetry_cfg["data_augmentation_func"] = string_to_callable(symmetry_cfg["data_augmentation_func"])
            if symmetry_cfg["use_data_augmentation"] and not callable(symmetry_cfg["data_augmentation_func"]):
                raise ValueError(
                    "Data augmentation enabled but the function is not callable:"
                    f" {symmetry_cfg['data_augmentation_func']}"
                )
            self.symmetry = symmetry_cfg
        else:
            self.symmetry = None

        # PPO components
        self.policy = policy
        self.policy.to(self.device)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=learning_rate)
        self.storage: RolloutStorage = None  # type: ignore
        self.transition = RolloutStorage.Transition()

        # PPO parameters
        self.clip_param = clip_param
        self.num_learning_epochs = num_learning_epochs
        self.num_mini_batches = num_mini_batches
        self.value_loss_coef = value_loss_coef
        self.entropy_coef = entropy_coef
        self.gamma = gamma
        self.lam = lam
        self.max_grad_norm = max_grad_norm
        self.use_clipped_value_loss = use_clipped_value_loss
        self.desired_kl = desired_kl
        self.schedule = schedule
        self.learning_rate = learning_rate
        self.normalize_advantage_per_mini_batch = normalize_advantage_per_mini_batch

        # AMP components
        self.discriminator = discriminator
        self.is_multi_amp = isinstance(discriminator, nn.ModuleDict)
        self.amp_style_keys = list(discriminator) if self.is_multi_amp else ["default"]
        self.amp_policy_minibatch_normalization = amp_policy_minibatch_normalization
        self.discriminator.to(self.device)
        discriminators = discriminator.values() if self.is_multi_amp else (discriminator,)
        discriminator_groups = []
        for style, disc in zip(self.amp_style_keys, discriminators):
            discriminator_groups.extend(
                [
                    {
                        "params": disc.trunk.parameters(),
                        "weight_decay": amp_discr_weight_decay_trunk,
                        "name": f"disc_trunk/{style}",
                    },
                    {
                        "params": disc.amp_linear.parameters(),
                        "weight_decay": amp_discr_weight_decay_linear,
                        "name": f"disc_head/{style}",
                    },
                ]
            )
        self.discriminator_optimizer = optim.Adam(
            discriminator_groups,
            lr=amp_discr_learning_rate,
        )
        self.amp_loss_function = amp_loss_function
        self.min_std = min_std
        self.disc_max_grad_norm = disc_max_grad_norm
        self.grad_penalty_scale = grad_penalty_scale
        # AMP rollout buffers (current rollout only)
        if self.is_multi_amp:
            self.amp_rollout_storage = {key: [] for key in self.amp_style_keys}
            self.amp_expert_rollout_storage = {key: [] for key in self.amp_style_keys}
        else:
            self.amp_rollout_storage: list[torch.Tensor] = []
            self.amp_expert_rollout_storage: list[torch.Tensor] = []

    def init_storage(
        self, training_type, num_envs, num_transitions_per_env, actor_obs_shape, critic_obs_shape, actions_shape
    ):
        if self.rnd:
            rnd_state_shape = [self.rnd.num_states]
        else:
            rnd_state_shape = None
        self.storage = RolloutStorage(
            training_type,
            num_envs,
            num_transitions_per_env,
            actor_obs_shape,
            critic_obs_shape,
            actions_shape,
            rnd_state_shape,
            self.device,
        )

    def act(self, obs, critic_obs):
        if self.policy.is_recurrent:
            self.transition.hidden_states = self.policy.get_hidden_states()
        self.transition.actions = self.policy.act(obs).detach()
        self.transition.values = self.policy.evaluate(critic_obs).detach()
        self.transition.actions_log_prob = self.policy.get_actions_log_prob(self.transition.actions).detach()
        self.transition.action_mean = self.policy.action_mean.detach()
        self.transition.action_sigma = self.policy.action_std.detach()
        self.transition.observations = obs
        self.transition.privileged_observations = critic_obs
        return self.transition.actions

    @torch.no_grad()
    def predict_amp_reward(self, amp_obs, task_rewards, style_ids):
        """Hard-route reward generation through one independent discriminator."""
        if not self.is_multi_amp:
            return self.discriminator.predict_amp_reward(amp_obs, task_rewards)
        if style_ids is None or style_ids.shape != (len(amp_obs),) or style_ids.dtype != torch.long:
            raise ValueError("Dual AMP requires one int64 style ID per environment")
        rewards = torch.empty_like(task_rewards)
        predictions = amp_obs.new_empty((len(amp_obs), 1))
        generation_sum = amp_obs.new_zeros(())
        for style_id, style in enumerate(self.amp_style_keys):
            mask = style_ids == style_id
            count = mask.sum()
            if not count:
                continue
            shaped, prediction, generation = self.discriminator[style].predict_amp_reward(
                amp_obs[mask], task_rewards[mask]
            )
            rewards[mask] = shaped.reshape(-1)
            predictions[mask] = prediction
            generation_sum += generation * count
        return rewards, predictions, generation_sum / len(amp_obs)

    def process_env_step(self, rewards, dones, infos, amp_obs, amp_expert_obs, style_ids=None):
        self.transition.rewards = rewards.clone()
        self.transition.dones = dones

        if self.rnd:
            rnd_state = infos["observations"]["rnd_state"]
            self.intrinsic_rewards, rnd_state = self.rnd.get_intrinsic_reward(rnd_state)
            self.transition.rewards += self.intrinsic_rewards
            self.transition.rnd_state = rnd_state.clone()

        if "time_outs" in infos:
            self.transition.rewards += self.gamma * torch.squeeze(
                self.transition.values * infos["time_outs"].unsqueeze(1).to(self.device), 1
            )

        self.storage.add_transitions(self.transition)
        self.transition.clear()
        self.policy.reset(dones)

        if self.is_multi_amp:
            if style_ids is None or style_ids.shape != (len(amp_obs),) or style_ids.dtype != torch.long:
                raise ValueError("Dual AMP requires one int64 style ID per environment")
            for style_id, style in enumerate(self.amp_style_keys):
                mask = style_ids == style_id
                if mask.any():
                    self.amp_rollout_storage[style].append(amp_obs[mask].to(self.device).detach().clone())
                    self.amp_expert_rollout_storage[style].append(
                        amp_expert_obs[mask].to(self.device).detach().clone()
                    )
        else:
            self.amp_rollout_storage.append(amp_obs.to(self.device).detach().clone())
            self.amp_expert_rollout_storage.append(amp_expert_obs.to(self.device).detach().clone())

    def compute_returns(self, last_critic_obs):
        last_values = self.policy.evaluate(last_critic_obs).detach()
        self.storage.compute_returns(
            last_values, self.gamma, self.lam, normalize_advantage=not self.normalize_advantage_per_mini_batch
        )

    def _rollout_mini_batch_generator(self, data: torch.Tensor, num_epochs: int, num_mini_batches: int):
        batch_size = data.shape[0]
        mini_batch_size = batch_size // num_mini_batches
        for _ in range(num_epochs):
            indices = torch.randperm(num_mini_batches * mini_batch_size, device=self.device)
            for i in range(num_mini_batches):
                start = i * mini_batch_size
                end = (i + 1) * mini_batch_size
                yield data[indices[start:end]]

    @torch.no_grad()
    def _update_normalizer_from_batches(
        self,
        normalizer: nn.Module,
        batches: tuple[torch.Tensor, ...],
    ) -> None:
        """Merge exactly one rollout of moments, synchronized across workers."""
        if isinstance(normalizer, nn.Identity) or not normalizer.training:
            return
        if not hasattr(normalizer, "update_from_moments"):
            raise TypeError("Rollout normalizer must expose update_from_moments().")

        local_count = 0
        local_sum = None
        local_square_sum = None
        for batch in batches:
            if batch.shape[0] == 0:
                continue
            var_x, mean_x = torch.var_mean(batch.detach(), dim=0, unbiased=False)
            mean_x = mean_x.to(dtype=torch.float64).reshape(-1)
            var_x = var_x.to(dtype=torch.float64).reshape(-1)
            count_x = batch.shape[0]
            sum_x = mean_x * count_x
            square_sum_x = (var_x + torch.square(mean_x)) * count_x
            local_count += count_x
            local_sum = sum_x if local_sum is None else local_sum + sum_x
            local_square_sum = square_sum_x if local_square_sum is None else local_square_sum + square_sum_x

        if local_count == 0:
            if not self.is_multi_gpu:
                return
            # A style can be absent on one rank but present on another.
            local_sum = torch.zeros_like(normalizer._mean, dtype=torch.float64).flatten()
            local_square_sum = torch.zeros_like(local_sum)
        packed = torch.cat(
            (
                torch.tensor([local_count], device=local_sum.device, dtype=torch.float64),
                local_sum,
                local_square_sum,
            )
        )
        if self.is_multi_gpu:
            if not torch.distributed.is_available() or not torch.distributed.is_initialized():
                raise RuntimeError("Multi-GPU normalization requires an initialized process group.")
            torch.distributed.all_reduce(packed, op=torch.distributed.ReduceOp.SUM)

        feature_dim = local_sum.numel()
        global_count = packed[0].round().to(dtype=torch.long)
        if global_count.item() == 0:
            return
        global_sum = packed[1 : 1 + feature_dim]
        global_square_sum = packed[1 + feature_dim :]
        global_mean = global_sum / global_count
        global_var = torch.clamp(
            global_square_sum / global_count - torch.square(global_mean), min=0.0
        )
        target_mean = normalizer._mean
        target_var = normalizer._var
        normalizer.update_from_moments(
            global_mean.to(dtype=target_mean.dtype).reshape_as(target_mean),
            global_var.to(dtype=target_var.dtype).reshape_as(target_var),
            global_count,
        )

    def update(self):  # noqa: C901
        mean_value_loss = 0
        mean_surrogate_loss = 0
        mean_entropy = 0
        if self.rnd:
            mean_rnd_loss = 0
        else:
            mean_rnd_loss = None
        if self.symmetry:
            mean_symmetry_loss = 0
        else:
            mean_symmetry_loss = None
        mean_amp_loss = 0
        mean_grad_pen_loss = 0
        mean_policy_pred = 0
        mean_expert_pred = 0
        skipped_non_finite_batches = 0
        effective_updates = 0

        if self.policy.is_recurrent:
            generator = self.storage.recurrent_mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        else:
            generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)

        if self.is_multi_amp:
            amp_policy_data = {
                style: torch.cat(self.amp_rollout_storage[style], dim=0).view(
                    -1, self.discriminator[style].input_dim
                )
                for style in self.amp_style_keys if self.amp_rollout_storage[style]
            }
            amp_expert_data = {
                style: torch.cat(self.amp_expert_rollout_storage[style], dim=0).view(
                    -1, self.discriminator[style].input_dim
                )
                for style in amp_policy_data
            }
            active_styles = list(amp_policy_data)
            if not active_styles:
                raise RuntimeError("Dual AMP rollout contains no routed samples")
            total_samples = sum(len(data) for data in amp_policy_data.values())
            style_batch_size = max(1, total_samples // self.num_mini_batches // len(active_styles))

            def amp_batches():
                for _ in range(self.num_learning_epochs * self.num_mini_batches):
                    yield {
                        style: (
                            amp_policy_data[style][torch.randint(
                                len(amp_policy_data[style]), (style_batch_size,), device=self.device
                            )],
                            amp_expert_data[style][torch.randint(
                                len(amp_expert_data[style]), (style_batch_size,), device=self.device
                            )],
                        )
                        for style in active_styles
                    }
        else:
            amp_policy_data = torch.cat(self.amp_rollout_storage, dim=0).view(
                -1, self.discriminator.input_dim
            )
            amp_expert_data = torch.cat(self.amp_expert_rollout_storage, dim=0).view(
                -1, self.discriminator.input_dim
            )
            amp_policy_generator = self._rollout_mini_batch_generator(
                amp_policy_data, self.num_learning_epochs, self.num_mini_batches
            )
            amp_expert_generator = self._rollout_mini_batch_generator(
                amp_expert_data, self.num_learning_epochs, self.num_mini_batches
            )

            def amp_batches():
                for policy_batch, expert_batch in zip(amp_policy_generator, amp_expert_generator):
                    yield {"default": (policy_batch, expert_batch)}

        style_metrics = {
            style: {name: 0.0 for name in ("amp", "grad_pen", "policy_pred", "expert_pred")}
            for style in self.amp_style_keys
        }
        style_updates = {style: 0 for style in self.amp_style_keys}

        for ppo_batch, discriminator_batches in zip(generator, amp_batches()):
            (
                obs_batch,
                critic_obs_batch,
                actions_batch,
                target_values_batch,
                advantages_batch,
                returns_batch,
                old_actions_log_prob_batch,
                old_mu_batch,
                old_sigma_batch,
                hid_states_batch,
                masks_batch,
                rnd_state_batch,
            ) = ppo_batch

            num_aug = 1
            original_batch_size = obs_batch.shape[0]

            if self.normalize_advantage_per_mini_batch:
                with torch.no_grad():
                    advantages_batch = (advantages_batch - advantages_batch.mean()) / (advantages_batch.std() + 1e-8)

            if self.symmetry and self.symmetry["use_data_augmentation"]:
                data_augmentation_func = self.symmetry["data_augmentation_func"]
                obs_batch, actions_batch = data_augmentation_func(
                    obs=obs_batch, actions=actions_batch, env=self.symmetry["_env"], obs_type="policy"
                )
                critic_obs_batch, _ = data_augmentation_func(
                    obs=critic_obs_batch, actions=None, env=self.symmetry["_env"], obs_type="critic"
                )
                num_aug = int(obs_batch.shape[0] / original_batch_size)
                old_actions_log_prob_batch = old_actions_log_prob_batch.repeat(num_aug, 1)
                target_values_batch = target_values_batch.repeat(num_aug, 1)
                advantages_batch = advantages_batch.repeat(num_aug, 1)
                returns_batch = returns_batch.repeat(num_aug, 1)

            self.policy.act(obs_batch, masks=masks_batch, hidden_states=hid_states_batch[0])
            actions_log_prob_batch = self.policy.get_actions_log_prob(actions_batch)
            value_batch = self.policy.evaluate(critic_obs_batch, masks=masks_batch, hidden_states=hid_states_batch[1])
            if not torch.isfinite(returns_batch).all() or not torch.isfinite(value_batch).all():
                skipped_non_finite_batches += 1
                continue
            mu_batch = self.policy.action_mean[:original_batch_size]
            sigma_batch = self.policy.action_std[:original_batch_size]
            entropy_batch = self.policy.entropy[:original_batch_size]

            if self.desired_kl is not None and self.schedule == "adaptive":
                with torch.inference_mode():
                    kl = torch.sum(
                        torch.log(sigma_batch / old_sigma_batch + 1.0e-5)
                        + (torch.square(old_sigma_batch) + torch.square(old_mu_batch - mu_batch))
                        / (2.0 * torch.square(sigma_batch))
                        - 0.5,
                        axis=-1,
                    )
                    kl_mean = torch.mean(kl)

                    if self.is_multi_gpu:
                        torch.distributed.all_reduce(kl_mean, op=torch.distributed.ReduceOp.SUM)
                        kl_mean /= self.gpu_world_size

                    if self.gpu_global_rank == 0:
                        if kl_mean > self.desired_kl * 2.0:
                            self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                        elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
                            self.learning_rate = min(1e-2, self.learning_rate * 1.5)

                    if self.is_multi_gpu:
                        lr_tensor = torch.tensor(self.learning_rate, device=self.device)
                        torch.distributed.broadcast(lr_tensor, src=0)
                        self.learning_rate = lr_tensor.item()

                    for param_group in self.optimizer.param_groups:
                        param_group["lr"] = self.learning_rate

            ratio = torch.exp(actions_log_prob_batch - torch.squeeze(old_actions_log_prob_batch))
            surrogate = -torch.squeeze(advantages_batch) * ratio
            surrogate_clipped = -torch.squeeze(advantages_batch) * torch.clamp(
                ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
            )
            surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

            if self.use_clipped_value_loss:
                value_clipped = target_values_batch + (value_batch - target_values_batch).clamp(
                    -self.clip_param, self.clip_param
                )
                value_losses = (value_batch - returns_batch).pow(2)
                value_losses_clipped = (value_clipped - returns_batch).pow(2)
                value_loss = torch.max(value_losses, value_losses_clipped).mean()
            else:
                value_loss = (returns_batch - value_batch).pow(2).mean()

            if not torch.isfinite(value_loss):
                skipped_non_finite_batches += 1
                continue

            loss = surrogate_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy_batch.mean()
            if not torch.isfinite(loss):
                skipped_non_finite_batches += 1
                continue

            # Symmetry loss
            if self.symmetry:
                if not self.symmetry["use_data_augmentation"]:
                    data_augmentation_func = self.symmetry["data_augmentation_func"]
                    obs_batch, _ = data_augmentation_func(
                        obs=obs_batch, actions=None, env=self.symmetry["_env"], obs_type="policy"
                    )
                    num_aug = int(obs_batch.shape[0] / original_batch_size)

                mean_actions_batch = self.policy.act_inference(obs_batch.detach().clone())
                action_mean_orig = mean_actions_batch[:original_batch_size]
                _, actions_mean_symm_batch = data_augmentation_func(
                    obs=None, actions=action_mean_orig, env=self.symmetry["_env"], obs_type="policy"
                )
                mse_loss = torch.nn.MSELoss()
                symmetry_loss = mse_loss(
                    mean_actions_batch[original_batch_size:], actions_mean_symm_batch.detach()[original_batch_size:]
                )
                if self.symmetry["use_mirror_loss"]:
                    loss += self.symmetry["mirror_loss_coeff"] * symmetry_loss
                else:
                    symmetry_loss = symmetry_loss.detach()

            # RND loss
            if self.rnd:
                predicted_embedding = self.rnd.predictor(rnd_state_batch)
                target_embedding = self.rnd.target(rnd_state_batch).detach()
                mseloss = torch.nn.MSELoss()
                rnd_loss = mseloss(predicted_embedding, target_embedding)

            # AMP discriminator loss. In dual mode each style uses independent
            # parameters, normalization, policy samples and expert samples.
            disc_total_loss = torch.zeros((), device=self.device)
            amp_loss = torch.zeros((), device=self.device)
            grad_pen_loss = torch.zeros((), device=self.device)
            policy_pred = torch.zeros((), device=self.device)
            expert_pred = torch.zeros((), device=self.device)
            style_count = len(discriminator_batches)
            batch_style_metrics = {}
            for style, (sample_amp_policy, sample_amp_expert) in discriminator_batches.items():
                disc = self.discriminator[style] if self.is_multi_amp else self.discriminator
                with torch.no_grad():
                    sample_amp_policy_normed = disc.normalize_disc_obs_flat(sample_amp_policy)
                    sample_amp_expert_normed = disc.normalize_disc_obs_flat(sample_amp_expert)
                policy_d = disc(sample_amp_policy_normed)
                expert_d = disc(sample_amp_expert_normed)
                if self.amp_loss_function == "GAN":
                    expert_style_loss = nn.BCEWithLogitsLoss()(
                        expert_d, torch.ones(expert_d.size(), device=self.device)
                    )
                    policy_style_loss = nn.BCEWithLogitsLoss()(
                        policy_d, torch.zeros(policy_d.size(), device=self.device)
                    )
                    style_amp_loss = 0.5 * (expert_style_loss + policy_style_loss)
                elif self.amp_loss_function == "WGAN":
                    style_amp_loss = -expert_d.mean() + policy_d.mean()
                else:
                    expert_style_loss = nn.MSELoss()(
                        expert_d, torch.ones(expert_d.size(), device=self.device)
                    )
                    policy_style_loss = nn.MSELoss()(
                        policy_d, -torch.ones(policy_d.size(), device=self.device)
                    )
                    style_amp_loss = 0.5 * (expert_style_loss + policy_style_loss)
                style_grad_pen = disc.compute_grad_pen(
                    sample_amp_expert_normed, lambda_=self.grad_penalty_scale
                )
                disc_total_loss = disc_total_loss + (style_amp_loss + style_grad_pen) / style_count
                amp_loss = amp_loss + style_amp_loss / style_count
                grad_pen_loss = grad_pen_loss + style_grad_pen / style_count
                policy_pred = policy_pred + policy_d.mean() / style_count
                expert_pred = expert_pred + expert_d.mean() / style_count
                batch_style_metrics[style] = (
                    style_amp_loss.detach(), style_grad_pen.detach(),
                    policy_d.detach().mean(), expert_d.detach().mean(),
                )

            # Gradients
            self.optimizer.zero_grad()
            loss.backward()
            self.discriminator_optimizer.zero_grad()
            disc_total_loss.backward()
            if self.rnd:
                self.rnd_optimizer.zero_grad()  # type: ignore
                rnd_loss.backward()

            if self.is_multi_gpu:
                self.reduce_parameters()

            nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.optimizer.step()
            nn.utils.clip_grad_norm_(self.discriminator.parameters(), self.disc_max_grad_norm)
            self.discriminator_optimizer.step()
            if self.rnd_optimizer:
                self.rnd_optimizer.step()

            # Keep policy noise above configured floor to avoid invalid Normal std.
            if self.min_std is not None and hasattr(self.policy, "noise_std_type"):
                with torch.no_grad():
                    min_std = torch.as_tensor(self.min_std, device=self.device, dtype=torch.float32)
                    if min_std.ndim == 0:
                        min_std = min_std.unsqueeze(0)
                    if getattr(self.policy, "noise_std_type") == "scalar" and hasattr(self.policy, "std"):
                        target_std = self.policy.std
                        if min_std.numel() == 1:
                            min_std = min_std.expand_as(target_std)
                        elif min_std.numel() != target_std.numel():
                            fallback = torch.clamp_min(min_std.min(), 1.0e-6)
                            min_std = fallback.expand_as(target_std)
                        target_std.clamp_(min=min_std)
                    elif getattr(self.policy, "noise_std_type") == "log" and hasattr(self.policy, "log_std"):
                        target_log_std = self.policy.log_std
                        if min_std.numel() == 1:
                            min_std = min_std.expand_as(target_log_std)
                        elif min_std.numel() != target_log_std.numel():
                            fallback = torch.clamp_min(min_std.min(), 1.0e-6)
                            min_std = fallback.expand_as(target_log_std)
                        target_log_std.clamp_(min=torch.log(torch.clamp_min(min_std, 1.0e-6)))
            elif self.min_std is not None and hasattr(self.policy, "std"):
                self.policy.std.data = self.policy.std.data.clamp(min=self.min_std)

            if self.amp_policy_minibatch_normalization:
                for style, (sample_amp_policy, _) in discriminator_batches.items():
                    disc = self.discriminator[style] if self.is_multi_amp else self.discriminator
                    disc.update_normalization_flat(sample_amp_policy, legacy=True)

            effective_updates += 1
            mean_value_loss += value_loss.item()
            mean_surrogate_loss += surrogate_loss.item()
            mean_entropy += entropy_batch.mean().item()
            mean_amp_loss += amp_loss.item()
            mean_grad_pen_loss += grad_pen_loss.item()
            mean_policy_pred += policy_pred.item()
            mean_expert_pred += expert_pred.item()
            for style, values in batch_style_metrics.items():
                for name, value in zip(style_metrics[style], values):
                    style_metrics[style][name] += value.item()
                style_updates[style] += 1
            if mean_rnd_loss is not None:
                mean_rnd_loss += rnd_loss.item()
            if mean_symmetry_loss is not None:
                mean_symmetry_loss += symmetry_loss.item()

        num_updates = max(effective_updates, 1)
        mean_value_loss /= num_updates
        mean_surrogate_loss /= num_updates
        mean_entropy /= num_updates
        mean_amp_loss /= num_updates
        mean_grad_pen_loss /= num_updates
        mean_policy_pred /= num_updates
        mean_expert_pred /= num_updates
        if mean_rnd_loss is not None:
            mean_rnd_loss /= num_updates
        if mean_symmetry_loss is not None:
            mean_symmetry_loss /= num_updates
        # Use the same frozen discriminator statistics for reward collection
        # and every optimization epoch. Count policy and expert rollout frames
        # once each, rather than re-counting policy frames for every PPO epoch.
        if not self.amp_policy_minibatch_normalization:
            if self.is_multi_amp:
                for style in active_styles:
                    disc = self.discriminator[style]
                    step_dim = disc.one_step_input_dim
                    self._update_normalizer_from_batches(
                        disc.disc_obs_normalizer,
                        (
                            amp_policy_data[style].reshape(-1, step_dim),
                            amp_expert_data[style].reshape(-1, step_dim),
                        ),
                    )
            else:
                step_dim = self.discriminator.one_step_input_dim
                self._update_normalizer_from_batches(
                    self.discriminator.disc_obs_normalizer,
                    (amp_policy_data.reshape(-1, step_dim), amp_expert_data.reshape(-1, step_dim)),
                )
        self.storage.clear()
        if self.is_multi_amp:
            for storage in (self.amp_rollout_storage, self.amp_expert_rollout_storage):
                for batches in storage.values():
                    batches.clear()
        else:
            self.amp_rollout_storage.clear()
            self.amp_expert_rollout_storage.clear()

        loss_dict = {
            "value_function": mean_value_loss,
            "surrogate": mean_surrogate_loss,
            "entropy": mean_entropy,
            "amp": mean_amp_loss,
            # LeggedLab-parity curve names (Loss/grad_pen, Loss/policy_pred,
            # Loss/expert_pred) so curves overlay 1:1 with the reference repo.
            "grad_pen": mean_grad_pen_loss,
            "policy_pred": mean_policy_pred,
            "expert_pred": mean_expert_pred,
            "skipped_non_finite_batches": float(skipped_non_finite_batches),
        }
        if self.rnd:
            loss_dict["rnd"] = mean_rnd_loss
        if self.symmetry:
            loss_dict["symmetry"] = mean_symmetry_loss
        if self.is_multi_amp:
            for style in self.amp_style_keys:
                updates = max(style_updates[style], 1)
                for name, value in style_metrics[style].items():
                    loss_dict[f"{name}/{style}"] = value / updates
                loss_dict[f"samples/{style}"] = float(
                    len(amp_policy_data[style]) if style in amp_policy_data else 0
                )
        return loss_dict

    """
    Helper functions
    """

    def broadcast_parameters(self):
        model_params = [self.policy.state_dict(), self.discriminator.state_dict()]
        if self.rnd:
            model_params.append(self.rnd.predictor.state_dict())
        torch.distributed.broadcast_object_list(model_params, src=0)
        self.policy.load_state_dict(model_params[0])
        self.discriminator.load_state_dict(model_params[1])
        if self.rnd:
            self.rnd.predictor.load_state_dict(model_params[2])

    def get_policy(self):
        return self.policy

    def reduce_parameters(self):
        grads = [param.grad.view(-1) for param in self.policy.parameters() if param.grad is not None]
        grads += [param.grad.view(-1) for param in self.discriminator.parameters() if param.grad is not None]
        if self.rnd:
            grads += [param.grad.view(-1) for param in self.rnd.parameters() if param.grad is not None]
        all_grads = torch.cat(grads)

        torch.distributed.all_reduce(all_grads, op=torch.distributed.ReduceOp.SUM)
        all_grads /= self.gpu_world_size

        all_params = chain(self.policy.parameters(), self.discriminator.parameters())
        if self.rnd:
            all_params = chain(all_params, self.rnd.parameters())

        offset = 0
        for param in all_params:
            if param.grad is not None:
                numel = param.numel()
                param.grad.data.copy_(all_grads[offset:offset + numel].view_as(param.grad.data))
                offset += numel
