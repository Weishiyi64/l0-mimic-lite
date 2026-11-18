# Copyright (c) 2025-2026, The Legged Lab / AMP_mjlab Project Developers.
# All rights reserved. BSD-3-Clause.
#
# AMP discriminator (LeggedLab-parity port).
#
# Differences from the previous body-centric Discriminator:
#  - operates on flat [B, one_step_input_dim * num_steps] AMP observations,
#  - owns a GPU-native running-mean/std normalizer (forward = pure normalize,
#    explicit update — matches LeggedLab semantics, no auto-update),
#  - selectable LSGAN / GAN / WGAN loss + matching style-reward mapping,
#  - zero-centered gradient penalty on (normalized) expert data,
#  - optional per-feature obs_weights applied after normalization.

import torch
import torch.nn as nn
from torch import autograd


class _DiscNormalizer(nn.Module):
    """Online running mean/std normalizer (Welford). forward = pure normalize.

    Matches LeggedLab's EmpiricalNormalization: statistics are updated only via
    explicit ``update()`` calls, never inside ``forward``.
    """

    def __init__(self, shape: int, until: float = 1e8, epsilon: float = 1e-8, mirror_index=None, mirror_sign=None):
        super().__init__()
        self.until = until
        self.register_buffer("mirror_index", mirror_index)
        self.register_buffer("mirror_sign", mirror_sign)
        self.epsilon = epsilon
        self.register_buffer("_mean", torch.zeros(shape))
        self.register_buffer("_var", torch.ones(shape))
        self.register_buffer("count", torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self._mean) / (torch.sqrt(self._var) + self.epsilon)

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        if self.count.item() >= self.until or x.shape[0] == 0:
            return
        variance, mean = torch.var_mean(x, dim=0, unbiased=False)
        self.update_from_moments(mean, variance, x.shape[0])

    @torch.no_grad()
    def update_legacy(self, x: torch.Tensor) -> None:
        """Pre-23:02 minibatch update, retaining its original reduction order."""
        if self.count.item() >= self.until:
            return
        n = x.shape[0]
        if n == 0:
            return
        if self.mirror_index is not None:
            self.update(x)
            return
        new_count = self.count + n
        delta = x.mean(dim=0) - self._mean
        self._mean = self._mean + delta * (n / new_count)
        m_a = self._var * self.count
        m_b = x.var(dim=0, unbiased=False) * n
        m2 = m_a + m_b + delta ** 2 * self.count * n / new_count
        self._var = m2 / new_count
        self.count = new_count

    @torch.no_grad()
    def update_from_moments(self, mean, variance, n) -> None:
        """Merge one rollout's moments without replacing registered buffers."""
        if self.count.item() >= self.until or n <= 0:
            return
        if self.mirror_index is not None:
            reflected_mean = mean[self.mirror_index] * self.mirror_sign
            reflected_var = variance[self.mirror_index]
            symmetric_mean = 0.5 * (mean + reflected_mean)
            variance = (0.5 * (variance + mean.square() + reflected_var + reflected_mean.square())
                        - symmetric_mean.square()).clamp_min(0)
            mean = symmetric_mean
        new_count = self.count + n
        delta = mean - self._mean
        m_a = self._var * self.count
        m_b = variance * n
        m2 = m_a + m_b + delta ** 2 * self.count * n / new_count
        self._mean.add_(delta * (n / new_count))
        self._var.copy_((m2 / new_count).clamp_min(0.0))
        self.count.copy_(new_count)


class AMPDiscriminator(nn.Module):
    def __init__(
        self,
        one_step_input_dim,
        num_steps,
        amp_reward_coef,
        hidden_layer_sizes,
        device,
        task_reward_lerp=0.0,
        loss_function="LSGAN",
        obs_weights=None,
        mirror_invariant=False,
    ):
        super().__init__()

        self.device = device
        self.num_steps = num_steps
        self.one_step_input_dim = one_step_input_dim
        self.input_dim = one_step_input_dim * num_steps

        self.amp_reward_coef = amp_reward_coef
        amp_layers = []
        curr_in_dim = self.input_dim
        for hidden_dim in hidden_layer_sizes:
            amp_layers.append(nn.Linear(curr_in_dim, hidden_dim))
            amp_layers.append(nn.ReLU())
            curr_in_dim = hidden_dim
        self.trunk = nn.Sequential(*amp_layers).to(device)
        self.amp_linear = nn.Linear(hidden_layer_sizes[-1], 1).to(device)

        self.trunk.train()
        self.amp_linear.train()

        self.task_reward_lerp = task_reward_lerp
        self.loss_function = loss_function

        if loss_function == "WGAN":
            self.style_reward_function = "wasserstein_mapping"
        elif loss_function == "GAN":
            self.style_reward_function = "log_mapping"
        else:
            self.style_reward_function = "quad_mapping"  # LSGAN default

        if obs_weights is not None:
            w = torch.tensor(obs_weights, dtype=torch.float, device=device)
            assert w.shape[0] == one_step_input_dim, (
                f"obs_weights length {w.shape[0]} != one_step_input_dim {one_step_input_dim}"
            )
            self.register_buffer("obs_weights", w)
        else:
            self.obs_weights = None

        self.mirror_invariant = mirror_invariant
        index = sign = None
        if mirror_invariant:
            from rsl_rl.utils.l0_amp_symmetry import amp_mirror_map
            if one_step_input_dim != 48:
                raise ValueError("Invariant L0 discriminator requires the 48-D AMP layout")
            index, sign = amp_mirror_map(device)
            if self.obs_weights is not None and not torch.equal(self.obs_weights, self.obs_weights[index]):
                raise ValueError("AMP feature weights must be mirror symmetric")
        self.disc_obs_normalizer = _DiscNormalizer(
            shape=one_step_input_dim, until=1e8, mirror_index=index, mirror_sign=sign
        ).to(device)
        if loss_function == "WGAN":
            self.disc_output_normalizer = _DiscNormalizer(shape=1, until=1e8).to(device)
        else:
            self.disc_output_normalizer = nn.Identity()

    def mirror(self, x):
        shape = x.shape
        frames = x.reshape(-1, self.num_steps, self.one_step_input_dim)
        normalizer = self.disc_obs_normalizer
        return (frames[..., normalizer.mirror_index] * normalizer.mirror_sign).reshape(shape)

    def forward(self, x):
        direct = self.amp_linear(self.trunk(x))
        if not self.mirror_invariant:
            return direct
        return 0.5 * (direct + self.amp_linear(self.trunk(self.mirror(x))))

    # ── normalization helpers ──
    def normalize_disc_obs_flat(self, x_2d: torch.Tensor) -> torch.Tensor:
        """Normalize flat [B, one_step_input_dim*num_steps] using internal obs normalizer."""
        B = x_2d.shape[0]
        per_step = x_2d.view(B * self.num_steps, self.one_step_input_dim)
        normed = self.disc_obs_normalizer(per_step)
        if self.obs_weights is not None:
            normed = normed * self.obs_weights
        return normed.view(B, self.input_dim)

    def update_normalization_flat(self, x_2d: torch.Tensor, *, legacy: bool = False) -> None:
        B = x_2d.shape[0]
        per_step = x_2d.detach().view(B * self.num_steps, self.one_step_input_dim)
        if legacy:
            self.disc_obs_normalizer.update_legacy(per_step)
        else:
            self.disc_obs_normalizer.update(per_step)

    # ── gradient penalty ──
    def compute_grad_pen(self, expert_state, lambda_=10):
        """Zero-centered gradient penalty on (normalized) expert data."""
        expert_data = expert_state.clone().detach().requires_grad_(True)
        disc = self(expert_data)
        ones = torch.ones(disc.size(), device=disc.device)
        grad = autograd.grad(
            outputs=disc,
            inputs=expert_data,
            grad_outputs=ones,
            create_graph=True,
            retain_graph=True,
            only_inputs=True,
        )[0]
        grad_pen = lambda_ * (grad.norm(2, dim=1) - 0).pow(2).mean()
        return grad_pen

    # ── reward prediction ──
    def predict_amp_reward(self, state, task_reward, normalizer=None, style_reward_normalizer=None):
        was_training = self.training
        with torch.no_grad():
            self.eval()
            normed_state = self.normalize_disc_obs_flat(state)
            d = self(normed_state)

            if self.style_reward_function == "quad_mapping":
                reward_generation = self.amp_reward_coef * torch.clamp(
                    1 - (1 / 4) * torch.square(d - 1), min=0
                )
            elif self.style_reward_function == "log_mapping":
                prob = 1.0 / (1.0 + torch.exp(-d))
                reward_generation = self.amp_reward_coef * (-torch.log(torch.clamp(1 - prob, min=1e-6)))
            elif self.style_reward_function == "wasserstein_mapping":
                reward_generation = self.amp_reward_coef * self.disc_output_normalizer(d)
            else:
                raise ValueError(f"Unknown style_reward_function: {self.style_reward_function}")

            if self.task_reward_lerp > 0:
                reward = self._lerp_reward(reward_generation, task_reward.unsqueeze(-1))
            else:
                reward = reward_generation

            if was_training:
                self.train()
                if self.loss_function == "WGAN" and isinstance(self.disc_output_normalizer, _DiscNormalizer):
                    self.disc_output_normalizer.update(d)

        return reward.squeeze(), d, torch.mean(reward_generation)

    def _lerp_reward(self, disc_r, task_r):
        return (1.0 - self.task_reward_lerp) * disc_r + self.task_reward_lerp * task_r
