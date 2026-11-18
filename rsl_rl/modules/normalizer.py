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

#  Copyright (c) 2020 Preferred Networks, Inc.

from __future__ import annotations

import torch
from torch import nn


class EmpiricalNormalization(nn.Module):
    """Normalize mean and variance of values based on empirical values."""

    def __init__(self, shape, eps=1e-2, until=None):
        """Initialize EmpiricalNormalization module.

        Args:
            shape (int or tuple of int): Shape of input values except batch axis.
            eps (float): Small value for stability.
            until (int or None): If this arg is specified, the link learns input values until the sum of batch sizes
            exceeds it.
        """
        super().__init__()
        self.eps = eps
        self.until = until
        self.register_buffer("_mean", torch.zeros(shape).unsqueeze(0))
        self.register_buffer("_var", torch.ones(shape).unsqueeze(0))
        self.register_buffer("_std", torch.ones(shape).unsqueeze(0))
        self.register_buffer("count", torch.tensor(0, dtype=torch.long))

    @property
    def mean(self):
        return self._mean.squeeze(0).clone()

    @property
    def std(self):
        return self._std.squeeze(0).clone()

    def forward(self, x):
        """Normalize mean and variance of values based on empirical values.

        Args:
            x (ndarray or Variable): Input values

        Returns:
            ndarray or Variable: Normalized output values
        """

        if self.training:
            self.update(x)
        return (x - self._mean) / (self._std + self.eps)

    @torch.jit.unused
    def update(self, x):
        """Learn input values without computing the output values of them"""

        if self.until is not None and self.count >= self.until:
            return

        var_x = torch.var(x, dim=0, unbiased=False, keepdim=True)
        mean_x = torch.mean(x, dim=0, keepdim=True)
        self.update_from_moments(mean_x, var_x, x.shape[0])

    @torch.jit.unused
    @torch.no_grad()
    def update_from_moments(self, mean_x, var_x, count_x):
        if self.until is not None and self.count >= self.until:
            return
        self.count += count_x
        rate = count_x / self.count

        delta_mean = mean_x - self._mean
        self._mean += rate * delta_mean
        self._var += rate * (var_x - self._var + delta_mean * (mean_x - self._mean))
        # Preserve the registered buffer as a normal tensor, even when the
        # rollout runs in inference_mode (checkpoint reload copies into it).
        self._std.copy_(torch.sqrt(self._var))

    @torch.jit.unused
    def inverse(self, y):
        return y * (self._std + self.eps) + self._mean


class SymmetricEmpiricalNormalization(EmpiricalNormalization):
    """Empirical normalization whose statistics respect a C2 reflection.

    ``mirror_index`` and ``mirror_sign`` define ``T(x) = sign * x[index]``.
    Every incoming batch of moments is replaced by the exact moments of the
    equally weighted union ``{x, T(x)}``.  Consequently normalization commutes
    with reflection: ``N(T(x)) == T(N(x))`` up to floating-point error.
    """

    def __init__(self, shape, mirror_index, mirror_sign, eps=1e-2, until=None):
        super().__init__(shape=shape, eps=eps, until=until)
        mirror_index = torch.as_tensor(mirror_index, dtype=torch.long).reshape(-1)
        mirror_sign = torch.as_tensor(mirror_sign, dtype=torch.float32).reshape(-1)
        feature_dim = self._mean.numel()
        if mirror_index.numel() != feature_dim or mirror_sign.numel() != feature_dim:
            raise ValueError(
                f"Mirror specification has {mirror_index.numel()} indices and "
                f"{mirror_sign.numel()} signs for {feature_dim} features."
            )
        self.register_buffer("mirror_index", mirror_index)
        self.register_buffer("mirror_sign", mirror_sign)

    @torch.jit.unused
    @torch.no_grad()
    def update_from_moments(self, mean_x, var_x, count_x):
        mean_x = mean_x.reshape_as(self._mean)
        var_x = var_x.reshape_as(self._var)
        mirrored_mean = mean_x.index_select(-1, self.mirror_index) * self.mirror_sign
        mirrored_var = var_x.index_select(-1, self.mirror_index)

        symmetric_mean = 0.5 * (mean_x + mirrored_mean)
        symmetric_second_moment = 0.5 * (
            var_x + torch.square(mean_x) + mirrored_var + torch.square(mirrored_mean)
        )
        symmetric_var = torch.clamp(
            symmetric_second_moment - torch.square(symmetric_mean), min=0.0
        )
        # Count raw samples, not the artificial mirrored copies.  Since every
        # update is symmetrized, this preserves the correct relative weighting
        # between successive rollout batches and the configured ``until``.
        super().update_from_moments(symmetric_mean, symmetric_var, count_x)


class EmpiricalDiscountedVariationNormalization(nn.Module):
    """Reward normalization from Pathak's large scale study on PPO.

    Reward normalization. Since the reward function is non-stationary, it is useful to normalize
    the scale of the rewards so that the value function can learn quickly. We did this by dividing
    the rewards by a running estimate of the standard deviation of the sum of discounted rewards.
    """

    def __init__(self, shape, eps=1e-2, gamma=0.99, until=None):
        super().__init__()

        self.emp_norm = EmpiricalNormalization(shape, eps, until)
        self.disc_avg = DiscountedAverage(gamma)

    def forward(self, rew):
        if self.training:
            # update discounected rewards
            avg = self.disc_avg.update(rew)

            # update moments from discounted rewards
            self.emp_norm.update(avg)

        if self.emp_norm._std > 0:
            return rew / self.emp_norm._std
        else:
            return rew


class DiscountedAverage:
    r"""Discounted average of rewards.

    The discounted average is defined as:

    .. math::

        \bar{R}_t = \gamma \bar{R}_{t-1} + r_t

    Args:
        gamma (float): Discount factor.
    """

    def __init__(self, gamma):
        self.avg = None
        self.gamma = gamma

    def update(self, rew: torch.Tensor) -> torch.Tensor:
        if self.avg is None:
            self.avg = rew
        else:
            self.avg = self.avg * self.gamma + rew
        return self.avg
