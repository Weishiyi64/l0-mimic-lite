"""Generic regularization rewards used by mimic tracking tasks."""

import torch

from .base import Reward


class survival(Reward):
    """Return a constant alive bonus for every active environment."""

    def _compute(self) -> torch.Tensor:
        return torch.ones(self.num_envs, 1, device=self.device)


class action_rate_l2(Reward):
    """Penalize the squared first-order difference between actions."""

    def __init__(
        self,
        env,
        weight: float,
        key: str = "action",
        enabled: bool = True,
        track_var: bool = False,
    ):
        super().__init__(env, weight, enabled=enabled, track_var=track_var)
        self.action_manager = self.env.input_managers[key]
        assert (
            self.action_manager.action_buf.shape[-1]
            == self.action_manager.action_dim
        )

    def _compute(self) -> torch.Tensor:
        action_buf = self.action_manager.action_buf
        action_diff = action_buf[:, 0] - action_buf[:, 1]
        return -action_diff.square().sum(dim=-1, keepdim=True)
