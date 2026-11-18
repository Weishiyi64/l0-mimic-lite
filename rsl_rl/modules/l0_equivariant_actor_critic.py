# Copyright (c) 2026, Luvbotics
# SPDX-License-Identifier: BSD-3-Clause

"""Strictly left-right equivariant actor-critic for the L0 biped.

The construction follows the NET2 idea from UBCMOCCA/SymmetricRL: features
are split into reflection-invariant scalars, sign-changing scalars, and
left/right pairs, while every learned linear map has weights tied according
to the C2 reflection action.  Hidden features use the regular representation
(left/right pairs), so ordinary elementwise activations preserve equivariance.

Unlike dual inference, this is one network evaluation.  There are no two
unconstrained predictions whose average happens to be symmetric.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

from rsl_rl.modules.actor_critic import ActorCritic
from rsl_rl.utils import resolve_nn_activation


_NUM_JOINTS = 12
_ACTOR_FRAME_DIM = 45
_CRITIC_FRAME_DIM = 50
_JOINT_PAIR_SIGNS = (1.0, -1.0, -1.0, 1.0, 1.0, -1.0)


class _L0C2InputAdapter(nn.Module):
    """Reorder physical observations into C2 feature types.

    Returned features are ``(constant, negative, left, right)``.  Signed
    left/right pairs are canonicalized by applying the physical mirror sign
    to the left entry.  Reflection is consequently just ``left <-> right``
    in the canonical side representation.
    """

    def __init__(self, history_length: int, critic: bool):
        super().__init__()
        self.history_length = int(history_length)
        self.critic = bool(critic)
        frame_dim = _CRITIC_FRAME_DIM if critic else _ACTOR_FRAME_DIM

        constant_indices: list[int] = []
        negative_indices: list[int] = []
        left_indices: list[int] = []
        right_indices: list[int] = []
        left_signs: list[float] = []
        mirror_indices: list[int] = []
        mirror_signs: list[float] = []

        for history_step in range(self.history_length):
            offset = history_step * frame_dim

            # ang_vel [wx, wy, wz], gravity [gx, gy, gz], command [vx, vy, wz]
            constant_indices.extend(offset + i for i in (1, 3, 5, 6))
            negative_indices.extend(offset + i for i in (0, 2, 4, 7, 8))

            frame_mirror_index = list(range(frame_dim))
            frame_mirror_sign = [1.0] * frame_dim
            for i in (0, 2, 4, 7, 8):
                frame_mirror_sign[i] = -1.0

            # joint position, joint velocity, and previous action
            for block_start in (9, 21, 33):
                for pair_index, pair_sign in enumerate(_JOINT_PAIR_SIGNS):
                    left = block_start + pair_index
                    right = left + 6
                    left_indices.append(offset + left)
                    right_indices.append(offset + right)
                    left_signs.append(pair_sign)
                    frame_mirror_index[left] = right
                    frame_mirror_index[right] = left
                    frame_mirror_sign[left] = pair_sign
                    frame_mirror_sign[right] = pair_sign

            if self.critic:
                # privileged base linear velocity [vx, vy, vz]
                constant_indices.extend(offset + i for i in (45, 47))
                negative_indices.append(offset + 46)
                frame_mirror_sign[46] = -1.0

                # left/right foot contacts
                left_indices.append(offset + 48)
                right_indices.append(offset + 49)
                left_signs.append(1.0)
                frame_mirror_index[48] = 49
                frame_mirror_index[49] = 48

            mirror_indices.extend(offset + i for i in frame_mirror_index)
            mirror_signs.extend(frame_mirror_sign)

        self.register_buffer("constant_indices", torch.tensor(constant_indices, dtype=torch.long))
        self.register_buffer("negative_indices", torch.tensor(negative_indices, dtype=torch.long))
        self.register_buffer("left_indices", torch.tensor(left_indices, dtype=torch.long))
        self.register_buffer("right_indices", torch.tensor(right_indices, dtype=torch.long))
        self.register_buffer("left_signs", torch.tensor(left_signs, dtype=torch.float32))
        self.register_buffer("mirror_indices", torch.tensor(mirror_indices, dtype=torch.long))
        self.register_buffer("mirror_signs", torch.tensor(mirror_signs, dtype=torch.float32))

    @property
    def constant_dim(self) -> int:
        return self.constant_indices.numel()

    @property
    def negative_dim(self) -> int:
        return self.negative_indices.numel()

    @property
    def side_dim(self) -> int:
        return self.left_indices.numel()

    def forward(self, observations: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        constant = observations.index_select(-1, self.constant_indices)
        negative = observations.index_select(-1, self.negative_indices)
        left = observations.index_select(-1, self.left_indices) * self.left_signs
        right = observations.index_select(-1, self.right_indices)
        return constant, negative, left, right


class _C2InputToRegular(nn.Module):
    """Equivariant map from (trivial, sign, left, right) to side pairs."""

    def __init__(self, constant_in: int, negative_in: int, side_in: int, side_out: int):
        super().__init__()
        self.constant_weight = nn.Parameter(torch.empty(side_out, constant_in))
        self.negative_weight = nn.Parameter(torch.empty(side_out, negative_in))
        self.same_side_weight = nn.Parameter(torch.empty(side_out, side_in))
        self.cross_side_weight = nn.Parameter(torch.empty(side_out, side_in))
        self.bias = nn.Parameter(torch.zeros(side_out))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for weight in (
            self.constant_weight,
            self.negative_weight,
            self.same_side_weight,
            self.cross_side_weight,
        ):
            nn.init.xavier_uniform_(weight)
        nn.init.zeros_(self.bias)

    def forward(
        self,
        constant: torch.Tensor,
        negative: torch.Tensor,
        left: torch.Tensor,
        right: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        constant_part = F.linear(constant, self.constant_weight, self.bias)
        negative_part = F.linear(negative, self.negative_weight)
        left_out = (
            constant_part
            + negative_part
            + F.linear(left, self.same_side_weight)
            + F.linear(right, self.cross_side_weight)
        )
        right_out = (
            constant_part
            - negative_part
            + F.linear(right, self.same_side_weight)
            + F.linear(left, self.cross_side_weight)
        )
        return left_out, right_out


class _C2RegularLinear(nn.Module):
    """Equivariant linear map between two C2 regular representations."""

    def __init__(self, side_in: int, side_out: int, final_gain: float | None = None):
        super().__init__()
        self.same_side_weight = nn.Parameter(torch.empty(side_out, side_in))
        self.cross_side_weight = nn.Parameter(torch.empty(side_out, side_in))
        self.bias = nn.Parameter(torch.zeros(side_out))
        gain = 1.0 if final_gain is None else float(final_gain)
        nn.init.xavier_uniform_(self.same_side_weight, gain=gain)
        nn.init.xavier_uniform_(self.cross_side_weight, gain=gain)
        nn.init.zeros_(self.bias)

    def forward(self, left: torch.Tensor, right: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        left_out = (
            F.linear(left, self.same_side_weight, self.bias)
            + F.linear(right, self.cross_side_weight)
        )
        right_out = (
            F.linear(right, self.same_side_weight, self.bias)
            + F.linear(left, self.cross_side_weight)
        )
        return left_out, right_out


class _L0C2Actor(nn.Module):
    def __init__(self, history_length: int, hidden_dims: list[int], activation: str):
        super().__init__()
        if not hidden_dims or any(dim <= 0 or dim % 2 != 0 for dim in hidden_dims):
            raise ValueError(f"Equivariant hidden dimensions must be positive and even, got {hidden_dims}.")

        self.input_adapter = _L0C2InputAdapter(history_length, critic=False)
        side_hidden_dims = [dim // 2 for dim in hidden_dims]
        self.input_layer = _C2InputToRegular(
            self.input_adapter.constant_dim,
            self.input_adapter.negative_dim,
            self.input_adapter.side_dim,
            side_hidden_dims[0],
        )
        self.hidden_layers = nn.ModuleList(
            _C2RegularLinear(side_hidden_dims[i], side_hidden_dims[i + 1])
            for i in range(len(side_hidden_dims) - 1)
        )
        # Six canonical left/right joint-type outputs.  A small final gain is
        # the initialization used by SymmetricRL's NET2 output layer.
        self.output_layer = _C2RegularLinear(side_hidden_dims[-1], 6, final_gain=0.01)
        # The activation is stateless and is applied identically to both sides
        # after every hidden layer.  A single module also keeps TorchScript
        # free of data-dependent ModuleList indexing.
        self.activation = resolve_nn_activation(activation)
        self.register_buffer("joint_pair_signs", torch.tensor(_JOINT_PAIR_SIGNS, dtype=torch.float32))
        self.register_buffer(
            "action_mirror_indices",
            torch.tensor([6, 7, 8, 9, 10, 11, 0, 1, 2, 3, 4, 5], dtype=torch.long),
        )
        self.register_buffer(
            "action_mirror_signs",
            torch.tensor([1, -1, -1, 1, 1, -1] * 2, dtype=torch.float32),
        )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        constant, negative, left, right = self.input_adapter(observations)
        left, right = self.input_layer(constant, negative, left, right)
        left = self.activation(left)
        right = self.activation(right)
        for layer in self.hidden_layers:
            left, right = layer(left, right)
            left = self.activation(left)
            right = self.activation(right)
        left, right = self.output_layer(left, right)

        # Undo the signed-pair canonicalization in mjlab side-major order:
        # [L0, L1, ..., L5, R0, R1, ..., R5].
        physical_left = left * self.joint_pair_signs
        return torch.cat((physical_left, right), dim=-1)


class _L0C2InvariantCritic(nn.Module):
    def __init__(self, history_length: int, hidden_dims: list[int], activation: str):
        super().__init__()
        if not hidden_dims or any(dim <= 0 or dim % 2 != 0 for dim in hidden_dims):
            raise ValueError(f"Equivariant hidden dimensions must be positive and even, got {hidden_dims}.")

        self.input_adapter = _L0C2InputAdapter(history_length, critic=True)
        side_hidden_dims = [dim // 2 for dim in hidden_dims]
        self.input_layer = _C2InputToRegular(
            self.input_adapter.constant_dim,
            self.input_adapter.negative_dim,
            self.input_adapter.side_dim,
            side_hidden_dims[0],
        )
        self.hidden_layers = nn.ModuleList(
            _C2RegularLinear(side_hidden_dims[i], side_hidden_dims[i + 1])
            for i in range(len(side_hidden_dims) - 1)
        )
        self.activation = resolve_nn_activation(activation)
        self.value_weight = nn.Parameter(torch.empty(1, side_hidden_dims[-1]))
        self.value_bias = nn.Parameter(torch.zeros(1))
        nn.init.xavier_uniform_(self.value_weight, gain=0.01)
        nn.init.zeros_(self.value_bias)

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        constant, negative, left, right = self.input_adapter(observations)
        left, right = self.input_layer(constant, negative, left, right)
        left = self.activation(left)
        right = self.activation(right)
        for layer in self.hidden_layers:
            left, right = layer(left, right)
            left = self.activation(left)
            right = self.activation(right)
        return F.linear(0.5 * (left + right), self.value_weight, self.value_bias)


class L0EquivariantActorCritic(ActorCritic):
    """Isaac Lab C2 architecture, adapted only to mjlab side-major joint order."""

    is_recurrent = False

    def __init__(
        self,
        num_actor_obs: int,
        num_critic_obs: int,
        num_actions: int,
        actor_hidden_dims: list[int] = [512, 256, 128],
        critic_hidden_dims: list[int] = [512, 256, 128],
        activation: str = "elu",
        init_noise_std: float = 1.0,
        noise_std_type: str = "scalar",
        **kwargs,
    ):
        if kwargs:
            print(
                "L0EquivariantActorCritic.__init__ got unexpected arguments, which will be ignored: "
                + str(sorted(kwargs))
            )
        nn.Module.__init__(self)

        if num_actions != _NUM_JOINTS:
            raise ValueError(f"L0 equivariant policy requires 12 actions, got {num_actions}.")
        if num_actor_obs % _ACTOR_FRAME_DIM != 0:
            raise ValueError(f"Actor observation dimension {num_actor_obs} is not divisible by 45.")
        if num_critic_obs % _CRITIC_FRAME_DIM != 0:
            raise ValueError(f"Critic observation dimension {num_critic_obs} is not divisible by 50.")

        self.num_actor_obs = int(num_actor_obs)
        self.num_critic_obs = int(num_critic_obs)
        self.num_actions = int(num_actions)
        self.actor_hidden_dims = list(actor_hidden_dims)
        self.critic_hidden_dims = list(critic_hidden_dims)
        self.activation_name = activation

        self.actor = _L0C2Actor(num_actor_obs // _ACTOR_FRAME_DIM, actor_hidden_dims, activation)
        self.critic = _L0C2InvariantCritic(num_critic_obs // _CRITIC_FRAME_DIM, critic_hidden_dims, activation)

        self.noise_std_type = noise_std_type
        if noise_std_type == "scalar":
            self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
        elif noise_std_type == "log":
            self.log_std = nn.Parameter(torch.log(init_noise_std * torch.ones(num_actions)))
        else:
            raise ValueError(f"Unsupported noise_std_type: {noise_std_type}")
        self.distribution = None
        Normal.set_default_validate_args(False)

        print(f"Equivariant Actor: {self.actor}")
        print(f"Invariant Critic: {self.critic}")

    @property
    def actor_obs_mirror_index(self) -> torch.Tensor:
        return self.actor.input_adapter.mirror_indices

    @property
    def actor_obs_mirror_sign(self) -> torch.Tensor:
        return self.actor.input_adapter.mirror_signs

    @property
    def critic_obs_mirror_index(self) -> torch.Tensor:
        return self.critic.input_adapter.mirror_indices

    @property
    def critic_obs_mirror_sign(self) -> torch.Tensor:
        return self.critic.input_adapter.mirror_signs

    def load_state_dict(self, state_dict, strict=True):
        # Isaac's otherwise identical network uses interleaved joint buffers.
        # Never silently load those buffers into a side-major deployment model.
        for name in ("actor.action_mirror_indices", "actor.input_adapter.mirror_indices",
                     "critic.input_adapter.mirror_indices"):
            if name in state_dict and not torch.equal(
                state_dict[name].detach().cpu(), self.state_dict()[name].detach().cpu()
            ):
                raise ValueError("L0 checkpoint joint/observation order differs from mjlab side-major order.")
        return super().load_state_dict(state_dict, strict=strict)

    def get_std(self) -> torch.Tensor:
        if self.noise_std_type == "scalar":
            base_std = self.std
        else:
            base_std = torch.exp(self.log_std)
        mirrored_std = base_std.index_select(0, self.actor.action_mirror_indices)
        return 0.5 * (base_std + mirrored_std)

    def update_distribution(self, observations):
        # The legacy ActorCritic does not call get_std(); keep paired exploration
        # noise here as well as an equivariant mean.
        mean = self.actor(observations)
        self.distribution = Normal(mean, self.get_std().clamp_min(1.0e-6).expand_as(mean))

    def checkpoint_metadata(self) -> dict:
        return {
            "class_name": self.__class__.__name__,
            "num_actor_obs": self.num_actor_obs,
            "num_critic_obs": self.num_critic_obs,
            "num_actions": self.num_actions,
            "actor_hidden_dims": self.actor_hidden_dims,
            "critic_hidden_dims": self.critic_hidden_dims,
            "activation": self.activation_name,
            "noise_std_type": self.noise_std_type,
        }
