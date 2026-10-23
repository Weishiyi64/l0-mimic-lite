from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Linear):
    """Linear layer with a frozen base weight and a trainable low-rank delta."""

    def __init__(
        self,
        linear: nn.Linear,
        *,
        rank: int,
        alpha: float,
        dropout: float = 0.0,
        train_bias: bool = True,
    ) -> None:
        if rank <= 0:
            raise ValueError(f"LoRA rank must be positive, got {rank}")
        if dropout < 0.0 or dropout >= 1.0:
            raise ValueError(f"LoRA dropout must be in [0, 1), got {dropout}")
        super().__init__(
            linear.in_features,
            linear.out_features,
            bias=linear.bias is not None,
            device=linear.weight.device,
            dtype=linear.weight.dtype,
        )
        with torch.no_grad():
            self.weight.copy_(linear.weight)
            if self.bias is not None:
                self.bias.copy_(linear.bias)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.rank
        self.dropout = nn.Dropout(float(dropout)) if dropout else nn.Identity()
        self.lora_A = nn.Parameter(linear.weight.new_empty(self.rank, self.in_features))
        self.lora_B = nn.Parameter(linear.weight.new_zeros(self.out_features, self.rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.weight.requires_grad_(False)
        if self.bias is not None:
            self.bias.requires_grad_(bool(train_bias))

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        base = F.linear(input, self.weight, self.bias)
        delta = F.linear(F.linear(self.dropout(input), self.lora_A), self.lora_B)
        return base + delta * self.scaling

    @torch.no_grad()
    def merged_weight(self) -> torch.Tensor:
        return self.weight + self.scaling * (self.lora_B @ self.lora_A)


@dataclass(frozen=True)
class LoRAInjection:
    names: tuple[str, ...]
    trainable_parameters: int


def inject_lora_linear_layers(
    module: nn.Module,
    *,
    rank: int,
    alpha: float,
    dropout: float = 0.0,
    train_bias: bool = True,
) -> LoRAInjection:
    """Replace every initialized Linear descendant and return their stable names."""
    replacements: list[tuple[nn.Module, str, str, nn.Linear]] = []
    for full_name, child in module.named_modules():
        for local_name, grandchild in child.named_children():
            if isinstance(grandchild, nn.Linear) and not isinstance(grandchild, LoRALinear):
                name = f"{full_name}.{local_name}" if full_name else local_name
                replacements.append((child, local_name, name, grandchild))

    for parent, local_name, _, linear in replacements:
        setattr(
            parent,
            local_name,
            LoRALinear(
                linear,
                rank=rank,
                alpha=alpha,
                dropout=dropout,
                train_bias=train_bias,
            ),
        )

    names = tuple(name for _, _, name, _ in replacements)
    trainable = sum(
        parameter.numel() for parameter in module.parameters() if parameter.requires_grad
    )
    return LoRAInjection(names=names, trainable_parameters=trainable)


def freeze_non_lora_actor_parameters(
    actor: nn.Module,
    *,
    train_bias: bool,
    train_layer_norm: bool,
    train_actor_std: bool,
) -> None:
    for parameter in actor.parameters():
        parameter.requires_grad_(False)
    for child in actor.modules():
        if isinstance(child, LoRALinear):
            child.lora_A.requires_grad_(True)
            child.lora_B.requires_grad_(True)
            if child.bias is not None:
                child.bias.requires_grad_(train_bias)
        elif isinstance(child, nn.LayerNorm) and train_layer_norm:
            for parameter in child.parameters():
                parameter.requires_grad_(True)
    if train_actor_std:
        for name, parameter in actor.named_parameters():
            if name.endswith("actor_std"):
                parameter.requires_grad_(True)


def lora_parameter_names(module: nn.Module) -> tuple[str, ...]:
    return tuple(
        name
        for name, parameter in module.named_parameters()
        if parameter.requires_grad
    )
