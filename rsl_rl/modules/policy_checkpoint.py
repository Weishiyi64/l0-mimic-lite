"""Reconstruct native MLP and structural L0 policies without guessing architecture."""
from __future__ import annotations

import torch

from .actor_critic import ActorCritic
from .l0_equivariant_actor_critic import L0EquivariantActorCritic
from .normalizer import EmpiricalNormalization, SymmetricEmpiricalNormalization


def policy_config_from_checkpoint(checkpoint: dict) -> dict:
    state = checkpoint["model_state_dict"]
    metadata = checkpoint.get("policy_metadata")
    if metadata is not None:
        return dict(metadata)
    if "actor.input_layer.constant_weight" in state:
        raise ValueError("Structural L0 checkpoint is missing policy_metadata.")

    def linear_shapes(prefix):
        weights = [(int(k.split(".")[1]), v) for k, v in state.items()
                   if k.startswith(prefix + ".") and k.endswith(".weight") and v.ndim == 2]
        return [v for _, v in sorted(weights)]

    actor, critic = linear_shapes("actor"), linear_shapes("critic")
    if not actor or not critic:
        raise ValueError("Unrecognized native actor/critic checkpoint architecture.")
    return dict(class_name="ActorCritic", num_actor_obs=actor[0].shape[1],
                num_critic_obs=critic[0].shape[1], num_actions=actor[-1].shape[0],
                actor_hidden_dims=[w.shape[0] for w in actor[:-1]],
                critic_hidden_dims=[w.shape[0] for w in critic[:-1]], activation="elu",
                noise_std_type="log" if "log_std" in state else "scalar")


def load_policy_for_inference(checkpoint: dict):
    config = policy_config_from_checkpoint(checkpoint)
    cls = {"ActorCritic": ActorCritic, "L0EquivariantActorCritic": L0EquivariantActorCritic}[config.pop("class_name")]
    policy = cls(**config)
    policy.load_state_dict(checkpoint["model_state_dict"])
    policy.eval()
    normalizer = None
    if "obs_norm_state_dict" in checkpoint:
        if isinstance(policy, L0EquivariantActorCritic):
            normalizer = SymmetricEmpiricalNormalization(config["num_actor_obs"],
                policy.actor_obs_mirror_index, policy.actor_obs_mirror_sign)
        else:
            normalizer = EmpiricalNormalization(config["num_actor_obs"])
        normalizer.load_state_dict(checkpoint["obs_norm_state_dict"])
        normalizer.eval()
    return policy, normalizer
