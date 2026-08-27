#!/usr/bin/env python3
"""Convert a PPO-ROA student checkpoint into a mimic_lite_ppo checkpoint.

This is a separate Stage-II adapter. It does not change the existing
``pace_star`` / ``roa_student`` load path. The output can be transferred into
``+exp=ppo/pace_star_roa``, whose actor matches the PPO-ROA student.
"""

from __future__ import annotations

import hashlib
from collections import OrderedDict
from pathlib import Path
from typing import Iterable, Mapping

import hydra
import torch
from omegaconf import DictConfig, OmegaConf
from torch.nn.parallel import DistributedDataParallel as DDP

import active_adaptation as aa
from active_adaptation.utils.wandb import parse_checkpoint_path


FILE_PATH = Path(__file__).resolve().parent
CONFIG_PATH = FILE_PATH.parent / "cfg"


def tensor_values(state: Mapping) -> list[torch.Tensor]:
    return [value for value in state.values() if torch.is_tensor(value)]


def copy_parameters_by_order(
    src_tensors: list[torch.Tensor],
    dst_params: Iterable,
    label: str,
) -> None:
    dst_params = list(dst_params)
    if len(src_tensors) != len(dst_params):
        raise ValueError(
            f"{label}: ROA remap tensor count {len(src_tensors)} != "
            f"destination {len(dst_params)}"
        )
    for index, (src, dst) in enumerate(zip(src_tensors, dst_params)):
        if tuple(src.shape) != tuple(dst.shape):
            raise ValueError(
                f"{label}: shape mismatch at tensor {index}: "
                f"{tuple(src.shape)} vs {tuple(dst.shape)}"
            )
        dst.data.copy_(src.to(device=dst.device, dtype=dst.dtype))


def _unwrap_ddp(module):
    return module.module if isinstance(module, DDP) else module


def _require_roa_student(policy_state: Mapping) -> None:
    if "encoder_student" not in policy_state or "actor_student" not in policy_state:
        raise KeyError(
            "Source checkpoint is not a PPO-ROA student state; "
            "expected encoder_student and actor_student"
        )
    if "actor" in policy_state:
        raise KeyError(
            "Source checkpoint already has a mimic_lite_ppo actor; "
            "conversion is not needed"
        )


def convert_roa_student_policy(policy, policy_state: Mapping) -> OrderedDict:
    _require_roa_student(policy_state)
    if not getattr(policy.cfg, "use_actor_encoder", False):
        raise ValueError("Destination policy must use the ppo_roa_student encoder")
    encoder_params = getattr(policy, "_actor_encoder_parameters", None)
    body_params = getattr(policy, "_actor_body_parameters", None)
    if not encoder_params or not body_params:
        raise ValueError(
            "Destination policy is missing encoder/body parameter groups"
        )

    copy_parameters_by_order(
        tensor_values(policy_state["encoder_student"]),
        encoder_params,
        "encoder_student",
    )
    copy_parameters_by_order(
        tensor_values(policy_state["actor_student"]),
        body_params,
        "actor_student",
    )

    critic = _unwrap_ddp(policy.critic)
    try:
        critic.load_state_dict(policy_state["critic"], strict=True)
    except Exception as exc:
        print(f"Direct critic load failed ({exc}); remapping critic tensors by order.")
        copy_parameters_by_order(
            tensor_values(policy_state["critic"]),
            critic.parameters(),
            "critic",
        )

    if "vecnorms" in policy_state:
        policy.vecnorms.load_state_dict(policy_state["vecnorms"], strict=True)
    elif "vecnorm" in policy_state:
        policy.vecnorm.load_state_dict(policy_state["vecnorm"], strict=True)
    if "value_norm" in policy_state:
        policy.value_norm.load_state_dict(policy_state["value_norm"], strict=True)

    converted = OrderedDict()
    converted["actor"] = _unwrap_ddp(policy.actor).state_dict()
    converted["critic"] = critic.state_dict()
    converted["vecnorm"] = policy.vecnorm.state_dict()
    converted["vecnorms"] = policy.vecnorms.state_dict()
    converted["value_norm"] = policy.value_norm.state_dict()
    return converted


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@hydra.main(
    config_path=str(CONFIG_PATH),
    config_name="convert_roa_student",
    version_base=None,
)
def main(cfg: DictConfig) -> None:
    OmegaConf.resolve(cfg)
    OmegaConf.set_struct(cfg, False)
    aa.init(cfg, auto_rank=False)

    from active_adaptation.helpers import make_env_policy

    src_path = parse_checkpoint_path(cfg.src_checkpoint)
    if src_path is None:
        raise ValueError("src_checkpoint is required")
    src_path = Path(src_path).resolve()
    output_path = Path(cfg.output_path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    source = torch.load(src_path, map_location="cpu", weights_only=False)
    if "policy" not in source:
        raise KeyError(f"{src_path} is missing policy state")

    cfg.checkpoint_path = None
    env, policy = make_env_policy(cfg)
    converted_policy = convert_roa_student_policy(policy, source["policy"])
    payload = {
        "policy": converted_policy,
        "cfg": cfg,
        "roa_source": {
            "path": str(src_path),
            "sha256": _sha256(src_path),
            "last_phase": source["policy"].get("last_phase"),
            "last_iter": source["policy"].get("last_iter"),
        },
    }
    torch.save(payload, output_path)
    print(f"Wrote mimic_lite_ppo student checkpoint: {output_path}")
    print(f"Source ROA checkpoint sha256: {payload['roa_source']['sha256']}")
    env.close()


if __name__ == "__main__":
    main()
