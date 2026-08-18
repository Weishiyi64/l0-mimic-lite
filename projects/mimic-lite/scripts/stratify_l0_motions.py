"""Evaluate a unified L0 checkpoint and emit mastered/challenging clip roles."""

from __future__ import annotations

import json
from pathlib import Path

import hydra
import torch
from omegaconf import DictConfig, OmegaConf
from torchrl.envs.utils import ExplorationType, set_exploration_type
from tqdm import tqdm

import active_adaptation as aa
from active_adaptation.learning.modules.vecnorm import VecNorm
from active_adaptation.utils.wandb import parse_checkpoint_path


FILE_PATH = Path(__file__).resolve().parent
CONFIG_PATH = FILE_PATH.parent / "cfg"


@VecNorm.freeze()
def stratify(cfg: DictConfig, env, policy) -> dict:
    env.base_env.eval()
    command = env.base_env.command_manager
    if not hasattr(command, "force_motion_ids"):
        raise TypeError(
            "stratification requires task=tracking-pace-star-l0"
        )

    num_motions = command.dataset.num_motions
    trials = int(cfg.stratify_trials)
    threshold = float(cfg.mastered_completion_threshold)
    if trials <= 0:
        raise ValueError("stratify_trials must be positive")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("mastered_completion_threshold must be in [0, 1]")

    assignments = torch.arange(num_motions).repeat_interleave(trials)
    successes = torch.zeros(num_motions, dtype=torch.long)
    attempts = torch.zeros_like(successes)
    rollout_policy = policy.get_rollout_policy("eval")
    num_envs = int(env.num_envs)

    with torch.inference_mode(), set_exploration_type(ExplorationType.DETERMINISTIC):
        for start in tqdm(
            range(0, len(assignments), num_envs),
            desc="Stratifying L0 clips",
            unit="batch",
        ):
            batch = assignments[start : start + num_envs]
            valid_count = len(batch)
            if valid_count < num_envs:
                batch = torch.cat(
                    [batch, batch[-1:].expand(num_envs - valid_count)]
                )
            batch_device = batch.to(env.device)
            command.force_motion_ids(batch_device)
            carry = env.reset()
            finished = torch.zeros(num_envs, dtype=torch.bool, device=env.device)
            batch_success = torch.zeros_like(finished)
            max_steps = int(command.motion_len.max().item()) + 2

            for _ in range(max_steps):
                carry = rollout_policy(carry)
                td, carry = env.step_and_maybe_reset(carry)
                done = td["next", "done"].squeeze(-1)
                newly_done = done & ~finished
                if torch.any(newly_done):
                    motion_timeout = td[
                        "next", "stats", "termination", "motion_timeout"
                    ].squeeze(-1).bool()
                    batch_success[newly_done] = motion_timeout[newly_done]
                    finished |= newly_done
                if torch.all(finished):
                    break

            valid_motion_ids = batch[:valid_count]
            valid_success = batch_success[:valid_count].cpu().long()
            successes.scatter_add_(0, valid_motion_ids, valid_success)
            attempts.scatter_add_(
                0, valid_motion_ids, torch.ones_like(valid_motion_ids)
            )

    completion = successes.float() / attempts.clamp_min(1).float()
    motion_names = [Path(path).name for path in command.dataset.motion_paths]
    mastered = [
        name for name, rate in zip(motion_names, completion.tolist())
        if rate >= threshold
    ]
    challenging = [
        name for name, rate in zip(motion_names, completion.tolist())
        if rate < threshold
    ]
    per_motion = [
        {
            "motion_id": motion_id,
            "name": motion_names[motion_id],
            "successes": int(successes[motion_id].item()),
            "trials": int(attempts[motion_id].item()),
            "completion_rate": float(completion[motion_id].item()),
            "role": "mastered" if completion[motion_id] >= threshold else "challenging",
        }
        for motion_id in range(num_motions)
    ]
    return {
        "format_version": 1,
        "checkpoint_path": str(cfg.checkpoint_path),
        "trials": trials,
        "mastered_completion_threshold": threshold,
        "mastered": mastered,
        "challenging": challenging,
        "motions": per_motion,
    }


@hydra.main(
    config_path=str(CONFIG_PATH), config_name="stratify_l0", version_base=None
)
def main(cfg: DictConfig) -> None:
    OmegaConf.resolve(cfg)
    OmegaConf.set_struct(cfg, False)
    aa.init(cfg, auto_rank=False)

    from active_adaptation.helpers import make_env_policy

    checkpoint_path = parse_checkpoint_path(cfg.checkpoint_path)
    if checkpoint_path is None:
        raise ValueError("A Stage-I checkpoint_path is required")
    cfg.checkpoint_path = checkpoint_path
    env, policy = make_env_policy(cfg)
    payload = stratify(cfg, env, policy)

    output_path = Path(cfg.motion_role_output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as file:
        json.dump(payload, file, indent=2, sort_keys=True)
    print(
        "Saved motion roles:",
        f"mastered={len(payload['mastered'])}",
        f"challenging={len(payload['challenging'])}",
        f"path={output_path}",
    )
    env.close()


if __name__ == "__main__":
    main()
