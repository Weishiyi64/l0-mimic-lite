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
    # Importing ``mimic_lite`` loads backend-specific task modules, so this
    # must happen after ``aa.init()`` in ``main`` has selected the backend.
    from mimic_lite.tasks.pace_star_roles import (
        ROLE_MAP_FORMAT_VERSION,
        load_clip_filter,
        make_motion_clips,
    )

    env.base_env.eval()
    command = env.base_env.command_manager
    if not hasattr(command, "force_motion_ids"):
        raise TypeError(
            "stratification requires task=tracking-pace-star-l0"
        )

    trials = int(cfg.stratify_trials)
    threshold = float(cfg.mastered_completion_threshold)
    clip_seconds = float(cfg.stratify_clip_seconds)
    if trials <= 0:
        raise ValueError("stratify_trials must be positive")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("mastered_completion_threshold must be in [0, 1]")
    if clip_seconds <= 0.0:
        raise ValueError("stratify_clip_seconds must be positive")

    target_fps = int(round(1.0 / float(env.base_env.step_dt)))
    clip_steps = int(round(clip_seconds * target_fps))
    if clip_steps <= 0:
        raise ValueError("stratify_clip_seconds resolves to zero steps")
    if clip_steps % int(command.difficulty_bin_steps) != 0:
        raise ValueError(
            "stratification clip length must align with difficulty_bin_steps"
        )
    clips = make_motion_clips(
        command.dataset.motion_paths,
        command.dataset.lengths.detach().cpu().tolist(),
        clip_steps,
    )
    clip_filter = load_clip_filter(cfg.get("stratify_clip_filter", None))
    if clip_filter is not None:
        available = {clip.clip_id for clip in clips}
        missing = sorted(clip_filter.difference(available))
        if missing:
            preview = ", ".join(missing[:3])
            raise ValueError(
                f"stratify_clip_filter contains {len(missing)} unknown clips: "
                f"{preview}"
            )
        clips = [clip for clip in clips if clip.clip_id in clip_filter]
        if not clips:
            raise ValueError(
                "stratify_clip_filter has no clips in the current dataset"
            )
    num_clips = len(clips)

    assignments = torch.arange(num_clips).repeat_interleave(trials)
    successes = torch.zeros(num_clips, dtype=torch.long)
    attempts = torch.zeros_like(successes)
    termination_counts: dict[str, torch.Tensor] = {}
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
            batch_clips = [clips[index] for index in batch.tolist()]
            batch_motion_ids = torch.tensor(
                [clip.motion_id for clip in batch_clips],
                dtype=torch.long,
                device=env.device,
            )
            batch_starts = torch.tensor(
                [clip.start_step for clip in batch_clips],
                dtype=torch.long,
                device=env.device,
            )
            batch_ends = torch.tensor(
                [clip.end_step for clip in batch_clips],
                dtype=torch.long,
                device=env.device,
            )
            command.force_motion_clips(
                batch_motion_ids, batch_starts, batch_ends
            )
            carry = env.reset()
            finished = torch.zeros(num_envs, dtype=torch.bool, device=env.device)
            batch_success = torch.zeros_like(finished)
            batch_termination_flags: dict[str, torch.Tensor] = {}
            max_steps = int((batch_ends - batch_starts).max().item()) + 2

            for _ in range(max_steps):
                carry = rollout_policy(carry)
                td, carry = env.step_and_maybe_reset(carry)
                done = td["next", "done"].squeeze(-1)
                newly_done = done & ~finished
                if torch.any(newly_done):
                    termination_stats = td["next", "stats", "termination"]
                    for name in termination_stats.keys():
                        values = termination_stats[name].squeeze(-1).bool()
                        flags = batch_termination_flags.setdefault(
                            name, torch.zeros_like(finished)
                        )
                        flags[newly_done] = values[newly_done]
                    motion_timeout = td[
                        "next", "stats", "termination", "motion_timeout"
                    ].squeeze(-1).bool()
                    terminated = td["next", "terminated"].squeeze(-1).bool()
                    batch_success[newly_done] = (
                        motion_timeout & ~terminated
                    )[newly_done]
                    finished |= newly_done
                if torch.all(finished):
                    break

            valid_clip_ids = batch[:valid_count]
            valid_success = batch_success[:valid_count].cpu().long()
            successes.scatter_add_(0, valid_clip_ids, valid_success)
            attempts.scatter_add_(
                0, valid_clip_ids, torch.ones_like(valid_clip_ids)
            )
            for name, flags in batch_termination_flags.items():
                counts = termination_counts.setdefault(
                    name, torch.zeros(num_clips, dtype=torch.long)
                )
                counts.scatter_add_(
                    0, valid_clip_ids, flags[:valid_count].cpu().long()
                )
    command.clear_forced_motion_ids()

    completion = successes.float() / attempts.clamp_min(1).float()
    mastered = [
        clip.clip_id for clip, rate in zip(clips, completion.tolist())
        if rate >= threshold
    ]
    challenging = [
        clip.clip_id for clip, rate in zip(clips, completion.tolist())
        if rate < threshold
    ]
    if cfg.get("stratify_require_both_roles", True) and (
        not mastered or not challenging
    ):
        raise RuntimeError(
            "Stratification must produce both mastered and challenging clips; "
            f"got mastered={len(mastered)}, challenging={len(challenging)}"
        )
    per_clip = [
        {
            "clip_id": clip.clip_id,
            "motion_id": clip.motion_id,
            "motion_path": clip.motion_path,
            "start_step": clip.start_step,
            "end_step": clip.end_step,
            "start_seconds": clip.start_step / target_fps,
            "end_seconds": clip.end_step / target_fps,
            "successes": int(successes[clip_id].item()),
            "trials": int(attempts[clip_id].item()),
            "completion_rate": float(completion[clip_id].item()),
            "termination_counts": {
                name: int(counts[clip_id].item())
                for name, counts in sorted(termination_counts.items())
            },
            "role": (
                "mastered"
                if completion[clip_id] >= threshold
                else "challenging"
            ),
        }
        for clip_id, clip in enumerate(clips)
    ]
    return {
        "format_version": ROLE_MAP_FORMAT_VERSION,
        "checkpoint_path": str(cfg.checkpoint_path),
        "trials": trials,
        "mastered_completion_threshold": threshold,
        "stage1_upper_position_scale": float(cfg.stage1_upper_position_scale),
        "target_fps": target_fps,
        "clip_seconds": clip_seconds,
        "clip_steps": clip_steps,
        "is_complete_role_map": clip_filter is None,
        "clip_filter_path": (
            None
            if cfg.get("stratify_clip_filter", None) is None
            else str(cfg.stratify_clip_filter)
        ),
        "clip_filter_evaluated_count": len(clips),
        "mastered": mastered,
        "challenging": challenging,
        "clips": per_clip,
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
