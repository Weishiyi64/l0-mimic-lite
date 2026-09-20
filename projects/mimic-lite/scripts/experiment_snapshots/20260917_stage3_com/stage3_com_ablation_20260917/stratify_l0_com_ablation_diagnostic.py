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
        classify_clip_role,
        load_clip_filter,
        make_motion_clips,
    )

    from active_adaptation.utils.math import quat_angle_magnitude, quat_conjugate, quat_mul
    env.base_env.eval()
    command = env.base_env.command_manager
    if not hasattr(command, "force_motion_ids"):
        raise TypeError(
            "stratification requires task=tracking-pace-star-l0"
        )

    trials = int(cfg.stratify_trials)
    threshold = float(cfg.mastered_completion_threshold)
    foot_error_threshold = float(
        cfg.mastered_foot_endpoint_error_threshold
    )
    clip_seconds = float(cfg.stratify_clip_seconds)
    if trials <= 0:
        raise ValueError("stratify_trials must be positive")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("mastered_completion_threshold must be in [0, 1]")
    if foot_error_threshold <= 0.0:
        raise ValueError(
            "mastered_foot_endpoint_error_threshold must be positive"
        )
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

    foot_body_names = list(cfg.stratify_foot_body_names)
    tracking_body_names = list(command.tracking_body_names)
    missing_foot_names = sorted(
        set(foot_body_names).difference(tracking_body_names)
    )
    if missing_foot_names:
        raise ValueError(
            "stratify_foot_body_names are absent from tracking bodies: "
            f"{missing_foot_names}"
        )
    if len(foot_body_names) != 2 or len(set(foot_body_names)) != 2:
        raise ValueError(
            "stratify_foot_body_names must contain two distinct feet"
        )
    foot_body_indices = [
        tracking_body_names.index(name) for name in foot_body_names
    ]
    assignments = torch.arange(num_clips).repeat_interleave(trials)
    successes = torch.zeros(num_clips, dtype=torch.long)
    attempts = torch.zeros_like(successes)
    foot_squared_error_sums = torch.zeros(num_clips, dtype=torch.float64)
    foot_error_samples = torch.zeros(num_clips, dtype=torch.long)
    metric_sums = {}
    termination_counts: dict[str, torch.Tensor] = {}
    rollout_policy = policy.get_rollout_policy("eval")
    num_envs = int(env.num_envs)
    from com_probe import ComProbe as HeightProbe
    probe = HeightProbe(env, command, foot_body_names, foot_body_indices, clips)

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
            torch.manual_seed(int(cfg.seed) + start)
            carry = env.reset()
            assert command.use_motion_upper_body and not command.pace_enabled
            assert command.dataset.num_motions == 45
            motion_joints = [command.dataset.joint_names.index(n) for n in command.tracking_joint_names]
            assert torch.equal(command.ref_joint_pos_future_, command.future_ref_motion.joint_pos[..., motion_joints])
            assert torch.equal(command.ref_joint_vel_future_, command.future_ref_motion.joint_vel[..., motion_joints])
            if start == 0:
                print("STAGE3_FULLBODY_REFERENCE_PASS: all 21 joint position/velocity references match motion data", flush=True)
                print("STAGE3_OBSERVATION_SHAPES:", {k: list(carry[k].shape) for k in ("policy", "command", "command_short")}, flush=True)
            finished = torch.zeros(num_envs, dtype=torch.bool, device=env.device)
            batch_success = torch.zeros_like(finished)
            batch_foot_squared_error_sum = torch.zeros(
                num_envs, dtype=torch.float64, device=env.device
            )
            batch_foot_error_samples = torch.zeros(
                num_envs, dtype=torch.long, device=env.device
            )
            batch_metrics = {}
            batch_termination_flags: dict[str, torch.Tensor] = {}
            max_steps = int((batch_ends - batch_starts).max().item()) + 2

            probe.begin(start, batch, valid_count, max_steps)
            for _ in range(max_steps):
                active = ~finished
                probe.sample(active)
                current_foot_error = command.body_pos_error_local[
                    :, foot_body_indices
                ].amax(dim=1)
                batch_foot_squared_error_sum += (
                    current_foot_error.double().square() * active
                )
                batch_foot_error_samples += active.long()
                root_idx = command.tracking_body_names.index(command.root_body_name)
                errors = {
                    "root_pos_rms_m": command.body_pos_error[:, root_idx],
                    "root_ori_rms_rad": command.body_ori_error[:, root_idx],
                    "lower_joint_rms_rad": command.joint_pos_error[:, command.lower_joint_indices_tracking].square().mean(-1).sqrt(),
                    "upper_joint_rms_rad": command.joint_pos_error[:, command.random_joint_indices_tracking].square().mean(-1).sqrt(),
                }
                ref_step = command.reward_current_step_index
                upper_pos_delta = (command.ref_hybrid_upper_body_pos_future_w[:, ref_step]
                                   - command.robot_hybrid_upper_body_pos_w)
                errors["upper_body_endpoint_rms_m"] = upper_pos_delta.square().sum(-1).mean(-1).sqrt()
                hands = [command.hybrid_upper_body_names.index(n) for n in ("left_elbow_roll_link", "right_elbow_roll_link")]
                head = command.hybrid_upper_body_names.index("neck_roll_link")
                errors["hand_endpoint_world_rms_m"] = upper_pos_delta[:, hands].square().sum(-1).mean(-1).sqrt()
                errors["head_ori_world_rms_rad"] = quat_angle_magnitude(quat_mul(
                    quat_conjugate(command.ref_hybrid_upper_body_quat_future_w[:, ref_step, head]),
                    command.robot_hybrid_upper_body_quat_w[:, head]))
                for name, error in errors.items():
                    if name not in batch_metrics:
                        batch_metrics[name] = torch.zeros(num_envs, dtype=torch.float64, device=env.device)
                    batch_metrics[name] += error.double().square() * active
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

            probe.end()
            valid_clip_ids = batch[:valid_count]
            valid_success = batch_success[:valid_count].cpu().long()
            successes.scatter_add_(0, valid_clip_ids, valid_success)
            attempts.scatter_add_(
                0, valid_clip_ids, torch.ones_like(valid_clip_ids)
            )
            foot_squared_error_sums.scatter_add_(
                0,
                valid_clip_ids,
                batch_foot_squared_error_sum[:valid_count].cpu(),
            )
            foot_error_samples.scatter_add_(
                0,
                valid_clip_ids,
                batch_foot_error_samples[:valid_count].cpu(),
            )
            for name, sums in batch_metrics.items():
                if name not in metric_sums:
                    metric_sums[name] = torch.zeros(num_clips, dtype=torch.float64)
                metric_sums[name].scatter_add_(0, valid_clip_ids, sums[:valid_count].cpu())
            for name, flags in batch_termination_flags.items():
                counts = termination_counts.setdefault(
                    name, torch.zeros(num_clips, dtype=torch.long)
                )
                counts.scatter_add_(
                    0, valid_clip_ids, flags[:valid_count].cpu().long()
                )
    command.clear_forced_motion_ids()

    completion = successes.float() / attempts.clamp_min(1).float()
    foot_endpoint_error = torch.sqrt(
        foot_squared_error_sums / foot_error_samples.clamp_min(1)
    )
    role_results = [
        classify_clip_role(
            float(rate),
            threshold,
            float(error),
            foot_error_threshold,
        )
        for rate, error in zip(
            completion.tolist(), foot_endpoint_error.tolist()
        )
    ]
    mastered = [
        clip.clip_id for clip, (role, _) in zip(clips, role_results)
        if role == "mastered"
    ]
    challenging = [
        clip.clip_id for clip, (role, _) in zip(clips, role_results)
        if role == "challenging"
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
            "foot_endpoint_error_rms": float(
                foot_endpoint_error[clip_id].item()
            ),
            "fullbody_metrics": {
                name: float((sums[clip_id] / foot_error_samples[clip_id].clamp_min(1)).sqrt())
                for name, sums in metric_sums.items()
            },
            "mastery_rejection_reasons": role_results[clip_id][1],
            "termination_counts": {
                name: int(counts[clip_id].item())
                for name, counts in sorted(termination_counts.items())
            },
            "role": role_results[clip_id][0],
        }
        for clip_id, clip in enumerate(clips)
    ]
    return {
        "format_version": ROLE_MAP_FORMAT_VERSION,
        "checkpoint_path": str(cfg.checkpoint_path),
        "trials": trials,
        "mastered_completion_threshold": threshold,
        "mastered_foot_endpoint_error_threshold": foot_error_threshold,
        "foot_endpoint_body_names": foot_body_names,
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
