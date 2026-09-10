from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import torch
from any4hdmi.dataset.full import FullMotionDataset

from mimic_lite.tasks.command import HybridRandomJointTracking
from mimic_lite.tasks.multi_dataset import WeightedMultiMotionDataset
from mimic_lite.tasks.mirrored_dataset import MirroredMotionDataset
from mimic_lite.tasks.pace_star_roles import (
    MotionClip,
    reason_balanced_clip_weights,
    validate_role_payload,
)


def _contains_consecutive_true(mask: torch.Tensor, min_steps: int) -> bool:
    """Whether a one-dimensional mask contains a sustained true run."""
    if mask.ndim != 1:
        raise ValueError("mask must be one-dimensional")
    if min_steps <= 0:
        raise ValueError("min_steps must be positive")
    if len(mask) < min_steps:
        return False
    return bool(mask.unfold(0, min_steps, 1).all(dim=1).any().item())


def _set_group_probability_mass(
    probabilities: torch.Tensor,
    group_mask: torch.Tensor,
    group_fraction: float,
) -> torch.Tensor:
    """Normalize probabilities while assigning an exact mass to one group."""
    if probabilities.ndim != 1 or group_mask.shape != probabilities.shape:
        raise ValueError("probabilities and group_mask must be matching vectors")
    if not 0.0 < group_fraction < 1.0:
        raise ValueError("group_fraction must be in (0, 1)")
    if not torch.any(group_mask) or not torch.any(~group_mask):
        raise ValueError("both probability groups must be non-empty")
    result = torch.empty_like(probabilities)
    result[group_mask] = (
        probabilities[group_mask]
        / probabilities[group_mask].sum().clamp_min(1e-12)
        * group_fraction
    )
    result[~group_mask] = (
        probabilities[~group_mask]
        / probabilities[~group_mask].sum().clamp_min(1e-12)
        * (1.0 - group_fraction)
    )
    return result


class ProgressiveL0Tracking(HybridRandomJointTracking, namespace="mimic_lite"):
    """L0 hybrid tracking with completion-derived PACE motion roles.

    With ``motion_role_path=None`` this command behaves like the unified L0
    task and additionally permits the stratification script to force motions.
    With a role map, acquisition environments draw challenging clips while
    consolidation environments draw mastered clips.
    """

    def __init__(
        self,
        env,
        motion_role_path: str | None = None,
        acquisition_fraction: float = 0.8,
        difficulty_bin_steps: int = 20,
        difficulty_ema_alpha: float = 0.05,
        difficulty_uniform_ratio: float = 0.1,
        flight_acquisition_fraction: float = 0.0,
        flight_min_consecutive_steps: int = 5,
        stage2_upper_position_scale: float | None = None,
        reference_mirror_augmentation: bool = False,
        **kwargs,
    ) -> None:
        super().__init__(env, **kwargs)
        self.reference_mirror_augmentation = bool(reference_mirror_augmentation)
        if self.reference_mirror_augmentation:
            if self.use_motion_upper_body:
                raise ValueError("Stage-II reference mirroring requires random upper-body targets")
            self.dataset = MirroredMotionDataset(
                self.dataset,
                num_envs=self.num_envs,
                joint_mapping=self.asset.cfg.joint_symmetry_mapping,
                body_mapping=self.asset.cfg.spatial_symmetry_mapping,
            )
        supports_forced_motion_state = isinstance(
            self.dataset, FullMotionDataset
        ) or (
            isinstance(self.dataset, (WeightedMultiMotionDataset, MirroredMotionDataset))
            and self.dataset.supports_forced_motion_state
        )
        if not supports_forced_motion_state:
            raise TypeError(
                "ProgressiveL0Tracking requires one or more full_motion=true datasets"
            )
        if motion_role_path is not None and self.num_envs < 2:
            raise ValueError("Stage II requires at least two parallel environments")
        if not 0.0 < acquisition_fraction < 1.0:
            raise ValueError("acquisition_fraction must be in (0, 1)")
        if difficulty_bin_steps <= 0:
            raise ValueError("difficulty_bin_steps must be positive")
        if not 0.0 < difficulty_ema_alpha <= 1.0:
            raise ValueError("difficulty_ema_alpha must be in (0, 1]")
        if not 0.0 < difficulty_uniform_ratio <= 1.0:
            raise ValueError("difficulty_uniform_ratio must be in (0, 1]")
        if not 0.0 <= flight_acquisition_fraction < 1.0:
            raise ValueError("flight_acquisition_fraction must be in [0, 1)")
        if flight_min_consecutive_steps <= 0:
            raise ValueError("flight_min_consecutive_steps must be positive")

        self.motion_role_path = motion_role_path
        self.acquisition_fraction = float(acquisition_fraction)
        self.difficulty_bin_steps = int(difficulty_bin_steps)
        self.difficulty_ema_alpha = float(difficulty_ema_alpha)
        self.difficulty_uniform_ratio = float(difficulty_uniform_ratio)
        self.flight_acquisition_fraction = float(flight_acquisition_fraction)
        self.flight_min_consecutive_steps = int(flight_min_consecutive_steps)
        self._forced_motion_ids: torch.Tensor | None = None
        self._forced_start_ts: torch.Tensor | None = None
        self._forced_end_ts: torch.Tensor | None = None
        self._active_clip_start = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device
        )
        self._active_clip_end = torch.zeros_like(self._active_clip_start)

        num_acquisition = int(round(self.num_envs * self.acquisition_fraction))
        if self.num_envs > 1:
            num_acquisition = min(self.num_envs - 1, max(1, num_acquisition))
        else:
            num_acquisition = 1
        self.pace_acquisition_env = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self.pace_acquisition_env[:num_acquisition] = True

        motion_lengths = self.dataset.lengths.long()
        bins_per_motion = torch.div(
            motion_lengths + self.difficulty_bin_steps - 1,
            self.difficulty_bin_steps,
            rounding_mode="floor",
        )
        self._motion_bin_offsets = torch.zeros(
            self.dataset.num_motions + 1,
            dtype=torch.long,
            device=self.device,
        )
        self._motion_bin_offsets[1:] = bins_per_motion.cumsum(0)
        num_bins = int(self._motion_bin_offsets[-1].item())
        self._difficulty_scores = torch.zeros(
            num_bins, dtype=torch.float32, device=self.device
        )

        all_motion_ids = torch.arange(
            self.dataset.num_motions, dtype=torch.long, device=self.device
        )
        whole_motion_clips = torch.stack(
            [
                all_motion_ids,
                torch.zeros_like(all_motion_ids),
                motion_lengths,
            ],
            dim=-1,
        )
        if motion_role_path is None:
            self._configure_role_clips(whole_motion_clips, whole_motion_clips)
        else:
            self._load_motion_roles(Path(motion_role_path))
            if stage2_upper_position_scale is None:
                raise ValueError(
                    "Stage II requires stage2_upper_position_scale from the "
                    "selected Stage-I checkpoint logs"
                )
            if not 0.0 < stage2_upper_position_scale <= 1.0:
                raise ValueError("stage2_upper_position_scale must be in (0, 1]")
            if abs(
                float(stage2_upper_position_scale) - self._role_position_scale
            ) > 1e-6:
                raise ValueError(
                    "stage2_upper_position_scale does not match the Stage-I "
                    "stratification role map"
                )
            self.position_scale = float(stage2_upper_position_scale)

        print(
            "[mimic_lite][progressive_l0]"
            f" role_map={motion_role_path or 'disabled'}"
            f" mastered={len(self.mastered_motion_ids)}"
            f" challenging={len(self.challenging_motion_ids)}"
            f" acquisition_envs={int(self.pace_acquisition_env.sum().item())}"
            f" consolidation_envs={int((~self.pace_acquisition_env).sum().item())}"
        )

    @property
    def pace_enabled(self) -> bool:
        return self.motion_role_path is not None

    def _load_motion_roles(self, path: Path) -> None:
        if not path.is_absolute():
            path = Path.cwd() / path
        with path.open() as file:
            payload = json.load(file)
        try:
            self._role_position_scale = float(
                payload["stage1_upper_position_scale"]
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                "Motion role map is missing stage1_upper_position_scale"
            ) from exc
        if not 0.0 < self._role_position_scale <= 1.0:
            raise ValueError(
                "Motion role map stage1_upper_position_scale must be in (0, 1]"
            )
        try:
            role_target_fps = int(payload["target_fps"])
            role_clip_steps = int(payload["clip_steps"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                "Motion role map is missing target_fps or clip_steps"
            ) from exc
        current_target_fps = int(round(1.0 / float(self.env.step_dt)))
        if role_target_fps != current_target_fps:
            raise ValueError(
                "Motion role map target_fps does not match the Stage-II task"
            )
        if role_clip_steps <= 0 or (
            role_clip_steps % self.difficulty_bin_steps != 0
        ):
            raise ValueError(
                "Motion role map clip_steps must align with difficulty_bin_steps"
            )
        clips = (
            self.dataset.validate_role_clips(payload)
            if isinstance(self.dataset, MirroredMotionDataset)
            else validate_role_payload(
                payload,
                self.dataset.motion_paths,
                self.dataset.lengths.detach().cpu().tolist(),
            )
        )
        mastered = self._clip_tensor(
            [clip for clip in clips if clip.role == "mastered"]
        )
        challenging = self._clip_tensor(
            [clip for clip in clips if clip.role == "challenging"]
        )
        self._configure_role_clips(
            mastered,
            challenging,
            reason_balanced_clip_weights(
                [clip for clip in clips if clip.role == "challenging"]
            ),
        )

    def _clip_tensor(self, clips: list[MotionClip]) -> torch.Tensor:
        return torch.tensor(
            [
                [clip.motion_id, clip.start_step, clip.end_step]
                for clip in clips
            ],
            dtype=torch.long,
            device=self.device,
        )

    def _configure_role_clips(
        self,
        mastered_clips: torch.Tensor,
        challenging_clips: torch.Tensor,
        challenging_clip_weights: Sequence[float] | None = None,
    ) -> None:
        self._mastered_clips = mastered_clips
        self._challenging_clips = challenging_clips
        self.mastered_motion_ids = torch.unique(mastered_clips[:, 0])
        self.challenging_motion_ids = torch.unique(challenging_clips[:, 0])

        bin_ids = []
        bin_starts = []
        bin_ends = []
        clip_starts = []
        clip_ends = []
        bin_base_weights = []
        bin_motion_ids = []
        if challenging_clip_weights is None:
            challenging_clip_weights = [1.0] * len(challenging_clips)
        if len(challenging_clip_weights) != len(challenging_clips):
            raise ValueError(
                "challenging clip weights must match challenging clips"
            )
        if any(weight <= 0.0 for weight in challenging_clip_weights):
            raise ValueError("challenging clip weights must be positive")
        for (motion_id, clip_start, clip_end), clip_weight in zip(
            challenging_clips.tolist(), challenging_clip_weights
        ):
            first_local_bin = clip_start // self.difficulty_bin_steps
            last_local_bin = (clip_end - 1) // self.difficulty_bin_steps
            clip_bin_count = last_local_bin - first_local_bin + 1
            for local_bin in range(first_local_bin, last_local_bin + 1):
                bin_ids.append(
                    int(self._motion_bin_offsets[motion_id].item()) + local_bin
                )
                bin_starts.append(
                    max(clip_start, local_bin * self.difficulty_bin_steps)
                )
                bin_ends.append(
                    min(clip_end, (local_bin + 1) * self.difficulty_bin_steps)
                )
                clip_starts.append(clip_start)
                clip_ends.append(clip_end)
                bin_base_weights.append(float(clip_weight) / clip_bin_count)
                bin_motion_ids.append(motion_id)
        if len(set(bin_ids)) != len(bin_ids):
            raise ValueError(
                "Challenging clip boundaries reuse a difficulty bin; choose a "
                "stratification clip length aligned with difficulty_bin_steps"
            )
        self._challenging_bin_ids = torch.tensor(
            bin_ids, dtype=torch.long, device=self.device
        )
        self._challenging_bin_starts = torch.tensor(
            bin_starts, dtype=torch.long, device=self.device
        )
        self._challenging_bin_ends = torch.tensor(
            bin_ends, dtype=torch.long, device=self.device
        )
        self._challenging_bin_clip_starts = torch.tensor(
            clip_starts, dtype=torch.long, device=self.device
        )
        self._challenging_bin_clip_ends = torch.tensor(
            clip_ends, dtype=torch.long, device=self.device
        )
        self._challenging_bin_base_weights = torch.tensor(
            bin_base_weights, dtype=torch.float32, device=self.device
        )
        self._challenging_bin_base_weights /= (
            self._challenging_bin_base_weights.sum().clamp_min(1e-12)
        )
        self._challenging_bin_is_flight = self._sustained_flight_bin_mask(
            torch.tensor(bin_motion_ids, dtype=torch.long, device=self.device),
            self._challenging_bin_starts,
            self._challenging_bin_ends,
        )
        if self.flight_acquisition_fraction > 0.0 and (
            not torch.any(self._challenging_bin_is_flight)
            or not torch.any(~self._challenging_bin_is_flight)
        ):
            raise ValueError(
                "flight-targeted sampling requires both sustained-flight and "
                "non-flight challenging bins"
            )

    def _sustained_flight_bin_mask(
        self,
        motion_ids: torch.Tensor,
        start_steps: torch.Tensor,
        end_steps: torch.Tensor,
    ) -> torch.Tensor:
        """Classify all bins with one vectorized pass over contact labels."""
        reference_contact = getattr(
            self.dataset, "reference_foot_contact", None
        )
        starts = getattr(self.dataset, "starts", None)
        if reference_contact is None or starts is None:
            if self.flight_acquisition_fraction > 0.0:
                raise RuntimeError(
                    "flight-targeted sampling requires reference contact labels"
                )
            return torch.zeros_like(start_steps, dtype=torch.bool)

        min_steps = self.flight_min_consecutive_steps
        # This is a one-time initialization pass.  Keep it on CPU so malformed
        # role boundaries produce an ordinary diagnostic instead of an
        # asynchronous CUDA device-side assertion.
        reference_contact_cpu = reference_contact.detach().cpu()
        starts_cpu = starts.detach().cpu()
        motion_ids_cpu = motion_ids.detach().cpu()
        start_steps_cpu = start_steps.detach().cpu()
        end_steps_cpu = end_steps.detach().cpu()
        two_foot_flight = ~reference_contact_cpu.bool().any(dim=1)
        if len(two_foot_flight) < min_steps:
            return torch.zeros_like(start_steps, dtype=torch.bool)
        sustained_start = two_foot_flight.unfold(0, min_steps, 1).all(dim=1)
        prefix = torch.cat(
            [
                torch.zeros(1, dtype=torch.long),
                sustained_start.long().cumsum(dim=0),
            ]
        )
        global_starts = starts_cpu[motion_ids_cpu] + start_steps_cpu
        last_valid_starts = (
            starts_cpu[motion_ids_cpu] + end_steps_cpu - min_steps
        )
        valid_length = last_valid_starts.ge(global_starts)
        global_ends = starts_cpu[motion_ids_cpu] + end_steps_cpu
        if (
            torch.any(global_starts < 0)
            or torch.any(global_ends > len(reference_contact_cpu))
            or torch.any(last_valid_starts + 1 >= len(prefix))
        ):
            raise ValueError(
                "flight-bin boundaries are outside packed reference contacts"
            )
        # A final remainder bin may be shorter than ``min_steps``.  Such a bin
        # has no valid window start, so clamp its otherwise out-of-range prefix
        # index and let ``valid_length`` classify it as non-flight.
        max_prefix_index = len(prefix) - 1
        safe_first = global_starts.clamp(0, max_prefix_index)
        safe_after_last = (last_valid_starts + 1).clamp(0, max_prefix_index)
        window_count = prefix[safe_after_last] - prefix[safe_first]
        return (valid_length & window_count.gt(0)).to(self.device)

    def force_motion_ids(self, motion_ids: Sequence[int] | torch.Tensor) -> None:
        forced = torch.as_tensor(
            motion_ids, dtype=torch.long, device=self.device
        ).reshape(-1)
        if len(forced) != self.num_envs:
            raise ValueError(
                f"Expected {self.num_envs} forced motion ids, got {len(forced)}"
            )
        if torch.any((forced < 0) | (forced >= self.dataset.num_motions)):
            raise ValueError("Forced motion ids are outside the dataset")
        self.force_motion_clips(
            forced,
            torch.zeros_like(forced),
            self.dataset.lengths[forced].long(),
        )

    def force_motion_clips(
        self,
        motion_ids: Sequence[int] | torch.Tensor,
        start_ts: Sequence[int] | torch.Tensor,
        end_ts: Sequence[int] | torch.Tensor,
    ) -> None:
        forced = torch.as_tensor(
            motion_ids, dtype=torch.long, device=self.device
        ).reshape(-1)
        starts = torch.as_tensor(
            start_ts, dtype=torch.long, device=self.device
        ).reshape(-1)
        ends = torch.as_tensor(
            end_ts, dtype=torch.long, device=self.device
        ).reshape(-1)
        if not (len(forced) == len(starts) == len(ends) == self.num_envs):
            raise ValueError(
                "Forced motion ids, starts, and ends must match num_envs"
            )
        if torch.any((forced < 0) | (forced >= self.dataset.num_motions)):
            raise ValueError("Forced motion ids are outside the dataset")
        lengths = self.dataset.lengths[forced].long()
        if torch.any((starts < 0) | (starts >= ends) | (ends > lengths)):
            raise ValueError("Forced clip ranges are outside their motions")
        self._forced_motion_ids = forced
        self._forced_start_ts = starts
        self._forced_end_ts = ends

    def clear_forced_motion_ids(self) -> None:
        self._forced_motion_ids = None
        self._forced_start_ts = None
        self._forced_end_ts = None

    def _difficulty_probabilities(self) -> torch.Tensor:
        scores = self._difficulty_scores[self._challenging_bin_ids]
        if not torch.any(scores > 0.0):
            probabilities = self._challenging_bin_base_weights
        else:
            difficulty = scores.clamp_min(0.0)
            difficulty /= difficulty.sum().clamp_min(1e-12)
            probabilities = (
                self.difficulty_uniform_ratio
                * self._challenging_bin_base_weights
                + (1.0 - self.difficulty_uniform_ratio) * difficulty
            )
        if self.flight_acquisition_fraction > 0.0:
            probabilities = _set_group_probability_mass(
                probabilities,
                self._challenging_bin_is_flight,
                self.flight_acquisition_fraction,
            )
        return probabilities

    def _motion_bin_ids(
        self, motion_ids: torch.Tensor, motion_t: torch.Tensor
    ) -> torch.Tensor:
        local_bin = torch.div(
            motion_t,
            self.difficulty_bin_steps,
            rounding_mode="floor",
        )
        max_local_bin = (
            self._motion_bin_offsets[motion_ids + 1]
            - self._motion_bin_offsets[motion_ids]
            - 1
        )
        return self._motion_bin_offsets[motion_ids] + torch.minimum(
            local_bin, max_local_bin
        )

    def _update_difficulty(
        self,
        env_ids: torch.Tensor,
        terminated: torch.Tensor | None,
        truncated: torch.Tensor | None,
    ) -> None:
        if not self.pace_enabled or (terminated is None and truncated is None):
            return
        terminated_mask = (
            torch.zeros(len(env_ids), dtype=torch.bool, device=self.device)
            if terminated is None
            else terminated.to(self.device).bool().reshape(-1)
        )
        truncated_mask = (
            torch.zeros_like(terminated_mask)
            if truncated is None
            else truncated.to(self.device).bool().reshape(-1)
        )
        episode_end = terminated_mask | truncated_mask
        # Some tracking failures are configured as timeouts in the base task.
        # A reset before consuming the clip is therefore a failure regardless
        # of whether TorchRL labels it terminated or truncated.
        failure = episode_end & (
            self.t[env_ids] < self.motion_len[env_ids]
        )
        valid = episode_end & self.pace_acquisition_env[env_ids]
        terminal_t = torch.minimum(
            self.t[env_ids], self.motion_len[env_ids] - 1
        ).clamp_min_(0)
        bin_ids = self._motion_bin_ids(
            self.motion_ids[env_ids][valid], terminal_t[valid]
        )
        outcomes = failure[valid].float()
        if not len(bin_ids):
            return
        unique_bins, inverse = torch.unique(bin_ids, return_inverse=True)
        sums = torch.zeros(
            len(unique_bins), dtype=torch.float32, device=self.device
        )
        counts = torch.zeros_like(sums)
        sums.scatter_add_(0, inverse, outcomes)
        counts.scatter_add_(0, inverse, torch.ones_like(outcomes))
        observed = sums / counts.clamp_min_(1.0)
        old = self._difficulty_scores[unique_bins]
        self._difficulty_scores[unique_bins] = (
            (1.0 - self.difficulty_ema_alpha) * old
            + self.difficulty_ema_alpha * observed
        )

    def _set_dataset_state(
        self,
        env_ids: torch.Tensor,
        motion_ids: torch.Tensor,
        start_t: torch.Tensor,
        clip_start: torch.Tensor | None = None,
        clip_end: torch.Tensor | None = None,
    ) -> None:
        full_motion_lengths = self.dataset.lengths[motion_ids].long()
        if clip_start is None:
            clip_start = torch.zeros_like(start_t)
        if clip_end is None:
            clip_end = full_motion_lengths
        if torch.any(
            (clip_start < 0)
            | (clip_start > start_t)
            | (start_t >= clip_end)
            | (clip_end > full_motion_lengths)
        ):
            raise ValueError("Motion state is outside the selected clip")
        self.motion_ids[env_ids] = motion_ids
        self.motion_len[env_ids] = clip_end
        self.t[env_ids] = start_t
        self.success_horizon[env_ids] = (clip_end - start_t).clamp_min_(1)
        self._active_clip_start[env_ids] = clip_start
        self._active_clip_end[env_ids] = clip_end
        if isinstance(self.dataset, FullMotionDataset):
            self.dataset._env_motion_id.index_copy_(0, env_ids, motion_ids)
            self.dataset._env_motion_len.index_copy_(
                0, env_ids, full_motion_lengths
            )
        else:
            assert isinstance(self.dataset, (WeightedMultiMotionDataset, MirroredMotionDataset))
            self.dataset.set_motion_state(
                env_ids, motion_ids, full_motion_lengths
            )

    def _sample_motions(
        self,
        env_ids: torch.Tensor,
        *,
        terminated: torch.Tensor | None = None,
        truncated: torch.Tensor | None = None,
    ) -> None:
        self._update_difficulty(env_ids, terminated, truncated)
        if self._forced_motion_ids is not None:
            assert self._forced_start_ts is not None
            assert self._forced_end_ts is not None
            motion_ids = self._forced_motion_ids[env_ids]
            self._set_dataset_state(
                env_ids,
                motion_ids,
                self._forced_start_ts[env_ids],
                self._forced_start_ts[env_ids],
                self._forced_end_ts[env_ids],
            )
            self.first_sample_motion = False
            return
        if not self.pace_enabled:
            super()._sample_motions(
                env_ids, terminated=terminated, truncated=truncated
            )
            return

        terminated_mask = (
            torch.zeros(len(env_ids), dtype=torch.bool, device=self.device)
            if terminated is None
            else terminated.to(self.device).bool().reshape(-1)
        )
        rewind_mask = (
            torch.rand(len(env_ids), device=self.device) < self.rewind_prob
        ) & terminated_mask
        rewind_mask &= self.t[env_ids] < self.motion_len[env_ids] - 50
        if self.first_sample_motion:
            rewind_mask.zero_()

        motion_ids = self.motion_ids[env_ids].clone()
        start_t = torch.empty_like(motion_ids)
        clip_starts = self._active_clip_start[env_ids].clone()
        clip_ends = self._active_clip_end[env_ids].clone()
        if torch.any(rewind_mask):
            rewind_steps = torch.randint(
                *self.rewind_steps_range,
                (int(rewind_mask.sum().item()),),
                device=self.device,
            )
            start_t[rewind_mask] = (
                self.t[env_ids][rewind_mask] - rewind_steps
            )
            start_t[rewind_mask] = torch.maximum(
                start_t[rewind_mask], clip_starts[rewind_mask]
            )

        fresh_mask = ~rewind_mask
        fresh_env_ids = env_ids[fresh_mask]
        if len(fresh_env_ids):
            acquisition = self.pace_acquisition_env[fresh_env_ids]
            fresh_positions = torch.nonzero(fresh_mask, as_tuple=False).flatten()
            acquisition_positions = fresh_positions[acquisition]
            if len(acquisition_positions):
                probabilities = self._difficulty_probabilities()
                selected = torch.multinomial(
                    probabilities, len(acquisition_positions), replacement=True
                )
                bin_ids = self._challenging_bin_ids[selected]
                selected_motion_ids = torch.searchsorted(
                    self._motion_bin_offsets[1:], bin_ids, right=True
                )
                selected_starts = self._challenging_bin_starts[selected]
                selected_ends = self._challenging_bin_ends[selected]
                random_fraction = torch.rand(
                    len(acquisition_positions), device=self.device
                )
                selected_t = selected_starts + (
                    random_fraction * (selected_ends - selected_starts).float()
                ).long()
                motion_ids[acquisition_positions] = selected_motion_ids
                start_t[acquisition_positions] = selected_t
                clip_starts[acquisition_positions] = (
                    self._challenging_bin_clip_starts[selected]
                )
                clip_ends[acquisition_positions] = (
                    self._challenging_bin_clip_ends[selected]
                )

            consolidation_positions = fresh_positions[~acquisition]
            if len(consolidation_positions):
                selected = torch.randint(
                    len(self._mastered_clips),
                    (len(consolidation_positions),),
                    device=self.device,
                )
                selected_clips = self._mastered_clips[selected]
                selected_motion_ids = selected_clips[:, 0]
                random_fraction = torch.rand(
                    len(consolidation_positions), device=self.device
                )
                selected_t = selected_clips[:, 1] + (
                    random_fraction
                    * (selected_clips[:, 2] - selected_clips[:, 1]).float()
                ).long()
                motion_ids[consolidation_positions] = selected_motion_ids
                start_t[consolidation_positions] = selected_t
                clip_starts[consolidation_positions] = selected_clips[:, 1]
                clip_ends[consolidation_positions] = selected_clips[:, 2]

        self._set_dataset_state(
            env_ids, motion_ids, start_t, clip_starts, clip_ends
        )
        self.first_sample_motion = False

    def pace_star_metadata(self) -> torch.Tensor:
        role = (
            self.pace_acquisition_env.float()
            if self.pace_enabled
            else torch.ones(self.num_envs, device=self.device)
        )
        difficulty = torch.ones_like(role)
        bin_ids = self._motion_bin_ids(self.motion_ids, self.t)
        if self.pace_enabled:
            probabilities = self._difficulty_probabilities()
            probability_by_bin = torch.zeros_like(self._difficulty_scores)
            probability_by_bin[self._challenging_bin_ids] = probabilities
            acquisition_ids = torch.nonzero(
                self.pace_acquisition_env, as_tuple=False
            ).flatten()
            difficulty[acquisition_ids] = (
                len(self._challenging_bin_ids)
                * probability_by_bin[bin_ids[acquisition_ids]]
            )
        return torch.stack([role, difficulty, bin_ids.float()], dim=-1)
