from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import torch
from any4hdmi.dataset.full import FullMotionDataset

from mimic_lite.tasks.command import HybridRandomJointTracking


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
        stage2_full_upper_curriculum: bool = True,
        **kwargs,
    ) -> None:
        super().__init__(env, **kwargs)
        if not isinstance(self.dataset, FullMotionDataset):
            raise TypeError(
                "ProgressiveL0Tracking requires one full_motion=true dataset"
            )
        if motion_role_path is not None and self.num_envs < 2:
            raise ValueError("Stage II requires at least two parallel environments")
        if not 0.0 < acquisition_fraction < 1.0:
            raise ValueError("acquisition_fraction must be in (0, 1)")
        if difficulty_bin_steps <= 0:
            raise ValueError("difficulty_bin_steps must be positive")
        if not 0.0 < difficulty_ema_alpha <= 1.0:
            raise ValueError("difficulty_ema_alpha must be in (0, 1]")
        if difficulty_uniform_ratio <= 0.0:
            raise ValueError("difficulty_uniform_ratio must be positive")

        self.motion_role_path = motion_role_path
        self.acquisition_fraction = float(acquisition_fraction)
        self.difficulty_bin_steps = int(difficulty_bin_steps)
        self.difficulty_ema_alpha = float(difficulty_ema_alpha)
        self.difficulty_uniform_ratio = float(difficulty_uniform_ratio)
        self.stage2_full_upper_curriculum = bool(stage2_full_upper_curriculum)
        self._forced_motion_ids: torch.Tensor | None = None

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

        self.mastered_motion_ids = torch.arange(
            self.dataset.num_motions, dtype=torch.long, device=self.device
        )
        self.challenging_motion_ids = self.mastered_motion_ids
        self._challenging_bin_ids = torch.arange(
            num_bins, dtype=torch.long, device=self.device
        )
        if motion_role_path is not None:
            self._load_motion_roles(Path(motion_role_path))
            if self.stage2_full_upper_curriculum:
                # A new Stage-II process cannot restore the command-side
                # curriculum from the policy checkpoint. Keep the mature
                # Stage-I upper-body distribution instead of restarting V0.
                self.position_scale = 1.0
                self.speed_level = len(self.speed_levels) - 1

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
        mastered_names = set(payload.get("mastered", []))
        challenging_names = set(payload.get("challenging", []))
        if not mastered_names or not challenging_names:
            raise ValueError(
                "Motion role map must contain non-empty mastered and challenging lists"
            )
        overlap = mastered_names & challenging_names
        if overlap:
            raise ValueError(
                "Motion role map contains overlapping clips: "
                f"{sorted(overlap)[:5]}"
            )

        dataset_names = [Path(path).name for path in self.dataset.motion_paths]
        name_to_id = {name: index for index, name in enumerate(dataset_names)}
        if len(name_to_id) != len(dataset_names):
            raise ValueError("Dataset contains duplicate motion basenames")
        unknown = (mastered_names | challenging_names) - set(name_to_id)
        missing = set(name_to_id) - (mastered_names | challenging_names)
        if unknown or missing:
            raise ValueError(
                "Motion role map does not match the loaded dataset: "
                f"unknown={sorted(unknown)[:5]}, missing={sorted(missing)[:5]}"
            )
        self.mastered_motion_ids = torch.tensor(
            [
                motion_id
                for motion_id, name in enumerate(dataset_names)
                if name in mastered_names
            ],
            dtype=torch.long,
            device=self.device,
        )
        self.challenging_motion_ids = torch.tensor(
            [
                motion_id
                for motion_id, name in enumerate(dataset_names)
                if name in challenging_names
            ],
            dtype=torch.long,
            device=self.device,
        )
        challenging_bins = [
            torch.arange(
                self._motion_bin_offsets[motion_id],
                self._motion_bin_offsets[motion_id + 1],
                device=self.device,
            )
            for motion_id in self.challenging_motion_ids.tolist()
        ]
        self._challenging_bin_ids = torch.cat(challenging_bins)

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
        self._forced_motion_ids = forced

    def clear_forced_motion_ids(self) -> None:
        self._forced_motion_ids = None

    def _difficulty_probabilities(self) -> torch.Tensor:
        scores = self._difficulty_scores[self._challenging_bin_ids]
        if not torch.any(scores > 0.0):
            return torch.full_like(scores, 1.0 / len(scores))
        normalized = scores / scores.max().clamp_min(1e-6)
        weights = normalized + self.difficulty_uniform_ratio / len(scores)
        return weights / weights.sum()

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
        if not torch.any(valid):
            return
        bin_ids = self._motion_bin_ids(
            self.motion_ids[env_ids][valid], self.t[env_ids][valid]
        )
        outcomes = failure[valid].float()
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
    ) -> None:
        motion_lengths = self.dataset.lengths[motion_ids].long()
        self.motion_ids[env_ids] = motion_ids
        self.motion_len[env_ids] = motion_lengths
        self.t[env_ids] = start_t
        self.dataset._env_motion_id.index_copy_(0, env_ids, motion_ids)
        self.dataset._env_motion_len.index_copy_(0, env_ids, motion_lengths)

    def _sample_motions(
        self,
        env_ids: torch.Tensor,
        *,
        terminated: torch.Tensor | None = None,
        truncated: torch.Tensor | None = None,
    ) -> None:
        self._update_difficulty(env_ids, terminated, truncated)
        if self._forced_motion_ids is not None:
            motion_ids = self._forced_motion_ids[env_ids]
            self._set_dataset_state(
                env_ids, motion_ids, torch.zeros_like(motion_ids)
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
        if torch.any(rewind_mask):
            rewind_steps = torch.randint(
                *self.rewind_steps_range,
                (int(rewind_mask.sum().item()),),
                device=self.device,
            )
            start_t[rewind_mask] = (
                self.t[env_ids][rewind_mask] - rewind_steps
            ).clamp_min_(0)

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
                local_bin = bin_ids - self._motion_bin_offsets[selected_motion_ids]
                offsets = torch.randint(
                    self.difficulty_bin_steps,
                    (len(acquisition_positions),),
                    device=self.device,
                )
                selected_t = local_bin * self.difficulty_bin_steps + offsets
                selected_t = torch.minimum(
                    selected_t,
                    self.dataset.lengths[selected_motion_ids].long() - 1,
                )
                motion_ids[acquisition_positions] = selected_motion_ids
                start_t[acquisition_positions] = selected_t

            consolidation_positions = fresh_positions[~acquisition]
            if len(consolidation_positions):
                selected = torch.randint(
                    len(self.mastered_motion_ids),
                    (len(consolidation_positions),),
                    device=self.device,
                )
                selected_motion_ids = self.mastered_motion_ids[selected]
                random_fraction = torch.rand(
                    len(consolidation_positions), device=self.device
                )
                selected_t = (
                    random_fraction
                    * self.dataset.lengths[selected_motion_ids].float()
                ).long()
                motion_ids[consolidation_positions] = selected_motion_ids
                start_t[consolidation_positions] = selected_t

        self._set_dataset_state(env_ids, motion_ids, start_t)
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
