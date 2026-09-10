"""A doubled motion index: original references followed by mirrored references.

Mirror IDs are stable dataset entries, not episode-time random transforms. Large
pose tensors share source storage; a mirror entry is materialized on lookup.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Mapping

import torch
from any4hdmi import BaseDataset, MotionSample
from any4hdmi.dataset.full import FullMotionDataset

from mimic_lite.tasks.multi_dataset import WeightedMultiMotionDataset
from mimic_lite.tasks.pace_star_roles import make_clip_id, validate_role_payload


class MirroredMotionDataset(BaseDataset):
    dataset_kind = "original_plus_mirrored"
    supports_forced_motion_state = True

    def __init__(
        self,
        source: BaseDataset,
        *,
        num_envs: int,
        joint_mapping: Mapping[str, tuple[int, str]],
        body_mapping: Mapping[str, str],
    ):
        if not (isinstance(source, FullMotionDataset) or (
            isinstance(source, WeightedMultiMotionDataset)
            and source.supports_forced_motion_state
        )):
            raise TypeError("Reference mirroring requires full_motion=true datasets")
        self.source = source
        self.original_num_motions = source.num_motions
        self.body_names = list(source.body_names)
        self.joint_names = list(source.joint_names)
        self.device = source.device
        self.motion_paths = list(source.motion_paths) + [
            Path(str(path) + "::mirror_xz") for path in source.motion_paths
        ]
        if len(set(map(str, self.motion_paths))) != len(self.motion_paths):
            raise ValueError("Original/mirrored motion paths must be unique")
        self.starts = torch.cat((source.starts, source.starts + source.num_steps))
        self.ends = torch.cat((source.ends, source.ends + source.num_steps))
        self.lengths = torch.cat((source.lengths, source.lengths))
        if self.original_num_motions == 0 or torch.any(self.lengths <= 0):
            raise ValueError("Mirrored dataset requires non-empty motions")
        joint_indices, signs, body_indices = [], [], []
        for name in self.joint_names:
            if name not in joint_mapping:
                raise ValueError(f"Missing joint mirror mapping: {name}")
            sign, partner = joint_mapping[name]
            if (sign not in (-1, 1) or partner not in self.joint_names
                    or joint_mapping.get(partner) != (sign, name)):
                raise ValueError(f"Invalid reciprocal joint mirror mapping: {name}")
            joint_indices.append(self.joint_names.index(partner))
            signs.append(sign)
        for name in self.body_names:
            partner = body_mapping.get(name)
            if partner not in self.body_names or body_mapping.get(partner) != name:
                raise ValueError(f"Invalid reciprocal body mirror mapping: {name}")
            body_indices.append(self.body_names.index(partner))
        self._joint_indices = torch.tensor(joint_indices, device=self.device)
        self._joint_signs = torch.tensor(signs, device=self.device)
        self._body_indices = torch.tensor(body_indices, device=self.device)
        self._env_motion_id = torch.full((num_envs,), -1, dtype=torch.long, device=self.device)
        # Preserve source-family weights and within-family frame-weighted sampling.
        if isinstance(source, WeightedMultiMotionDataset):
            weights = torch.cat([
                child.lengths.float() / child.lengths.sum() * probability
                for child, probability in zip(source.datasets, source._dataset_probs)
            ])
        else:
            weights = source.lengths.float() / source.lengths.sum()
        self._motion_probs = torch.cat((weights, weights)) / 2
        contacts = getattr(source, "reference_foot_contact", None)
        self.reference_foot_contact = (
            None if contacts is None else torch.cat((contacts, contacts.flip(-1)))
        )
        print(
            "[mimic_lite][reference_mirror]"
            f" original_motions={self.original_num_motions}"
            f" mirrored_motions={self.original_num_motions} total_motions={self.num_motions}"
            f" original_frames={source.num_steps} total_frames={self.num_steps}"
            " stable_ids=true plane=world_xz"
        )

    @property
    def num_steps(self):
        return self.source.num_steps * 2

    def to(self, device):
        self.source.to(device)
        self.device = self.source.device
        for name in ("starts", "ends", "lengths", "_joint_indices", "_joint_signs",
                     "_body_indices", "_env_motion_id", "_motion_probs", "reference_foot_contact"):
            value = getattr(self, name)
            if value is not None:
                setattr(self, name, value.to(self.device))
        return self

    def get_slice(self, motion_ids, starts, steps):
        motion_ids = motion_ids.to(device=self.device, dtype=torch.long)
        source_ids = motion_ids.remainder(self.original_num_motions)
        mirrored = motion_ids >= self.original_num_motions
        # Clone to ensure neither augmentation nor reset noise mutates source data.
        result = self.source.get_slice(source_ids, starts, steps).clone()
        for field in ("joint_pos", "joint_vel"):
            value = getattr(result, field)
            transformed = value.index_select(-1, self._joint_indices) * self._joint_signs
            setattr(result, field, torch.where(mirrored[:, None, None], transformed, value))
        for field, signs in (
            ("body_pos_w", (1, -1, 1)),
            ("body_lin_vel_w", (1, -1, 1)),
            ("body_quat_w", (1, -1, 1, -1)),
            ("body_ang_vel_w", (-1, 1, -1)),
        ):
            value = getattr(result, field)
            transformed = value.index_select(-2, self._body_indices) * value.new_tensor(signs)
            setattr(result, field, torch.where(mirrored[:, None, None, None], transformed, value))
        result.motion_id = motion_ids[:, None].expand_as(result.motion_id).clone()
        return result

    def get_reference_foot_contact_slice(self, motion_ids, starts, steps):
        if self.reference_foot_contact is None:
            return None
        motion_ids = motion_ids.to(device=self.device, dtype=torch.long)
        idx = (self.starts[motion_ids] + starts.to(self.device))[:, None] + steps.to(self.device)[None]
        idx = idx.clamp(min=self.starts[motion_ids, None], max=self.ends[motion_ids, None] - 1)
        return self.reference_foot_contact[idx]

    def set_motion_state(self, env_ids, motion_ids, motion_lengths):
        self._env_motion_id[env_ids] = motion_ids

    def sample_motion(self, env_ids, *, terminated_t, rewind_mask, rewind_steps):
        env_ids = env_ids.to(device=self.device, dtype=torch.long)
        if not env_ids.numel():
            return MotionSample(env_ids, env_ids, env_ids)
        motion_ids = torch.multinomial(self._motion_probs, len(env_ids), replacement=True)
        starts = (torch.rand(len(env_ids), device=self.device) * self.lengths[motion_ids]).long()
        previous = self._env_motion_id[env_ids]
        rewind = rewind_mask.to(self.device).bool() & (previous >= 0)
        motion_ids = torch.where(rewind, previous, motion_ids)
        starts = torch.where(rewind, (terminated_t.to(self.device) - rewind_steps.to(self.device)).clamp_min(0), starts)
        self._env_motion_id[env_ids] = motion_ids
        return MotionSample(motion_ids, self.lengths[motion_ids], starts)

    def validate_role_clips(self, payload):
        """Accept a measured 2N map, or explicitly inherit original clip roles.

        Inherited roles are initialization labels, not a measurement of mirrored
        mastery. PACE allocates separate difficulty bins for each mirror ID.
        """
        paths = {str(clip.get("motion_path", "")) for clip in payload.get("clips", [])}
        if paths & set(map(str, self.motion_paths[self.original_num_motions:])):
            return validate_role_payload(payload, self.motion_paths, self.lengths.cpu().tolist())
        original = validate_role_payload(payload, self.source.motion_paths, self.source.lengths.cpu().tolist())
        mirrored = []
        for clip in original:
            motion_id = clip.motion_id + self.original_num_motions
            path = str(self.motion_paths[motion_id])
            mirrored.append(replace(clip, motion_id=motion_id, motion_path=path,
                                    clip_id=make_clip_id(path, clip.start_step, clip.end_step)))
        print(f"[mimic_lite][reference_mirror] role_clips={len(original)}->{2*len(original)} mirrored_roles=inherited_not_measured")
        return original + mirrored
