"""Lower-body policy symmetry loss helpers.

L_sym = mean ||π(s)_J - Ma(π(Ms(s)))_J||^2 on configured joint indices J.
"""
from __future__ import annotations

import re
from typing import Mapping, Sequence

import torch

from active_adaptation.utils.symmetry import SymmetryTransform


SAGITTAL_6D_ROW_SIGNS = (1.0, -1.0, 1.0, -1.0, 1.0, -1.0)


def sagittal_6d_row_body_transform(body_names, spatial_mapping) -> SymmetryTransform:
    """Permute bodies then apply 6D row signs for each body block."""
    perm = []
    signs = []
    block_signs = list(SAGITTAL_6D_ROW_SIGNS)
    for name in body_names:
        partner = spatial_mapping[name]
        partner_index = body_names.index(partner)
        perm.extend(range(partner_index * 6, partner_index * 6 + 6))
        signs.extend(block_signs)
    if not perm:
        raise ValueError("body_names must be non-empty")
    return SymmetryTransform(perm, signs)


def sagittal_6d_row_transform(num_steps: int = 1) -> SymmetryTransform:
    """Mirror the first two rows of a 3x3 rotation, flattened as (2, 3)."""
    if num_steps <= 0:
        raise ValueError("num_steps must be positive")
    return SymmetryTransform(
        torch.arange(6),
        torch.tensor(SAGITTAL_6D_ROW_SIGNS),
    ).repeat(num_steps)


def select_joint_indices(
    joint_names: Sequence[str],
    patterns: Sequence[str],
) -> list[int]:
    """Resolve regex/exact joint patterns against an action joint order."""
    if not patterns:
        raise ValueError("sym_loss_joint_names must contain at least one pattern")
    indices: list[int] = []
    seen: set[int] = set()
    for pattern in patterns:
        regex = re.compile(f"^{pattern}$")
        matched = [i for i, name in enumerate(joint_names) if regex.match(name)]
        if not matched:
            raise ValueError(
                f"sym_loss_joint_names pattern {pattern!r} matched no action joints "
                f"in {list(joint_names)}"
            )
        for index in matched:
            if index not in seen:
                seen.add(index)
                indices.append(index)
    return indices


def lower_body_symmetry_loss(
    loc: torch.Tensor,
    loc_mirrored: torch.Tensor,
    act_transform: SymmetryTransform,
    joint_indices: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Mean squared error between loc_J and Ma(loc_mirrored)_J."""
    unmirrored = act_transform(loc_mirrored)
    error = (loc[..., joint_indices] - unmirrored[..., joint_indices]).square()
    if mask is None:
        return error.mean()
    mask = mask.reshape(-1).bool()
    if not torch.any(mask):
        return loc.sum() * 0.0
    return error[mask].mean()


def observation_group_transforms(
    observation_funcs: Mapping,
    keys: Sequence[str],
    device,
) -> dict[str, SymmetryTransform]:
    """Build Ms for named observation groups used by the actor."""
    transforms = {}
    for key in keys:
        if key not in observation_funcs:
            raise KeyError(f"Actor symmetry requires observation group {key!r}")
        transform = observation_funcs[key].symmetry_transform()
        if transform is None:
            raise ValueError(f"Observation group {key!r} has no symmetry_transform")
        transforms[key] = transform.to(device)
    return transforms
