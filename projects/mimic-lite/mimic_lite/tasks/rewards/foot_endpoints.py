"""L0 foot capsule endpoints in the ankle-roll body frame.

The L0 V2 asset has no toe body.  Four foot capsules live on
``*_ankle_roll_link``:

    toe  x in [0.040, 0.060], z = -0.026
    heel x in [-0.075, -0.055], z = -0.026

``swing_foot_height_exp`` used to gate on the ankle-roll body origin, which
stays several centimetres above the ground even when the toe capsules are
planted.  These helpers evaluate the lowest sole point instead.
"""

from __future__ import annotations

import torch

from active_adaptation.utils.math import quat_rotate

# Midpoints of the four L0 V2 foot capsules, ankle-roll body frame.
L0_FOOT_SOLE_OFFSETS = (
    (0.050, 0.030, -0.026),
    (0.050, -0.030, -0.026),
    (-0.065, 0.030, -0.026),
    (-0.065, -0.030, -0.026),
)

# Convex hull of the four horizontal capsule centerlines. The capsule radius is
# intentionally omitted: at the lowest contact height its circular cross
# section collapses to the centerline in XY.
L0_FOOT_SUPPORT_POLYGON_OFFSETS = (
    (0.060, 0.030, -0.026),
    (0.060, -0.030, -0.026),
    (-0.075, -0.030, -0.026),
    (-0.075, 0.030, -0.026),
)


def l0_foot_sole_offsets(device: torch.device | str, dtype: torch.dtype) -> torch.Tensor:
    return torch.tensor(L0_FOOT_SOLE_OFFSETS, device=device, dtype=dtype)


def l0_foot_support_polygon_offsets(
    device: torch.device | str,
    dtype: torch.dtype,
) -> torch.Tensor:
    return torch.tensor(
        L0_FOOT_SUPPORT_POLYGON_OFFSETS,
        device=device,
        dtype=dtype,
    )


def foot_sole_points_w(
    body_pos_w: torch.Tensor,
    body_quat_w: torch.Tensor,
    offsets: torch.Tensor,
) -> torch.Tensor:
    """Return world-frame sole points. Shapes: [N, B, 3], [N, B, 4], [P, 3] -> [N, B, P, 3]."""
    rotated = quat_rotate(body_quat_w.unsqueeze(-2), offsets.view(1, 1, -1, 3))
    return body_pos_w.unsqueeze(-2) + rotated


def foot_sole_height_w(body_pos_w: torch.Tensor, body_quat_w: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
    """Lowest sole point height. Shape [N, B]."""
    return foot_sole_points_w(body_pos_w, body_quat_w, offsets)[..., 2].min(dim=-1).values


def point_to_convex_polygon_distance_2d(
    point_xy: torch.Tensor,
    polygon_xy: torch.Tensor,
    eps: float = 1.0e-9,
) -> torch.Tensor:
    """Distance from a point to a batched convex polygon, zero when inside.

    ``point_xy`` has shape ``[..., 2]`` and ``polygon_xy`` has shape
    ``[..., P, 2]``. Polygon vertices may be clockwise or counter-clockwise.
    """
    if point_xy.shape[-1] != 2 or polygon_xy.shape[-1] != 2:
        raise ValueError("point and polygon coordinates must be two-dimensional")
    if polygon_xy.shape[-2] < 3:
        raise ValueError("a polygon requires at least three vertices")

    edge_start = polygon_xy
    edge_end = torch.roll(polygon_xy, shifts=-1, dims=-2)
    edge = edge_end - edge_start
    relative = point_xy.unsqueeze(-2) - edge_start

    cross = edge[..., 0] * relative[..., 1] - edge[..., 1] * relative[..., 0]
    inside = (cross >= -eps).all(dim=-1) | (cross <= eps).all(dim=-1)

    edge_len_sq = edge.square().sum(dim=-1).clamp_min(eps)
    segment_fraction = (relative * edge).sum(dim=-1) / edge_len_sq
    segment_fraction = segment_fraction.clamp(0.0, 1.0)
    projection = edge_start + segment_fraction.unsqueeze(-1) * edge
    boundary_distance = (
        point_xy.unsqueeze(-2) - projection
    ).norm(dim=-1).amin(dim=-1)
    return torch.where(inside, torch.zeros_like(boundary_distance), boundary_distance)


def reference_foot_contact_mask(
    ref_foot_height: torch.Tensor,
    ref_foot_lin_vel_w: torch.Tensor,
    height_threshold: float,
    speed_threshold: float,
) -> torch.Tensor:
    """Infer reference contacts from a low, nearly stationary foot."""
    ref_planar_speed = ref_foot_lin_vel_w[..., :2].norm(dim=-1)
    return (ref_foot_height <= height_threshold) & (ref_planar_speed <= speed_threshold)
