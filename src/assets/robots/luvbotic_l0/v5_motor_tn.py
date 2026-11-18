"""Torch interpolation of digitized V5 torque-speed curves.

A repeated final speed with a zero final torque represents the vertical drop
specified by the user. Torque is zero at and beyond that cutoff. Low-speed
horizontal extensions are explicit points in l0_constants.MOTOR_TN_TABLES.
"""
import torch


def validate_tn_curve(speed, torque):
    if len(speed) != len(torque) or len(speed) < 2:
        raise ValueError('TN curve requires at least two paired points')
    import math
    if any(not math.isfinite(v) or v < 0 for v in (*speed, *torque)):
        raise ValueError('TN points must be finite and nonnegative')
    if speed[0] != 0 or torque[-1] != 0:
        raise ValueError('TN curve must start at zero speed and end at zero torque')
    for i, (a, b) in enumerate(zip(speed, speed[1:])):
        terminal_drop = i == len(speed)-2 and a == b and torque[-1] == 0
        if b <= a and not terminal_drop:
            raise ValueError('Only the terminal vertical drop may repeat a speed')


def interpolate_tn_limit(speed, speed_breakpoints, torque_breakpoints):
    """Piecewise-linear torque magnitude; supports a terminal vertical drop.

    Tensor operations only: suitable for the existing CUDA graph capture.
    The caller applies the independent effort limit and randomization factors.
    """
    speed = speed.abs()
    segment = torch.searchsorted(speed_breakpoints, speed.contiguous(), right=True)-1
    segment = segment.clamp(0, speed_breakpoints.numel()-2)
    left, right = speed_breakpoints[segment], speed_breakpoints[segment+1]
    fraction = ((speed-left)/(right-left).clamp_min(1e-9)).clamp(0, 1)
    limit = torque_breakpoints[segment] + fraction*(torque_breakpoints[segment+1]-torque_breakpoints[segment])
    return torch.where(speed < speed_breakpoints[-1], limit.clamp_min(0), torch.zeros_like(limit))
