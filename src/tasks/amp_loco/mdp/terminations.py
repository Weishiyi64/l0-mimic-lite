from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.sensor import ContactSensor

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


def illegal_contact(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    threshold: float = 1.0,
) -> torch.Tensor:
    """Terminate when any tracked body's contact force exceeds ``threshold`` (N).

    LeggedLab-parity termination: base + hip links touching the ground. The
    contact sensor reports per-slot net force against the terrain. Note the
    threshold is engine-dependent (MuJoCo contact force != PhysX); tune if envs
    terminate immediately on spawn.
    """
    sensor: ContactSensor = env.scene[sensor_name]
    data = sensor.data
    if data.force_history is not None:
        mag = torch.norm(data.force_history, dim=-1)  # [B, N, H]
        return (mag > threshold).any(dim=-1).any(dim=-1)
    if data.force is not None:
        mag = torch.norm(data.force, dim=-1)  # [B, N]
        return (mag > threshold).any(dim=1)
    assert data.found is not None
    return (data.found > 0).any(dim=1)
