"""Stage-II experiment: symmetric reference sole-clearance tracking."""
import torch

from .feet import (
    swing_foot_height_exp,
    _foot_clearance_heights,
    _reference_foot_contact_mask,
    _reference_airborne_foot_mask,
)


class swing_foot_height_tracking_exp(swing_foot_height_exp, namespace="mimic_lite"):
    """Positive reward in [0, 1]; penalize both underlift and overlift.

    Preserve the legacy reference-contact/clearance activation and exact sole
    geometry. The target has no extra clearance bias. Inactive feet contribute
    nothing; normalize over active feet so single support and flight agree.
    """

    def __init__(self, env, *args, clearance_margin=0.0, **kwargs):
        if clearance_margin != 0.0:
            raise ValueError("symmetric height tracking requires clearance_margin=0")
        super().__init__(env, *args, clearance_margin=0.0, **kwargs)
        if self.tolerance < 0.0:
            raise ValueError("height tracking tolerance must be non-negative")

    def _compute(self):
        indices = self.body_indices_tracking
        ground_height = self.env.scene.env_origins[:, None, 2]
        ref_height, robot_height = _foot_clearance_heights(
            self.command_manager, indices, ground_height,
            use_sole_endpoints=self.use_sole_endpoints,
            capsule_segments=self.capsule_segments,
        )
        ref_vel = self.command_manager.ref_body_lin_vel_w[:, indices]
        ref_contact = _reference_foot_contact_mask(
            self.command_manager, self.body_names, ref_height, ref_vel,
            self.reference_contact_height, self.reference_contact_speed,
        )
        active_foot = _reference_airborne_foot_mask(
            ref_contact, ref_height, self.min_reference_height,
        )
        error = ((robot_height - ref_height).abs() - self.tolerance).clamp_min(0.0)
        per_foot_reward = torch.exp(-error.square() / self.sigma**2)
        active_count = active_foot.sum(dim=1, keepdim=True)
        reward = (per_foot_reward * active_foot).sum(dim=1, keepdim=True)
        return reward / active_count.clamp_min(1), active_count > 0
