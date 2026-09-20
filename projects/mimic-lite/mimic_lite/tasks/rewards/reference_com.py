"""Opt-in full-body Stage3 CoM rewards; positive rewards in [0, 1]."""
import torch
from .feet import (
    single_support_polygon_com_exp,
    _foot_clearance_heights,
    _reference_foot_contact_mask,
    _current_in_contact,
)
from .foot_endpoints import (
    foot_sole_points_w,
    point_to_convex_polygon_distance_2d,
)
from .reference_fk import ReferenceFK, rotate, shaped_reward

class matched_polygon_com_exp(single_support_polygon_com_exp, namespace='mimic_lite'):
    """Original positive CoM reward gated by matching reference support side."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.root_id = self.command_manager.tracking_body_names.index('base_link')

    def _contacts(self):
        c = self.command_manager
        indices = self.body_indices_tracking
        rh, _ = _foot_clearance_heights(
            c, indices, self.env.scene.env_origins[:, None, 2],
            use_sole_endpoints=True, capsule_segments=self.capsule_segments,
        )
        ref = _reference_foot_contact_mask(
            c, self.body_names, rh, c.ref_body_lin_vel_w[:, indices],
            self.reference_contact_height, self.reference_contact_speed,
        )
        actual = _current_in_contact(self.contact_sensor, self.sensor_body_ids)
        active = ref.sum(1, keepdim=True) == 1
        same = (actual == ref).all(1, keepdim=True) & (actual.sum(1, keepdim=True) == 1)
        return (ref, active, same)

    def _compute(self):
        reward, active = super()._compute()
        _, _, same = self._contacts()
        return (reward * same.float(), active)

class reference_compatible_polygon_com_exp(matched_polygon_com_exp, namespace='mimic_lite'):
    """Reward in [0, 1] for not exceeding reference polygon distance.

    Uses full-body reference FK and per-environment randomized inertial data.
    The scalar distance allowance does not constrain the direction of CoM error.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.model = self.env.sim.mj_model
        self.fk = ReferenceFK(self.model, self.device)
        self.free = self.asset.indexing.free_joint_q_adr
        self.joint = self.asset.indexing.joint_q_adr
        assert (
            len(self.command_manager.tracking_joint_names) == 21
            and self.command_manager.use_motion_upper_body
        ), 'reference CoM requires full-body L0 tracking'

    def _compute(self):
        c = self.command_manager
        ref, active, same = self._contacts()
        ids = self.body_indices_tracking
        mass = self.env.sim.model.body_mass[:, self.global_body_ids]
        ipos = self.env.sim.model.body_ipos[:, self.global_body_ids]
        actual_com = (
            self.asset.data.data.xipos[:, self.global_body_ids] * mass[..., None]
        ).sum(1) / mass.sum(1, keepdim=True).clamp_min(1e-06)
        q = torch.zeros(len(ref), self.model.nq, device=self.device)
        q[:, self.free[:3]] = c.ref_body_pos_w[:, self.root_id]
        q[:, self.free[3:7]] = c.ref_body_quat_w[:, self.root_id]
        q[:, self.joint] = c.current_ref_motion.joint_pos[:, c.asset_joint_idx_motion]
        q[:, self.joint[c.tracking_joint_indices_asset]] = c.ref_joint_pos
        pos, quat = self.fk(q)
        ref_ipos = pos[:, self.global_body_ids] + rotate(
            quat[:, self.global_body_ids], ipos.expand(len(ref), -1, -1),
        )
        reference_com = (ref_ipos * mass[..., None]).sum(1) / mass.sum(
            1, keepdim=True,
        ).clamp_min(1e-06)
        ap = foot_sole_points_w(
            c.robot_body_link_pos_w[:, ids], c.robot_body_link_quat_w[:, ids],
            self.support_polygon_offsets,
        )[..., :2]
        rp = foot_sole_points_w(
            c.ref_body_pos_w[:, ids], c.ref_body_quat_w[:, ids],
            self.support_polygon_offsets,
        )[..., :2]
        ap = (ap * ref[..., None, None]).sum(1)
        rp = (rp * ref[..., None, None]).sum(1)
        da = point_to_convex_polygon_distance_2d(actual_com[:, :2], ap).unsqueeze(-1)
        dr = point_to_convex_polygon_distance_2d(reference_com[:, :2], rp).unsqueeze(-1)
        return (shaped_reward(da, dr, same, self.sigma, self.tolerance), active)
