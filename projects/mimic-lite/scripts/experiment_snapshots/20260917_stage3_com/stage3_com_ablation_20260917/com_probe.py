"""Diagnostic-only reference FK and measured support/CoM, no simulation mutation."""
import json
import numpy as np
import torch
import mujoco
from height_probe import HeightProbe
from mimic_lite.tasks.rewards.foot_endpoints import (
    l0_foot_support_polygon_offsets, foot_sole_points_w,
)


class ComProbe(HeightProbe):
    def __init__(self, *args):
        super().__init__(*args)
        self.asset = self.env.base_env.scene.articulations['robot']
        self.model = self.env.base_env.sim.mj_model
        self.body_ids = self.asset.data.indexing.body_ids.cpu().numpy()
        self.free = self.asset.indexing.free_joint_q_adr.cpu().numpy()
        self.joint = self.asset.indexing.joint_q_adr.cpu().numpy()
        self.track_joint = self.command.tracking_joint_indices_asset
        assert len(self.command.tracking_joint_names) == 21
        assert self.command.use_motion_upper_body
        self.root_id = self.command.tracking_body_names.index('base_link')
        self.foot_ids = self.body_ids[np.array(self.command.tracking_body_indices_asset)[self.indices]]
        self.offsets = l0_foot_support_polygon_offsets(self.env.device, torch.float32)

    def begin(self, *args):
        super().begin(*args)
        shape = (self.values.shape[0], self.values.shape[1])
        def allocate(*tail):
            return torch.zeros(*shape, *tail, device=self.env.device)
        self.refq = allocate(self.model.nq)
        self.actual_com = allocate(3)
        self.root_pair = allocate(2, 3)
        self.foot_pair = allocate(2, 2, 3)
        self.polygons = allocate(2, 2, 4, 2)
        self.actual_root_quat = allocate(4)
        sim_model = self.env.base_env.sim.model
        self.mass = sim_model.body_mass[:, self.body_ids].clone()
        self.ipos = sim_model.body_ipos[:, self.body_ids].clone()
        self.origins = self.env.base_env.scene.env_origins
        assert self.mass.shape[0] in [1, shape[1]]

    def sample(self, active):
        t = self.step
        super().sample(active)
        c = self.command
        q = self.refq[t]
        q[:, self.free[:3]] = c.ref_body_pos_w[:, self.root_id] - self.origins
        q[:, self.free[3:7]] = c.ref_body_quat_w[:, self.root_id]
        q[:, self.joint] = c.current_ref_motion.joint_pos[:, c.asset_joint_idx_motion]
        q[:, self.joint[self.track_joint]] = c.ref_joint_pos
        ipos_w = self.asset.data.data.xipos[:, self.body_ids]
        self.actual_com[t] = (ipos_w * self.mass[..., None]).sum(1) / self.mass.sum(1, keepdim=True) - self.origins
        for k, (pos, quat) in enumerate([(c.ref_body_pos_w, c.ref_body_quat_w), (c.robot_body_link_pos_w, c.robot_body_link_quat_w)]):
            self.root_pair[t, :, k] = pos[:, self.root_id] - self.origins
            self.foot_pair[t, :, k] = pos[:, self.indices] - self.origins[:, None]
            self.polygons[t, :, k] = foot_sole_points_w(pos[:, self.indices], quat[:, self.indices], self.offsets)[..., :2] - self.origins[:, None, None, :2]
        self.actual_root_quat[t] = c.robot_body_link_quat_w[:, self.root_id]

    def end(self):
        super().end()
        n, steps = self.valid_count, self.step
        get = lambda x: x[:steps, :n].cpu().numpy()
        qpos = get(self.refq)
        ref_com = np.zeros((steps, n, 3), np.float32)
        nominal_com = np.zeros_like(ref_com)
        mass = self.mass.cpu().numpy()
        ipos = self.ipos.cpu().numpy()
        reference_feet = get(self.foot_pair)[:, :, 0]
        active = get(self.flags)[..., 2].any(-1)
        max_fk_delta = 0.0
        data = mujoco.MjData(self.model)
        nominal_mass = self.model.body_mass[self.body_ids]
        nominal_ipos = self.model.body_ipos[self.body_ids]
        # No integration: FK only. Reconstruct reference all-body inertial points
        # using each environment's sampled masses/local CoM offsets.
        for t in range(steps):
            for i in np.flatnonzero(active[t]):
                data.qpos[:] = qpos[t, i]
                mujoco.mj_kinematics(self.model, data)
                xyz = data.xpos[self.body_ids]
                rot = data.xmat[self.body_ids].reshape(-1, 3, 3)
                mi, pi = mass[min(i, len(mass)-1)], ipos[min(i, len(ipos)-1)]
                xipos = xyz + np.einsum('bij,bj->bi', rot, pi)
                ref_com[t, i] = (xipos * mi[:, None]).sum(0) / mi.sum()
                nominal_xipos = xyz + np.einsum('bij,bj->bi', rot, nominal_ipos)
                nominal_com[t, i] = (nominal_xipos * nominal_mass[:, None]).sum(0) / nominal_mass.sum()
                if t >= 2:
                    max_fk_delta = max(max_fk_delta, float(np.abs(data.xpos[self.foot_ids] - reference_feet[t, i]).max()))
        assert max_fk_delta < .005, ('Reference FK foot mismatch', max_fk_delta)
        np.savez_compressed(self.out / f'com_{self.start:05d}.npz',
            actual_com=get(self.actual_com), ref_com=ref_com, nominal_ref_com=nominal_com,
            root_pair=get(self.root_pair), foot_pair=get(self.foot_pair), polygons=get(self.polygons),
            actual_root_quat=get(self.actual_root_quat), reference_qpos=qpos,
            mass=mass[:n], local_com=ipos[:n], clip_ids=self.batch[:n].numpy())
        (self.out / 'com_verification.json').write_text(json.dumps(dict(
            reference_fk_foot_max_abs_delta_m=max_fk_delta,
            reference_com_uses_environment_mass_and_local_com=True,
            nominal_reference_com_also_recorded=True,
            joint_names=self.command.tracking_joint_names,
            body_names=list(self.asset.body_names),
        ), indent=2))
        print('[COM-DIAGNOSTIC] Reference FK check passed:', max_fk_delta, flush=True)
