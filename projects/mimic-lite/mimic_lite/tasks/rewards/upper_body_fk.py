"""L0 upper-body reference kinematics read from the selected MJCF."""

import mujoco
import numpy as np
import torch

from active_adaptation.utils.math import quat_mul, quat_rotate


class UpperBodyFK:
    """Three named hinge chains; supports arbitrary leading batch dimensions."""

    def __init__(self, model_path, device):
        model = mujoco.MjModel.from_xml_path(str(model_path))
        self.chains = {}
        for key, chains in {
            "arms": [[f"{side}_{part}_joint" for part in
                      ("shoulder_pitch", "shoulder_roll", "elbow_roll")]
                     for side in ("left", "right")],
            "neck": [[f"neck_{part}_joint" for part in ("yaw", "pitch", "roll")]],
        }.items():
            steps = []
            parents = [model.body("base_link").id] * len(chains)
            for depth in range(3):
                joints = [model.joint(chain[depth]).id for chain in chains]
                bodies = model.jnt_bodyid[joints]
                if not np.array_equal(model.body_parentid[bodies], parents):
                    raise ValueError(f"Unexpected L0 {key} kinematic chain")
                if np.any(model.jnt_type[joints] != mujoco.mjtJoint.mjJNT_HINGE):
                    raise ValueError("Upper-body FK requires hinge joints")
                fields = (model.body_pos[bodies], model.body_quat[bodies],
                          model.jnt_pos[joints], model.jnt_axis[joints],
                          model.qpos0[model.jnt_qposadr[joints]])
                steps.append(tuple(torch.tensor(v.copy(), device=device, dtype=torch.float32)
                                   for v in fields))
                parents = bodies
            self.chains[key] = steps
        self.hand_offsets = torch.tensor(np.stack([
            model.geom_pos[model.geom(f"{side}_elbow_roll_link_collision").id]
            for side in ("left", "right")
        ]), device=device, dtype=torch.float32)

    def _chain(self, root_pos, root_quat, joints, key):
        count = joints.shape[-2]
        pos = root_pos.unsqueeze(-2).expand(*root_pos.shape[:-1], count, 3)
        quat = root_quat.unsqueeze(-2).expand(*root_quat.shape[:-1], count, 4)
        for depth, (offset, rotation, pivot, axis, zero) in enumerate(self.chains[key]):
            offset, rotation, pivot, axis, zero = (
                v.to(dtype=joints.dtype) for v in (offset, rotation, pivot, axis, zero)
            )
            pos = pos + quat_rotate(quat, offset.expand_as(pos))
            quat = quat_mul(quat, rotation.expand_as(quat))
            anchor = pos + quat_rotate(quat, pivot.expand_as(pos))
            half = (joints[..., depth] - zero) * 0.5
            turn = torch.cat((half.cos().unsqueeze(-1), half.sin().unsqueeze(-1) * axis), -1)
            quat = quat_mul(quat, turn)
            pos = anchor - quat_rotate(quat, pivot.expand_as(pos))
        return pos, quat

    def arms(self, root_pos, root_quat, joints):
        return self._chain(root_pos, root_quat, joints, "arms")

    def neck(self, root_pos, root_quat, joints):
        pos, quat = self._chain(root_pos, root_quat, joints.unsqueeze(-2), "neck")
        return pos.squeeze(-2), quat.squeeze(-2)

    def __call__(self, root_pos, root_quat, arms, neck):
        arm_pos, arm_quat = self.arms(root_pos, root_quat, arms)
        neck_pos, neck_quat = self.neck(root_pos, root_quat, neck)
        return (torch.cat((arm_pos, neck_pos.unsqueeze(-2)), -2),
                torch.cat((arm_quat, neck_quat.unsqueeze(-2)), -2))
