"""Batched MuJoCo hinge/free forward kinematics, no physics integration."""
import torch

def mul(a, b):
    """Hamilton product of wxyz quaternions."""
    return torch.cat((
        a[..., :1] * b[..., :1] - (a[..., 1:] * b[..., 1:]).sum(-1, keepdim=True),
        a[..., :1] * b[..., 1:] + b[..., :1] * a[..., 1:]
        + torch.cross(a[..., 1:], b[..., 1:], dim=-1),
    ), -1)

def rotate(q, v):
    t = 2 * torch.cross(q[..., 1:], v, dim=-1)
    return v + q[..., :1] * t + torch.cross(q[..., 1:], t, dim=-1)

class ReferenceFK:
    """L0-compatible fixed/free/hinge tree; outputs world body frames."""

    def __init__(self, model, device):
        self.model = model
        self.device = device
        self.pos = torch.as_tensor(model.body_pos.copy(), device=device, dtype=torch.float32)
        self.quat = torch.as_tensor(model.body_quat.copy(), device=device, dtype=torch.float32)
        self.axis = torch.as_tensor(model.jnt_axis.copy(), device=device, dtype=torch.float32)
        self.jpos = torch.as_tensor(model.jnt_pos.copy(), device=device, dtype=torch.float32)
        self.qzero = torch.as_tensor(model.qpos0.copy(), device=device, dtype=torch.float32)
        self.plan = []
        for b in range(1, model.nbody):
            assert model.body_jntnum[b] <= 1, 'one joint per body required'
            j = int(model.body_jntadr[b]) if model.body_jntnum[b] else -1
            kind = int(model.jnt_type[j]) if j >= 0 else -1
            assert kind in [-1, 0, 3], 'only fixed, free, hinge joints supported'
            self.plan.append((
                b, int(model.body_parentid[b]), j, kind,
                int(model.jnt_qposadr[j]) if j >= 0 else -1,
            ))

    def __call__(self, qpos):
        n = len(qpos)
        positions = [torch.zeros(n, 3, device=qpos.device)]
        quats = [self.quat[0].expand(n, -1)]
        for b, parent, j, kind, adr in self.plan:
            if kind == 0:
                p = qpos[:, adr:adr + 3]
                q = qpos[:, adr + 3:adr + 7]
            else:
                p = positions[parent] + rotate(quats[parent], self.pos[b].expand(n, -1))
                q = mul(quats[parent], self.quat[b].expand(n, -1))
                if kind == 3:
                    anchor = p + rotate(q, self.jpos[j].expand(n, -1))
                    half = (qpos[:, adr:adr + 1] - self.qzero[adr]) * 0.5
                    rq = torch.cat((half.cos(), half.sin() * self.axis[j]), -1)
                    q = mul(q, rq)
                    p = anchor - rotate(q, self.jpos[j].expand(n, -1))
            positions.append(p)
            quats.append(q)
        return (torch.stack(positions, 1), torch.stack(quats, 1))

def shaped_reward(actual_distance, reference_distance, same_support, sigma, tolerance):
    """Positive reward in [0, 1], zero for a mismatched actual support side."""
    excess = (actual_distance - reference_distance - tolerance).clamp_min(0)
    return torch.exp(-excess.square() / sigma ** 2) * same_support.float()
