"""Reflection in the sagittal plane for the side-major L0 AMP layout."""
import torch


def amp_mirror_map(device="cpu"):
    index = list(range(48))
    sign = [1.] * 48
    joint_sign = [1., -1., -1., 1., 1., -1.]
    for start in (0, 32):
        index[start:start+12] = list(range(start+6, start+12)) + list(range(start, start+6))
        sign[start:start+12] = joint_sign * 2
    index[12:26] = list(range(19, 26)) + list(range(12, 19))
    sign[12:26] = [1., -1., 1., -1., 1., -1., 1.] * 2
    sign[26:29] = [1., -1., 1.]
    sign[29:32] = [-1., 1., -1.]
    sign[44:47] = [1., -1., 1.]
    return torch.tensor(index, device=device), torch.tensor(sign, device=device)
