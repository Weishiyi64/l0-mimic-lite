"""Verify doubled reference indexing against a resolved Stage-II motion set (CPU)."""
import argparse
import json
import re
from pathlib import Path

import torch
from omegaconf import OmegaConf
import active_adaptation as aa

aa.set_backend("mjlab")

from mimic_lite.assets.l0_v2 import L0_V2_CFG, L0_V2_BODY_NAMES, L0_V2_JOINT_NAMES
from mimic_lite.tasks.motion import create_dataset_from_path
from mimic_lite.tasks.multi_dataset import normalize_motion_cfgs, load_motion_dataset_collection
from mimic_lite.tasks.mirrored_dataset import MirroredMotionDataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    cfg = OmegaConf.load(args.config)
    command = cfg.task.command
    body_names = [name for name in L0_V2_BODY_NAMES if any(re.fullmatch(pattern, name) for pattern in command.tracking_body_names)]
    source = load_motion_dataset_collection(
        normalize_motion_cfgs(OmegaConf.to_container(command.motion_cfgs, resolve=True)),
        create_dataset_fn=create_dataset_from_path, target_fps=50, num_envs=16,
        body_names=body_names, joint_names=list(L0_V2_JOINT_NAMES),
        reference_contact_key=command.get('reference_contact_key'),
        require_reference_contact_mask=command.get('require_reference_contact_mask', False),
    ).to('cpu')
    ds = MirroredMotionDataset(source, num_envs=16,
                              joint_mapping=L0_V2_CFG.joint_symmetry_mapping,
                              body_mapping=L0_V2_CFG.spatial_symmetry_mapping)
    n = source.num_motions
    assert ds.num_motions == 2*n and ds.num_steps == 2*source.num_steps
    ids = torch.arange(n)
    starts = torch.div(source.lengths, 2, rounding_mode='floor')
    offsets = torch.tensor([-8, -4, -2, 0, 1, 2, 3, 4])
    original = source.get_slice(ids, starts, offsets)
    preserved = ds.get_slice(ids, starts, offsets)
    mirrored = ds.get_slice(ids+n, starts, offsets)
    for key in ('joint_pos', 'joint_vel', 'body_pos_w', 'body_quat_w', 'body_lin_vel_w', 'body_ang_vel_w'):
        torch.testing.assert_close(getattr(original, key), getattr(preserved, key), rtol=0, atol=0)
        assert torch.isfinite(getattr(mirrored, key)).all()
    for side, other in [('left', 'right'), ('right', 'left')]:
        a = source.joint_names.index(f'{side}_knee_joint')
        b = source.joint_names.index(f'{other}_knee_joint')
        torch.testing.assert_close(mirrored.joint_pos[..., a], original.joint_pos[..., b], rtol=0, atol=0)
    contacts = ds.get_reference_foot_contact_slice(ids, starts, offsets)
    if contacts is not None:
        torch.testing.assert_close(ds.get_reference_foot_contact_slice(ids+n, starts, offsets), contacts.flip(-1))
    roles = ds.validate_role_clips(json.loads(Path(command.motion_role_path).read_text()))
    assert len({clip.clip_id for clip in roles}) == len(roles)
    manifest = [{'original_id': i, 'mirrored_id': i+n, 'original_path': str(source.motion_paths[i]),
                 'mirrored_path': str(ds.motion_paths[i+n]), 'frames_each': int(source.lengths[i])} for i in range(n)]
    result = {'status': 'PASS', 'original_motions': n, 'mirrored_motions': n, 'total_motions': ds.num_motions,
              'original_frames': source.num_steps, 'total_frames': ds.num_steps, 'total_role_clips': len(roles),
              'original_values_unchanged': True, 'mirror_entries_finite': True, 'knee_exchange_exact': True,
              'contact_swap_checked': contacts is not None, 'sampled_reference_offsets': offsets.tolist()}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir/'dataset_validation.json').write_text(json.dumps(result, indent=2))
    (args.output_dir/'motion_pair_manifest.json').write_text(json.dumps(manifest, indent=2))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
