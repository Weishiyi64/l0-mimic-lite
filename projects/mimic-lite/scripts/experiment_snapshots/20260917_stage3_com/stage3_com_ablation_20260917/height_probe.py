"""Read-only, pre-step diagnostics; never include post-reset states."""
from pathlib import Path
import json
import numpy as np
import torch
from active_adaptation.envs.utils import find_sensor_bodies
from mimic_lite.tasks.rewards.feet import (
    _foot_clearance_heights, _reference_foot_contact_mask, _current_in_contact,
    l0_foot_capsule_segments,
)


class HeightProbe:
    def __init__(self, env, command, names, indices, clips):
        self.env, self.command = env, command
        self.names, self.indices = names, indices
        self.segments = l0_foot_capsule_segments(env.device, torch.float32)
        self.sensor = env.base_env.scene.sensors['contact_forces']
        asset = env.base_env.scene.articulations['robot']
        ids, ordered_names = find_sensor_bodies(asset, self.sensor, names)
        assert list(ordered_names) == list(names), (ordered_names, names)
        self.sensor_ids = torch.as_tensor(ids, device=env.device)
        self.out = Path('height_traces')
        self.out.mkdir(exist_ok=False)
        (self.out / 'clips.json').write_text(json.dumps([
            dict(clip_id=c.clip_id, motion_path=c.motion_path, start=c.start_step, end=c.end_step)
            for c in clips], indent=2))

    def begin(self, start, batch, valid_count, max_steps):
        self.start, self.batch, self.valid_count = start, batch, valid_count
        n = len(batch)
        self.values = torch.zeros(max_steps, n, 2, 3, device=self.env.device)
        self.flags = torch.zeros(max_steps, n, 2, 3, dtype=torch.bool, device=self.env.device)
        self.step = 0

    def sample(self, active):
        ref, actual = _foot_clearance_heights(
            self.command, self.indices, self.env.base_env.scene.env_origins[:, None, 2],
            use_sole_endpoints=True, capsule_segments=self.segments)
        contact = _reference_foot_contact_mask(
            self.command, self.names, ref,
            self.command.ref_body_lin_vel_w[:, self.indices], 0.015, 0.25)
        current = _current_in_contact(self.sensor, self.sensor_ids)
        self.values[self.step] = torch.stack([
            ref, actual, self.command.body_pos_error_local[:, self.indices]], dim=-1)
        self.flags[self.step] = torch.stack([
            contact, current, active[:, None].expand_as(contact)], dim=-1)
        self.step += 1

    def end(self):
        np.savez_compressed(self.out / f'batch_{self.start:05d}.npz',
            values=self.values[:self.step, :self.valid_count].cpu().numpy(),
            flags=self.flags[:self.step, :self.valid_count].cpu().numpy(),
            clip_ids=self.batch[:self.valid_count].numpy())
