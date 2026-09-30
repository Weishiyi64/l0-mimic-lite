"""Derive a transfer recipe from k16190jj/10000 inside the isolated container."""
from pathlib import Path
import copy
import json

import numpy as np
import torch
from omegaconf import OmegaConf

ROOT = Path('/workspace/l0_mimic-lite')
EXPERIMENT = '20260928_stage25_stance_upper_1k'
EXP = ROOT / 'projects/mimic-lite/experiments' / EXPERIMENT


def main():
    source = EXP / 'source_inputs/k16190jj_checkpoint_10000.pt'
    state = torch.load(source, map_location='cpu', weights_only=False)
    assert state['wandb']['id'] == 'k16190jj', state.get('wandb')
    cfg = OmegaConf.create(OmegaConf.to_container(state['cfg'], resolve=True))
    OmegaConf.set_struct(cfg, False)
    OmegaConf.save(cfg, EXP / 'records/source_config.yaml')
    cfg.task.command.use_motion_upper_body = True
    cfg.task.command.upper_motion_probability = 0.5
    cfg.task.command.position_scale_start = 1.0
    cfg.task.command.stage2_upper_position_scale = 1.0
    cfg.algo.pace_enabled = cfg.algo.star_enabled = False
    cfg.algo.freeze_vecnorm = True
    cfg.algo.grad_sync_mode = "ddp"
    data = EXP / 'stance_data/knee_00/motions'
    files = sorted(data.glob('*.npz'))
    assert len(files) == 45
    for file in files:
        with np.load(file, allow_pickle=False) as motion:
            assert motion['qpos'].shape[1] == 28
            assert float(motion['fps'].reshape(-1)[0]) == 50
            assert np.isfinite(motion['qpos']).all()
    cfg.checkpoint_path = str(source)
    cfg.checkpoint_load_mode = 'transfer'
    cfg.total_iters = 1000
    cfg.checkpoint_interval = cfg.upload_interval = 250
    cfg.seed = 42
    cfg.task.num_envs = 8192  # per rank; global 16384
    cfg.task.command.motion_cfgs = {f'pose_{k}': {'path': str(EXP / f'stance_data/knee_{k:02d}'), 'weight': .2, 'full_motion': True} for k in [0,15,30,45,60]}
    cfg.task.command.rewind_prob = 0.0
    cfg.task.command.flight_acquisition_fraction = 0.0
    cfg.task.command.reference_mirror_augmentation = False
    cfg.task.command.motion_role_path = None
    cfg.algo.policy_lr = 1e-5
    cfg.algo.critic_lr = 1e-4
    cfg.algo.adaptive_lr_max = 3e-5
    cfg.algo.load_noise_scale = None
    cfg.algo.entropy_coef_start = .001
    cfg.algo.entropy_coef_end = .0002
    cfg.algo.entropy_decay_start = 0
    cfg.algo.entropy_decay_end = 1000
    if 'sym_loss_coef' in cfg.algo:
        cfg.algo.sym_loss_coef = 0.0
    # Enter Blender finetuning at the final Stage2 reward values, as in prior Stage3.
    for schedule in cfg.task.reward_weight_schedule:
        final = float(schedule.points[-1][1])
        cfg.task.reward[schedule.group][schedule.term].weight = final
        schedule.points = [[0, final], [1000, final]]
    cfg.task.reward.loco.stance_lower_velocity = {'_target_': 'mimic_lite.stance_lower_velocity', 'weight': .2}
    cfg.task.reward.loco.stance_lower_target_rate = {'_target_': 'mimic_lite.stance_lower_target_rate', 'weight': .01}
    cfg.task.reward.loco.feet_slip.enabled = True
    cfg.task.reward.loco.feet_slip.weight = .5
    cfg.wandb.mode, cfg.wandb.id, cfg.wandb.name = 'offline', None, EXPERIMENT
    cfg.hydra = {'job': {'chdir': True}, 'run': {'dir': str(EXP / 'runs/train')}}
    OmegaConf.save(cfg, EXP / 'inputs/finetune.yaml')
    evaluation = copy.deepcopy(cfg)
    evaluation.checkpoint_load_mode = 'eval'
    evaluation.task.num_envs = 256
    evaluation.task.max_episode_length = 50000
    evaluation.task.command.start_from_zero = True
    evaluation.task.command.eval_at_full_curriculum = False
    evaluation.task.command.flight_acquisition_fraction = 0.0
    evaluation.headless = evaluation.app.headless = True
    evaluation.stage1_upper_position_scale = 1.0
    evaluation.stratify_trials = 5
    evaluation.stratify_clip_seconds = 1000.0
    evaluation.stratify_clip_filter = None
    evaluation.stratify_require_both_roles = False
    evaluation.stratify_foot_body_names = ['left_ankle_roll_link', 'right_ankle_roll_link']
    evaluation.mastered_completion_threshold = .8
    evaluation.mastered_foot_endpoint_error_threshold = .06
    evaluation.motion_role_output = str(EXP / 'records/eval.json')
    OmegaConf.save(evaluation, EXP / 'inputs/eval.yaml')
    (EXP / 'records/config_prepared.json').write_text(json.dumps({
        'source_run': 'k16190jj', 'source_iteration': 10000, 'updates': 1000,
        'motion_count': 225, 'pose_count': 5, 'status': 'configuration prepared; GPU verification pending'}, indent=2))


if __name__ == '__main__':
    main()
