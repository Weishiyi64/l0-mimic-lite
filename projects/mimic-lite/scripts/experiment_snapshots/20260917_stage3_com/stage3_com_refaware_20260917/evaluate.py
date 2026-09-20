import hashlib
import json
import os
from pathlib import Path
import sys
import torch
from omegaconf import OmegaConf

root = Path('/workspace/l0_mimic-lite')
exp = Path('/experiment')
label,iteration=sys.argv[1:]; panel='blender'
checkpoint = next((exp / f'runs/train_{label}').glob('wandb/offline-run-*/files/checkpoint_'+iteration+'.pt'))
cfg = OmegaConf.load('/prior/inputs/com2.yaml')
OmegaConf.set_struct(cfg, False)
cfg.checkpoint_path = str(checkpoint)
cfg.checkpoint_load_mode = 'eval'
cfg.task.num_envs = 256
cfg.task.max_episode_length = 50000
cfg.task.command.motion_role_path = None
cfg.task.command.start_from_zero = True
cfg.task.command.position_scale_start = 1.0
cfg.task.command.eval_at_full_curriculum = False
cfg.task.command.reference_mirror_augmentation = False
cfg.task.command.flight_acquisition_fraction = 0.0
cfg.task.command.use_motion_upper_body = True
cfg.algo.pace_enabled = False
cfg.algo.star_enabled = False
cfg.task.termination.root_pos_error.enabled = False
cfg.headless = True
cfg.app.headless = True
cfg.seed = 42
cfg.stratify_trials = 5
cfg.mastered_completion_threshold = 0.8
cfg.mastered_foot_endpoint_error_threshold = 0.06
cfg.stratify_foot_body_names = ['left_ankle_roll_link', 'right_ankle_roll_link']
cfg.stratify_clip_seconds = 1000.0
cfg.stratify_clip_filter = None
cfg.stratify_require_both_roles = False
cfg.stage1_upper_position_scale = 1.0
if panel == 'blender':
    cfg.task.command.motion_cfgs = {'blender': {'path': '/blender', 'weight': 1.0, 'full_motion': True}}
work = exp / panel / f'{label}_{iteration}'
work.mkdir(parents=True, exist_ok=False)
cfg.motion_role_output = str(work / 'results.json')
OmegaConf.save(cfg, work / 'eval_config.yaml')
(work / 'provenance.json').write_text(json.dumps({
    'label': label, 'panel': panel, 'checkpoint': str(checkpoint),
    'sha256': hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
    'seed': 42, 'trials': 5, 'num_envs': cfg.task.num_envs,
    'semantics': 'Stage3 all 21 joints track Blender; identical new Stage3 eval config for both policies',
    'measurement': 'pre-step exact sole capsule clearance; first episode only; reference single support; no mirror during evaluation',
}, indent=2))
os.chdir(work)
sys.path.insert(0, str(root / 'projects/mimic-lite/scripts'))
from active_adaptation.learning.modules.vecnorm import VecNorm
import stratify_l0_com_ablation_diagnostic
assert Path(stratify_l0_com_ablation_diagnostic.__file__).parent == Path('/prior')
with VecNorm.freeze():
    stratify_l0_com_ablation_diagnostic.main.__wrapped__(cfg)

sys.stdout.flush(); sys.stderr.flush(); os._exit(0)
