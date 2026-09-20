import os
from pathlib import Path
import sys
import numpy as np
from omegaconf import OmegaConf

label, motion_label = sys.argv[1:]
root = Path('/workspace/l0_mimic-lite')
exp = Path('/experiment')
cfg = OmegaConf.load(exp / 'blender' / label / 'eval_config.yaml')
filename = {'yoga': 'L0_yoga_24fps_direct_ocp.npz', 'huanhu': 'L0-huanhu_24fps_direct_ocp.npz', 'huanhu_high': 'L0_huanhu_high_25fps_direct_ocp.npz'}[motion_label]
cfg.task.num_envs = 1
cfg.task.max_episode_length = 5000
cfg.task.command.motion_cfgs = {'selected': {'path': '/blender', 'weight': 1., 'full_motion': True, 'filenames': [filename]}}
with np.load(Path('/blender/motions') / filename) as motion:
    cfg.render_seconds = (len(motion['qpos'])-1)/float(motion['fps'].reshape(-1)[0])
    center = motion['qpos'][:, :2].mean(axis=0)
cfg.export_policy = False
cfg.render_path = str(exp / 'videos' / f'{label}_{motion_label}.mp4')
cfg.task.viewer.resolution = [1280, 720]
cfg.task.viewer.lookat = [float(center[0]), float(center[1]), .55]
cfg.task.viewer.eye = [float(center[0])+2.2, float(center[1])+1.8, 1.7]
(exp / 'videos').mkdir(exist_ok=True)
work = exp / 'video_runs' / f'{label}_{motion_label}'
work.mkdir(parents=True, exist_ok=False)
OmegaConf.save(cfg, work / 'config.yaml')
os.chdir(work)
sys.path.insert(0, str(root / 'projects/mimic-lite/scripts'))
from active_adaptation.learning.modules.vecnorm import VecNorm
import play
with VecNorm.freeze():
    play.main.__wrapped__(cfg)
