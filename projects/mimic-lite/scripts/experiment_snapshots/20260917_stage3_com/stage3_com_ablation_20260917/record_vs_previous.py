import os,json,hashlib,sys
from pathlib import Path
import numpy as np
from omegaconf import OmegaConf
root=Path('/workspace/l0_mimic-lite'); out=Path('/experiment')
label,motion=sys.argv[1:]
cfg=OmegaConf.load(out/'blender'/('com2' if label=='previous_stage3' else label)/'eval_config.yaml')
if label=='previous_stage3':
    cfg.checkpoint_path=str(next(root.glob('projects/mimic-lite/experiments/20260917_stage3_blender_k16190jj/runs/train/wandb/offline-run-*-giafcizf/files/checkpoint_500.pt')))
filename={'yoga':'L0_yoga_24fps_direct_ocp.npz','chars':'charston_HandsDown_direct_ocp.npz'}[motion]
cfg.task.num_envs=1
cfg.task.max_episode_length=5000
cfg.task.command.motion_cfgs={'selected':{'path':'/blender','weight':1.,'full_motion':True,'filenames':[filename]}}
with np.load(Path('/blender/motions')/filename) as data:
    cfg.render_seconds=(len(data['qpos'])-1)/float(data['fps'].reshape(-1)[0])
    center=data['qpos'][:,:2].mean(axis=0)
cfg.export_policy=False
cfg.render_path=str(out/'videos'/f'{label}_{motion}.mp4')
cfg.task.viewer.resolution=[1280,720]
cfg.task.viewer.lookat=[float(center[0]),float(center[1]),.55]
cfg.task.viewer.eye=[float(center[0])+2.2,float(center[1])+1.8,1.7]
work=out/'video_runs'/f'{label}_{motion}'
work.mkdir(parents=True,exist_ok=False)
OmegaConf.save(cfg,work/'config.yaml')
(work/'provenance.json').write_text(json.dumps(dict(label=label,motion=filename,checkpoint=cfg.checkpoint_path,
    checkpoint_sha256=hashlib.sha256(Path(cfg.checkpoint_path).read_bytes()).hexdigest(),seed=cfg.seed,
    fullbody=cfg.task.command.use_motion_upper_body,normalization='frozen'),indent=2))
os.chdir(work)
sys.path.insert(0,str(root/'projects/mimic-lite/scripts'))
from active_adaptation.learning.modules.vecnorm import VecNorm
import play
with VecNorm.freeze():
    play.main.__wrapped__(cfg)
