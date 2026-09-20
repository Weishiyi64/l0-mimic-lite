import copy,json,os,sys,hashlib
from pathlib import Path
import numpy as np
import torch
import onnxruntime as ort
from omegaconf import OmegaConf
from torchrl.envs.utils import set_exploration_type,ExplorationType
root=Path('/workspace/l0_mimic-lite'); out=Path('/experiment/sim2sim_three'); label=sys.argv[1]
sys.path.insert(0,str(root/'projects/mimic-lite/scripts'))
import play
from active_adaptation.learning.modules.vecnorm import VecNorm
existing=out/label/'parity.json'
if existing.exists():
    result=json.loads(existing.read_text())
    assert result['passed'] and Path(result['export']).is_file()
    print('REUSE_VALIDATED_EXPORT',result,flush=True)
    sys.exit(0)
cfg=OmegaConf.load('/experiment/blender/com0/eval_config.yaml')
OmegaConf.set_struct(cfg,False)
checkpoints={
 'original':Path('/original/checkpoint_750.pt'),
 'footfix':next(root.glob('projects/mimic-lite/experiments/20260917_stage3_blender_k16190jj/runs/train/wandb/offline-run-*-giafcizf/files/checkpoint_500.pt')),
 'nocom':next(Path('/experiment/runs/train_com0/wandb').glob('offline-run-*-oyj5okc9/files/checkpoint_500.pt'))}
cfg.checkpoint_path=str(checkpoints[label]); cfg.task.num_envs=1
cfg.task.command.motion_cfgs={'selected':{'path':'/blender','weight':1.,'full_motion':True,'filenames':['L0_yoga_24fps_direct_ocp.npz']}}
cfg.export_policy=True; cfg.export_only=True; cfg.export_name_suffix=label
work=out/label; work.mkdir(parents=True,exist_ok=True); os.chdir(work)
play.FILE_PATH=work
original_export=play.export_policy
def export(cfg,env,policy):
    original_export(cfg,env,policy)
    path=next((work/'exports').rglob('*.onnx'))
    session=ort.InferenceSession(str(path),providers=['CPUExecutionProvider'])
    deploy=copy.deepcopy(policy.get_rollout_policy('deploy')).eval()
    rollout=policy.get_rollout_policy('eval')
    carry=env.reset(); errors=[]; saved={x.name:[] for x in session.get_inputs()}; actions=[]
    with torch.inference_mode(),set_exploration_type(ExplorationType.DETERMINISTIC):
        for i in range(32):
            feed={}
            for inp,key in zip(session.get_inputs(),deploy.in_keys):
                v=carry[key].detach().cpu().numpy()
                if len(inp.shape)==v.ndim-1: v=v[0]
                feed[inp.name]=v.copy(); saved[inp.name].append(v.copy())
            carry=rollout(carry)
            actual=carry['action'].detach().cpu().numpy().reshape(-1)
            predicted=session.run(None,feed)[0].reshape(-1)
            errors.append(float(np.abs(actual-predicted).max())); actions.append(actual.copy())
            _,carry=env.step_and_maybe_reset(carry)
    result=dict(label=label,checkpoint=str(checkpoints[label]),sha256=hashlib.sha256(checkpoints[label].read_bytes()).hexdigest(),samples=32,max_abs_action_error=max(errors),tolerance=1e-4,passed=max(errors)<1e-4,export=str(path))
    (work/'parity.json').write_text(json.dumps(result,indent=2))
    np.savez_compressed(work/'parity_inputs.npz',**{k:np.array(v) for k,v in saved.items()},actions=np.array(actions))
    print('EXPORT_PARITY',result,flush=True)
    assert result['passed'],result
    env.close()
play.export_policy=export
with VecNorm.freeze(): play.main.__wrapped__(cfg)
