import json,os,subprocess,sys,shutil
from pathlib import Path
import onnx
root=Path('/workspace/l0_mimic-lite'); out=Path('/experiment/sim2sim_three')
scripts=root/'projects/mimic-lite/scripts/deploy'
label=sys.argv[1]; work=out/label
policy=next((work/'exports').rglob('*.onnx'))
model=onnx.load(policy)
if any(v.name=='command_short' for v in model.graph.input):
    for node in model.graph.node:
        for i,name in enumerate(node.input):
            if name=='command_short': node.input[i]='command'
    for v in list(model.graph.input)+list(model.graph.value_info):
        if v.name=='command_short': v.name='command'
    renamed=work/'native_abi.onnx'; onnx.save(model,renamed)
    shutil.copy2(policy.with_suffix('.yaml'),renamed.with_suffix('.yaml')); policy=renamed
for motion,filename,duration in [('yoga','L0_yoga_24fps_direct_ocp.npz',12.48),('chars','charston_HandsDown_direct_ocp.npz',19.54)]:
    bundle=work/motion; bundle.mkdir(exist_ok=True)
    def run(args):
        print('COMMAND',args,flush=True); subprocess.run(args,check=True)
    py=sys.executable
    motion_onnx=bundle/'reference.onnx'
    run([py,str(scripts/'export_motion_to_onnx.py'),'--motion-file','/blender/motions/'+filename,'--output-path',str(motion_onnx),'--target-fps','50'])
    # Execute the canonical shell text directly so CRLF in a source snapshot cannot affect bash.
    shell=(scripts/'prepare_monolithic_deploy.sh').read_text()
    shell=shell.replace('SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"',f'SCRIPT_DIR="{scripts}"')
    run(['bash','-c',shell,'prepare',str(policy),str(motion_onnx),str(bundle)])
    video=out/f'{label}_{motion}_ref.mp4'
    cmd=[py,str(scripts/'validate_monolithic_sim2sim.py'),'--policy',str(bundle/'policy.onnx'),'--config',str(bundle/'rl_config.yaml'),'--reference-motion',str(bundle/'native_motion_deploy.onnx'),'--duration',str(duration),'--physics-dt','.005','--action-delay','0','--action-alpha','1','--seed','42','--no-randomization','--no-realtime','--headless','--tn-motor','--record','--record-path',str(video),'--record-width','1280','--record-height','720','--reference-ghost','--reference-ghost-color','.15','.75','1','.35']
    (bundle/'command.json').write_text(json.dumps(cmd,indent=2))
    with (bundle/'sim2sim.log').open('w') as log: subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
    print('RECORDED',video,flush=True)
