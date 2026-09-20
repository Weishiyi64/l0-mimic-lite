from pathlib import Path
p=Path(__file__).resolve().parent; prior=p.parent/'stage3_com_ablation_20260917'
s=(prior/'verify.py').read_text()
s=s.replace("{'com2':2.0,'com0':0.0}","{'com05':.5,'matched':2.,'refaware':2.}")
s=s.replace("print(json.dumps(report,indent=2))",'''initial=list(folder.rglob('checkpoint_0.pt'))
assert len(initial)==1
initial=torch.load(initial[0],map_location='cpu',weights_only=False)
for group in ['actor','critic','vecnorms']:
    assert all(torch.equal(v,source['policy'][group][k]) for k,v in initial['policy'][group].items()),group
report['initial_actor_critic_norm_equal_source']=True
(OUT/f'records/{label}_{mode}_verification.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))''')
(p/'verify.py').write_text(s)
s=(prior/'evaluate.py').read_text()
s=s.replace('label, panel = sys.argv[1:]',"label,iteration=sys.argv[1:]; panel='blender'")
s=s.replace("checkpoint_500.pt'", "checkpoint_'+iteration+'.pt'")
s=s.replace("cfg = OmegaConf.load(exp / 'inputs/com2.yaml')", "cfg = OmegaConf.load('/prior/inputs/com2.yaml')")
s=s.replace("work = exp / panel / label", "work = exp / panel / f'{label}_{iteration}'")
s=s.replace('== exp',"== Path('/prior')")
s+='\nsys.stdout.flush(); sys.stderr.flush(); os._exit(0)\n'
(p/'evaluate.py').write_text(s)
