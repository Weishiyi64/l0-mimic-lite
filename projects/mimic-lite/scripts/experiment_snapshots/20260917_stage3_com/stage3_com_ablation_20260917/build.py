from pathlib import Path
import shutil
out=Path(__file__).resolve().parent
prev=out.parent/'stage3_com_diagnostic_20260917'
for name in ['com_probe.py','height_probe.py']:
    shutil.copy2(prev/name,out/name)
text=(prev/'install_probe.py').read_text(encoding='utf-8').replace('stratify_l0_com_diagnostic','stratify_l0_com_ablation_diagnostic')
(out/'install_probe.py').write_text(text,encoding='utf-8')
text=(prev/'evaluate.py').read_text(encoding='utf-8')
start=text.index("old = Path(")
end=text.index('OmegaConf.set_struct')
text=text[:start]+'''checkpoint = next((exp / f'runs/train_{label}').glob('wandb/offline-run-*/files/checkpoint_500.pt'))
cfg = OmegaConf.load(exp / 'inputs/com2.yaml')
'''+text[end:]
text=text.replace("cfg.task.num_envs = 256 if panel == 'blender' else 1024", "cfg.task.num_envs = 256\ncfg.task.max_episode_length = 50000")
text=text.replace('stratify_l0_com_diagnostic','stratify_l0_com_ablation_diagnostic')
text=text.replace('with VecNorm.freeze():', "assert Path(stratify_l0_com_ablation_diagnostic.__file__).parent == exp\nwith VecNorm.freeze():")
(out/'evaluate.py').write_text(text,encoding='utf-8')
shutil.copy2(out.parent/'stage3_height_compare_20260917/record.py',out/'record.py')
for source,target in [(prev/'analyze_com.py','analyze_com.py'),(out.parent/'stage3_height_compare_20260917/analyze.py','analyze_height.py'),(prev/'plot_com.py','plot_com.py')]:
    text=source.read_text(encoding='utf-8').replace("'old'","'com2'").replace("'new'","'com0'").replace('blender/old','blender/com2').replace('blender/new','blender/com0')
    (out/target).write_text(text,encoding='utf-8')
