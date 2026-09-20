"""Instrument an isolated copy of the canonical evaluator, with exact anchors."""
from pathlib import Path
root = Path('/workspace/l0_mimic-lite')
src = root / 'projects/mimic-lite/scripts/stratify_l0_motions.py'
dst = Path('/experiment/stratify_l0_com_ablation_diagnostic.py')
assert not dst.exists()
text = src.read_text()
changes = {
    '    num_envs = int(env.num_envs)\n': '    num_envs = int(env.num_envs)\n    from com_probe import ComProbe as HeightProbe\n    probe = HeightProbe(env, command, foot_body_names, foot_body_indices, clips)\n',
    '            carry = env.reset()\n': '            torch.manual_seed(int(cfg.seed) + start)\n            carry = env.reset()\n',
    '            for _ in range(max_steps):\n': '            probe.begin(start, batch, valid_count, max_steps)\n            for _ in range(max_steps):\n',
    '                active = ~finished\n': '                active = ~finished\n                probe.sample(active)\n',
    '            valid_clip_ids = batch[:valid_count]\n': '            probe.end()\n            valid_clip_ids = batch[:valid_count]\n',
}
for old, new in changes.items():
    assert text.count(old) == 1, old
    text = text.replace(old, new)
dst.write_text(text)
print(dst)
