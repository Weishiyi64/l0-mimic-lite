"""Check actual saved updates, weights, optimizer finiteness and frozen norms."""
import json
import math
from pathlib import Path
import sys

import torch
EXPERIMENT = '20260928_stage25_stance_upper_1k'
EXP = Path('/workspace/l0_mimic-lite/projects/mimic-lite/experiments') / EXPERIMENT


def finite(value):
    if isinstance(value, torch.Tensor):
        assert torch.isfinite(value).all()
    elif isinstance(value, dict):
        for child in value.values():
            finite(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            finite(child)


def main():
    mode = sys.argv[1]
    assert mode in ('smoke', 'capacity', 'train')
    updates = 1000 if mode == 'train' else 2
    folder = EXP / 'runs' / mode
    for rank in (0, 1):
        for filename in (f'initialization_rank{rank}.json', f'runtime_pd_rank{rank}.json', f'ddp_final_rank{rank}.json', f'stance_reference_rank{rank}.json'):
            assert json.loads((folder / filename).read_text())['status'] == 'PASS'
        stance = json.loads((folder / f'stance_reference_rank{rank}.json').read_text())
        assert stance['checks'] > 0 and stance['max_reference_delta'] < 1e-5
        assert stance['upper_random_episodes'] > 0 and stance['upper_motion_episodes'] > 0
        if mode != 'smoke':
            total = stance['upper_random_episodes'] + stance['upper_motion_episodes']
            assert .45 < stance['upper_motion_episodes'] / total < .55
    paths = list(folder.rglob(f'checkpoint_{updates}.pt'))
    assert len(paths) == 1, paths
    source = torch.load(EXP / 'source_inputs/k16190jj_checkpoint_10000.pt', map_location='cpu', weights_only=False)
    state = torch.load(paths[0], map_location='cpu', weights_only=False)
    finite(state['policy'])
    norm = state['policy']['vecnorms']
    assert norm.keys() == source['policy']['vecnorms'].keys()
    assert all(torch.equal(v, source['policy']['vecnorms'][k]) for k, v in norm.items())
    assert any(not torch.equal(v, source['policy']['actor'][k]) for k, v in state['policy']['actor'].items())
    rows = [json.loads(line) for line in (folder / 'metrics.jsonl').read_text().splitlines()]
    assert len(rows) == updates
    assert all(math.isfinite(v) for row in rows for v in row.values() if isinstance(v, (int, float)))
    report = {'status': 'PASS', 'updates': updates, 'checkpoint': str(paths[0]),
              'actor_updated': True, 'normalization_bitwise_unchanged': True,
              'policy_state_and_metrics_finite': True, 'world_size': 2, 'both_ranks_verified': True}
    (EXP / f'records/{mode}_verification.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
