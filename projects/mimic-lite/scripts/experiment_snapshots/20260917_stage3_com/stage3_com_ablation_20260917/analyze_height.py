"""Paired first-episode comparison; SI input, cm output."""
import json
from pathlib import Path
import sys
import numpy as np

root = Path(sys.argv[1])
panels = sys.argv[2:] or ['blender', 'full']


def stats(errors, wrong_contact):
    x = np.concatenate(errors) if errors else np.empty(0)
    c = np.concatenate(wrong_contact) if wrong_contact else np.empty(0)
    if not x.size:
        return {'samples': 0}
    return dict(samples=int(x.size), signed_mean_cm=float(x.mean()*100),
                positive_error_mean_cm=float(np.maximum(x, 0).mean()*100),
                absolute_mean_cm=float(np.abs(x).mean()*100),
                rms_cm=float(np.sqrt(np.mean(x*x))*100),
                positive_p95_cm=float(np.quantile(np.maximum(x, 0), .95)*100),
                over_3cm_pct=float((x > .03).mean()*100),
                over_5cm_pct=float((x > .05).mean()*100),
                under_3cm_pct=float((x < -.03).mean()*100),
                wrong_contact_pct=float(c.mean()*100))


for panel in panels:
    dirs = {label: root / panel / label for label in ['com2', 'com0']}
    results = {label: json.loads((p / 'results.json').read_text()) for label, p in dirs.items()}
    clips = json.loads((dirs['com2'] / 'height_traces/clips.json').read_text())
    assert clips == json.loads((dirs['com0'] / 'height_traces/clips.json').read_text())
    collections = {kind: {label: [[], []] for label in dirs} for kind in ['all_surviving', 'common_surviving']}
    clip_data = {label: {i: [[], []] for i in range(len(clips))} for label in dirs}
    old_batches = sorted((dirs['com2'] / 'height_traces').glob('batch_*.npz'))
    assert [p.name for p in old_batches] == [p.name for p in sorted((dirs['com0'] / 'height_traces').glob('batch_*.npz'))]
    max_reference_delta = 0.0
    for old_batch in old_batches:
        traces = {label: np.load(p / 'height_traces' / old_batch.name) for label, p in dirs.items()}
        np.testing.assert_array_equal(traces['com2']['clip_ids'], traces['com0']['clip_ids'])
        n = min(len(t['values']) for t in traces.values())
        common_alive = traces['com2']['flags'][:n, :, :, 2] & traces['com0']['flags'][:n, :, :, 2]
        # Reset boundary has two frames of reference-history settling. Exclude
        # exactly 40 ms for both policies and both panels, never cherry-pick by error.
        common_alive[:2] = False
        for label, trace in traces.items():
            v, f = trace['values'], trace['flags']
            f[:2, :, :, 2] = False
            single = f[:, :, :, 0].sum(axis=2) == 1
            swing = single[:, :, None] & ~f[:, :, :, 0] & (v[:, :, :, 0] >= .02)
            error = v[:, :, :, 1] - v[:, :, :, 0]
            valid = swing & f[:, :, :, 2]
            collections['all_surviving'][label][0].append(error[valid])
            collections['all_surviving'][label][1].append(f[:, :, :, 1][valid])
            common = swing[:n] & common_alive
            collections['common_surviving'][label][0].append(error[:n][common])
            collections['common_surviving'][label][1].append(f[:n, :, :, 1][common])
            for clip_id in np.unique(trace['clip_ids']):
                selected = trace['clip_ids'] == clip_id
                mask = common[:, selected]
                clip_data[label][int(clip_id)][0].append(error[:n, selected][mask])
                clip_data[label][int(clip_id)][1].append(f[:n, :, :, 1][:, selected][mask])
        # Reference motion timing must agree before comparing paired heights.
        ref_delta = np.abs(traces['com2']['values'][:n, :, :, 0] - traces['com0']['values'][:n, :, :, 0])
        max_reference_delta = max(max_reference_delta, float(ref_delta[common_alive].max(initial=0)))
        assert max_reference_delta < 1e-4, max_reference_delta
        np.testing.assert_array_equal(traces['com2']['flags'][:n, :, :, 0][common_alive], traces['com0']['flags'][:n, :, :, 0][common_alive])
    summary = {'panel': panel, 'reference_height_max_delta_m': max_reference_delta,
               'height': {kind: {label: stats(*values) for label, values in labels.items()} for kind, labels in collections.items()}}
    summary['completion'] = {}
    for label, data in results.items():
        rows = data['clips']
        summary['completion'][label] = dict(clips=len(rows), trials=sum(r['trials'] for r in rows),
            successes=sum(r['successes'] for r in rows),
            trial_success_pct=100*sum(r['successes'] for r in rows)/sum(r['trials'] for r in rows),
            completion_pass=sum(r['completion_rate'] >= .8 for r in rows),
            mastered=sum(r['role'] == 'mastered' for r in rows),
            mean_foot_rms_cm=100*float(np.mean([r['foot_endpoint_error_rms'] for r in rows])),
            termination_counts={key: sum(r['termination_counts'].get(key, 0) for r in rows)
                                for key in sorted({k for r in rows for k in r['termination_counts']})})
    per_clip = []
    for i, clip in enumerate(clips):
        row = dict(clip)
        for label in dirs:
            row[label] = stats(*clip_data[label][i])
            row[label]['completion_rate'] = results[label]['clips'][i]['completion_rate']
            row[label]['foot_rms_cm'] = 100*results[label]['clips'][i]['foot_endpoint_error_rms']
        per_clip.append(row)
    applicable = [r for r in per_clip if r['com2']['samples'] > 0 and r['com0']['samples'] > 0]
    deltas = np.array([r['com0']['positive_error_mean_cm']-r['com2']['positive_error_mean_cm'] for r in applicable])
    rng = np.random.default_rng(42)
    means = np.array([rng.choice(deltas, len(deltas), replace=True).mean() for _ in range(2000)]) if len(deltas) else np.array([np.nan])
    summary['paired_clips'] = dict(with_single_support=len(applicable), improved=int((deltas < 0).sum()),
        worsened=int((deltas > 0).sum()), mean_positive_error_delta_cm=float(deltas.mean()) if len(deltas) else None,
        descriptive_bootstrap95_delta_cm=np.quantile(means, [.025, .975]).tolist())
    (root / panel / 'comparison.json').write_text(json.dumps(summary, indent=2))
    (root / panel / 'per_clip_comparison.json').write_text(json.dumps(per_clip, indent=2))
    print(json.dumps(summary, indent=2))
