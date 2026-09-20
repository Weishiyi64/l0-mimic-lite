"""Paired geometry diagnostics. Distinguishes conflict from causal attribution."""
import json
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parent


def distance(point, polygon):
    edge = np.roll(polygon, -1, axis=-2) - polygon
    rel = point[..., None, :] - polygon
    cross = edge[..., 0]*rel[..., 1] - edge[..., 1]*rel[..., 0]
    inside = (cross >= -1e-9).all(-1) | (cross <= 1e-9).all(-1)
    fraction = np.clip((rel*edge).sum(-1)/np.maximum((edge*edge).sum(-1), 1e-9), 0, 1)
    proj = polygon + fraction[..., None]*edge
    dd = np.linalg.norm(point[..., None, :] - proj, axis=-1)
    best = dd.argmin(-1)
    nearest = np.take_along_axis(proj, best[..., None, None], axis=-2)[..., 0, :]
    return np.where(inside, 0, dd.min(-1)), nearest


def select_foot(x, side):
    return x[np.arange(x.shape[0])[:, None], np.arange(x.shape[1])[None, :], side]


def foot_frame(point, polygon):
    center = polygon.mean(-2)
    forward = polygon[..., 0, :] - polygon[..., 3, :]
    theta = np.arctan2(forward[..., 1], forward[..., 0])
    delta = point - center
    return np.stack([np.cos(theta)*delta[..., 0] + np.sin(theta)*delta[..., 1],
                     -np.sin(theta)*delta[..., 0] + np.cos(theta)*delta[..., 1]], -1)


traces = {}
summary = {}
clips = json.loads((root/'blender/com2/height_traces/clips.json').read_text())
horizon = min(len(np.load(root/'blender'/label/'height_traces/batch_00000.npz')['values']) for label in ['com2','com0'])
for label in ['com2', 'com0']:
    directory = root/'blender'/label/'height_traces'
    h = np.load(directory/'batch_00000.npz')
    c = np.load(directory/'com_00000.npz')
    h = {k: v[:horizon] if k in ['values','flags'] else v for k,v in h.items()}
    c = {k: v if k in ['mass','local_com','clip_ids'] else v[:horizon] for k,v in c.items()}
    flags = h['flags']
    ref_contact, actual_contact, alive = flags[..., 0], flags[..., 1], flags[..., 2].all(-1)
    alive[:2] = False
    single = (ref_contact.sum(-1) == 1) & alive
    actual_count = actual_contact.sum(-1)
    ref_side = ref_contact.argmax(-1)
    act_side = actual_contact.argmax(-1)
    correct = (actual_count == 1) & (ref_side == act_side)
    ref_poly = select_foot(c['polygons'][:, :, 0], ref_side)
    act_refside_poly = select_foot(c['polygons'][:, :, 1], ref_side)
    act_poly = select_foot(c['polygons'][:, :, 1], act_side)
    refdist, nearest = distance(c['ref_com'][..., :2], ref_poly)
    nomdist, _ = distance(c['nominal_ref_com'][..., :2], ref_poly)
    actdist, _ = distance(c['actual_com'][..., :2], act_poly)
    refreward = np.exp(-np.maximum(refdist-.01, 0)**2/.08**2)
    actreward = np.exp(-np.maximum(actdist-.01, 0)**2/.08**2)*(actual_count == 1)
    ref_local = foot_frame(c['ref_com'][..., :2], ref_poly)
    actual_local = foot_frame(c['actual_com'][..., :2], act_refside_poly)
    local_delta = actual_local - ref_local
    root_delta = foot_frame(c['root_pair'][:, :, 1, :2], act_refside_poly) - foot_frame(c['root_pair'][:, :, 0, :2], ref_poly)
    near_local = foot_frame(nearest, ref_poly)
    direction = near_local-ref_local
    direction /= np.maximum(np.linalg.norm(direction, axis=-1, keepdims=True), 1e-9)
    inward = (local_delta*direction).sum(-1)
    root_inward = (root_delta*direction).sum(-1)
    swing_side = 1-ref_side
    height_error = select_foot(h['values'][..., 1]-h['values'][..., 0], swing_side)
    actual_swing_contact = select_foot(actual_contact, swing_side)
    data = dict(single=single, correct=correct, actual_count=actual_count, ref_side=ref_side, act_side=act_side,
                refdist=refdist, nomdist=nomdist, actdist=actdist, refreward=refreward, actreward=actreward,
                local_delta=local_delta, root_delta=root_delta, inward=inward, root_inward=root_inward,
                height_error=height_error, actual_swing_contact=actual_swing_contact, clip_ids=c['clip_ids'],
                ref_local=ref_local, actual_local=actual_local)
    traces[label] = data
    np.savez_compressed(root/f'{label}_derived.npz', **data)


def summarize(d, mask):
    count = int(mask.sum())
    if not count:
        return dict(samples=0)
    pct = lambda x: float(x[mask].mean()*100)
    mean = lambda x: float(x[mask].mean())
    conflict = mask & (d['refdist'] > .01)
    matched_conflict = conflict & d['correct']
    result = dict(samples=count,
        reference_outside_polygon_pct=pct(d['refdist'] > 1e-5),
        reference_outside_tolerance_pct=pct(d['refdist'] > .01),
        nominal_reference_outside_tolerance_pct=pct(d['nomdist'] > .01),
        reference_outside_mean_cm=mean(d['refdist'])*100,
        reference_outside_p95_cm=float(np.quantile(d['refdist'][mask], .95)*100),
        reference_reward_mean=mean(d['refreward']), actual_reward_mean=mean(d['actreward']),
        correct_support_pct=pct(d['correct']), wrong_single_support_pct=pct((d['actual_count']==1)&~d['correct']),
        actual_double_support_pct=pct(d['actual_count']==2), actual_flight_pct=pct(d['actual_count']==0),
        support_relative_com_error_cm=mean(np.linalg.norm(d['local_delta'], axis=-1))*100,
        support_relative_root_error_cm=mean(np.linalg.norm(d['root_delta'], axis=-1))*100,
        com_forward_shift_cm=mean(d['local_delta'][..., 0])*100,
        com_lateral_shift_cm=mean(d['local_delta'][..., 1])*100,
        swing_signed_height_cm=mean(d['height_error'])*100,
        swing_wrong_contact_pct=pct(d['actual_swing_contact']))
    if matched_conflict.any():
        result['conflict_correct_support'] = dict(samples=int(matched_conflict.sum()),
            inward_com_shift_mean_cm=float(d['inward'][matched_conflict].mean()*100),
            inward_root_shift_mean_cm=float(d['root_inward'][matched_conflict].mean()*100),
            inward_com_shift_positive_pct=float((d['inward'][matched_conflict] > 0).mean()*100),
            reference_outside_mean_cm=float(d['refdist'][matched_conflict].mean()*100),
            actual_outside_mean_cm=float(d['actdist'][matched_conflict].mean()*100),
            reference_reward_mean=float(d['refreward'][matched_conflict].mean()),
            actual_reward_mean=float(d['actreward'][matched_conflict].mean()))
    return result


common = traces['com2']['single'] & traces['com0']['single']
np.testing.assert_array_equal(traces['com2']['ref_side'][common], traces['com0']['ref_side'][common])
summary['all_reference_single_support'] = {l:summarize(d,common) for l,d in traces.items()}
summary['by_reference_conflict'] = {key:{l:summarize(d,common & condition(d)) for l,d in traces.items()}
    for key,condition in [('outside_tolerance', lambda d:d['refdist']>.01),('within_tolerance',lambda d:d['refdist']<=.01)]}
rows=[]
for i,clip in enumerate(clips):
    mask=common & (traces['com2']['clip_ids'][None,:]==i)
    rows.append(dict(clip, **{l:summarize(d,mask) for l,d in traces.items()}))
summary['motion_counts'] = dict(total=len(clips), with_reference_single_support=sum(r['com0']['samples']>0 for r in rows),
    with_reference_conflict=sum(r['com0'].get('reference_outside_tolerance_pct',0)>0 for r in rows))
summary['selected_motions']=[r for r in rows if any(s in r['motion_path'] for s in ['L0_yoga_24fps_','L0-huanhu_24fps_','L0_huanhu_high_25fps_'])]
(root/'comparison.json').write_text(json.dumps(summary,indent=2))
(root/'per_motion.json').write_text(json.dumps(rows,indent=2))
print(json.dumps(summary,indent=2))
