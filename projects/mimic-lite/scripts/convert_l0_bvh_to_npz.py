"""Convert Blender L0 robot BVHs to MuJoCo motion NPZ (50 Hz by default).

Supports the L0 export convention: animated base (optionally below identity
__0), joint-named bones, metres, Z-up, and position channels containing OFFSET.
This is not a general human BVH retargeter.

Preserves motion speed and source hinge angles without clipping. Non-hinge BVH
rotation components cannot be represented by a robot hinge: their projection
residuals are reported. This is not contact/OCP certification or simulation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import mujoco
import numpy as np


JOINT_NAME_ALIASES = {'left_eblow_roll_joint': 'left_elbow_roll_joint'}


def rotation(values, channels):
    result = []
    for row in values:
        q = np.array([1., 0., 0., 0.])
        for channel, value in zip(channels, row):
            if channel.endswith('rotation'):
                half_angle = np.deg2rad(value) / 2
                r = np.zeros(4)
                r[0] = np.cos(half_angle)
                r['XYZ'.index(channel[0]) + 1] = np.sin(half_angle)
                product = np.empty(4)
                mujoco.mju_mulQuat(product, q, r)
                q = product
        result.append(q / np.linalg.norm(q))
    return np.asarray(result)


def parse(path):
    lines = path.read_text(encoding='utf-8-sig').splitlines()
    nodes, current, column, expected_frames = {}, None, 0, None
    for line in lines:
        fields = line.strip().split()
        if not fields:
            continue
        if fields[0] in ('ROOT', 'JOINT'):
            current = fields[1]
            if current in nodes:
                raise ValueError(f'duplicate node: {current}')
            nodes[current] = {'is_root': fields[0] == 'ROOT'}
        elif fields[0] == 'End':
            current = None
        elif fields[0] == 'OFFSET' and current:
            nodes[current]['offset'] = np.asarray(fields[1:], dtype=float)
        elif fields[0] == 'CHANNELS':
            count = int(fields[1])
            if count != len(fields[2:]):
                raise ValueError('invalid channel count')
            nodes[current].update(channels=fields[2:], column=column)
            column += count
        elif fields[0] == 'Frames:':
            expected_frames = int(fields[1])
    start = next(i for i, line in enumerate(lines) if line.strip().startswith('Frame Time:'))
    dt = float(lines[start].split(':')[1])
    values = np.loadtxt(lines[start + 1:], ndmin=2)
    if values.shape != (expected_frames, column) or len(values) < 2:
        raise ValueError(f'invalid frame matrix: {values.shape}')
    if not np.isfinite(dt) or dt <= 0 or not np.isfinite(values).all():
        raise ValueError('non-finite motion or invalid frame time')
    for name, node in nodes.items():
        begin = node['column']
        node['values'] = values[:, begin:begin + len(node['channels'])]
        node['quat'] = rotation(node['values'], node['channels'])
        pos = np.tile(node['offset'], (len(values), 1))
        for i, ch in enumerate(node['channels']):
            if ch.endswith('position'):
                pos[:, 'XYZ'.index(ch[0])] = node['values'][:, i]
        node['position'] = pos
    return nodes, dt, len(values)


def slerp(time, source_time, quats):
    quats = quats.copy()
    for i in range(1, len(quats)):
        if quats[i] @ quats[i - 1] < 0:
            quats[i] *= -1
    result = []
    for value in time:
        i = int(np.clip(np.searchsorted(source_time, value, side='right') - 1, 0, len(quats) - 2))
        u = np.clip((value - source_time[i]) / (source_time[i + 1] - source_time[i]), 0, 1)
        a, b = quats[i:i + 2]
        angle = np.arccos(np.clip(a @ b, -1, 1))
        q = ((1 - u) * a + u * b if angle < 1e-6 else
             (np.sin((1 - u) * angle) * a + np.sin(u * angle) * b) / np.sin(angle))
        result.append(q / np.linalg.norm(q))
    return np.asarray(result)


def sole_heights(model, qpos):
    data = mujoco.MjData(model)
    geoms = [i for i in range(model.ngeom) if
             'foot' in (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or '')
             and model.geom_type[i] == mujoco.mjtGeom.mjGEOM_CAPSULE]
    if not geoms:
        raise ValueError('L0 foot capsule geoms are required')
    result = []
    for row in qpos:
        data.qpos[:] = row
        mujoco.mj_forward(model, data)
        result.append([data.geom_xpos[g, 2] - abs(data.geom_xmat[g].reshape(3, 3)[2, 2])
                       * model.geom_size[g, 1] - model.geom_size[g, 0] for g in geoms])
    return np.asarray(result)


def convert(path, output, model, model_hash, fps, max_root_z_shift=0.02):
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError('fps must be finite and positive')
    if not np.isfinite(max_root_z_shift) or max_root_z_shift < 0:
        raise ValueError('max_root_z_shift must be finite and nonnegative')
    nodes, dt, source_frames = parse(path)
    aliases = {}
    for source, canonical in JOINT_NAME_ALIASES.items():
        if source in nodes:
            if canonical in nodes:
                raise ValueError(f'ambiguous joint names: {source} and {canonical}')
            nodes[canonical] = nodes.pop(source)
            aliases[source] = canonical
    required = {'base'} | {
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i)
        for i in range(model.njnt) if model.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE
    }
    missing = required - nodes.keys()
    if missing:
        raise ValueError(f'missing L0 BVH nodes: {sorted(missing)}')
    if '__0' in nodes:
        np.testing.assert_allclose(nodes['__0']['position'], 0, atol=1e-6)
        np.testing.assert_allclose(nodes['__0']['quat'], np.tile([1.,0,0,0], (source_frames,1)), atol=1e-6)
    elif not nodes['base']['is_root']:
        raise ValueError('expected ROOT base or an identity __0 wrapper')
    # This export convention writes OFFSET into position channels already.
    position_errors = [np.max(abs(n['position'] - n['offset'])) for name,n in nodes.items()
                       if name not in ('__0','base') and not name.endswith('.001')]
    if max(position_errors) > 2e-5:
        raise ValueError('unexpected animated link translations or BVH position convention')
    neutral = mujoco.MjData(model)
    mujoco.mj_forward(model, neutral)
    joint_ids = [i for i in range(model.njnt) if model.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE]
    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) for i in joint_ids]
    if len(names) != 21 or model.nq != 28 or model.nv != 27:
        raise ValueError('expected the 21-hinge L0 model with one free root')
    angles, mapping, warnings = [], [], []
    for name,jid in zip(names,joint_ids):
        axis = neutral.xaxis[jid].copy()
        q = nodes[name]['quat']
        projection = q[:, 1:] @ axis
        theta = np.unwrap(2 * np.arctan2(projection, q[:, 0]))
        residual = np.rad2deg(2 * np.arcsin(np.clip(np.linalg.norm(
            q[:, 1:] - projection[:, None] * axis, axis=1), 0, 1)))
        lo,hi = model.jnt_range[jid]
        violation = np.maximum.reduce([lo-theta, theta-hi, np.zeros_like(theta)])
        entry = dict(joint=name, axis_bvh=axis.tolist(),
                     source_angle_range_deg=np.rad2deg([theta.min(),theta.max()]).tolist(),
                     model_range_deg=np.rad2deg([lo,hi]).tolist(),
                     max_off_axis_residual_deg=float(residual.max()),
                     max_limit_excess_deg=float(np.rad2deg(violation.max())),
                     source_limit_excess_frames=int(np.count_nonzero(violation > 1e-4)))
        if residual.max() > 2:
            warnings.append(dict(kind='hinge_projection', joint=name, max_residual_deg=float(residual.max())))
        if violation.max() > 1e-4:
            warnings.append(dict(kind='joint_limit_exceeded_preserved', joint=name,
                                 max_excess_deg=float(np.rad2deg(violation.max()))))
        angles.append(theta)
        mapping.append(entry)
    source_qpos = np.column_stack([nodes['base']['position'],nodes['base']['quat'],np.asarray(angles).T])
    source_time = np.arange(source_frames) * dt
    time = np.arange(round(source_time[-1]*fps)+1) / fps
    if len(time) < 2:
        raise ValueError('motion is too short for at least two frames at the target fps')
    qpos = np.column_stack([np.interp(time,source_time,source_qpos[:,j]) for j in range(model.nq)])
    qpos[:,3:7] = slerp(time,source_time,source_qpos[:,3:7])
    heights = sole_heights(model,qpos)
    z_shift = -float(heights[0].min())
    if abs(z_shift) > max_root_z_shift:
        raise ValueError(
            f'unexpected first-frame floor alignment: {z_shift} m exceeds '
            f'--max-root-z-shift={max_root_z_shift} m'
        )
    qpos[:,2] += z_shift
    heights += z_shift
    qvel = np.empty((len(time),model.nv))
    for i in range(len(time)):
        a,b = max(0,i-1),min(len(time)-1,i+1)
        mujoco.mj_differentiatePos(model,qvel[i],time[b]-time[a],qpos[a],qpos[b])
    if not np.isfinite(qpos).all() or not np.isfinite(qvel).all():
        raise ValueError('non-finite converted data')
    np.testing.assert_allclose(np.linalg.norm(qpos[:,3:7],axis=1),1,atol=1e-7)
    packed = qpos.astype(np.float32)
    filename = output / (path.stem + '.npz')
    np.savez_compressed(filename,qpos=packed,qvel=qvel.astype(np.float32),
        fps=np.array([fps]),source_fps=np.array([1/dt]),temporal_scale=np.array([1.]),
        root_pos=packed[:,:3],root_quat_w=packed[:,3:7],root_quat=packed[:,3:7],
        joint_pos=packed[:,7:],joint_vel=qvel[:,6:].astype(np.float32),
        joint_names=np.asarray(names),time_s=time,source_sha256=np.array([hashlib.sha256(path.read_bytes()).hexdigest()]),
        root_z_alignment_m=np.array([z_shift]),model_xml_sha256=np.array([model_hash]))
    # Verify the serialized artifact, not only the in-memory arrays.
    with np.load(filename,allow_pickle=False) as loaded:
        np.testing.assert_array_equal(loaded['qpos'],packed)
        np.testing.assert_array_equal(loaded['joint_pos'],loaded['qpos'][:,7:])
        np.testing.assert_allclose(np.diff(loaded['time_s']),1/fps,atol=1e-12)
        for key in loaded.files:
            if loaded[key].dtype.kind in 'fc':
                assert np.isfinite(loaded[key]).all(),key
    report = dict(source=path.name,output=filename.name,source_frames=source_frames,
                  root_convention='identity___0' if '__0' in nodes else 'base',joint_name_aliases=aliases,
                  source_fps=1/dt,source_duration_s=float(source_time[-1]),fps=fps,frames=len(time),
                  sampled_duration_s=float(time[-1]),end_time_difference_s=float(time[-1]-source_time[-1]),
                  temporal_scale=1.,root_z_alignment_m=z_shift,
                  max_root_z_shift_m=max_root_z_shift,min_sole_height_m=float(heights.min()),
                  max_sole_height_m=float(heights.max()),max_off_axis_residual_deg=max(x['max_off_axis_residual_deg'] for x in mapping),
                  joint_limits_clipped=False,ocp_optimized=False,contact_certified=False,
                  warnings=warnings,joint_mapping=mapping,npz_sha256=hashlib.sha256(filename.read_bytes()).hexdigest())
    (output/'reports'/f'{path.stem}.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True, help='One BVH or a directory of BVHs (non-recursive)')
    parser.add_argument('--output', type=Path, required=True, help='Output directory; existing motion files are rejected')
    parser.add_argument('--model', type=Path,
                        default=Path(__file__).resolve().parents[3] / 'l0_v5_description/mjcf/l0.xml',
                        help='L0 MJCF; defaults to the model shipped in this repository')
    parser.add_argument('--fps', type=float, default=50., help='Target frame rate; motion speed is preserved')
    parser.add_argument('--max-root-z-shift', type=float, default=.02,
                        help='Reject a larger absolute first-frame floor-alignment shift (metres; default: 0.02)')
    args = parser.parse_args()
    if not np.isfinite(args.fps) or args.fps <= 0:
        raise ValueError('fps must be finite and positive')
    source = args.input.expanduser()
    output = args.output.expanduser()
    model_path = args.model.expanduser()
    if source.is_file():
        sources = [source] if source.suffix.lower() == '.bvh' else []
    elif source.is_dir():
        sources = sorted(p for p in source.iterdir() if p.is_file() and p.suffix.lower() == '.bvh')
    else:
        raise FileNotFoundError(f'input not found: {source}')
    if not sources:
        raise ValueError('no BVH files found')
    if any((output/(p.stem+'.npz')).exists() for p in sources):
        raise FileExistsError('output motions already exist; select a fresh --output directory')
    (output/'reports').mkdir(parents=True,exist_ok=True)
    model = mujoco.MjModel.from_xml_path(str(model_path))
    model_hash = hashlib.sha256(model_path.read_bytes()).hexdigest()
    results = []
    for path in sources:
        report = convert(path,output,model,model_hash,args.fps,args.max_root_z_shift)
        results.append(report)
        print(f'{path.name}: {report["source_frames"]} -> {report["frames"]} frames, '
              f'{report["sampled_duration_s"]:.2f}s @ {args.fps:g} fps, warnings={len(report["warnings"])}',flush=True)
    summary = dict(fps=args.fps,converted_count=len(results),model_xml_sha256=model_hash,
        units='metres, radians; root quaternion wxyz; qvel uses MuJoCo free-joint convention',
        interpolation='linear root translation and unwrapped hinge angles; SLERP root quaternion',
        position_convention='absolute local position channels (OFFSET already included)',
        euler_convention='intrinsic rotations in listed BVH channel order',
        joint_limit_policy='preserve source hinge angles without clipping; report violations',
        root_alignment='one constant vertical offset per clip, aligning first-frame lowest sole to z=0',
        motions=results)
    (output/'conversion_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print('CONVERSION_COMPLETE',output,flush=True)


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8',errors='replace')
    main()
