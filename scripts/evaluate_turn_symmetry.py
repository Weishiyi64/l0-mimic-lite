"""Measure ONNX reflection error and paired left/right sim2sim yaw tracking.

Uses the deployment viewer's observation, PD, torque limits and step ordering.
No training parameters or policy files are modified.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('MPLBACKEND', 'Agg')
import numpy as np
import mujoco
import onnxruntime as ort
from scripts import sim2sim_l0 as deploy


def mirror_map(names):
    index = np.arange(len(names))
    sign = np.ones(len(names))
    for i, name in enumerate(names):
        other = name.replace('left_', 'right_', 1) if name.startswith('left_') else name.replace('right_', 'left_', 1)
        index[i] = names.index(other)
        if any(axis in name for axis in ('roll', 'yaw')):
            sign[i] = -1
    return index, sign


def mirror_observation(obs, names, history):
    n = len(names)
    result = obs.reshape(history, 9 + 3*n).copy()
    result[:, [0, 2, 4, 7, 8]] *= -1
    index, sign = mirror_map(names)
    for start in (9, 9+n, 9+2*n):
        result[:, start:start+n] = result[:, start:start+n][:, index] * sign
    return result.reshape(obs.shape)


def session(path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    return ort.InferenceSession(path, sess_options=options, providers=['CPUExecutionProvider'])


def reflection_check(path, names, history, samples=1000):
    policy = session(path)
    rng = np.random.default_rng(42)
    index, sign = mirror_map(names)
    max_error = squared_error = action_max = 0.
    for _ in range(samples):
        frames = rng.normal(0, .3, (history, 9 + 3*len(names))).astype(np.float32)
        frames[:, 5] = -1
        frames[:, 8] = rng.uniform(-3.14, 3.14)
        obs = frames.reshape(1, -1)
        left = policy.run(None, {'obs': obs})[0].reshape(-1)
        right = policy.run(None, {'obs': mirror_observation(obs, names, history)})[0].reshape(-1)
        error = right - left[index]*sign
        max_error = max(max_error, float(np.max(np.abs(error))))
        squared_error += float(error @ error)
        action_max = max(action_max, float(np.max(np.abs(left))))
    return {'samples': samples, 'max_abs_action_error': max_error,
            'rms_action_error': (squared_error/(samples*len(names)))**.5,
            'max_abs_action': action_max}


def rollout(job):
    policy_path, xml_path, yaw_command, seed, direction, stand_s, run_s, transient_s = job
    with contextlib.redirect_stdout(io.StringIO()):
        names, default, default_mj, kp, kd, scales, history_len = deploy.load_policy_metadata(policy_path, deploy.JOINT_ORDER_MJ)
    policy = session(policy_path)
    model = mujoco.MjModel.from_xml_path(xml_path)
    model.opt.timestep = deploy.SIMULATION_DT
    compiled = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(model.njnt) if model.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE]
    if compiled != deploy.JOINT_ORDER_MJ or model.nu != len(compiled):
        raise ValueError('Deployment XML joint/actuator layout mismatch')
    data = mujoco.MjData(model)
    # Mirror finite perturbations exactly; seed 0 matches the viewer's reset.
    if seed:
        rng = np.random.default_rng(seed)
        data.qpos[3:7] = deploy.quaternion_from_euler(*rng.normal(0, .01, 3))
        data.qpos[7:] += rng.normal(0, .01, len(default))
        data.qvel[:] = rng.normal(0, .01, model.nv)
    if direction < 0:
        index, sign = mirror_map(deploy.JOINT_ORDER_MJ)
        data.qpos[1] *= -1
        data.qpos[3:7] *= [1, -1, 1, -1]
        data.qpos[7:] = data.qpos[7:][index]*sign
        data.qvel[:3] *= [1, -1, 1]
        data.qvel[3:6] *= [-1, 1, -1]
        data.qvel[6:] = data.qvel[6:][index]*sign
    mujoco.mj_forward(model, data)
    n = len(names)
    frame_size = 9 + 3*n
    history = np.zeros((history_len, frame_size), dtype=np.float32)
    actions = np.zeros(n, dtype=np.float32)
    target = default_mj.copy()
    tn_groups = deploy.build_tn_groups(deploy.JOINT_ORDER_MJ)
    policy_index = np.array([deploy.JOINT_ORDER_MJ.index(name) for name in names])
    mj_index = np.array([names.index(name) for name in deploy.JOINT_ORDER_MJ])
    dt = deploy.SIMULATION_DT * deploy.CONTROL_DECIMATION
    total_steps = round((stand_s+run_s)/dt)
    records = []
    fall_time = None
    torque_filter_alpha = np.exp(-deploy.SIMULATION_DT / deploy.TORQUE_FILTER_TC)
    filtered_torque = np.zeros(model.nu, dtype=np.float64)
    for step in range(total_steps):
        t = step*dt
        cmd = np.array([0., 0., direction*yaw_command if t >= stand_s else 0.])
        for _ in range(deploy.CONTROL_DECIMATION):
            torque = deploy.pd_control(target, data.qpos[7:], kp, np.zeros_like(kd), data.qvel[6:], kd)
            torque = deploy.apply_tn_limits_numpy(torque, data.qvel[6:], tn_groups)
            filtered_torque[:deploy.NUM_LEG_JOINTS] = (
                torque_filter_alpha * filtered_torque[:deploy.NUM_LEG_JOINTS]
                + (1.0 - torque_filter_alpha) * torque[:deploy.NUM_LEG_JOINTS]
            )
            filtered_torque[deploy.NUM_LEG_JOINTS:] = torque[deploy.NUM_LEG_JOINTS:]
            data.ctrl[:] = filtered_torque
            mujoco.mj_step(model, data)
        frame = np.zeros(frame_size, dtype=np.float32)
        frame[:3] = scales['ang_vel'] * data.qvel[3:6]
        frame[3:6] = deploy.quat_rotate_inverse_np(data.qpos[3:7], np.array([0., 0., -1.]))
        frame[6:9] = scales['commands'] * cmd
        frame[9:9+n] = scales['dof_pos'] * (data.qpos[7:][policy_index] - default)
        frame[9+n:9+2*n] = scales['dof_vel'] * data.qvel[6:][policy_index]
        frame[9+2*n:] = actions
        if step == 0:
            history[:] = frame
        else:
            history[:-1] = history[1:]
            history[-1] = frame
        actions = policy.run(None, {'obs': history.reshape(1,-1)})[0].reshape(-1)
        if not np.isfinite(actions).all() or not np.isfinite(data.qpos).all():
            raise RuntimeError('Nonfinite policy or simulation state')
        target = (actions*scales['action'] + default)[mj_index]
        roll, pitch, yaw = deploy.euler_from_quaternion(data.qpos[3:7])
        # Free-joint angular velocity is body-local; rotate to world for yaw tracking.
        omega_world = deploy.quat_rotate_inverse_np(deploy.quaternion_conjugate(data.qpos[3:7]), data.qvel[3:6])
        fell = data.qpos[2] < .22 or abs(roll) > 1. or abs(pitch) > 1.
        if fell and fall_time is None:
            fall_time = float(data.time)
        records.append([data.time, cmd[2], omega_world[2], *data.qpos[:3], roll, pitch,
                        *data.qpos[3:7], *data.qpos[7:], *data.qvel])
        if fell:
            break
    trace = np.asarray(records)
    steady = (trace[:,0] >= stand_s+transient_s) & (trace[:,1] != 0)
    valid = trace[steady]
    active = trace[trace[:,1] != 0]
    stats = {'magnitude': yaw_command, 'direction': direction, 'seed': seed,
             'fell': fall_time is not None, 'fall_time_s': fall_time,
             'completed_s': float(trace[-1,0]), 'steady_samples': int(len(valid)),
             'mean_yaw_rate': float(valid[:,2].mean()) if len(valid) else None,
             'yaw_rmse': float(np.sqrt(np.mean((valid[:,2]-direction*yaw_command)**2))) if len(valid) else None,
             'yaw_std': float(valid[:,2].std()) if len(valid) else None,
             'max_abs_roll_deg': float(np.rad2deg(np.abs(active[:,6]).max())) if len(active) else None,
             'xy_displacement_m': float(np.linalg.norm(active[-1,3:5]-active[0,3:5])) if len(active) else None}
    return stats, trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--policy', type=Path, required=True)
    parser.add_argument('--xml', type=Path, default=ROOT/deploy.XML_PATH)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--rates', type=float, nargs='+', default=[.5, 1., 1.5, 2., 2.5, 3.14])
    parser.add_argument('--seeds', type=int, default=5)
    parser.add_argument('--stand-s', type=float, default=2.)
    parser.add_argument('--run-s', type=float, default=15.)
    parser.add_argument('--transient-s', type=float, default=3.)
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with contextlib.redirect_stdout(io.StringIO()):
        names, _, _, _, _, _, history = deploy.load_policy_metadata(str(args.policy), deploy.JOINT_ORDER_MJ)
    reflection = reflection_check(str(args.policy), names, history)
    print('POLICY_REFLECTION', json.dumps(reflection), flush=True)
    jobs = [(str(args.policy.resolve()),str(args.xml.resolve()),rate,seed,direction,args.stand_s,args.run_s,args.transient_s)
            for rate in args.rates for seed in range(args.seeds) for direction in (1,-1)]
    results = []
    traces = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i,(stats,trace) in enumerate(pool.map(rollout, jobs)):
            results.append(stats)
            key = f"rate{stats['magnitude']}_seed{stats['seed']}_dir{stats['direction']}"
            traces[key] = trace
            print(f"{i+1}/{len(jobs)}", json.dumps(stats), flush=True)
    np.savez_compressed(args.output/'traces.npz', **traces)
    summary = []
    for rate in args.rates:
        rows = [r for r in results if r['magnitude']==rate]
        # Only compare steady tracking for pairs where both directions survived.
        seeds = [seed for seed in range(args.seeds) if all(not r['fell'] and r['mean_yaw_rate'] is not None for r in rows if r['seed']==seed)]
        left = [r['mean_yaw_rate'] for r in rows if r['seed'] in seeds and r['direction']==1]
        right = [r['mean_yaw_rate'] for r in rows if r['seed'] in seeds and r['direction']==-1]
        summary.append({'command_abs':rate,'surviving_pairs':len(seeds),
                        'left_falls':sum(r['fell'] for r in rows if r['direction']==1),
                        'right_falls':sum(r['fell'] for r in rows if r['direction']==-1),
                        'mean_left_yaw':float(np.mean(left)) if left else None,
                        'mean_right_yaw':float(np.mean(right)) if right else None,
                        'mean_paired_abs_asymmetry':float(np.mean(np.abs(np.array(left)+np.array(right)))) if left else None,
                        'relative_asymmetry_pct':float(100*np.mean(np.abs(np.array(left)+np.array(right)))/rate) if left else None})
    report = {'policy':str(args.policy.resolve()),'policy_sha256':hashlib.sha256(args.policy.read_bytes()).hexdigest(),
              'xml':str(args.xml.resolve()),'xml_sha256':hashlib.sha256(args.xml.read_bytes()).hexdigest(),
              'mujoco_version':mujoco.__version__,'onnxruntime_version':ort.__version__,
              'protocol':vars(args)|{'policy':str(args.policy),'xml':str(args.xml),'output':str(args.output)},
              'reflection':reflection,'summary':summary,'runs':results,
              'trace_columns':['time','cmd_yaw','world_omega_z','x','y','z','roll','pitch','qw','qx','qy','qz'] +
                              ['q_'+n for n in deploy.JOINT_ORDER_MJ] + ['v_'+str(i) for i in range(27)]}
    (args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    with (args.output/'summary.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=summary[0].keys());writer.writeheader();writer.writerows(summary)
    print('SUMMARY',json.dumps(summary),flush=True)


if __name__=='__main__':
    main()
