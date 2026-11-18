"""Reproduce turn/stop behavior with the deployment controller and log its state."""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLBACKEND", "Agg")
import mujoco
import numpy as np
from scripts import sim2sim_l0 as deploy
from scripts.evaluate_turn_symmetry import session


def simulate(policy_path, rate, turn_s, seed, perturb=False, ramp_s=0., keep=False):
  with contextlib.redirect_stdout(io.StringIO()):
    names, nominal, nominal_mj, kp, kd, scales, history_len = deploy.load_policy_metadata(
      str(policy_path), deploy.JOINT_ORDER_MJ,
    )
  policy = session(str(policy_path))
  model = mujoco.MjModel.from_xml_path(str(ROOT / deploy.XML_PATH))
  model.opt.timestep = deploy.SIMULATION_DT
  data = mujoco.MjData(model)
  if perturb:
    with contextlib.redirect_stdout(io.StringIO()):
      deploy.apply_training_startup_perturbation(model, data, seed, False)
  mujoco.mj_forward(model, data)
  feet = [model.body(f"{s}_ankle_roll_link").id for s in ("left", "right")]
  base = model.body("base_link").id
  geom = [[model.geom(f"{s}_foot{i}_collision").id for i in range(1, 5)] for s in ("left", "right")]
  foot_map = {g: (f, j) for f, gs in enumerate(geom) for j, g in enumerate(gs)}
  tn = deploy.build_tn_groups(deploy.JOINT_ORDER_MJ)
  n = len(names)
  history = np.zeros((history_len, 9 + 3 * n), np.float32)
  action = np.zeros(n, np.float32)
  target = nominal_mj.copy()
  torque_filtered = np.zeros(n)
  alpha = np.exp(-model.opt.timestep / deploy.TORQUE_FILTER_TC)
  force = np.zeros(6)
  stop = 2. + turn_s
  duration = stop + 4.
  records, positions, velocities, targets, actions, torques, snapshots = [], [], [], [], [], [], []
  previous = np.zeros(2, dtype=bool)
  air = np.zeros(2)
  landings = []
  fell = False
  for step in range(round(duration / .02)):
    t = step * .02
    yaw_command = rate if 2. <= t < stop else 0.
    if ramp_s and stop <= t < stop + ramp_s:
      yaw_command = rate * (1. - (t - stop) / ramp_s)
    cmd = np.array([0., 0., yaw_command])
    if step == 0:
      frame = deploy.build_policy_observation(data, names, nominal, scales, cmd, action)
      history[:] = frame
      action = policy.run(None, {"obs": history.reshape(1, -1)})[0].reshape(-1)
      target = deploy.isaac_to_mj(action * scales["action"] + nominal, names, deploy.JOINT_ORDER_MJ)
    for _ in range(deploy.CONTROL_DECIMATION):
      demand = deploy.pd_control(target, data.qpos[7:], kp, np.zeros_like(kd), data.qvel[6:], kd)
      torque = deploy.apply_tn_limits_numpy(demand, data.qvel[6:], tn)
      torque_filtered[:deploy.NUM_LEG_JOINTS] = (
        alpha * torque_filtered[:deploy.NUM_LEG_JOINTS]
        + (1. - alpha) * torque[:deploy.NUM_LEG_JOINTS]
      )
      torque_filtered[deploy.NUM_LEG_JOINTS:] = torque[deploy.NUM_LEG_JOINTS:]
      data.ctrl[:] = torque_filtered
      mujoco.mj_step(model, data)
    # Match the viewer: apply the previous target for a control interval, then
    # append the new observation/command and infer the next target.
    frame = deploy.build_policy_observation(data, names, nominal, scales, cmd, action)
    history[:-1] = history[1:]
    history[-1] = frame
    action = policy.run(None, {"obs": history.reshape(1, -1)})[0].reshape(-1)
    target = deploy.isaac_to_mj(action * scales["action"] + nominal, names, deploy.JOINT_ORDER_MJ)
    roll, pitch, yaw = deploy.euler_from_quaternion(data.qpos[3:7])
    yawq = deploy.yaw_quat_np(data.qpos[3:7])
    rotate = lambda v: deploy.quat_rotate_inverse_np(yawq, v)
    vel = rotate(data.qvel[:3])
    foot_delta = rotate(data.xpos[feet[1]] - data.xpos[feet[0]])
    foot_mid = (data.xpos[feet[0]] + data.xpos[feet[1]]) / 2
    base_offset = rotate(data.qpos[:3] - foot_mid)
    com_offset = rotate(data.subtree_com[base] - foot_mid)
    foot_yaw, foot_roll = [], []
    for body in feet:
      matrix = data.xmat[body].reshape(3, 3)
      angle = np.arctan2(matrix[1, 0], matrix[0, 0]) - yaw
      foot_yaw.append(np.arctan2(np.sin(angle), np.cos(angle)))
      foot_roll.append(np.arctan2(matrix[2, 1], matrix[2, 2]))
    normal = np.zeros(2)
    contact_mask = np.zeros((2, 4))
    support_y = []
    for ci in range(data.ncon):
      c = data.contact[ci]
      a, b = int(c.geom1), int(c.geom2)
      g = a if a in foot_map and model.geom_bodyid[b] == 0 else b if b in foot_map and model.geom_bodyid[a] == 0 else None
      if g is None:
        continue
      mujoco.mj_contactForce(model, data, ci, force)
      if force[0] <= 1.:
        continue
      f, j = foot_map[g]
      normal[f] += force[0]
      contact_mask[f, j] = 1
      support_y.append(rotate(c.pos - data.subtree_com[base])[1])
    contact = normal > 1.
    for f in range(2):
      if contact[f] and not previous[f] and air[f] >= .06:
        landings.append([float(data.time - stop), f, float(air[f])])
      air[f] = 0. if contact[f] else air[f] + .02
    previous = contact
    # Columns are documented in the saved NPZ/header, all angular values radians.
    row = [data.time, yaw_command, roll, pitch, yaw, data.qpos[2], *vel,
           *data.qvel[3:6], *base_offset, *com_offset, *foot_delta,
           *foot_yaw, *foot_roll, *normal, *contact_mask.sum(axis=1),
           min(support_y) if support_y else np.nan, max(support_y) if support_y else np.nan,
           float(np.mean(np.abs(demand - torque) > 1.e-5))]
    records.append(row)
    positions.append(data.qpos.copy()); velocities.append(data.qvel.copy())
    targets.append(target.copy()); actions.append(action.copy()); torques.append(torque.copy())
    if keep and step % 5 == 0:
      snapshots.append(data.qpos.copy())
    if data.qpos[2] < .22 or abs(roll) > 1. or abs(pitch) > 1.:
      fell = True
      break
  trace = np.asarray(records)
  after = trace[trace[:, 0] >= stop]
  settled = after[after[:, 0] >= stop + 2.]
  before = trace[(trace[:, 0] >= stop - .5) & (trace[:, 0] < stop)]
  summary = {
    "rate": rate, "turn_s": turn_s, "seed": seed, "perturb": perturb, "ramp_s": ramp_s,
    "stop_s": stop, "fell": fell, "completed_s": float(trace[-1, 0]),
    "pre_roll_mean_deg": float(np.rad2deg(before[:, 2].mean())) if len(before) else None,
    "post_roll_peak_deg": float(np.rad2deg(np.abs(after[:, 2]).max())) if len(after) else None,
    "settled_roll_mean_deg": float(np.rad2deg(settled[:, 2].mean())) if len(settled) else None,
    "settled_roll_std_deg": float(np.rad2deg(settled[:, 2].std())) if len(settled) else None,
    "settled_base_y_m": float(settled[:, 13].mean()) if len(settled) else None,
    "settled_contact_N": settled[:, 25:27].mean(axis=0).tolist() if len(settled) else None,
    "stop_landings": [e for e in landings if e[0] >= 0],
  }
  details = {"trace": trace, "qpos": np.asarray(positions), "qvel": np.asarray(velocities),
             "targets": np.asarray(targets), "actions": np.asarray(actions), "torques": np.asarray(torques),
             "snapshots": np.asarray(snapshots)}
  return summary, details


HEADER = "time cmd_yaw roll pitch yaw z vx vy vz wx wy wz base_dx base_dy base_dz com_dx com_dy com_dz feet_dx feet_dy feet_dz left_yaw right_yaw left_roll right_roll left_N right_N left_contacts right_contacts support_y_min support_y_max saturated_fraction".split()


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--policy", type=Path, required=True)
  parser.add_argument("--output", type=Path, required=True)
  parser.add_argument("--rate", type=float)
  parser.add_argument("--turn-s", type=float, default=3.)
  parser.add_argument("--seed", type=int, default=0)
  parser.add_argument("--perturb", action="store_true")
  parser.add_argument("--ramp-s", type=float, default=0.)
  args = parser.parse_args()
  args.output.mkdir(parents=True, exist_ok=True)
  jobs = [(args.rate, args.turn_s, args.seed, args.perturb, args.ramp_s)] if args.rate is not None else [
    (rate, duration, 0, False, 0.) for rate in (1., -1., 2., -2., 3., -3.) for duration in (1.5, 2., 2.5, 3., 4., 6.)
  ]
  summaries = []
  for rate, duration, seed, perturb, ramp in jobs:
    key = f"yaw{rate:g}_dwell{duration:g}_seed{seed}_perturb{int(perturb)}_ramp{ramp:g}"
    path = args.output / (key + ".json")
    if path.exists():
      row = json.loads(path.read_text())
    else:
      row, arrays = simulate(args.policy, rate, duration, seed, perturb, ramp, True)
      row["checkpoint_onnx_sha256"] = hashlib.sha256(args.policy.read_bytes()).hexdigest()
      np.savez_compressed(args.output / (key + ".npz"), header=HEADER, **arrays)
      path.write_text(json.dumps(row, indent=2) + "\n")
    summaries.append(row)
    print(json.dumps(row), flush=True)
  (args.output / "summary.json").write_text(json.dumps(summaries, indent=2) + "\n")


if __name__ == "__main__":
  main()
