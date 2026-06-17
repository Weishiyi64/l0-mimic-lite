"""Stabilize foot-ground contact in an L0_V2 reference-motion NPZ.

Retargeted / policy-recorded reference motions often have a foot that, while it
should be planted, is tilted (sole not parallel to the floor) or floating a few
centimetres above it. This script corrects those *stance* phases so the sole is
flat (roll = pitch = 0) and grounded (foot-link z = ground height), while keeping
the foot's horizontal placement (XY) and heading (yaw). Genuine *step swings* --
contiguous spans where the foot lifts clear of the ground and translates -- are
detected automatically and preserved, with a smooth blend at the take-off /
landing boundaries.

Method (per leg, independently):
  1. FK the original motion to get each foot-link world pose for every frame.
  2. Classify swings: contiguous frames with foot z > --swing-z lasting at least
     --min-swing frames. Build a ground weight w(f) = 1 in stance, 0 inside swings,
     Hann-smoothed over +/- --ramp frames at the edges.
  3. For frames with w > 0, solve damped-least-squares IK on that leg's 6 joints
     (hip pitch/roll/yaw, knee, ankle pitch/roll) so the foot reaches
     (original XY, ground z, flat orientation with original yaw). Blend the solved
     joints with the originals by w.
  4. Recompute all body poses by FK, and the leg DOFs'/bodies' velocities by finite
     difference. Root, torso, arms, head and un-touched leg frames are kept as-is.

The output NPZ mirrors the format written by ``record_l0_v2_policy_motion.py``.

Example:
  PYTHONPATH=$PWD python scripts/stabilize_foot_contact_l0_v2.py \
    --in-file  src/assets/motions/l0_v2/ground_1308_mimic_recorded.npz \
    --out-file src/assets/motions/l0_v2/ground_1308_mimic_recorded_footfix.npz
"""

from __future__ import annotations

import argparse
from pathlib import Path

import mujoco
import numpy as np

LEG_JOINTS = {
  "left": [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
  ],
  "right": [
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
  ],
}
FOOT_BODY = {"left": "left_ankle_roll_link", "right": "right_ankle_roll_link"}
# npz body indices for the leg chains whose velocities are recomputed.
LEG_BODY_NPZ_IDX = list(range(1, 13))  # left_hip_pitch_link .. right_ankle_roll_link


# --------------------------- quaternion helpers (wxyz) ---------------------------
def qmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
  w1, x1, y1, z1 = a
  w2, x2, y2, z2 = b
  return np.array([
    w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
    w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
    w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
  ])


def qconj(q: np.ndarray) -> np.ndarray:
  return np.array([q[0], -q[1], -q[2], -q[3]])


def qrotvec(q: np.ndarray) -> np.ndarray:
  """Quaternion -> rotation vector (axis * angle), shortest path."""
  q = q / np.linalg.norm(q)
  w = np.clip(q[0], -1.0, 1.0)
  ang = 2.0 * np.arccos(w)
  s = np.sqrt(max(1.0 - w * w, 1e-12))
  if ang < 1e-8:
    return np.zeros(3)
  if ang > np.pi:
    ang -= 2.0 * np.pi
  return (q[1:] / s) * ang


def yaw_of(q: np.ndarray) -> float:
  w, x, y, z = q
  return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def quat_flat(yaw: float) -> np.ndarray:
  """Upright orientation (roll = pitch = 0) with the given yaw."""
  return np.array([np.cos(yaw / 2.0), 0.0, 0.0, np.sin(yaw / 2.0)])


def swing_weight(foot_z: np.ndarray, swing_z: float, min_swing: int, ramp: int):
  """Ground weight: 1 in stance, 0 inside genuine step swings, Hann-smoothed edges."""
  n = len(foot_z)
  wbin = np.ones(n)
  spans = []
  f = 0
  while f < n:
    if foot_z[f] > swing_z:
      g = f
      while g < n and foot_z[g] > swing_z:
        g += 1
      if g - f >= min_swing:
        wbin[f:g] = 0.0
        spans.append((f, g - 1))
      f = g
    else:
      f += 1
  win = np.hanning(2 * ramp + 1)
  win /= win.sum()
  w = np.convolve(np.pad(wbin, ramp, mode="edge"), win, mode="same")[ramp:ramp + n]
  return np.clip(w, 0.0, 1.0), spans


class FootContactStabilizer:
  def __init__(self, xml_file: Path, args: argparse.Namespace) -> None:
    self.model = mujoco.MjModel.from_xml_path(str(xml_file))
    self.data = mujoco.MjData(self.model)
    self.args = args

  def _jid(self, name: str) -> int:
    return mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)

  def _bid(self, name: str) -> int:
    return mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)

  def _set_qpos(self, root_pos, root_quat, frame_joint_pos, joint_names):
    self.data.qpos[0:3] = root_pos
    self.data.qpos[3:7] = root_quat
    for i, n in enumerate(joint_names):
      self.data.qpos[self.model.jnt_qposadr[self._jid(n)]] = frame_joint_pos[i]

  def _fk(self):
    mujoco.mj_kinematics(self.model, self.data)
    mujoco.mj_comPos(self.model, self.data)

  def _ik_leg(self, jnames, foot_name, target_pos, target_quat, base_joint_pos,
              joint_names, root_pos, root_quat):
    """Damped-least-squares IK on one leg; returns updated full joint vector."""
    m, data, a = self.model, self.data, self.args
    fid = self._bid(foot_name)
    dofs = [m.jnt_dofadr[self._jid(n)] for n in jnames]
    ranges = [m.jnt_range[self._jid(n)] for n in jnames]
    idx_in_full = [joint_names.index(n) for n in jnames]
    cur = base_joint_pos.copy()
    jacp = np.zeros((3, m.nv))
    jacr = np.zeros((3, m.nv))
    for _ in range(a.ik_iters):
      self._set_qpos(root_pos, root_quat, cur, joint_names)
      self._fk()
      p = data.xpos[fid].copy()
      q = data.xquat[fid].copy()
      perr = (target_pos - p) * a.w_pos
      rerr = qrotvec(qmul(target_quat, qconj(q)))
      err = np.concatenate([perr, rerr])
      if np.linalg.norm(err) < 1e-4:
        break
      mujoco.mj_jacBody(m, data, jacp, jacr, fid)
      jac = np.vstack([jacp[:, dofs] * a.w_pos, jacr[:, dofs]])
      dq = jac.T @ np.linalg.solve(jac @ jac.T + a.damping * np.eye(6), err)
      for k, full_i in enumerate(idx_in_full):
        cur[full_i] = float(np.clip(cur[full_i] + dq[k], ranges[k][0], ranges[k][1]))
    return cur

  def run(self, d: dict) -> dict:
    data, a = self.data, self.args
    jn = [str(x) for x in d["joint_names"]]
    bn = [str(x) for x in d["body_names"]]
    mbid = [self._bid(n) for n in bn]  # npz body idx -> mj body id
    root_pos = d["root_pos_w"].astype(np.float64)
    root_quat = d["root_quat_w"].astype(np.float64)
    jp = d["joint_pos"].astype(np.float64)
    n_frames = jp.shape[0]

    # 1) FK original -> per-foot world pose.
    foot_pos = {leg: np.zeros((n_frames, 3)) for leg in LEG_JOINTS}
    foot_quat = {leg: np.zeros((n_frames, 4)) for leg in LEG_JOINTS}
    for f in range(n_frames):
      self._set_qpos(root_pos[f], root_quat[f], jp[f], jn)
      self._fk()
      for leg in LEG_JOINTS:
        bid = self._bid(FOOT_BODY[leg])
        foot_pos[leg][f] = data.xpos[bid]
        foot_quat[leg][f] = data.xquat[bid]

    ground_z = a.ground_z
    if ground_z is None:
      ground_z = float(min(foot_pos["left"][:, 2].min(), foot_pos["right"][:, 2].min()))
    print(f"[INFO] ground z (flat foot-link height) = {ground_z:.4f}")

    # 2) ground weights + 3) per-frame IK blend.
    w_arr = {}
    for leg in LEG_JOINTS:
      w_arr[leg], spans = swing_weight(
        foot_pos[leg][:, 2], a.swing_z, a.min_swing, a.ramp
      )
      print(f"[INFO] {leg}: preserved step swings = {spans} | "
            f"stance frames (w>0.99) = {int((w_arr[leg] > 0.99).sum())}")

    out_jp = jp.copy()
    for f in range(n_frames):
      new_jp = out_jp[f].copy()
      for leg, jnames in LEG_JOINTS.items():
        w = float(w_arr[leg][f])
        if w <= 1e-3:
          continue
        fp = foot_pos[leg][f]
        target_pos = np.array([fp[0], fp[1], ground_z])
        target_quat = quat_flat(yaw_of(foot_quat[leg][f]))
        sol = self._ik_leg(jnames, FOOT_BODY[leg], target_pos, target_quat,
                           jp[f], jn, root_pos[f], root_quat[f])
        for nm in jnames:
          qi = jn.index(nm)
          new_jp[qi] = (1.0 - w) * jp[f][qi] + w * sol[qi]
      out_jp[f] = new_jp

    # 4a) FK corrected -> body poses.
    bpw = d["body_pos_w"].astype(np.float64).copy()
    bqw = d["body_quat_w"].astype(np.float64).copy()
    for f in range(n_frames):
      self._set_qpos(root_pos[f], root_quat[f], out_jp[f], jn)
      self._fk()
      for k in range(len(bn)):
        bpw[f, k] = data.xpos[mbid[k]]
        bqw[f, k] = data.xquat[mbid[k]]

    # 4b) recompute leg velocities by finite difference (keep the rest as-is).
    fps = float(np.asarray(d["fps"]).reshape(-1)[0])
    dt = 1.0 / fps

    def cdiff(x):
      v = np.zeros_like(x)
      v[1:-1] = (x[2:] - x[:-2]) / (2.0 * dt)
      v[0] = (x[1] - x[0]) / dt
      v[-1] = (x[-1] - x[-2]) / dt
      return v

    jv = d["joint_vel"].astype(np.float64).copy()
    leg_j = [jn.index(nm) for names in LEG_JOINTS.values() for nm in names]
    jv[:, leg_j] = cdiff(out_jp)[:, leg_j]

    blv = d["body_lin_vel_w"].astype(np.float64).copy()
    bav = d["body_ang_vel_w"].astype(np.float64).copy()
    blv_new = cdiff(bpw)
    for k in LEG_BODY_NPZ_IDX:
      blv[:, k] = blv_new[:, k]
      for f in range(n_frames):
        f0, f1 = max(f - 1, 0), min(f + 1, n_frames - 1)
        h = (f1 - f0) * dt
        bav[f, k] = qrotvec(qmul(bqw[f1, k], qconj(bqw[f0, k]))) / h

    qpos = np.concatenate([root_pos, root_quat, out_jp], axis=-1).astype(np.float32)
    root_state = np.concatenate(
      [root_pos, root_quat, d["root_lin_vel_w"], d["root_ang_vel_w"]], axis=-1
    ).astype(np.float32)
    return {
      "fps": np.array([fps], np.float64),
      "root_pos_w": root_pos.astype(np.float32),
      "root_quat_w": root_quat.astype(np.float32),
      "root_lin_vel_w": d["root_lin_vel_w"],
      "root_ang_vel_w": d["root_ang_vel_w"],
      "root_state_w": root_state,
      "qpos": qpos,
      "joint_pos": out_jp.astype(np.float32),
      "joint_vel": jv.astype(np.float32),
      "dof_pos": out_jp.astype(np.float32),
      "dof_vel": jv.astype(np.float32),
      "body_pos_w": bpw.astype(np.float32),
      "body_quat_w": bqw.astype(np.float32),
      "body_lin_vel_w": blv.astype(np.float32),
      "body_ang_vel_w": bav.astype(np.float32),
      "joint_names": d["joint_names"],
      "body_names": d["body_names"],
      "quat_format": np.array(["wxyz"]),
      "joint_order": np.array(["l0_v2_xml"]),
      "body_order": np.array(["l0_v2_xml"]),
    }


def _repo_root() -> Path:
  return Path(__file__).resolve().parents[1]


def _resolve(path_like: str) -> Path:
  p = Path(path_like).expanduser()
  return p.resolve() if p.is_absolute() else (_repo_root() / p).resolve()


def parse_args() -> argparse.Namespace:
  default_xml = "src/assets/robots/l0_v2/xmls/l0_v2.xml"
  parser = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  parser.add_argument("--in-file", required=True, help="Input reference-motion NPZ.")
  parser.add_argument("--out-file", required=True, help="Output (corrected) NPZ.")
  parser.add_argument("--xml-file", default=default_xml)
  parser.add_argument("--ground-z", type=float, default=None,
                      help="Flat foot-link height. Default: auto (min foot z over motion).")
  parser.add_argument("--swing-z", type=float, default=0.065,
                      help="Foot z above this (contiguously) counts as a step swing.")
  parser.add_argument("--min-swing", type=int, default=15,
                      help="Min frames for a span to count as a genuine step.")
  parser.add_argument("--ramp", type=int, default=7,
                      help="Hann half-width for stance<->swing blending.")
  parser.add_argument("--ik-iters", type=int, default=150)
  parser.add_argument("--damping", type=float, default=3e-3)
  parser.add_argument("--w-pos", type=float, default=3.0,
                      help="Position-vs-orientation weight in the IK least squares.")
  args = parser.parse_args()
  args.in_file = _resolve(args.in_file)
  args.out_file = _resolve(args.out_file)
  args.xml_file = _resolve(args.xml_file)
  if not args.in_file.exists():
    raise FileNotFoundError(f"Input motion not found: {args.in_file}")
  if not args.xml_file.exists():
    raise FileNotFoundError(f"XML not found: {args.xml_file}")
  return args


def main() -> None:
  args = parse_args()
  d = dict(np.load(args.in_file, allow_pickle=True))
  stabilizer = FootContactStabilizer(args.xml_file, args)
  out = stabilizer.run(d)
  for name, arr in out.items():
    if getattr(arr, "dtype", None) is not None and arr.dtype.kind == "f":
      if not np.all(np.isfinite(arr)):
        raise ValueError(f"non-finite value produced in {name}")
  args.out_file.parent.mkdir(parents=True, exist_ok=True)
  np.savez(args.out_file, **out)
  print(f"[INFO] Wrote {args.out_file}")
  print(f"[INFO] frames={out['joint_pos'].shape[0]} fps={float(out['fps'][0]):.6g}")


if __name__ == "__main__":
  main()
