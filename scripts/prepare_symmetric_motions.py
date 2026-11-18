"""Build strict-symmetry experts: V5 FK anchors and exact reflected clip pairs."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.assets.robots.luvbotic_l0.v5_parameters import L0_LEG_JOINT_NAMES


def prepare(turn_source: Path):
    source_dir = ROOT / 'src/assets/motions/luvbotic_l0/amp_txt'
    destination = source_dir.with_name('amp_symmetric_turn')
    destination.mkdir(exist_ok=True)
    xml = ROOT / 'src/assets/robots/luvbotic_l0/xmls/l0_symmetric.xml'
    model = mujoco.MjModel.from_xml_path(str(xml))
    data = mujoco.MjData(model)
    sources = [p for p in sorted(source_dir.glob('*.txt'))
               if 'mirrored' not in p.name and not p.name.startswith('walk1_subject5')]
    sources.append(turn_source)
    records = []
    signs = np.array([1, -1, -1, 1, 1, -1] * 2)
    swap = np.r_[6:12, 0:6]
    for path in sources:
        motion = json.loads(path.read_text())
        frames = np.asarray(motion['Frames'], dtype=float)
        assert frames.ndim == 2 and frames.shape[1] in (51, 54) and np.isfinite(frames).all()
        captured_order = motion.get('Capture', {}).get('leg_joint_names')
        if captured_order is not None and list(captured_order) != list(L0_LEG_JOINT_NAMES):
            raise ValueError(f'Joint order mismatch: {path}')
        addresses = [model.jnt_qposadr[model.joint(n).id] for n in L0_LEG_JOINT_NAMES]
        limits = np.array([model.jnt_range[model.joint(n).id] for n in L0_LEG_JOINT_NAMES])
        if np.any(frames[:, 7:19] < limits[:, 0] - 1e-5) or np.any(frames[:, 7:19] > limits[:, 1] + 1e-5):
            raise ValueError(f'Joint limits exceeded: {path}')
        anchor_before = frames[:, 19:33].copy()
        for frame in frames:
            data.qpos[:] = model.qpos0
            data.qpos[:3] = frame[:3]
            data.qpos[3:7] = frame[[6, 3, 4, 5]]
            data.qpos[addresses] = frame[7:19]
            mujoco.mj_kinematics(model, data)
            base = Rotation.from_quat(frame[3:7])
            for i, side in enumerate(('left', 'right')):
                body = model.body(side + '_ankle_roll_link').id
                p = base.inv().apply(data.xpos[body] - frame[:3])
                q = (base.inv() * Rotation.from_matrix(data.xmat[body].reshape(3, 3))).as_quat()
                if q[3] < 0: q *= -1
                frame[19+7*i:26+7*i] = np.r_[p, q]
        mirrored = frames.copy()
        mirrored[:, :3] *= [1, -1, 1]
        mirrored[:, 3:7] *= [-1, 1, -1, 1]
        mirrored[:, 7:19] = frames[:, 7:19][:, swap] * signs
        mirrored[:, 19:33] = frames[:, 19:33].reshape(-1, 2, 7)[:, ::-1].reshape(-1, 14) * np.tile([1,-1,1,-1,1,-1,1], 2)
        mirrored[:, 33:36] *= [1, -1, 1]
        mirrored[:, 36:39] *= [-1, 1, -1]
        mirrored[:, 39:51] = frames[:, 39:51][:, swap] * signs
        if frames.shape[1] == 54: mirrored[:, 51:54] *= [1, -1, 1]
        record = {'source': str(path), 'source_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                  'frames': len(frames), 'max_anchor_change': float(np.abs(frames[:,19:33]-anchor_before).max())}
        for suffix, values in (('', frames), ('_mirrored', mirrored)):
            output = dict(motion)
            output['Frames'] = values.tolist()
            output['SymmetryPreparation'] = {**record, 'exact_mirror': bool(suffix),
                'xml_sha256': hashlib.sha256(xml.read_bytes()).hexdigest(),
                'method': 'preserve root/joints/velocities; recompute symmetric V5 anchors; exact sagittal reflection'}
            (destination / (path.stem + suffix + '.txt')).write_text(json.dumps(output, indent=2) + '\n')
        records.append(record)
    (destination / 'manifest.json').write_text(json.dumps(records, indent=2) + '\n')
    print(json.dumps(records, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('turn_source', type=Path)
    prepare(parser.parse_args().turn_source)
