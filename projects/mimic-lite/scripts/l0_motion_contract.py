"""Named L0 motion layouts shared by conversion, preparation and deployment."""

import ast
import hashlib
import json
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = PROJECT.parents[1] / "l0_v5_description/mjcf/l0.xml"

# Audited 2026-10-19 revision: ONLY both knee upper limits changed, 113 -> 135
# degrees. FK, joint axes/order and reference trajectories are identical. Keep
# the original NPZ provenance; accept this exact pair, never arbitrary V5 files.
MOTION_COMPATIBLE_MODELS = {
    "00f078128a9fdddcff1075cff30127afb93fc359e7a75ddbac18ad909e4cdeb7": {
        "b5902af77b5fb308369e3db4bc67e151126cca25f44cffc05cc05ebe26a4cbec",
    },
}


def canonical_joint_names():
    tree = ast.parse((PROJECT / "mimic_lite/assets/l0_v2.py").read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "L0_V2_JOINT_NAMES"
            for target in node.targets
        ):
            return ast.literal_eval(node.value)
    raise ValueError("Missing canonical L0 joint order")


def joint_permutation(source, target):
    source, target = list(source), list(target)
    if (len(source) != len(set(source)) or len(target) != len(set(target))
            or set(source) != set(target)):
        raise ValueError(f"Joint names must be unique and have identical sets: {source} vs {target}")
    return [source.index(name) for name in target]


def model_joint_names(model):
    import mujoco
    names = [model.joint(i).name for i in range(model.njnt)
             if model.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE]
    joint_permutation(names, canonical_joint_names())
    if model.nq != 28 or model.nv != 27:
        raise ValueError("Expected L0 free root and 21 hinge joints")
    return names


def source_joint_names(payload, motion_path):
    if "joint_names" in payload:
        return payload["joint_names"].astype(str).tolist()
    for folder in (motion_path.parent, motion_path.parent.parent):
        manifest_path = folder / "manifest.json"
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text())
            return manifest["qpos_names"][7:]
    raise ValueError(f"{motion_path}: joint_names or a dataset manifest is required")


def validate_model_hash(payload, model_path):
    if "model_xml_sha256" in payload:
        actual = str(payload["model_xml_sha256"].reshape(-1)[0])
        expected = hashlib.sha256(Path(model_path).read_bytes()).hexdigest()
        if actual != expected and actual not in MOTION_COMPATIBLE_MODELS.get(expected, set()):
            raise ValueError("Motion was converted against a different MJCF; reconvert the source BVH")
        return {"source_model_sha256": actual, "runtime_model_sha256": expected,
                "compatibility": "exact" if actual == expected else "knee_limit_only_113_to_135"}
