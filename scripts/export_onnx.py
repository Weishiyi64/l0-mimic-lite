"""Export a 21-DoF SIM2SIM deployment ONNX from a 12-DoF training checkpoint.

The trained L0 policy is 12-DoF (legs only). For sim2sim / hardware the robot is
21-DoF (12 leg + 6 arm + 3 neck). This wraps the trained 12-leg actor into an
ONNX whose interface is the full 21-DoF robot:

    input  : (batch, history_length * 72)   72 = 9 base + 21 jpos + 21 jvel + 21 act
    output : (batch, 21)                     12 leg actions (from the net) + 9 upper zeros

Inside the graph: slice the first 12 of each joint block (the deploy XML orders
legs first, left-then-right MuJoCo order, exactly the trained actor's order — so
NO PhysX-style reordering is needed), flatten to the 12-DoF actor's 45/step obs,
apply the (baked-in) obs normalizer, run the actor, and zero-pad the 9 upper
joints. scripts/sim2sim_l0.py then holds the upper body at default via fixed PD.

Leg metadata (joint_names / default_joint_pos / action_scale / stiffness /
damping) is read from the current L0 constants; the 9 upper-body entries are
appended (held at 0 with a fixed 50/1 PD). Output joint order ==
src/assets/.../xmls/l0_deploy.xml.

Usage:
    # latest run + latest checkpoint of an experiment
    python scripts/export_onnx.py --task=l0_flat_amp
    # specific run / checkpoint
    python scripts/export_onnx.py --task=l0_flat_amp \
        --load_run=2026-06-02_05-46-06 --checkpoint=model_700.pt
"""

from __future__ import annotations

import argparse
import copy
import os
import re
import sys
from typing import Optional

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT in sys.path:
    sys.path.remove(REPO_ROOT)
sys.path.insert(0, REPO_ROOT)

import numpy as np
import onnx
import torch
import torch.nn as nn
import yaml

from rsl_rl.modules import L0EquivariantActorCritic
from rsl_rl.modules.policy_checkpoint import load_policy_for_inference, policy_config_from_checkpoint

LOG_ROOT = os.path.join("logs", "rsl_rl")

# Upper-body joints, in the order they appear in l0_deploy.xml (arms then neck),
# appended after the 12 leg joints. Held at default (0) by a fixed PD in sim2sim.
UPPER_BODY_JOINTS = [
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_elbow_roll_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_elbow_roll_joint",
    "neck_yaw_joint", "neck_pitch_joint", "neck_roll_joint",
]
ARM_JOINT_STIFFNESS = 50.0
ARM_JOINT_DAMPING = 0.04
NECK_JOINT_STIFFNESS = 50.0
NECK_JOINT_DAMPING = 1.0
N_LEG = 12
N_UPPER = len(UPPER_BODY_JOINTS)
N_ALL = N_LEG + N_UPPER  # 21
OBS_BASE = 9             # ang_vel(3) + projected_gravity(3) + command(3)


def _l0_leg_deploy_metadata(joint_names: list[str]) -> dict[str, list[float]]:
    from src.assets.robots.luvbotic_l0 import l0_constants as l0

    stiffness_by_pattern = {}
    damping_by_pattern = {}
    for actuator in l0._L0_BASE_ACTUATORS:
        for pattern in actuator.target_names_expr:
            stiffness_by_pattern[pattern] = float(actuator.stiffness)
            damping_by_pattern[pattern] = float(actuator.damping)

    def by_pattern(mapping: dict[str, float], joint_name: str) -> float:
        for pattern, value in mapping.items():
            if re.fullmatch(pattern, joint_name):
                return value
        raise KeyError(f"No L0 actuator constant found for joint: {joint_name}")

    def default_pos(joint_name: str) -> float:
        if joint_name.endswith("_hip_pitch_joint"):
            return float(l0.DEFAULT_HIP_PITCH)
        if joint_name.endswith("_knee_joint"):
            return float(l0.DEFAULT_KNEE)
        if joint_name.endswith("_ankle_pitch_joint"):
            return float(l0.DEFAULT_ANKLE_PITCH)
        return 0.0

    return {
        "default_joint_pos": [default_pos(name) for name in joint_names],
        "action_scale": [
            by_pattern(l0.L0_ACTION_SCALE, name) for name in joint_names
        ],
        "joint_stiffness": [
            by_pattern(stiffness_by_pattern, name) for name in joint_names
        ],
        "joint_damping": [
            by_pattern(damping_by_pattern, name) for name in joint_names
        ],
    }


class OnnxPolicyWrapper(nn.Module):
    """Full-body (21-DoF) obs history -> leg-only actor -> full-body (21-DoF) action."""

    def __init__(
        self,
        actor: nn.Module,
        normalizer: Optional[nn.Module],
        history_length: int,
        mirror_equivariant: bool = False,
        mirror_raw_obs: bool = True,
    ):
        super().__init__()
        self.actor = actor
        self.normalizer = normalizer
        self.history_length = history_length
        self.mirror_equivariant = mirror_equivariant
        self.mirror_raw_obs = mirror_raw_obs
        self.obs_base = OBS_BASE
        self.n_leg = N_LEG
        self.n_all = N_ALL
        self.n_upper = N_UPPER
        self.obs_per_step_full = OBS_BASE + N_ALL * 3   # 72
        self.obs_per_step_leg = OBS_BASE + N_LEG * 3     # 45
        self.register_buffer(
            "mirror_joint_index",
            torch.tensor([6, 7, 8, 9, 10, 11, 0, 1, 2, 3, 4, 5], dtype=torch.long),
        )
        self.register_buffer(
            "mirror_joint_sign",
            torch.tensor([1.0, -1.0, -1.0, 1.0, 1.0, -1.0] * 2, dtype=torch.float32),
        )

    def _mirror_joints(self, joints: torch.Tensor) -> torch.Tensor:
        return joints.index_select(-1, self.mirror_joint_index) * self.mirror_joint_sign

    def _mirror_leg_obs(self, obs_flat: torch.Tensor) -> torch.Tensor:
        xr = obs_flat.view(-1, self.history_length, self.obs_per_step_leg)
        out = xr.clone()
        out[:, :, 0] = -xr[:, :, 0]
        out[:, :, 2] = -xr[:, :, 2]
        out[:, :, 4] = -xr[:, :, 4]
        out[:, :, 7] = -xr[:, :, 7]
        out[:, :, 8] = -xr[:, :, 8]
        jp = self.obs_base
        jv = self.obs_base + self.n_leg
        act = self.obs_base + 2 * self.n_leg
        out[:, :, jp:jp + self.n_leg] = self._mirror_joints(xr[:, :, jp:jp + self.n_leg])
        out[:, :, jv:jv + self.n_leg] = self._mirror_joints(xr[:, :, jv:jv + self.n_leg])
        out[:, :, act:act + self.n_leg] = self._mirror_joints(xr[:, :, act:act + self.n_leg])
        return out.reshape(-1, self.history_length * self.obs_per_step_leg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        T = self.history_length
        D = self.obs_per_step_full
        ob = self.obs_base
        n = self.n_leg
        na = self.n_all

        xr = x.view(-1, T, D)
        obs_leg = torch.cat(
            [
                xr[:, :, 0:ob],
                xr[:, :, ob:ob + n],
                xr[:, :, ob + na:ob + na + n],
                xr[:, :, ob + na * 2:ob + na * 2 + n],
            ],
            dim=-1,
        )
        obs_flat = obs_leg.reshape(-1, T * self.obs_per_step_leg)
        if self.mirror_equivariant:
            if self.mirror_raw_obs:
                mirrored_obs_flat = self._mirror_leg_obs(obs_flat)
                batched_obs_flat = torch.cat([obs_flat, mirrored_obs_flat], dim=0)
                if self.normalizer is not None:
                    batched_obs_flat = self.normalizer(batched_obs_flat)
            else:
                if self.normalizer is not None:
                    obs_flat = self.normalizer(obs_flat)
                mirrored_obs_flat = self._mirror_leg_obs(obs_flat)
                batched_obs_flat = torch.cat([obs_flat, mirrored_obs_flat], dim=0)
            batched_actions_leg = self.actor(batched_obs_flat)
            batch_size = obs_flat.shape[0]
            actions_leg = batched_actions_leg[:batch_size]
            mirrored_actions_leg = batched_actions_leg[batch_size:]
            remirrored_actions_leg = self._mirror_joints(mirrored_actions_leg)
            actions_leg = 0.5 * (actions_leg + remirrored_actions_leg)
        else:
            if self.normalizer is not None:
                obs_flat = self.normalizer(obs_flat)
            actions_leg = self.actor(obs_flat)
        zeros = torch.zeros(
            actions_leg.shape[0], self.n_upper, dtype=actions_leg.dtype, device=actions_leg.device
        )
        return torch.cat([actions_leg, zeros], dim=-1)


def _infer_actor_dims(state_dict: dict):
    """Infer (num_actor_obs, num_actions, actor_hidden_dims) from actor.*.weight shapes."""
    weight_keys = sorted(
        k for k in state_dict if k.startswith("actor.") and k.endswith(".weight")
    )
    if not weight_keys:
        raise ValueError("No 'actor.*' weight keys in checkpoint model_state_dict.")
    shapes = [tuple(state_dict[k].shape) for k in weight_keys]  # [(h0,in),...,(out,h_last)]
    return shapes[0][1], shapes[-1][0], [s[0] for s in shapes[:-1]]


def _infer_critic_obs(state_dict: dict, fallback: int) -> int:
    keys = sorted(k for k in state_dict if k.startswith("critic.") and k.endswith(".weight"))
    return tuple(state_dict[keys[0]].shape)[1] if keys else fallback


def _max_checkpoint_iter(run_dir: str) -> int:
    """Highest model_<N>.pt iteration in run_dir, or -1 if none."""
    iters = [
        int(re.search(r"model_(\d+)\.pt", f).group(1))
        for f in os.listdir(run_dir)
        if re.match(r"model_\d+\.pt$", f)
    ]
    return max(iters) if iters else -1


def _find_run_dir(task: str, load_run: str | None) -> str:
    root = os.path.join(LOG_ROOT, task)
    if not os.path.isdir(root):
        raise FileNotFoundError(f"Experiment dir not found: {root}")
    if load_run is not None:
        run_dir = os.path.join(root, load_run)
        if not os.path.isdir(run_dir):
            raise FileNotFoundError(f"Run dir not found: {run_dir}")
        return run_dir
    runs = sorted(
        d for d in os.listdir(root)
        if re.match(r"^\d{4}-\d{2}-\d{2}_", d) and os.path.isdir(os.path.join(root, d))
    )
    if not runs:
        raise FileNotFoundError(f"No timestamped runs in {root}")
    # Auto-pick the newest run that is actually trained (a checkpoint past model_0).
    # A run that only has model_0.pt is an in-progress/just-started training; exporting
    # it would overwrite the shared exported/amp_policy.onnx with a random untrained
    # network and the deployed robot would go crazy. Skip those. Pass --load_run to
    # export a specific run deterministically.
    for d in reversed(runs):
        if _max_checkpoint_iter(os.path.join(root, d)) > 0:
            if d != runs[-1]:
                print(f"[INFO] Skipping newer run(s) with only model_0 (training in progress).")
            print(f"[INFO] Using latest trained run: {d}")
            return os.path.join(root, d)
    raise FileNotFoundError(
        f"No run in {root} has a checkpoint past model_0. Train longer or pass --load_run."
    )


def _find_checkpoint(run_dir: str, checkpoint: str | None) -> str:
    if checkpoint is not None:
        path = os.path.join(run_dir, checkpoint)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        return path
    ckpts = sorted(
        (f for f in os.listdir(run_dir) if re.match(r"model_\d+\.pt$", f)),
        key=lambda n: int(re.search(r"model_(\d+)\.pt", n).group(1)),
    )
    if not ckpts:
        raise FileNotFoundError(f"No model_*.pt in {run_dir}")
    print(f"[INFO] Using latest checkpoint: {ckpts[-1]}")
    return os.path.join(run_dir, ckpts[-1])


def _read_leg_metadata(run_dir: str, checkpoint: dict | None = None) -> dict[str, list]:
    """Prefer the checkpoint/saved training config over mutable source constants."""
    fields = ("joint_names", "joint_stiffness", "joint_damping", "default_joint_pos", "action_scale")
    if checkpoint is not None and "deployment_metadata" in checkpoint:
        metadata = checkpoint["deployment_metadata"]
        out = {key: list(metadata[key]) for key in fields}
        if any(len(value) != N_LEG for value in out.values()):
            raise ValueError("Checkpoint deployment metadata must describe 12 leg joints.")
        return out
    policy_path = os.path.join(run_dir, "policy.onnx")
    meta = {}
    if os.path.isfile(policy_path):
        model = onnx.load(policy_path)
        meta = {p.key: p.value for p in model.metadata_props}
        out = {"joint_names": meta["joint_names"].split(",")}
        if len(out["joint_names"]) != N_LEG:
            raise AssertionError(
                f"Expected {N_LEG} leg joints in policy.onnx, got {len(out['joint_names'])}."
            )
    else:
        from src.tasks.amp_loco.config.l0.rl_cfg import _L0_AMP_JOINT_NAMES

        out = {"joint_names": list(_L0_AMP_JOINT_NAMES)}
        print("[INFO] Run-root policy.onnx not found; using current L0 constants for metadata.")

    saved_env = os.path.join(run_dir, "params", "env.yaml")
    if os.path.isfile(saved_env):
        # BaseLoader reads data only: python/name and enum tags in dumped configs
        # never import objects or execute constructors. Scalars are parsed below.
        with open(saved_env) as stream:
            cfg = yaml.load(stream, Loader=yaml.BaseLoader)
        robot = cfg["scene"]["entities"]["robot"]
        kp, kd = {}, {}
        for actuator in robot["articulation"]["actuators"]:
            actuator = actuator.get("base_cfg", actuator)
            for pattern in actuator["target_names_expr"]:
                kp[pattern] = float(actuator["stiffness"])
                kd[pattern] = float(actuator["damping"])

        def resolve(values, name):
            if not isinstance(values, dict):
                return float(values)
            matched = [float(v) for pattern, v in values.items() if re.fullmatch(pattern, name)]
            if len(matched) != 1:
                raise ValueError(f"Saved deployment parameter has {len(matched)} matches for {name}")
            return matched[0]

        action = cfg["actions"]["joint_pos"]
        offset = robot["init_state"]["joint_pos"] if str(action["use_default_offset"]).lower() == "true" else action["offset"]
        for key, values in (("joint_stiffness", kp), ("joint_damping", kd),
                            ("default_joint_pos", offset), ("action_scale", action["scale"])):
            out[key] = [resolve(values, name) for name in out["joint_names"]]
        return out
    if meta.get("deployment_metadata_version") == "1":
        for key in fields[1:]:
            out[key] = [float(v) for v in meta[key].split(",")]
        return out
    print("[WARN] No saved nominal deployment parameters; falling back to current L0 constants.")
    out.update(_l0_leg_deploy_metadata(out["joint_names"]))
    return out


def export(args):
    run_dir = _find_run_dir(args.task, args.load_run)
    ckpt_path = _find_checkpoint(run_dir, args.checkpoint)
    print(f"[INFO] Loading checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    leg = _read_leg_metadata(run_dir, ckpt)
    policy, normalizer = load_policy_for_inference(ckpt)
    config = policy_config_from_checkpoint(ckpt)
    num_actor_obs, num_actions = config["num_actor_obs"], config["num_actions"]
    if num_actions != N_LEG or num_actor_obs % 45:
        raise ValueError(f"Expected 12 leg actions / 45 features per frame, got {config}")
    history_length = num_actor_obs // 45
    structural = isinstance(policy, L0EquivariantActorCritic)
    mirror_equivariant = bool(args.mirror_equivariant) and not structural
    if structural:
        print("[INFO] Structural C2 equivariant actor: single network evaluation.")
    else:
        print(f"[INFO] Legacy MLP: mirror projection={mirror_equivariant}.")
    actor = copy.deepcopy(policy.actor).cpu().eval()

    wrapper = OnnxPolicyWrapper(
        actor,
        normalizer,
        history_length,
        mirror_equivariant=mirror_equivariant,
        mirror_raw_obs=args.mirror_raw_obs,
    ).eval()
    obs_per_step_full = OBS_BASE + N_ALL * 3  # 72
    dummy = torch.zeros(1, history_length * obs_per_step_full)

    export_dir = os.path.join(LOG_ROOT, args.task, "exported")
    os.makedirs(export_dir, exist_ok=True)
    onnx_path = os.path.join(export_dir, "amp_policy.onnx")
    tmp_onnx_path = os.path.join(export_dir, f".amp_policy.{os.getpid()}.onnx.tmp")

    try:
        torch.onnx.export(
            wrapper,
            (dummy,),
            tmp_onnx_path,
            export_params=True,
            opset_version=11,
            input_names=["obs"],
            output_names=["actions"],
            dynamo=False,
        )

        # 21-DoF metadata = 12 leg + 9 upper-body (held, fixed PD).
        joint_names = list(leg["joint_names"]) + list(UPPER_BODY_JOINTS)
        default_pos = leg["default_joint_pos"] + [0.0] * N_UPPER
        action_scale = leg["action_scale"] + [0.0] * N_UPPER
        stiffness = leg["joint_stiffness"] + [
            NECK_JOINT_STIFFNESS if name.startswith("neck_") else ARM_JOINT_STIFFNESS
            for name in UPPER_BODY_JOINTS
        ]
        damping = leg["joint_damping"] + [
            NECK_JOINT_DAMPING if name.startswith("neck_") else ARM_JOINT_DAMPING
            for name in UPPER_BODY_JOINTS
        ]

        def arr(a):
            return ",".join(str(x) for x in a)

        model = onnx.load(tmp_onnx_path)
        for key, value in [
            ("joint_names",       ",".join(joint_names)),
            ("default_joint_pos", arr(default_pos)),
            ("joint_stiffness",   arr(stiffness)),
            ("joint_damping",     arr(damping)),
            ("action_scale",      arr(action_scale)),
            ("ang_vel_scale",     arr(np.ones(3))),
            ("commands_scale",    arr(np.ones(3))),
            ("dof_pos_scale",     arr(np.ones(N_ALL))),
            ("dof_vel_scale",     arr(np.ones(N_ALL))),
            ("history_length",    str(history_length)),
            ("mirror_equivariant", str(structural or mirror_equivariant)),
            ("structural_equivariant", str(structural)),
            ("double_inference", str(mirror_equivariant)),
            ("policy_class", config["class_name"]),
            ("mirror_raw_obs", str(bool(args.mirror_raw_obs))),
        ]:
            m = model.metadata_props.add()
            m.key, m.value = key, value
        onnx.save(model, tmp_onnx_path)
        os.replace(tmp_onnx_path, onnx_path)
    finally:
        if os.path.exists(tmp_onnx_path):
            os.remove(tmp_onnx_path)

    # Also export TorchScript
    jit_path = os.path.join(export_dir, "amp_policy.pt")
    scripted = torch.jit.script(wrapper)
    scripted.save(jit_path)

    print(f"[INFO] ONNX exported: {onnx_path}")
    print(f"[INFO] structural_equivariant={structural}, double_inference={mirror_equivariant}")
    print(f"[INFO] mirror_raw_obs={bool(args.mirror_raw_obs)}")
    print(f"[INFO]   input : {history_length} x {obs_per_step_full} = {history_length * obs_per_step_full}")
    print(f"[INFO]   output: {N_ALL} (leg={N_LEG} from net, upper={N_UPPER} zeros; "
          f"arm Kp={ARM_JOINT_STIFFNESS}, arm Kd={ARM_JOINT_DAMPING}, "
          f"neck Kp={NECK_JOINT_STIFFNESS}, neck Kd={NECK_JOINT_DAMPING})")
    print(f"[INFO] TorchScript exported: {jit_path}")
    return onnx_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export 21-DoF sim2sim ONNX from a 12-DoF checkpoint.")
    parser.add_argument("--task", type=str, default="l0_flat_amp", help="Experiment name under logs/rsl_rl/.")
    parser.add_argument("--load_run", type=str, default=None, help="Run dir name. Defaults to latest.")
    parser.add_argument("--checkpoint", type=str, default=None, help="model_*.pt name. Defaults to latest.")
    parser.set_defaults(mirror_equivariant=True)
    parser.set_defaults(mirror_raw_obs=True)
    mirror_group = parser.add_mutually_exclusive_group()
    mirror_group.add_argument(
        "--mirror-equivariant",
        dest="mirror_equivariant",
        action="store_true",
        help="Export double-inference mirror-projected actor for sim2sim. This is the default.",
    )
    mirror_group.add_argument(
        "--no-mirror-equivariant",
        dest="mirror_equivariant",
        action="store_false",
        help="Export the raw single-inference actor for ablation.",
    )
    mirror_obs_group = parser.add_mutually_exclusive_group()
    mirror_obs_group.add_argument(
        "--mirror-raw-obs",
        dest="mirror_raw_obs",
        action="store_true",
        help="Mirror raw observations before normalizer for legacy MLP export.",
    )
    mirror_obs_group.add_argument(
        "--mirror-normalized-obs",
        dest="mirror_raw_obs",
        action="store_false",
        help="Ablation: normalize first, then mirror normalized observations.",
    )
    export(parser.parse_args())
