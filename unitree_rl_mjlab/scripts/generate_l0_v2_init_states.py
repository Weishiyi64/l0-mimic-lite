"""Generate the L0_V2 fall / recovery initial-state file used by Standing tasks.

Produces ``src/assets/motions/l0_v2/robot_init_states_8192.pth`` with the
schema expected by ``MotionStandingCommand`` in
``src/tasks/tracking/mdp/commands.py``:

  {
    "robot_root_states_xyzw": Tensor[N, 13]   # pos(3) + quat(4) + linvel(3) + angvel(3)
    "dof_pos":                Tensor[N, 21]
  }

Method
------
For each batch, randomize root orientation uniformly on SO(3), randomize joint
positions inside the per-joint soft limits, drop the robot from a height, and
let MuJoCo (via mjwarp) settle the contacts for ``settle_steps`` steps. The
final state of each env becomes one sample. Samples are accumulated across
batches until ``num_states`` is reached.

NOTE on the field name ``robot_root_states_xyzw``: the file name suffix is
legacy. The downstream consumers (``MotionStandingCommand._resample_command``
and ``robot.write_root_state_to_sim``) treat ``[:, 3:7]`` as a MuJoCo-style
``(w, x, y, z)`` quaternion. We therefore save in **wxyz** order under that
name. The visualization helper ``scripts/visualize_init_states.py`` calls a
xyzw->wxyz swap that does NOT match this convention; it will render with the
wrong rotation but training is unaffected.

Usage
-----
  python scripts/generate_l0_v2_init_states.py
  python scripts/generate_l0_v2_init_states.py --num-states 8192 --num-envs 1024
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch
import tyro
from tqdm import tqdm

import mjlab
from mjlab.entity import Entity
from mjlab.scene import Scene
from mjlab.sim.sim import Simulation, SimulationCfg

from src.tasks.tracking.config.l0_v2.env_cfgs import l0_v2_flat_tracking_env_cfg


OUTPUT_DIR = "./src/assets/motions/l0_v2"
DEFAULT_OUTPUT = "robot_init_states_8192.pth"


def _sample_uniform_quaternion_wxyz(n: int, device: str) -> torch.Tensor:
  """Uniform sample on SO(3) returned as (w, x, y, z)."""
  q = torch.randn(n, 4, device=device)
  q = q / q.norm(dim=-1, keepdim=True).clamp(min=1e-8)
  # Force real part >= 0 for canonical hemisphere (purely cosmetic).
  sign = torch.where(q[:, 0:1] < 0, -1.0, 1.0)
  return q * sign


def _sample_joint_pos(soft_limits: torch.Tensor, n: int) -> torch.Tensor:
  """Sample joint pos uniformly inside soft limits.

  Args:
    soft_limits: shape [num_envs, num_joints, 2]. Take the first env as the
      canonical limits (they are identical across envs unless DR is applied).
  """
  lo = soft_limits[0, :, 0]
  hi = soft_limits[0, :, 1]
  u = torch.rand(n, lo.numel(), device=soft_limits.device)
  return lo + (hi - lo) * u


def _collect_batch(
  sim: Simulation,
  scene: Scene,
  robot: Entity,
  drop_height: float,
  drop_height_jitter: float,
  init_lin_vel_scale: float,
  init_ang_vel_scale: float,
  settle_steps: int,
  device: str,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Randomize, settle, and return one batch of (root_state_13, dof_pos)."""
  num_envs = scene.num_envs

  # Random root pose / velocity.
  root_states = robot.data.default_root_state.clone()
  root_states[:, 0] = scene.env_origins[:, 0]
  root_states[:, 1] = scene.env_origins[:, 1]
  root_states[:, 2] = drop_height + (torch.rand(num_envs, device=device) - 0.5) * 2.0 * drop_height_jitter
  root_states[:, 3:7] = _sample_uniform_quaternion_wxyz(num_envs, device)
  root_states[:, 7:10] = (torch.rand(num_envs, 3, device=device) - 0.5) * 2.0 * init_lin_vel_scale
  root_states[:, 10:13] = (torch.rand(num_envs, 3, device=device) - 0.5) * 2.0 * init_ang_vel_scale
  robot.write_root_state_to_sim(root_states)

  # Random joints inside soft limits.
  joint_pos = _sample_joint_pos(robot.data.soft_joint_pos_limits, num_envs)
  joint_vel = torch.zeros_like(joint_pos)
  robot.write_joint_state_to_sim(joint_pos, joint_vel)

  # Settle: step physics so contacts and gravity bring the body to rest.
  for _ in range(settle_steps):
    sim.step()
  scene.update(sim.mj_model.opt.timestep)

  # Read back the settled state.
  # Root pose / velocity in WORLD frame, but strip the per-env translation
  # offset so saved samples are anchored at the origin.
  out_root = torch.zeros(num_envs, 13, device=device)
  out_root[:, 0:3] = robot.data.root_link_pos_w - scene.env_origins
  out_root[:, 3:7] = robot.data.root_link_quat_w  # (w, x, y, z) — see file docstring
  out_root[:, 7:10] = robot.data.root_link_lin_vel_w
  out_root[:, 10:13] = robot.data.root_link_ang_vel_w

  out_dof = robot.data.joint_pos.clone()
  return out_root, out_dof


def main(
  num_states: int = 8192,
  num_envs: int = 1024,
  device: str = "cuda:0",
  drop_height: float = 0.6,
  drop_height_jitter: float = 0.15,
  init_lin_vel_scale: float = 0.3,
  init_ang_vel_scale: float = 0.5,
  settle_steps: int = 300,
  timestep: float = 1.0 / 200.0,
  seed: int = 0,
  output_name: str = DEFAULT_OUTPUT,
):
  """Generate fall/recovery initial states for L0_V2.

  Args:
    num_states: Total number of states to collect.
    num_envs: Parallel environments per batch (limited by GPU memory; each
      batch produces ``num_envs`` samples, so ``ceil(num_states / num_envs)``
      batches are run).
    device: Torch device.
    drop_height: Mean root z when dropped.
    drop_height_jitter: Uniform +/- jitter added to the drop height.
    init_lin_vel_scale: Uniform +/- bound on initial linear velocity (m/s).
    init_ang_vel_scale: Uniform +/- bound on initial angular velocity (rad/s).
    settle_steps: Physics steps per batch to reach a (mostly) settled pose.
    timestep: Physics timestep used while settling. 200 Hz keeps contacts stable.
    seed: RNG seed.
    output_name: File name written under ``src/assets/motions/l0_v2/``.
  """
  torch.manual_seed(seed)
  np.random.seed(seed)

  # Build scene with the requested batch size.
  env_cfg = l0_v2_flat_tracking_env_cfg()
  env_cfg.scene.num_envs = num_envs
  scene = Scene(env_cfg.scene, device=device)
  model = scene.compile()

  sim_cfg = SimulationCfg()
  sim_cfg.mujoco.timestep = timestep
  sim = Simulation(num_envs=num_envs, cfg=sim_cfg, model=model, device=device)
  scene.initialize(sim.mj_model, sim.model, sim.data)

  robot: Entity = scene["robot"]
  scene.reset()

  num_batches = (num_states + num_envs - 1) // num_envs
  print(
    f"[INFO] Collecting {num_states} states using {num_batches} batches "
    f"of {num_envs} envs each (settle_steps={settle_steps}, "
    f"timestep={timestep})."
  )

  root_chunks: list[torch.Tensor] = []
  dof_chunks: list[torch.Tensor] = []

  for _ in tqdm(range(num_batches), desc="Sampling fall states", ncols=100):
    out_root, out_dof = _collect_batch(
      sim=sim,
      scene=scene,
      robot=robot,
      drop_height=drop_height,
      drop_height_jitter=drop_height_jitter,
      init_lin_vel_scale=init_lin_vel_scale,
      init_ang_vel_scale=init_ang_vel_scale,
      settle_steps=settle_steps,
      device=device,
    )
    root_chunks.append(out_root.cpu())
    dof_chunks.append(out_dof.cpu())

  all_root = torch.cat(root_chunks, dim=0)[:num_states].contiguous()
  all_dof = torch.cat(dof_chunks, dim=0)[:num_states].contiguous()

  # Drop pathological samples (NaN / unreasonably high z).
  valid = torch.isfinite(all_root).all(dim=1) & torch.isfinite(all_dof).all(dim=1)
  valid &= all_root[:, 2] < drop_height + drop_height_jitter
  if (~valid).any():
    n_dropped = int((~valid).sum())
    print(f"[WARN] Dropping {n_dropped} non-finite/airborne samples.")
    all_root = all_root[valid]
    all_dof = all_dof[valid]
    if all_root.shape[0] < num_states:
      print(
        f"[WARN] Only {all_root.shape[0]} valid samples remain "
        f"(< requested {num_states}). Re-run with a larger num_states or "
        f"larger settle_steps."
      )

  os.makedirs(OUTPUT_DIR, exist_ok=True)
  out_path = Path(OUTPUT_DIR) / output_name
  payload = {
    "robot_root_states_xyzw": all_root,  # legacy name, contents are (w,x,y,z) quat
    "dof_pos": all_dof,
  }
  torch.save(payload, out_path)
  print(
    f"[INFO] Saved {all_root.shape[0]} states to {out_path} "
    f"(root: {tuple(all_root.shape)}, dof: {tuple(all_dof.shape)})."
  )


if __name__ == "__main__":
  tyro.cli(main, config=mjlab.TYRO_FLAGS)
