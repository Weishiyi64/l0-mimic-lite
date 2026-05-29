import os
import re
from typing import cast

import torch
import wandb
from rsl_rl.env.vec_env import VecEnv
from torch import nn

from mjlab.rl import RslRlVecEnvWrapper
from mjlab.rl.exporter_utils import (
  attach_metadata_to_onnx,
  get_base_metadata,
)
from mjlab.rl.runner import MjlabOnPolicyRunner
from mjlab.tasks.tracking.mdp import MotionCommand


ACTOR_NOVEL_OBS_REMOVED_SLICES = ((42, 45), (51, 54))


def _kept_obs_columns(
  source_dim: int,
  remove_obs_slices: tuple[tuple[int, int], ...],
) -> torch.Tensor:
  keep = torch.ones(source_dim, dtype=torch.bool)
  for start, stop in remove_obs_slices:
    keep[start:stop] = False
  return torch.nonzero(keep, as_tuple=False).flatten()


def migrate_actor_obs_state_dict(
  loaded_actor_state_dict: dict[str, torch.Tensor],
  target_actor_state_dict: dict[str, torch.Tensor],
  remove_obs_slices: tuple[tuple[int, int], ...] = ACTOR_NOVEL_OBS_REMOVED_SLICES,
) -> dict[str, torch.Tensor]:
  """Adapt actor input tensors when selected actor observations are removed."""
  migrated = dict(loaded_actor_state_dict)
  loaded_dim = loaded_actor_state_dict["mlp.0.weight"].shape[1]
  target_dim = target_actor_state_dict["mlp.0.weight"].shape[1]
  keep_cols = _kept_obs_columns(loaded_dim, remove_obs_slices)

  if keep_cols.numel() != target_dim:
    raise ValueError(
      "Actor observation migration has incompatible dimensions: "
      f"loaded_dim={loaded_dim}, target_dim={target_dim}, kept={keep_cols.numel()}"
    )

  migrated["mlp.0.weight"] = loaded_actor_state_dict["mlp.0.weight"][:, keep_cols]
  for key in ("obs_normalizer._mean", "obs_normalizer._var", "obs_normalizer._std"):
    if key in loaded_actor_state_dict and key in target_actor_state_dict:
      migrated[key] = loaded_actor_state_dict[key][:, keep_cols]

  return migrated


def _migrate_loaded_actor_if_needed(
  loaded_dict: dict,
  target_actor_state_dict: dict[str, torch.Tensor],
) -> bool:
  loaded_actor_state_dict = loaded_dict.get("actor_state_dict")
  if not loaded_actor_state_dict:
    return False

  loaded_weight = loaded_actor_state_dict.get("mlp.0.weight")
  target_weight = target_actor_state_dict.get("mlp.0.weight")
  if loaded_weight is None or target_weight is None:
    return False
  if loaded_weight.shape == target_weight.shape:
    return False

  loaded_dim = loaded_weight.shape[1]
  target_dim = target_weight.shape[1]
  removed_dim = sum(
    stop - start for start, stop in ACTOR_NOVEL_OBS_REMOVED_SLICES
  )
  expected_target_dim = loaded_dim - removed_dim
  if target_dim != expected_target_dim:
    return False

  loaded_dict["actor_state_dict"] = migrate_actor_obs_state_dict(
    loaded_actor_state_dict,
    target_actor_state_dict,
  )
  loaded_dict.pop("optimizer_state_dict", None)
  return True


def _maybe_apply_l0_v2_export_metadata(
  metadata: dict[str, list | str | float],
) -> dict[str, list | str | float]:
  """Patch L0_V2 torque-motor metadata with software PD actuator gains."""
  joint_names = metadata.get("joint_names")
  if not isinstance(joint_names, list):
    return metadata
  try:
    from src.assets.robots.l0_v2.l0_v2_constants import L0_V2_ARTICULATION
    from src.assets.robots.l0_v2.l0_v2_constants import L0_V2_JOINT_TORQUE_LIMITS
  except Exception:
    return metadata
  if set(joint_names) != set(L0_V2_JOINT_TORQUE_LIMITS):
    return metadata

  def _actuator_for_joint(name: str):
    matches = [
      actuator
      for actuator in L0_V2_ARTICULATION.actuators
      if any(re.fullmatch(pattern, name) for pattern in actuator.target_names_expr)
    ]
    if len(matches) != 1:
      return None
    return matches[0]

  actuators = [_actuator_for_joint(str(name)) for name in joint_names]
  if any(actuator is None for actuator in actuators):
    return metadata
  patched = dict(metadata)
  patched["joint_stiffness"] = [float(actuator.stiffness) for actuator in actuators]
  patched["joint_damping"] = [float(actuator.damping) for actuator in actuators]
  return patched


class _OnnxMotionModel(nn.Module):
  """ONNX-exportable model that wraps the policy and bundles motion reference data."""

  def __init__(self, actor, motion):
    super().__init__()
    self.policy = actor.as_onnx(verbose=False)
    self.register_buffer("joint_pos", motion.joint_pos.to("cpu"))
    self.register_buffer("joint_vel", motion.joint_vel.to("cpu"))
    self.register_buffer("body_pos_w", motion.body_pos_w.to("cpu"))
    self.register_buffer("body_quat_w", motion.body_quat_w.to("cpu"))
    self.register_buffer("body_lin_vel_w", motion.body_lin_vel_w.to("cpu"))
    self.register_buffer("body_ang_vel_w", motion.body_ang_vel_w.to("cpu"))
    self.time_step_total: int = self.joint_pos.shape[0]  # type: ignore[index]

  def forward(self, x, time_step):
    time_step_clamped = torch.clamp(
      time_step.long().squeeze(-1), max=self.time_step_total - 1
    )
    return (
      self.policy(x),
      self.joint_pos[time_step_clamped],  # type: ignore[index]
      self.joint_vel[time_step_clamped],  # type: ignore[index]
      self.body_pos_w[time_step_clamped],  # type: ignore[index]
      self.body_quat_w[time_step_clamped],  # type: ignore[index]
      self.body_lin_vel_w[time_step_clamped],  # type: ignore[index]
      self.body_ang_vel_w[time_step_clamped],  # type: ignore[index]
    )


class _OnnxMotionReferenceModel(nn.Module):
  """ONNX-exportable model that returns only reference motion tensors."""

  def __init__(self, motion):
    super().__init__()
    self.register_buffer("joint_pos", motion.joint_pos.to("cpu"))
    self.register_buffer("joint_vel", motion.joint_vel.to("cpu"))
    self.register_buffer("body_pos_w", motion.body_pos_w.to("cpu"))
    self.register_buffer("body_quat_w", motion.body_quat_w.to("cpu"))
    self.register_buffer("body_lin_vel_w", motion.body_lin_vel_w.to("cpu"))
    self.register_buffer("body_ang_vel_w", motion.body_ang_vel_w.to("cpu"))
    self.time_step_total: int = self.joint_pos.shape[0]  # type: ignore[index]

  def forward(self, time_step):
    time_step_clamped = torch.clamp(
      time_step.long().squeeze(-1), max=self.time_step_total - 1
    )
    return (
      self.joint_pos[time_step_clamped],  # type: ignore[index]
      self.joint_vel[time_step_clamped],  # type: ignore[index]
      self.body_pos_w[time_step_clamped],  # type: ignore[index]
      self.body_quat_w[time_step_clamped],  # type: ignore[index]
      self.body_lin_vel_w[time_step_clamped],  # type: ignore[index]
      self.body_ang_vel_w[time_step_clamped],  # type: ignore[index]
    )


class MotionTrackingOnPolicyRunner(MjlabOnPolicyRunner):
  env: RslRlVecEnvWrapper

  def __init__(
    self,
    env: VecEnv,
    train_cfg: dict,
    log_dir: str | None = None,
    device: str = "cpu",
    registry_name: str | None = None,
  ):
    super().__init__(env, train_cfg, log_dir, device)
    self.registry_name = registry_name

  def export_motion_policy_to_onnx(
    self, path: str, filename: str = "policy.onnx", verbose: bool = False
  ) -> None:
    os.makedirs(path, exist_ok=True)
    cmd = cast(MotionCommand, self.env.unwrapped.command_manager.get_term("motion"))
    model = _OnnxMotionModel(self.alg.get_policy(), cmd.motion)
    model.to("cpu")
    model.eval()
    obs = torch.zeros(1, model.policy.input_size)
    time_step = torch.zeros(1, 1)
    torch.onnx.export(
      model,
      (obs, time_step),
      os.path.join(path, filename),
      export_params=True,
      opset_version=18,
      verbose=verbose,
      input_names=["obs", "time_step"],
      output_names=[
        "actions",
        "joint_pos",
        "joint_vel",
        "body_pos_w",
        "body_quat_w",
        "body_lin_vel_w",
        "body_ang_vel_w",
      ],
      dynamic_axes={},
      dynamo=False,
    )

  def export_motion_reference_to_onnx(
    self, path: str, filename: str = "motion.onnx", verbose: bool = False
  ) -> None:
    os.makedirs(path, exist_ok=True)
    cmd = cast(MotionCommand, self.env.unwrapped.command_manager.get_term("motion"))
    model = _OnnxMotionReferenceModel(cmd.motion)
    model.to("cpu")
    model.eval()
    time_step = torch.zeros(1, 1)
    torch.onnx.export(
      model,
      (time_step,),
      os.path.join(path, filename),
      export_params=True,
      opset_version=18,
      verbose=verbose,
      input_names=["time_step"],
      output_names=[
        "joint_pos",
        "joint_vel",
        "body_pos_w",
        "body_quat_w",
        "body_lin_vel_w",
        "body_ang_vel_w",
      ],
      dynamic_axes={},
      dynamo=False,
    )

  def attach_export_metadata(self, path: str, filename: str) -> None:
    run_name: str = (
      wandb.run.name
      if getattr(self.logger, "logger_type", None) == "wandb" and wandb.run
      else "local"
    )  # type: ignore[assignment]
    metadata = get_base_metadata(self.env.unwrapped, run_name)
    motion_term = cast(
      MotionCommand, self.env.unwrapped.command_manager.get_term("motion")
    )
    metadata.update(
      {
        "anchor_body_name": motion_term.cfg.anchor_body_name,
        "body_names": list(motion_term.cfg.body_names),
      }
    )
    metadata = _maybe_apply_l0_v2_export_metadata(metadata)
    attach_metadata_to_onnx(os.path.join(path, filename), metadata)

  def save(self, path: str, infos=None):
    super().save(path, infos)
    policy_path = path.split("model")[0]
    filename = policy_path.split("/")[-2] + ".onnx"
    self.export_motion_policy_to_onnx(policy_path, filename)
    self.export_policy_to_onnx(policy_path, "policy.onnx")
    self.attach_export_metadata(policy_path, filename)
    if self.logger.logger_type in ["wandb"]:
      wandb.save(policy_path + filename, base_path=os.path.dirname(policy_path))
      if self.registry_name is not None:
        wandb.run.use_artifact(self.registry_name)  # type: ignore
        self.registry_name = None

  def load(
    self,
    path: str,
    load_cfg: dict | None = None,
    strict: bool = True,
    map_location: str | None = None,
  ) -> dict:
    loaded_dict = torch.load(path, map_location=map_location, weights_only=False)

    if "model_state_dict" in loaded_dict:
      print(f"Detected legacy checkpoint at {path}. Migrating to new format...")
      model_state_dict = loaded_dict.pop("model_state_dict")
      actor_state_dict = {}
      critic_state_dict = {}

      for key, value in model_state_dict.items():
        if key.startswith("actor."):
          new_key = key.replace("actor.", "mlp.")
          actor_state_dict[new_key] = value
        elif key.startswith("actor_obs_normalizer."):
          new_key = key.replace("actor_obs_normalizer.", "obs_normalizer.")
          actor_state_dict[new_key] = value
        elif key in ["std", "log_std"]:
          actor_state_dict[key] = value

        if key.startswith("critic."):
          new_key = key.replace("critic.", "mlp.")
          critic_state_dict[new_key] = value
        elif key.startswith("critic_obs_normalizer."):
          new_key = key.replace("critic_obs_normalizer.", "obs_normalizer.")
          critic_state_dict[new_key] = value

      loaded_dict["actor_state_dict"] = actor_state_dict
      loaded_dict["critic_state_dict"] = critic_state_dict

    actor_sd = loaded_dict.get("actor_state_dict", {})
    if "std" in actor_sd:
      actor_sd["distribution.std_param"] = actor_sd.pop("std")
    if "log_std" in actor_sd:
      actor_sd["distribution.log_std_param"] = actor_sd.pop("log_std")

    migrated_actor = _migrate_loaded_actor_if_needed(
      loaded_dict,
      self.alg.actor.state_dict(),
    )
    if migrated_actor:
      print(
        "[INFO]: Migrated actor checkpoint from 120 obs to 114 obs "
        "by removing motion_anchor_pos_b/base_lin_vel columns; optimizer state skipped."
      )
      if load_cfg is None:
        load_cfg = {
          "actor": True,
          "critic": True,
          "optimizer": False,
          "iteration": True,
          "rnd": True,
        }
      else:
        load_cfg = {**load_cfg, "optimizer": False}

    load_iteration = self.alg.load(loaded_dict, load_cfg, strict)
    if load_iteration:
      self.current_learning_iteration = loaded_dict["iter"]

    infos = loaded_dict["infos"]
    if infos and "env_state" in infos:
      self.env.unwrapped.common_step_counter = infos["env_state"]["common_step_counter"]
    return infos
