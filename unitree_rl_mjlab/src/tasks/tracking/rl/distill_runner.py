"""DAgger-style distillation runner for L0_V2 Stage III.

Replaces the legacy weight-slicing stage III path. A 114-d student actor
learns to imitate the deterministic mean action of a frozen 120-d stage II
teacher actor via MSE. Rollouts are mixed teacher / student with a
linearly-annealed DAgger coefficient beta so the student progressively
explores its own state distribution.

Compatible runner interface with ``MjlabOnPolicyRunner`` (consumed by
``scripts/train.py``); only PPO-specific entry points are absent.
"""

from __future__ import annotations

import copy
import os
import time
from typing import cast

import torch
import wandb
from rsl_rl.env.vec_env import VecEnv
from rsl_rl.models import MLPModel
from rsl_rl.utils.logger import Logger
from tensordict import TensorDict
from torch import nn

from mjlab.rl import RslRlVecEnvWrapper
from mjlab.rl.exporter_utils import attach_metadata_to_onnx, get_base_metadata
from mjlab.tasks.tracking.mdp import MotionCommand

from .runner import _OnnxMotionModel
from .runner import _OnnxMotionReferenceModel
from .runner import _maybe_apply_l0_v2_export_metadata


class MotionDistillRunner:
  """DAgger-style distillation runner.

  Teacher: frozen 120-d stage II actor loaded from ``teacher_checkpoint``.
  Student: trainable 114-d actor, random init.
  Env: stage III distill env, exposes ``actor`` (114-d) and ``teacher_actor``
  (120-d) observation groups.
  """

  env: RslRlVecEnvWrapper

  def __init__(
    self,
    env: VecEnv,
    train_cfg: dict,
    log_dir: str | None = None,
    device: str = "cpu",
    *,
    teacher_checkpoint: str | None = None,
    beta_anneal_frac: float = 0.6,
    registry_name: str | None = None,
  ) -> None:
    if env is None and not teacher_checkpoint:
      raise ValueError(
        "MotionDistillRunner requires --teacher-checkpoint=<path.pt>."
      )

    self.env = env
    self.cfg = train_cfg
    self.device = device
    self.log_dir = log_dir
    self.teacher_checkpoint = teacher_checkpoint
    self.beta_anneal_frac = float(beta_anneal_frac)
    self.registry_name = registry_name
    self.teacher: MLPModel | None = None
    self.optimizer: torch.optim.Adam | None = None
    self.logger: Logger | None = None

    self.gpu_world_size = 1
    self.gpu_global_rank = 0
    self.is_distributed = False
    self.cfg.setdefault("multi_gpu", None)

    for key in ("actor", "critic"):
      if key in train_cfg:
        for opt in ("cnn_cfg", "distribution_cfg"):
          if train_cfg[key].get(opt) is None:
            train_cfg[key].pop(opt, None)

    obs = self.env.get_observations()
    if "actor" not in obs.keys():
      raise ValueError("Distill env must expose `actor` obs group (student input).")
    self.is_training_mode = "teacher_actor" in obs.keys()
    if self.is_training_mode and not teacher_checkpoint:
      raise ValueError(
        "MotionDistillRunner requires --teacher-checkpoint=<path.pt>."
      )

    actor_cfg_template: dict = train_cfg["actor"]

    def _build_actor(obs_set: str, obs_groups: dict[str, list[str]]) -> MLPModel:
      kwargs = copy.deepcopy(actor_cfg_template)
      kwargs.pop("class_name", None)
      return MLPModel(
        obs=obs,
        obs_groups=obs_groups,
        obs_set=obs_set,
        output_dim=self.env.num_actions,
        **kwargs,
      ).to(self.device)

    self.student: MLPModel = _build_actor("student", {"student": ["actor"]})
    if self.is_training_mode:
      self.teacher = _build_actor("teacher", {"teacher": ["teacher_actor"]})

      teacher_sd = self._load_teacher_state_dict(teacher_checkpoint)
      missing, unexpected = self.teacher.load_state_dict(teacher_sd, strict=False)
      if missing:
        print(f"[distill] teacher load missing keys: {missing}")
      if unexpected:
        print(f"[distill] teacher load unexpected keys: {unexpected}")
      self.teacher.eval()
      for p in self.teacher.parameters():
        p.requires_grad_(False)
      for b in self.teacher.buffers():
        b.requires_grad_(False)

      alg_cfg = train_cfg.get("algorithm", {})
      self.learning_rate = float(alg_cfg.get("learning_rate", 1.0e-3))
      self.max_grad_norm = float(alg_cfg.get("max_grad_norm", 1.0))
      self.num_learning_epochs = int(alg_cfg.get("num_learning_epochs", 5))
      self.num_mini_batches = int(alg_cfg.get("num_mini_batches", 4))
      self.optimizer = torch.optim.Adam(
        self.student.parameters(), lr=self.learning_rate
      )

      self.cfg.setdefault("logger", "tensorboard")
      self.cfg.setdefault("upload_model", False)
      self.cfg.setdefault("save_interval", 500)
      self.cfg["algorithm"] = dict(alg_cfg)
      self.cfg["algorithm"].setdefault("rnd_cfg", None)

      self.logger = Logger(
        log_dir=log_dir,
        cfg=self.cfg,
        env_cfg=self.env.cfg,
        num_envs=self.env.num_envs,
        is_distributed=False,
        gpu_world_size=1,
        gpu_global_rank=0,
        device=self.device,
      )
    else:
      self.learning_rate = 0.0
      self.max_grad_norm = 0.0
      self.num_learning_epochs = 0
      self.num_mini_batches = 0

    self.current_learning_iteration = 0

  def _load_teacher_state_dict(self, path: str) -> dict[str, torch.Tensor]:
    loaded = torch.load(path, map_location=self.device, weights_only=False)
    actor_sd = loaded.get("actor_state_dict")
    if actor_sd is None:
      model_state = loaded.get("model_state_dict")
      if model_state is not None:
        actor_sd = {}
        for k, v in model_state.items():
          if k.startswith("actor."):
            actor_sd[k.replace("actor.", "mlp.")] = v
          elif k.startswith("actor_obs_normalizer."):
            actor_sd[k.replace("actor_obs_normalizer.", "obs_normalizer.")] = v
          elif k in ("std", "log_std"):
            actor_sd[k] = v
      if actor_sd is None:
        raise ValueError(
          f"Teacher checkpoint {path} has neither `actor_state_dict` nor "
          "`model_state_dict`."
        )
    sd = dict(actor_sd)
    if "std" in sd:
      sd["distribution.std_param"] = sd.pop("std")
    if "log_std" in sd:
      sd["distribution.log_std_param"] = sd.pop("log_std")
    return sd

  def add_git_repo_to_log(self, repo_file_path: str) -> None:
    if self.logger is not None:
      self.logger.git_status_repos.append(repo_file_path)

  def learn(
    self, num_learning_iterations: int, init_at_random_ep_len: bool = False
  ) -> None:
    if not self.is_training_mode or self.teacher is None:
      raise RuntimeError(
        "MotionDistillRunner.learn() requires the distill training env with "
        "`teacher_actor` observations."
      )
    if self.optimizer is None or self.logger is None:
      raise RuntimeError("MotionDistillRunner training state is not initialized.")

    if init_at_random_ep_len:
      self.env.episode_length_buf = torch.randint_like(
        self.env.episode_length_buf, high=int(self.env.max_episode_length)
      )

    beta_anneal_iters = max(
      int(self.beta_anneal_frac * num_learning_iterations), 1
    )
    num_steps_per_env = int(self.cfg["num_steps_per_env"])
    save_interval = int(self.cfg.get("save_interval", 500))

    obs = self.env.get_observations().to(self.device)
    self.student.train()
    self.teacher.eval()
    self.logger.init_logging_writer()

    start_it = self.current_learning_iteration
    total_it = start_it + num_learning_iterations

    student_obs_dim = obs["actor"].shape[-1]
    num_envs = self.env.num_envs

    for it in range(start_it, total_it):
      iter_start = time.time()
      beta = max(0.0, 1.0 - it / beta_anneal_iters)

      obs_buf = torch.empty(
        num_steps_per_env, num_envs, student_obs_dim, device=self.device
      )
      target_buf = torch.empty(
        num_steps_per_env, num_envs, self.env.num_actions, device=self.device
      )
      teacher_drive_count = 0

      with torch.no_grad():
        for step in range(num_steps_per_env):
          teacher_action = self.teacher(obs).detach()
          student_action = self.student(obs).detach()
          use_teacher = torch.rand(num_envs, device=self.device) < beta
          teacher_drive_count += int(use_teacher.sum().item())
          env_action = torch.where(
            use_teacher.unsqueeze(-1), teacher_action, student_action
          )

          obs_buf[step].copy_(obs["actor"])
          target_buf[step].copy_(teacher_action)

          next_obs, rewards, dones, extras = self.env.step(
            env_action.to(self.env.device)
          )
          next_obs = next_obs.to(self.device)
          rewards = rewards.to(self.device)
          dones = dones.to(self.device)
          self.student.update_normalization(next_obs)
          self.logger.process_env_step(rewards, dones, extras, None)
          obs = next_obs

      stop = time.time()
      collect_time = stop - iter_start
      learn_start = stop

      obs_flat = obs_buf.reshape(-1, student_obs_dim)
      target_flat = target_buf.reshape(-1, self.env.num_actions)
      num_samples = obs_flat.shape[0]
      mini_batch_size = max(num_samples // self.num_mini_batches, 1)

      running_loss = 0.0
      count = 0
      for _epoch in range(self.num_learning_epochs):
        perm = torch.randperm(num_samples, device=self.device)
        for mb_start in range(0, num_samples, mini_batch_size):
          idx = perm[mb_start : mb_start + mini_batch_size]
          obs_td = TensorDict(
            {"actor": obs_flat[idx]}, batch_size=[idx.shape[0]]
          )
          pred = self.student(obs_td)
          loss = torch.nn.functional.mse_loss(pred, target_flat[idx])
          self.optimizer.zero_grad(set_to_none=True)
          loss.backward()
          nn.utils.clip_grad_norm_(
            self.student.parameters(), self.max_grad_norm
          )
          self.optimizer.step()
          running_loss += float(loss.item())
          count += 1
      mean_loss = running_loss / max(count, 1)

      stop = time.time()
      learn_time = stop - learn_start
      self.current_learning_iteration = it

      teacher_drive_frac = teacher_drive_count / float(
        num_steps_per_env * num_envs
      )
      with torch.no_grad():
        student_action_norm = float(target_buf.std().item())
        action_std_proxy = torch.tensor(
          [student_action_norm], device=self.device
        )

      loss_dict = {
        "behavior": mean_loss,
        "dagger_beta": beta,
        "teacher_drive_frac": teacher_drive_frac,
      }
      self.logger.log(
        it=it,
        start_it=start_it,
        total_it=total_it,
        collect_time=collect_time,
        learn_time=learn_time,
        loss_dict=loss_dict,
        learning_rate=self.learning_rate,
        action_std=action_std_proxy,
        rnd_weight=None,
      )

      if (
        self.logger.writer is not None
        and self.log_dir is not None
        and it % save_interval == 0
      ):
        self.save(os.path.join(self.log_dir, f"model_{it}.pt"))

    if self.logger.writer is not None and self.log_dir is not None:
      self.save(
        os.path.join(self.log_dir, f"model_{self.current_learning_iteration}.pt")
      )
      self.logger.stop_logging_writer()

  def save(self, path: str, infos: dict | None = None) -> None:
    env_state = {"common_step_counter": self.env.unwrapped.common_step_counter}
    infos = {**(infos or {}), "env_state": env_state}
    student_sd = self.student.state_dict()
    saved_dict = {
      "actor_state_dict": student_sd,
      "student_state_dict": student_sd,
      "optimizer_state_dict": (
        self.optimizer.state_dict() if self.optimizer is not None else None
      ),
      "iter": self.current_learning_iteration,
      "infos": infos,
    }
    torch.save(saved_dict, path)

    policy_path = os.path.dirname(path) + "/"
    filename = os.path.basename(policy_path.rstrip("/")) + ".onnx"
    self.export_motion_policy_to_onnx(policy_path, filename)
    self.export_policy_to_onnx(policy_path, "policy.onnx")

    if (
      getattr(self.logger, "logger_type", None) == "wandb"
      and wandb.run is not None
    ):
      wandb.save(policy_path + filename, base_path=os.path.dirname(policy_path))
      if self.registry_name is not None:
        wandb.run.use_artifact(self.registry_name)
        self.registry_name = None

  def load(
    self,
    path: str,
    load_cfg: dict | None = None,
    strict: bool = True,
    map_location: str | None = None,
  ) -> dict:
    del load_cfg
    loaded_dict = torch.load(
      path, map_location=map_location, weights_only=False
    )
    student_sd = (
      loaded_dict.get("student_state_dict")
      or loaded_dict.get("actor_state_dict")
    )
    if student_sd is None:
      raise ValueError(
        f"Checkpoint {path} has no `student_state_dict` / `actor_state_dict`."
      )
    self.student.load_state_dict(student_sd, strict=strict)
    if (
      self.optimizer is not None
      and loaded_dict.get("optimizer_state_dict") is not None
    ):
      self.optimizer.load_state_dict(loaded_dict["optimizer_state_dict"])
    if "iter" in loaded_dict:
      self.current_learning_iteration = int(loaded_dict["iter"])
    infos = loaded_dict.get("infos") or {}
    if infos and "env_state" in infos:
      self.env.unwrapped.common_step_counter = infos["env_state"][
        "common_step_counter"
      ]
    return infos

  def get_inference_policy(self, device: str | None = None) -> MLPModel:
    self.student.eval()
    return self.student.to(device) if device else self.student

  def export_policy_to_onnx(
    self, path: str, filename: str = "policy.onnx", verbose: bool = False
  ) -> None:
    os.makedirs(path, exist_ok=True)
    onnx_model = self.student.as_onnx(verbose=verbose)
    onnx_model.to("cpu")
    onnx_model.eval()
    torch.onnx.export(
      onnx_model,
      onnx_model.get_dummy_inputs(),
      os.path.join(path, filename),
      export_params=True,
      opset_version=18,
      verbose=verbose,
      input_names=onnx_model.input_names,
      output_names=onnx_model.output_names,
      dynamic_axes={},
      dynamo=False,
    )

  def export_motion_policy_to_onnx(
    self, path: str, filename: str = "policy.onnx", verbose: bool = False
  ) -> None:
    os.makedirs(path, exist_ok=True)
    cmd = cast(
      MotionCommand, self.env.unwrapped.command_manager.get_term("motion")
    )
    model = _OnnxMotionModel(self.student, cmd.motion)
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

    self.attach_export_metadata(path, filename)

  def export_motion_reference_to_onnx(
    self, path: str, filename: str = "motion.onnx", verbose: bool = False
  ) -> None:
    os.makedirs(path, exist_ok=True)
    cmd = cast(
      MotionCommand, self.env.unwrapped.command_manager.get_term("motion")
    )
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
    run_name = (
      wandb.run.name
      if getattr(self.logger, "logger_type", None) == "wandb" and wandb.run
      else "local"
    )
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
