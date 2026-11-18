import copy
import os
import inspect
import warnings

import torch
import wandb

from mjlab.rl import RslRlVecEnvWrapper
from mjlab.rl.exporter_utils import (
  attach_metadata_to_onnx,
)
from rsl_rl.runners.amp_on_policy_runner import AmpOnPolicyRunner
from .checkpoint_state import (
  deployment_metadata, onnx_metadata, restore_training_state, training_state,
)


class _OnnxPolicyWrapper(torch.nn.Module):
  """Thin wrapper that exposes ``act_inference`` as ``forward`` for ONNX export.
  
  Includes the obs normalizer so the exported ONNX model expects raw observations
  and C++ deployment does not need to implement normalization separately.
  """

  def __init__(self, actor, obs_normalizer=None):
    super().__init__()
    self.actor = actor
    self.obs_normalizer = obs_normalizer

  def forward(self, obs):
    if self.obs_normalizer is not None:
      obs = self.obs_normalizer(obs)
    return self.actor(obs)


def _onnx_export_kwargs_single_file() -> dict:
  """Build kwargs that request single-file ONNX export across torch versions."""
  try:
    params = inspect.signature(torch.onnx.export).parameters
  except (TypeError, ValueError):
    return {}

  if "external_data" in params:
    return {"external_data": False}
  if "use_external_data_format" in params:
    return {"use_external_data_format": False}
  return {}


def _inline_external_onnx_data(onnx_path: str) -> None:
  """Merge external tensor data back into a single ONNX file if needed."""
  data_path = f"{onnx_path}.data"
  if not os.path.exists(data_path):
    return

  try:
    import onnx

    model = onnx.load(onnx_path, load_external_data=True)
    onnx.save_model(model, onnx_path, save_as_external_data=False)
    if os.path.exists(data_path):
      os.remove(data_path)
    print(f"[INFO]: Inlined external ONNX data into single file: {onnx_path}")
  except Exception as exc:
    print(f"[WARN]: Failed to inline ONNX external data for {onnx_path}: {exc}")


class AMPOnPolicyRunner(AmpOnPolicyRunner):
  env: RslRlVecEnvWrapper

  def _extra_checkpoint_state(self):
    return {
      "deployment_metadata": deployment_metadata(self.env.unwrapped),
      "env_training_state": training_state(self.env.unwrapped),
    }

  def _load_extra_checkpoint_state(self, checkpoint, *, load_optimizer):
    if load_optimizer:
      if "env_training_state" in checkpoint:
        restore_training_state(self.env.unwrapped, checkpoint["env_training_state"])
      else:
        warnings.warn(
          "Legacy checkpoint has no saved curriculum state; command ranges and "
          "reward curriculum weights start from the supplied environment config."
        )

  def _export_policy_to_onnx(self, path: str, filename: str = "policy.onnx"):
    """Export the actor network to ONNX using the local ActorCritic model.
    
    The exported model includes the obs normalizer (if empirical_normalization
    is enabled) so that the ONNX model expects raw observations directly.
    """
    policy = self.alg.policy
    actor = copy.deepcopy(policy.actor).cpu().eval()
    # Include normalizer in the ONNX model if empirical normalization is used
    obs_normalizer = None
    if self.empirical_normalization:
      obs_normalizer = copy.deepcopy(self.obs_normalizer)
      obs_normalizer.to("cpu")
      obs_normalizer.eval()
    wrapper = _OnnxPolicyWrapper(actor, obs_normalizer)
    wrapper.to("cpu")
    wrapper.eval()
    num_obs = policy.num_actor_obs if hasattr(policy, "num_actor_obs") else policy.actor[0].in_features
    dummy_input = torch.zeros(2, num_obs)  # Batch 1 is specialized by torch.export.
    os.makedirs(path, exist_ok=True)

    export_kwargs = dict(
      export_params=True,
      opset_version=18,
      input_names=["obs"],
      output_names=["actions"],
      **_onnx_export_kwargs_single_file(),
    )
    # Prefer the dynamo exporter with dynamic_shapes (avoids the
    # "dynamic_axes is not recommended when dynamo=True" warning). Fall back to
    # dynamic_axes on older torch that lacks dynamic_shapes support.
    if "dynamic_shapes" in inspect.signature(torch.onnx.export).parameters:
      export_kwargs["dynamo"] = True
      export_kwargs["dynamic_shapes"] = {"obs": {0: torch.export.Dim("batch")}}
    else:
      export_kwargs["dynamic_axes"] = {"obs": {0: "batch"}, "actions": {0: "batch"}}

    with warnings.catch_warnings():
      # Silence an internal torch pytree FutureWarning emitted during export.
      warnings.filterwarnings("ignore", category=FutureWarning)
      torch.onnx.export(wrapper, dummy_input, os.path.join(path, filename), **export_kwargs)
    _inline_external_onnx_data(os.path.join(path, filename))

    if self.amp_semantics.export_leaves_actor_in_eval:
      # The 19:18 exporter left the live policy and actor normalizer in eval.
      # Preserve that training effect ONLY for the explicit Original variant,
      # while still exporting a copy instead of moving optimizer parameters.
      policy.eval()
      if self.empirical_normalization:
        self.obs_normalizer.eval()

  def save(self, path: str, infos=None):
    super().save(path, infos)
    policy_path = os.path.dirname(path)
    filename = "policy.onnx"
    self._export_policy_to_onnx(policy_path, filename)
    run_name: str = (
      wandb.run.name if self.logger_type == "wandb" and wandb.run else "local"
    )  # type: ignore[assignment]
    onnx_path = os.path.join(policy_path, filename)
    metadata = deployment_metadata(self.env.unwrapped, run_name)
    attach_metadata_to_onnx(onnx_path, onnx_metadata(metadata))
    _inline_external_onnx_data(onnx_path)
    if self.logger_type in ["wandb"]:
      wandb.save(os.path.join(policy_path, filename), base_path=os.path.dirname(policy_path))
