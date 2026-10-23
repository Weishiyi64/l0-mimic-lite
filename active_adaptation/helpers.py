import torch
import hydra
import numpy as np
import time
import os
import datetime
import imageio.v2 as imageio
from collections import OrderedDict

from termcolor import colored
from omegaconf import OmegaConf, DictConfig
from tensordict import TensorDictBase
from active_adaptation.utils.wandb import parse_checkpoint, CheckpointBase
from active_adaptation.utils.profiling import ScopedTimer

import active_adaptation


_CHECKPOINT_LOAD_MODES = {"transfer", "resume", "eval"}
_TRAINING_STATE_KEYS = {"last_iter", "optimizer_state", "pace_state"}


def verify_policy_checkpoint(policy, checkpoint_state, modules=None):
    """Verify loaded tensors, including modules whose loader only emits warnings."""
    actual = policy.state_dict()
    if modules is None:
        modules = [name for name in ("gae", "value_norm", "actor", "critic", "vecnorms") if name in actual]
    for name in modules:
        saved = checkpoint_state["policy"][name]
        current = actual[name]
        saved_keys = set(saved)
        current_keys = set(current)
        allowed_lora_keys = {
            key
            for key in current_keys
            if key.endswith(("lora_A", "lora_B"))
        }
        loading_plain_actor_into_lora = (
            name == "actor"
            and bool(getattr(getattr(policy, "cfg", None), "lora_enabled", False))
            and saved_keys <= current_keys
            and current_keys - saved_keys <= allowed_lora_keys
        )
        if saved_keys != current_keys and not loading_plain_actor_into_lora:
            raise ValueError(f"Checkpoint {name} keys do not match the policy")
        for key, value in saved.items():
            if isinstance(value, torch.Tensor):
                loaded = current[key]
                if not torch.isfinite(value).all() or not torch.equal(value.cpu(), loaded.detach().cpu()):
                    raise ValueError(f"Checkpoint was not loaded exactly or is non-finite: {name}.{key}")


def prepare_policy_checkpoint(
    checkpoint_state: dict,
    load_mode: str,
) -> dict:
    """Validate and filter a policy checkpoint for the requested load mode."""
    if load_mode not in _CHECKPOINT_LOAD_MODES:
        choices = ", ".join(sorted(_CHECKPOINT_LOAD_MODES))
        raise ValueError(
            f"checkpoint_load_mode must be one of {choices}; got {load_mode!r}"
        )
    if "policy" not in checkpoint_state:
        raise KeyError("Checkpoint is missing required 'policy' state")

    policy_state = checkpoint_state["policy"]
    if not isinstance(policy_state, dict):
        raise TypeError("Checkpoint 'policy' state must be a mapping")
    if load_mode == "resume":
        return policy_state
    return OrderedDict(
        (key, value)
        for key, value in policy_state.items()
        if key not in _TRAINING_STATE_KEYS
    )

class Every:
    def __init__(self, func, steps):
        self.func = func
        self.steps = steps
        self.i = 0

    def __call__(self, *args, **kwargs):
        if self.i % self.steps == 0:
            self.func(*args, **kwargs)
        self.i += 1


def make_env_policy(cfg: DictConfig, checkpoint: CheckpointBase | None = None):
    OmegaConf.set_struct(cfg, False)
    cfg.seed = cfg.seed + active_adaptation.get_local_rank()
    
    from active_adaptation.envs import _EnvBase
    from torchrl.envs.transforms import TransformedEnv, Compose, InitTracker, StepCounter
    
    # Select the appropriate backend-specific environment class
    backend = active_adaptation.get_backend()
    if backend == "isaaclab":
        env_cls = _EnvBase.registry[cfg.task.get("env_class", "IsaacBackendEnv")]
    elif backend == "mujoco":
        env_cls = _EnvBase.registry[cfg.task.get("env_class", "MujocoBackendEnv")]
        cfg.task.num_envs = 1
        cfg.task.reward = {}
    elif backend == "mjlab":
        env_cls = _EnvBase.registry[cfg.task.get("env_class", "MjlabBackendEnv")]
    else:
        raise ValueError(f"Unknown backend: {backend}")
    
    policy_in_keys = cfg.algo.get("in_keys", None)
    if policy_in_keys is None:
        raise ValueError("Specify `in_keys` (e.g., `policy`, `priv`) in `cfg.algo`.")

    for obs_group_key in list(cfg.task.observation.keys()):
        if (
            obs_group_key not in policy_in_keys
            and not obs_group_key.endswith("_")
            and not obs_group_key.startswith("_")
        ):
            cfg.task.observation.pop(obs_group_key)
            print(colored(f"Discard obs group {obs_group_key} as it is not used.", "yellow"))
    
    base_env = env_cls(cfg.task, str(cfg.device), headless=cfg.headless)

    if checkpoint is None:
        checkpoint = parse_checkpoint(cfg.checkpoint_path)
    if checkpoint is not None:
        checkpoint.update()
    checkpoint_path = checkpoint.get_path() if checkpoint else None
    print(f"[Info]: Using checkpoint from: {checkpoint_path}")
    if checkpoint_path is not None:
        # Eval does not restore optimizer state. Keep its potentially large CUDA
        # tensors off the GPU; enabled controls also use CPU staging on resume.
        controls = cfg.get("training_control", {})
        cpu_load = (cfg.get("checkpoint_load_mode", "resume") == "eval" or
                    controls.get("early_stop", False) or controls.get("select_best", False))
        state_dict = torch.load(checkpoint_path, weights_only=False,
                                **({"map_location": "cpu"} if cpu_load else {}))
    else:
        state_dict = {}
    
    transform = Compose(InitTracker(), StepCounter())

    env = TransformedEnv(base_env, transform)
    env.set_seed(cfg.seed)
    
    # setup policy
    policy_cls = hydra.utils.get_class(cfg.algo._target_)
    print(f"Creating policy {policy_cls} on device {base_env.device}")
    policy = policy_cls(
        cfg.algo,
        env.observation_spec, 
        env.action_spec, 
        env.reward_spec,
        device=base_env.device,
        env=env
    )
    
    if checkpoint_path is not None:
        load_mode = str(cfg.get("checkpoint_load_mode", "resume"))
        policy_state = prepare_policy_checkpoint(state_dict, load_mode)
        print(colored("[Info]: Load policy from checkpoint.", "green"))
        print(colored(f"[Info]: Checkpoint load mode: {load_mode}.", "green"))
        policy.load_state_dict(policy_state)
        controls = cfg.get("training_control", {})
        if (cfg.get("strict_checkpoint_loading", False) or
                controls.get("early_stop", False) or controls.get("select_best", False)):
            verify_policy_checkpoint(policy, state_dict)
    
    if hasattr(policy, "make_tensordict_primer"):
        primer = policy.make_tensordict_primer()
        print(colored(f"[Info]: Add TensorDictPrimer {primer}.", "green"))
        transform.append(primer)
        env = TransformedEnv(env.base_env, transform)

    controls = cfg.get("training_control", {})
    if controls.get("early_stop", False) or controls.get("select_best", False):
        from mimic_lite_learning.training_control_runtime import restore_environment
        restore_environment(base_env, cfg, state_dict, checkpoint_path)

    return env, policy


from torchrl.envs import TransformedEnv, ExplorationType, set_exploration_type
from tqdm import tqdm

@torch.inference_mode()
def evaluate(
    env: TransformedEnv,
    policy: torch.nn.Module,
    seed: int=0, 
    exploration_type: ExplorationType=ExplorationType.MODE,
    render=False,
    keys=[("next", "stats")],
):
    """
    Evaluate the policy on the environment, selecting `keys` from the trajectory.
    If `render` is True, record and save the video.
    """
    keys = set(keys)
    keys.add(("next", "done"))

    env.eval()
    env.set_seed(seed)

    tensordict_ = env.reset()
    trajs = []
    frames = []

    inference_time = []
    torch.compiler.cudagraph_mark_step_begin()
    max_episode_length = env.cfg.max_episode_length
    with ScopedTimer("rollout"), set_exploration_type(exploration_type):
        for i in tqdm(range(max_episode_length), miniters=10):
            s = time.perf_counter()
            tensordict_ = policy(tensordict_)
            e = time.perf_counter()
            inference_time.append(e - s)
            tensordict, tensordict_ = env.step_and_maybe_reset(tensordict_)
            trajs.append(tensordict.select(*keys, strict=False).cpu())
            if render:
                frames.append(env.render("rgb_array"))
    inference_time = np.mean(inference_time[5:])
    print(f"Average inference time: {inference_time:.4f} s")

    trajs: TensorDictBase = torch.stack(trajs, dim=1)
    done = trajs.get(("next", "done"))
    episode_cnt = len(done.nonzero())
    first_done = torch.argmax(done.long(), dim=1).cpu()

    def take_first_episode(tensor: torch.Tensor):
        indices = first_done.reshape(first_done.shape+(1,)*(tensor.ndim-2))
        return torch.take_along_dim(tensor, indices, dim=1).reshape(-1)

    info = {}
    stats = {}
    compute_std_for = ["return", "survival"]
    for k, v in trajs["next", "stats"].items(True, True):
        v = take_first_episode(v)
        key = "eval/" + ("/".join(k) if isinstance(k, tuple) else k)
        stats[key] = v
        info[key] = torch.mean(v.float()).item()
        if k in compute_std_for:
            info[key + "_std"] = torch.std(v.float()).item()

    # log video
    if len(frames):
        time_str = datetime.datetime.now().strftime("%m-%d_%H-%M")
        video_path = os.path.join(os.path.dirname(__file__), f"recording-{time_str}.mp4")
        with imageio.get_writer(video_path, fps=int(1 / env.step_dt), codec="h264") as writer:
            for frame in frames:
                writer.append_data(np.asarray(frame, dtype=np.uint8))
        frames.clear()

    info["episode_cnt"] = episode_cnt
    return dict(sorted(info.items())), trajs, stats
