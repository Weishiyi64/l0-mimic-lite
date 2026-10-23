from __future__ import annotations

import copy
import os
import warnings
from collections import OrderedDict
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence, Tuple, Union

import torch
import torch.distributions as D
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import torch.utils._pytree as pytree
from hydra.core.config_store import ConfigStore
from tensordict import TensorDict
from tensordict.nn import (
    TensorDictModule as Mod,
    TensorDictSequential as Seq,
    set_composite_lp_aggregate,
)
from torch.nn.parallel import DistributedDataParallel as DDP
from torchrl.data import Composite as CompositeSpec, TensorSpec
from torchrl.envs.transforms import TensorDictPrimer
from torchrl.modules import ProbabilisticActor

import active_adaptation as aa
from active_adaptation.learning.modules.distributions import IndependentNormal
from active_adaptation.learning.modules.vecnorm import VecNorm
from active_adaptation.learning.ppo.common import (
    ACTION_KEY,
    CMD_KEY,
    DONE_KEY,
    OBS_KEY,
    OBS_PRIV_KEY,
    REWARD_KEY,
    TERM_KEY,
    CatTensors,
    GAE,
    make_batch,
    make_mlp,
)
from active_adaptation.learning.ppo.ppo_base import PPOBase
from active_adaptation.learning.utils.opt import MuonAdamWWrapper
from active_adaptation.learning.utils.valuenorm import ValueNorm1, ValueNormFake
from active_adaptation.utils.profiling import ScopedTimer

from .common import (
    ActorROA,
    MeanAction,
    NullVecNorm,
    ObsOODDetector,
    check_vecnorm_divergence,
)
from .lora import freeze_non_lora_actor_parameters, inject_lora_linear_layers


torch.set_float32_matmul_precision("high")

PROFILE_SYNC_TIMERS = os.environ.get("AA_PROFILE_SYNC_TIMERS", "0").lower() in {
    "1",
    "true",
    "yes",
    "on",
}


class ResidualActorFeatureGate(nn.Module):
    def __init__(self, alpha_init: float) -> None:
        super().__init__()
        self.alpha_raw = nn.Parameter(torch.tensor(alpha_init, dtype=torch.float32))

    @property
    def alpha(self) -> torch.Tensor:
        return torch.sigmoid(self.alpha_raw)

    def forward(
        self,
        base_feature: torch.Tensor,
        residual_feature: torch.Tensor,
    ) -> torch.Tensor:
        alpha = self.alpha.to(dtype=base_feature.dtype)
        return base_feature + alpha * residual_feature


class RolloutActorAutocast(nn.Module):
    def __init__(
        self,
        actor: ProbabilisticActor,
        *,
        dist_cls: type[D.Distribution],
        dist_keys: tuple[str, ...],
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.actor = actor
        self.dist_cls = dist_cls
        self.dist_keys = dist_keys
        self.dtype = dtype
        self.in_keys = actor.in_keys
        self.out_keys = [f"{ACTION_KEY}_log_prob", ACTION_KEY] + list(dist_keys)

    def forward(self, tensordict: TensorDict) -> TensorDict:
        actor = self.actor.module if isinstance(self.actor, DDP) else self.actor
        actor_module = (
            actor.module[0] if isinstance(actor.module, nn.ModuleList) else actor.module
        )
        device_type = next(actor_module.parameters()).device.type

        with torch.no_grad(), torch.autocast(
            device_type=device_type,
            dtype=self.dtype,
            enabled=device_type == "cuda",
        ):
            actor_module(tensordict)

        for key in self.dist_keys:
            tensordict.set(key, tensordict[key].float())

        dist_now = self.dist_cls(**tensordict.select(*self.dist_keys))
        action = dist_now.sample()
        with set_composite_lp_aggregate(True):
            log_prob = dist_now.log_prob(action)
        tensordict.set(ACTION_KEY, action.float())
        tensordict.set(f"{ACTION_KEY}_log_prob", log_prob.float())
        return tensordict


@dataclass
class PPOConfig:
    _target_: str = f"{__package__}.ppo.PPOPolicy"
    name: str = "mimic_lite_ppo"
    train_every: int = 32
    ppo_epochs: int = 5
    num_minibatches: int = 8
    clip_param: float = 0.2
    gamma: float = 0.99
    lmbda: float = 0.95

    lr: float = 3e-4
    # Optional split rates keep historical configs compatible while allowing
    # Stage-II fine-tuning to update the critic at a useful rate independently
    # from the conservatively updated actor.
    policy_lr: float | None = None
    critic_lr: float | None = None
    desired_kl: float | None = 0.01
    adaptive_lr_min: float = 1e-5
    adaptive_lr_max: float = 1e-2
    kl_early_stop_multiplier: float | None = None
    opt: str = "muon"
    compile: bool = False
    compile_rollout: bool = False
    compile_train_modules: bool = False

    entropy_coef_start: float = 0.008
    entropy_coef_end: float = 0.002
    entropy_decay_start: int = 500
    entropy_decay_end: int = 3500
    init_noise_scale: float = 1.0
    load_noise_scale: float | None = None

    clip_neg_reward: bool = False
    normalize_before_sum: bool = False

    layer_norm: Union[str, None] = "before"
    value_norm: bool = False

    actor_hidden_dims: Tuple[int, ...] = (1024, 512, 512)
    use_actor_encoder: bool = False
    encoder_hidden_dims: Tuple[int, ...] = ()
    latent_dim: int = 256
    encoder_in_keys: Tuple[str, ...] = (OBS_PRIV_KEY,)
    res_actor_hidden_dims: Tuple[int, ...] = ()
    actor_residual_alpha_init: float = -4.0
    critic_hidden_dims: Tuple[int, ...] = (1024, 512, 512)
    max_grad_norm: float = 4.0
    separate_actor_encoder_grad_clip: bool = False
    in_keys: Tuple[str, ...] = (CMD_KEY, OBS_KEY, OBS_PRIV_KEY)
    actor_in_keys: Tuple[str, ...] = (OBS_KEY, CMD_KEY)

    vecnorm: bool = True
    # Opt-in Stage3 freeze, independent of PACE and legacy ROA flags.
    freeze_rollout_vecnorm: bool = False

    # Lower-body symmetry loss L_PPO + w * ||π(s)_J - Ma(π(Ms(s)))_J||^2.
    # coef=0 disables the extra forward and the loss. Joint patterns are
    # matched against the action joint order; leave None to use the hybrid
    # command's lower_joint_names.
    sym_loss_coef: float = 0.0
    sym_loss_joint_names: Union[Tuple[str, ...], None] = None

    grad_sync_mode: str | None = "ddp"
    ddp_bucket_cap_mb: float = 4.0
    ddp_gradient_as_bucket_view: bool = True
    manual_construct_dist_now: bool = True
    value_chunk_size: int | None = 65536
    rollout_amp_dtype: str | None = None
    train_amp_dtype: str | None = "bf16"
    grad_accum_steps: int = 1

    # Shared-base, single-motion low-rank adapters.
    lora_enabled: bool = False
    lora_rank: int = 16
    lora_alpha: float = 16.0
    lora_dropout: float = 0.0
    lora_expected_linear_layers: int = 7
    lora_train_bias: bool = True
    lora_train_layer_norm: bool = True
    lora_train_actor_std: bool = True
    lora_teacher_checkpoint: str | None = None
    lora_distill_coef: float = 0.0
    lora_distill_decay_iters: int = 1000

    # Progressive Acquisition and Consolidation for Expansion (PACE).
    pace_enabled: bool = False
    pace_metadata_key: str = "_pace_star"
    pace_consolidation_base: float = 0.3
    pace_consolidation_gain: float = 5.0
    pace_reference_acquisition_ratio: float = 0.6
    pace_ratio_ema_beta: float = 0.99
    pace_freeze_vecnorm: bool = True

    # Segment-Aware Trajectory Advantage Resampling (STAR).
    star_enabled: bool = False
    star_start_update: int = 0
    star_topk_ratio: float = 0.05
    star_resample_ratio: float = 0.25
    
    def __post_init__(self):
        if isinstance(self.opt, str):
            self.opt = self.opt.lower()

        if self.opt not in {"adam", "adamw", "muon"}:
            raise ValueError(
                "opt must be one of {'adam', 'adamw', 'muon'}, " f"got {self.opt!r}"
            )
        if not 0.0 < self.adaptive_lr_min <= self.adaptive_lr_max:
            raise ValueError(
                "adaptive_lr_min must be positive and no greater than "
                "adaptive_lr_max"
            )
        if self.policy_lr is not None and self.policy_lr <= 0.0:
            raise ValueError("policy_lr must be positive when configured")
        if self.critic_lr is not None and self.critic_lr <= 0.0:
            raise ValueError("critic_lr must be positive when configured")
        self.sym_loss_coef = float(self.sym_loss_coef)
        if self.sym_loss_coef < 0.0:
            raise ValueError("sym_loss_coef must be >= 0")
        if self.sym_loss_joint_names is not None:
            names = self.sym_loss_joint_names
            if isinstance(names, str):
                names = (names,)
            else:
                names = tuple(str(name) for name in names)
            if not names or any(not name for name in names):
                raise ValueError("sym_loss_joint_names must be non-empty when set")
            self.sym_loss_joint_names = names
        if (
            self.kl_early_stop_multiplier is not None
            and self.kl_early_stop_multiplier <= 0.0
        ):
            raise ValueError(
                "kl_early_stop_multiplier must be positive when configured"
            )

        if isinstance(self.grad_sync_mode, str):
            self.grad_sync_mode = self.grad_sync_mode.lower()
            if self.grad_sync_mode in {"none", "null"}:
                self.grad_sync_mode = None

        if self.grad_sync_mode not in {"ddp", "manual", None}:
            raise ValueError(
                "grad_sync_mode must be one of {'ddp', 'manual', None}, "
                f"got {self.grad_sync_mode!r}"
            )
        if self.grad_sync_mode == "ddp" and not self.manual_construct_dist_now:
            raise ValueError(
                "grad_sync_mode='ddp' requires manual_construct_dist_now=True "
                "so PPO actor training enters the DDP forward path"
            )

        self.ddp_bucket_cap_mb = float(self.ddp_bucket_cap_mb)
        if self.ddp_bucket_cap_mb <= 0:
            raise ValueError(
                f"ddp_bucket_cap_mb must be positive, got {self.ddp_bucket_cap_mb}"
            )

        if not self.actor_hidden_dims:
            raise ValueError(
                "actor_hidden_dims must be non-empty."
            )

        if self.use_actor_encoder and not self.encoder_hidden_dims:
            raise ValueError(
                "encoder_hidden_dims must be non-empty when "
                "use_actor_encoder=True."
            )

        if self.use_actor_encoder and self.latent_dim <= 0:
            raise ValueError(
                "latent_dim must be positive when use_actor_encoder=True."
            )

        if self.separate_actor_encoder_grad_clip and not self.use_actor_encoder:
            raise ValueError(
                "separate_actor_encoder_grad_clip requires "
                "use_actor_encoder=True."
            )

        if self.value_chunk_size is not None:
            self.value_chunk_size = int(self.value_chunk_size)
            if self.value_chunk_size <= 0:
                self.value_chunk_size = None

        self.grad_accum_steps = max(1, int(self.grad_accum_steps))

        self.lora_rank = int(self.lora_rank)
        self.lora_alpha = float(self.lora_alpha)
        self.lora_dropout = float(self.lora_dropout)
        self.lora_distill_coef = float(self.lora_distill_coef)
        self.lora_distill_decay_iters = int(self.lora_distill_decay_iters)
        if self.lora_enabled and self.lora_rank <= 0:
            raise ValueError("lora_rank must be positive")
        if not 0.0 <= self.lora_dropout < 1.0:
            raise ValueError("lora_dropout must be in [0, 1)")
        if self.lora_distill_coef < 0.0:
            raise ValueError("lora_distill_coef must be non-negative")
        if self.lora_distill_coef > 0.0 and not self.lora_teacher_checkpoint:
            raise ValueError(
                "lora_teacher_checkpoint is required when lora_distill_coef > 0"
            )
        if self.lora_distill_coef > 0.0 and self.grad_accum_steps != 1:
            raise ValueError(
                "LoRA teacher distillation currently requires grad_accum_steps=1"
            )

        if self.pace_enabled:
            if not 0.0 <= self.pace_consolidation_base <= 1.0:
                raise ValueError("pace_consolidation_base must be in [0, 1]")
            if self.pace_consolidation_gain < 0.0:
                raise ValueError("pace_consolidation_gain must be non-negative")
            if not 0.0 <= self.pace_reference_acquisition_ratio <= 1.0:
                raise ValueError(
                    "pace_reference_acquisition_ratio must be in [0, 1]"
                )
            if not 0.0 <= self.pace_ratio_ema_beta < 1.0:
                raise ValueError("pace_ratio_ema_beta must be in [0, 1)")
            if self.grad_accum_steps != 1:
                raise ValueError("PACE currently requires grad_accum_steps=1")
        if self.star_enabled and not self.pace_enabled:
            raise ValueError("STAR requires pace_enabled=true")
        if self.star_start_update < 0:
            raise ValueError("star_start_update must be non-negative")
        if not 0.0 < self.star_topk_ratio <= 1.0:
            raise ValueError("star_topk_ratio must be in (0, 1]")
        if not 0.0 <= self.star_resample_ratio < 1.0:
            raise ValueError("star_resample_ratio must be in [0, 1)")

        if isinstance(self.rollout_amp_dtype, str):
            self.rollout_amp_dtype = self.rollout_amp_dtype.lower()
            if self.rollout_amp_dtype in {"none", "null", "false", "0"}:
                self.rollout_amp_dtype = None

        if self.rollout_amp_dtype not in {
            "bf16",
            "bfloat16",
            "fp16",
            "float16",
            None,
        }:
            raise ValueError(
                "rollout_amp_dtype must be one of {'bf16', 'bfloat16', "
                "'fp16', 'float16', None}, "
                f"got {self.rollout_amp_dtype!r}"
            )

        if isinstance(self.train_amp_dtype, str):
            self.train_amp_dtype = self.train_amp_dtype.lower()
            if self.train_amp_dtype in {"none", "null", "false", "0"}:
                self.train_amp_dtype = None

        if self.train_amp_dtype not in {
            "bf16",
            "bfloat16",
            "fp16",
            "float16",
            None,
        }:
            raise ValueError(
                "train_amp_dtype must be one of {'bf16', 'bfloat16', "
                "'fp16', 'float16', None}, "
                f"got {self.train_amp_dtype!r}"
            )


cs = ConfigStore.instance()
cs.store("mimic_lite_ppo", node=PPOConfig, group="algo")


class PPOPolicy(PPOBase):
    def __init__(
        self,
        cfg: PPOConfig,
        observation_spec: CompositeSpec,
        action_spec: CompositeSpec,
        reward_spec: TensorSpec,
        device,
        env,
    ):
        super().__init__()
        cfg = dict(cfg)
        for old_key, new_key in (
            ("actor_encoder_hidden_dims", "encoder_hidden_dims"),
            ("actor_encoder_dim", "latent_dim"),
            ("actor_encoder_in_keys", "encoder_in_keys"),
        ):
            if new_key not in cfg and old_key in cfg:
                cfg[new_key] = cfg[old_key]
            cfg.pop(old_key, None)
        # Historical PPO checkpoints selected this mode implicitly by setting
        # encoder hidden dimensions. Keep those checkpoints loadable while new
        # configs use the explicit boolean.
        cfg.setdefault(
            "use_actor_encoder", bool(cfg.get("encoder_hidden_dims"))
        )
        # Old run configs carried a PPO-only no-op switch. PPO has no frozen
        # rollout stage; deploy/export freezes the ordinary VecNorm forward.
        cfg.pop("freeze_vecnorm", None)
        self.cfg = PPOConfig(**cfg)
        self.device = device
        self.observation_spec = observation_spec

        self.desired_kl = self.cfg.desired_kl
        self.clip_param = self.cfg.clip_param
        self.gae = GAE(gamma=self.cfg.gamma, lmbda=self.cfg.lmbda)

        self.reward_groups = []
        for group_name, group_cfg in env.cfg.reward.items():
            if group_cfg.get("_enabled_", True):
                self.reward_groups.append(group_name)
        num_reward_groups = len(self.reward_groups)
        self.reward_scales = torch.ones(num_reward_groups, device=self.device)
        self.reward_scales /= self.reward_scales.sum()
        value_norm_cls = ValueNorm1 if self.cfg.value_norm else ValueNormFake
        self.value_norm = value_norm_cls(input_shape=num_reward_groups).to(self.device)

        object.__setattr__(self, "env", env)

        self.action_dim = env.action_manager.action_dim
        self.joint_names = env.action_manager.joint_names
        self._setup_sym_loss(env)

        self._build_vecnorm_modules(observation_spec)
        self._train_amp_dtype = None
        if self.cfg.train_amp_dtype is not None:
            self._train_amp_dtype = (
                torch.bfloat16
                if self.cfg.train_amp_dtype in {"bf16", "bfloat16"}
                else torch.float16
            )

        observation_keys = set(observation_spec.keys(True, True))
        missing_keys = sorted(
            set(self.cfg.in_keys).difference(observation_keys)
        )
        if missing_keys:
            raise KeyError(f"Missing required observation keys: {missing_keys}")
        if self.cfg.pace_enabled and self.cfg.pace_metadata_key not in observation_keys:
            raise KeyError(
                "PACE is enabled but the task does not expose observation group "
                f"{self.cfg.pace_metadata_key!r}"
            )
        command = getattr(getattr(env, "base_env", None), "command_manager", None)
        if self.cfg.pace_enabled and not getattr(command, "pace_enabled", False):
            raise ValueError(
                "PACE is enabled but the task has no motion role map. "
                "Set task.command.motion_role_path to a Stage-I stratification JSON."
            )

        actor_in_keys = list(self.cfg.actor_in_keys)
        critic_in_keys = [OBS_PRIV_KEY, OBS_KEY, CMD_KEY]

        self.actor = self._build_actor(actor_in_keys)
        self.critic = Seq(
            CatTensors(critic_in_keys, "_critic_input", del_keys=False, sort=False),
            Mod(
                nn.Sequential(
                    make_mlp(
                        list(self.cfg.critic_hidden_dims),
                        norm=self.cfg.layer_norm,
                    ),
                    nn.LazyLinear(num_reward_groups),
                ),
                ["_critic_input"],
                ["state_value"],
            ),
            selected_out_keys=["state_value"],
        ).to(self.device)

        fake_input = observation_spec.zero()
        with VecNorm.freeze():
            self.vecnorm(fake_input)
        self.actor(fake_input)
        self.critic(fake_input)

        if self.cfg.use_actor_encoder:
            encoder_parameter_ids = {
                id(parameter) for parameter in self._actor_encoder_parameters
            }
            object.__setattr__(
                self,
                "_actor_body_parameters",
                tuple(
                    parameter
                    for parameter in self.actor.parameters()
                    if id(parameter) not in encoder_parameter_ids
                ),
            )

        def init_(module):
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, 0.01)
                nn.init.constant_(module.bias, 0.0)

        self.apply(init_)
        self._lora_linear_names: tuple[str, ...] = ()
        self._lora_teacher_actor = None
        if self.cfg.lora_enabled:
            injection = inject_lora_linear_layers(
                self.actor,
                rank=self.cfg.lora_rank,
                alpha=self.cfg.lora_alpha,
                dropout=self.cfg.lora_dropout,
                train_bias=self.cfg.lora_train_bias,
            )
            self._lora_linear_names = injection.names
            expected = int(self.cfg.lora_expected_linear_layers)
            if len(injection.names) != expected:
                raise RuntimeError(
                    f"Expected {expected} actor Linear layers for LoRA, found "
                    f"{len(injection.names)}: {list(injection.names)}"
                )
            freeze_non_lora_actor_parameters(
                self.actor,
                train_bias=self.cfg.lora_train_bias,
                train_layer_norm=self.cfg.lora_train_layer_norm,
                train_actor_std=self.cfg.lora_train_actor_std,
            )
            if self.cfg.use_actor_encoder:
                encoder_parameters = tuple(self._actor_encoder_module.parameters())
                encoder_parameter_ids = {id(parameter) for parameter in encoder_parameters}
                object.__setattr__(self, "_actor_encoder_parameters", encoder_parameters)
                object.__setattr__(
                    self,
                    "_actor_body_parameters",
                    tuple(
                        parameter
                        for parameter in self.actor.parameters()
                        if id(parameter) not in encoder_parameter_ids
                    ),
                )
            print(
                "[mimic_lite][lora]"
                f" rank={self.cfg.lora_rank} alpha={self.cfg.lora_alpha}"
                f" layers={list(self._lora_linear_names)}"
                f" trainable={sum(p.numel() for p in self.actor.parameters() if p.requires_grad)}"
            )
        if self.cfg.compile_train_modules:
            # Follow PyTorch's supported compile/DDP ordering by compiling the
            # inner modules before DDP wraps them. Module.compile() preserves
            # parameter identity for the subsequent DDP and optimizer setup.
            self.actor.compile()
            self.critic.compile()

        if aa.is_distributed():
            self.world_size = aa.get_world_size()
            if self.cfg.grad_sync_mode == "ddp":
                self._wrap_ddp(local_rank=aa.get_local_rank())
            self._broadcast_parameters()

        self.lr_policy = (
            self.cfg.lr if self.cfg.policy_lr is None else self.cfg.policy_lr
        )
        self.lr_critic = (
            self.cfg.lr if self.cfg.critic_lr is None else self.cfg.critic_lr
        )
        self.opt_policy = self._make_optimizer([self.actor], lr=self.lr_policy)
        self.opt_critic = self._make_optimizer([self.critic], lr=self.lr_critic)

        self.pace_acquisition_ratio_ema = float(
            self.cfg.pace_reference_acquisition_ratio
        )
        self.pace_consolidation_weight = float(
            self.cfg.pace_consolidation_base
        )
        if self.cfg.pace_enabled:
            self.pace_reference_actor = copy.deepcopy(
                self._unwrap_ddp(self.actor)
            ).to(self.device)
            self.pace_reference_actor.eval()
            self.pace_reference_actor.requires_grad_(False)

        self.update_ppo = self._update_ppo
        if self.cfg.compile and not aa.is_distributed():
            self.update_ppo = torch.compile(self._update_ppo)

        self.num_updates = 0

    def _make_optimizer(
        self, modules: list[nn.Module], *, lr: float
    ) -> torch.optim.Optimizer:
        parameters = [
            parameter
            for module in modules
            for parameter in module.parameters()
            if parameter.requires_grad
        ]
        if not parameters:
            raise ValueError("Optimizer received no trainable parameters")
        if self.cfg.opt == "muon":
            return MuonAdamWWrapper(modules, lr=lr, weight_decay=0.01)
        elif self.cfg.opt == "adam":
            return torch.optim.Adam(parameters, lr=lr)
        elif self.cfg.opt == "adamw":
            return torch.optim.AdamW(
                parameters,
                lr=lr,
                weight_decay=0.01,
            )

    def _build_actor(self, in_keys: list[str]) -> ProbabilisticActor:
        actor_modules = []
        if self.cfg.use_actor_encoder:
            actor_encoder = nn.Sequential(
                make_mlp(
                    list(self.cfg.encoder_hidden_dims),
                    norm=self.cfg.layer_norm,
                ),
                nn.LazyLinear(self.cfg.latent_dim),
            )
            object.__setattr__(self, "_actor_encoder_module", actor_encoder)
            object.__setattr__(
                self,
                "_actor_encoder_parameters",
                tuple(actor_encoder.parameters()),
            )
            actor_modules.extend(
                [
                    CatTensors(
                        list(self.cfg.encoder_in_keys),
                        "_actor_encoder_input",
                        del_keys=False,
                        sort=False,
                    ),
                    Mod(
                        actor_encoder,
                        ["_actor_encoder_input"],
                        ["_actor_encoder_feature"],
                    ),
                ]
            )
            in_keys = [*in_keys, "_actor_encoder_feature"]

        actor_modules.append(
            CatTensors(in_keys, "_actor_input", del_keys=False, sort=False)
        )

        if self.cfg.res_actor_hidden_dims:
            actor_feature_dim = self.cfg.actor_hidden_dims[-1]
            self.actor_residual_gate = ResidualActorFeatureGate(
                self.cfg.actor_residual_alpha_init
            )
            actor_modules.extend(
                [
                    Mod(
                        make_mlp(
                            list(self.cfg.actor_hidden_dims),
                            norm=self.cfg.layer_norm,
                        ),
                        ["_actor_input"],
                        ["_actor_feature_base"],
                    ),
                    Mod(
                        nn.Sequential(
                            make_mlp(
                                list(self.cfg.res_actor_hidden_dims),
                                norm=self.cfg.layer_norm,
                            ),
                            nn.LazyLinear(actor_feature_dim),
                        ),
                        ["_actor_input"],
                        ["_actor_feature_residual"],
                    ),
                    Mod(
                        self.actor_residual_gate,
                        ["_actor_feature_base", "_actor_feature_residual"],
                        ["_actor_feature"],
                    ),
                ]
            )
        else:
            self.actor_residual_gate = None
            actor_modules.append(
                Mod(
                    make_mlp(
                        list(self.cfg.actor_hidden_dims),
                        norm=self.cfg.layer_norm,
                    ),
                    ["_actor_input"],
                    ["_actor_feature"],
                ),
            )

        actor_modules.append(
            Mod(
                ActorROA(
                    self.action_dim,
                    init_noise_scale=self.cfg.init_noise_scale,
                    load_noise_scale=self.cfg.load_noise_scale,
                ),
                ["_actor_feature"],
                ["loc", "scale"],
            ),
        )
        self.dist_cls = IndependentNormal
        self.dist_keys = ["loc", "scale"]
        actor = ProbabilisticActor(
            module=Seq(*actor_modules),
            in_keys=["loc", "scale"],
            out_keys=[ACTION_KEY],
            distribution_class=IndependentNormal,
            return_log_prob=True,
        ).to(self.device)
        actor.actor_residual_gate = self.actor_residual_gate
        return actor

    def _actor_obs_keys(self) -> list[str]:
        keys: list[str] = []
        if self.cfg.use_actor_encoder:
            keys.extend(self.cfg.encoder_in_keys)
        keys.extend(self.cfg.actor_in_keys)
        unique: list[str] = []
        for key in keys:
            if str(key).startswith("_"):
                continue
            if key not in unique:
                unique.append(key)
        return unique

    def _setup_sym_loss(self, env) -> None:
        self._sym_obs_keys: list[str] = []
        self._obs_transforms = {}
        self._act_transform = None
        self._sym_joint_indices = None
        self._sym_loss_fn = None
        if self.cfg.sym_loss_coef <= 0.0:
            return
        from mimic_lite.tasks.symmetry_loss import (
            lower_body_symmetry_loss,
            observation_group_transforms,
            select_joint_indices,
        )
        self._sym_loss_fn = lower_body_symmetry_loss

        base_env = getattr(env, "base_env", env)
        command = getattr(base_env, "command_manager", None)
        patterns: Sequence[str] | None = self.cfg.sym_loss_joint_names
        if not patterns:
            patterns = getattr(command, "lower_joint_names", None)
        if not patterns:
            raise ValueError(
                "sym_loss_coef>0 requires algo.sym_loss_joint_names or "
                "command.lower_joint_names"
            )
        indices = select_joint_indices(self.joint_names, patterns)
        self._sym_joint_indices = torch.tensor(
            indices, device=self.device, dtype=torch.long
        )
        self._sym_obs_keys = self._actor_obs_keys()
        self._obs_transforms = observation_group_transforms(
            base_env.observation_funcs,
            self._sym_obs_keys,
            self.device,
        )
        self._act_transform = env.action_manager.symmetry_transform().to(self.device)
        print(
            "[mimic_lite][sym_loss]"
            f" coef={self.cfg.sym_loss_coef}"
            f" joints={[self.joint_names[i] for i in indices]}"
            f" obs_keys={self._sym_obs_keys}"
        )

    def _actor_dist_and_mirror_loc(
        self, tensordict: TensorDict
    ) -> tuple[D.Independent, torch.Tensor | None]:
        if self.cfg.sym_loss_coef <= 0.0:
            return self._actor_training_dist(tensordict), None
        keys = self._sym_obs_keys
        mirrored = {
            key: self._obs_transforms[key](tensordict[key]) for key in keys
        }
        batch = int(tensordict.batch_size[0])
        stacked = TensorDict(
            {
                key: torch.cat([tensordict[key], mirrored[key]], dim=0)
                for key in keys
            },
            batch_size=[batch * 2],
            device=tensordict.device,
        )
        self._actor_training_dist(stacked)
        loc, loc_mirrored = stacked["loc"].chunk(2)
        scale, _ = stacked["scale"].chunk(2)
        tensordict.set("loc", loc)
        tensordict.set("scale", scale)
        return self.dist_cls(loc=loc, scale=scale), loc_mirrored

    def _lower_sym_loss(
        self,
        loc: torch.Tensor,
        loc_mirrored: torch.Tensor | None,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        if (
            loc_mirrored is None
            or self._sym_loss_fn is None
            or self.cfg.sym_loss_coef <= 0.0
        ):
            return torch.zeros((), device=loc.device, dtype=torch.float32)
        return self._sym_loss_fn(
            loc.float(),
            loc_mirrored.float(),
            self._act_transform,
            self._sym_joint_indices,
            mask,
        )

    def _build_vecnorm_modules(self, observation_spec: CompositeSpec):
        modules = []
        self.vecnorms: Mapping[str, VecNorm] = nn.ModuleDict()
        vecnorm_cls = NullVecNorm if self.cfg.vecnorm is None else VecNorm

        for key in self.cfg.in_keys:
            if key not in observation_spec.keys(True, True):
                continue
            shape = observation_spec[key].shape[-1:]
            vecnorm = vecnorm_cls(input_shape=shape, stats_shape=shape, decay=0.9999)
            self.vecnorms[key] = vecnorm
            modules.append(Mod(vecnorm, [key], [key]))

        self.vecnorm = Seq(*modules).to(self.device)

    @VecNorm.freeze()
    def compute_value(self, tensordict):
        self.vecnorm(tensordict)
        critic = self._unwrap_ddp(self.critic)
        return critic(tensordict)

    @torch.no_grad()
    def _critic_values_chunked(self, tensordict: TensorDict) -> torch.Tensor:
        critic = self._unwrap_ddp(self.critic)
        tensordict_flat = tensordict.view(-1)
        numel = tensordict_flat.numel()
        chunk_size = self.cfg.value_chunk_size

        if chunk_size is None or numel <= chunk_size:
            values = critic(tensordict_flat)["state_value"]
            return values.view(*tensordict.batch_size, *values.shape[1:])

        values_flat = None
        for start in range(0, numel, chunk_size):
            end = min(start + chunk_size, numel)
            chunk = tensordict_flat[start:end]
            chunk_values = critic(chunk)["state_value"]
            if values_flat is None:
                values_flat = chunk_values.new_empty(
                    (numel, *chunk_values.shape[1:])
                )
            values_flat[start:end].copy_(chunk_values)

        assert values_flat is not None
        return values_flat.view(*tensordict.batch_size, *values_flat.shape[1:])

    @VecNorm.freeze()
    @torch.no_grad()
    def compute_rollout_values(self, tensordict: TensorDict, carry: TensorDict):
        values = self._critic_values_chunked(tensordict)
        last_value = self.compute_value(carry)["state_value"]

        next_values = torch.empty_like(values)
        next_values[:, :-1].copy_(values[:, 1:])
        next_values[:, -1].copy_(last_value)

        tensordict.set("state_value", values)
        tensordict.set(
            ("next", "state_value"),
            torch.where(tensordict["next", "done"], values, next_values),
        )
        return tensordict

    def _wrap_ddp(self, local_rank: int):
        ddp_kwargs = dict(
            device_ids=[local_rank],
            output_device=local_rank,
            broadcast_buffers=False,
            find_unused_parameters=False,
            bucket_cap_mb=self.cfg.ddp_bucket_cap_mb,
            gradient_as_bucket_view=self.cfg.ddp_gradient_as_bucket_view,
        )

        class DDPWithAttr(DDP):
            def __getattr__(self, name: str):
                try:
                    return super().__getattr__(name)
                except AttributeError:
                    if self.module is not None and hasattr(self.module, name):
                        return getattr(self.module, name)
                    raise

        def wrap_td_module(module):
            return DDPWithAttr(module, **ddp_kwargs)

        self.actor = wrap_td_module(self.actor)
        self.critic = wrap_td_module(self.critic)

    @staticmethod
    def _unwrap_ddp(module: nn.Module) -> nn.Module:
        return module.module if isinstance(module, DDP) else module

    @torch.no_grad()
    def _broadcast_parameters(self):
        for module in (self.actor, self.critic):
            for param in module.parameters():
                dist.broadcast(param, src=0)

    @torch.no_grad()
    def _all_reduce_grads(self, *modules):
        for module in modules:
            for param in module.parameters():
                if param.grad is None:
                    continue
                dist.all_reduce(param.grad.data, op=dist.ReduceOp.AVG)

    @staticmethod
    def _ddp_sync_context(module: nn.Module, *, synchronize: bool):
        if isinstance(module, DDP) and not synchronize:
            return module.no_sync()
        return nullcontext()

    def _actor_training_dist(self, tensordict: TensorDict) -> D.Independent:
        if isinstance(self.actor, DDP) or self.cfg.manual_construct_dist_now:
            # DDP training must enter the wrapper's forward so its reducer can
            # prepare gradient buckets and overlap reduction with backward.
            self.actor(tensordict)
            return self.dist_cls(
                loc=tensordict["loc"], scale=tensordict["scale"]
            )
        return self.actor.get_dist(tensordict)

    def _lora_distill_weight(self) -> float:
        if self._lora_teacher_actor is None or self.cfg.lora_distill_coef <= 0.0:
            return 0.0
        if self.cfg.lora_distill_decay_iters <= 0:
            return self.cfg.lora_distill_coef
        remaining = 1.0 - self.num_updates / self.cfg.lora_distill_decay_iters
        return self.cfg.lora_distill_coef * max(0.0, remaining)

    def _lora_distill_loss(
        self,
        tensordict: TensorDict,
        student_loc: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        weight = self._lora_distill_weight()
        if weight == 0.0:
            return student_loc.sum() * 0.0
        teacher_td = tensordict.exclude(
            ACTION_KEY,
            f"{ACTION_KEY}_log_prob",
            *self.dist_keys,
        ).clone(False)
        with torch.no_grad(), self._train_autocast():
            self._lora_teacher_actor.module[0](teacher_td)
        action_error = (
            student_loc.float() - teacher_td["loc"].float()
        ).square().mean(dim=-1)
        return action_error[mask].mean()

    def _load_lora_teacher_actor(self) -> None:
        path_value = self.cfg.lora_teacher_checkpoint
        if not self.cfg.lora_enabled or self.cfg.lora_distill_coef <= 0.0:
            return
        path = Path(str(path_value)).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"LoRA teacher checkpoint not found: {path}")
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        try:
            actor_state = checkpoint["policy"]["actor"]
        except (KeyError, TypeError) as exc:
            raise KeyError(f"LoRA teacher has no policy.actor state: {path}") from exc
        actor = copy.deepcopy(self._unwrap_ddp(self.actor)).to(self.device)
        incompatible = actor.load_state_dict(actor_state, strict=False)
        unexpected = list(incompatible.unexpected_keys)
        missing = [
            key
            for key in incompatible.missing_keys
            if not key.endswith(("lora_A", "lora_B"))
        ]
        if missing or unexpected:
            raise ValueError(
                "LoRA teacher actor is not ABI-compatible: "
                f"missing={missing}, unexpected={unexpected}"
            )
        actor.eval()
        actor.requires_grad_(False)
        object.__setattr__(self, "_lora_teacher_actor", actor)
        print(f"[mimic_lite][lora] loaded distillation teacher: {path}")

    def get_next_saved_keys(self):
        return ()

    def make_tensordict_primer(self):
        return TensorDictPrimer({}, reset_key="done", expand_specs=False)

    def _get_current_iter(self) -> int:
        return int(getattr(self.env, "current_iter", 0))

    def get_rollout_policy(self, mode: str = "train", critic: bool = False):
        actor_module = self._unwrap_ddp(self.actor)
        if mode == "deploy":
            in_keys = set(actor_module.in_keys)
            in_keys = [key for key in in_keys if key in self.vecnorms]
            vecnorm = Seq(
                *(Mod(self.vecnorms[key], [key], [key]) for key in in_keys)
            ).to(self.device)
            ood_detector = ObsOODDetector(list(in_keys), sigma=5.0)
            modules = [vecnorm, ood_detector, actor_module.module[0]]
            modules.append(MeanAction())
            out_keys = [ACTION_KEY]
        else:
            actor = actor_module
            if self.cfg.rollout_amp_dtype is not None:
                dtype = (
                    torch.bfloat16
                    if self.cfg.rollout_amp_dtype in {"bf16", "bfloat16"}
                    else torch.float16
                )
                actor = RolloutActorAutocast(
                    actor_module,
                    dist_cls=self.dist_cls,
                    dist_keys=tuple(self.dist_keys),
                    dtype=dtype,
                )
            modules = [self.vecnorm, actor]
            out_keys = [f"{ACTION_KEY}_log_prob", ACTION_KEY] + self.dist_keys

        rollout_policy = Seq(*modules, selected_out_keys=out_keys)
        if mode == "deploy" or self.cfg.freeze_rollout_vecnorm or (
            self.cfg.pace_enabled and self.cfg.pace_freeze_vecnorm
        ):
            rollout_policy.forward = VecNorm.freeze()(rollout_policy.forward)
        if (self.cfg.compile or self.cfg.compile_rollout) and mode != "deploy":
            # Rollout inference is rank-local even when PPO training uses DDP.
            # Avoid CUDA graphs because the rollout TensorDict is mutated and
            # reused across environment steps; Inductor fusion is sufficient.
            rollout_policy = torch.compile(
                rollout_policy,
                mode="max-autotune-no-cudagraphs",
            )
        return rollout_policy

    @VecNorm.freeze()
    def train_op(self, tensordict: TensorDict):
        with ScopedTimer("training.exclude_stats", sync=False):
            tensordict = tensordict.exclude("stats", ("next", "stats"))

        with ScopedTimer("training.policy", sync=False):
            info = self.train_policy(tensordict.copy())

        self.num_updates += 1

        if aa.is_distributed():
            with ScopedTimer("training.distributed_sync", sync=PROFILE_SYNC_TIMERS):
                command = getattr(
                    getattr(self.env, "base_env", None),
                    "command_manager",
                    None,
                )
                difficulty_scores = getattr(command, "_difficulty_scores", None)
                if difficulty_scores is not None:
                    # Each rank observes different acquisition failures.  Keep
                    # the next rollout's PACE sampler and the rank-0 checkpoint
                    # on one shared EMA state instead of letting rank-local
                    # difficulty distributions drift apart.
                    dist.all_reduce(difficulty_scores, op=dist.ReduceOp.SUM)
                    difficulty_scores.div_(aa.get_world_size())

                for module in [self.value_norm]:
                    for param in module.parameters():
                        dist.all_reduce(param, op=dist.ReduceOp.AVG)
                    for buffer in module.buffers():
                        dist.all_reduce(buffer, op=dist.ReduceOp.AVG)

                if self.cfg.vecnorm is not None:
                    for name, vecnorm in self.vecnorms.items():
                        loc_diffs, scale_diffs = check_vecnorm_divergence(vecnorm)
                        if aa.is_main_process():
                            info[f"vecnorm/{name}/loc_diff_max"] = max(loc_diffs)
                            info[f"vecnorm/{name}/scale_diff_max"] = max(scale_diffs)
                            info[f"vecnorm/{name}/loc_diff_mean"] = sum(
                                loc_diffs
                            ) / len(loc_diffs)
                            info[f"vecnorm/{name}/scale_diff_mean"] = sum(
                                scale_diffs
                            ) / len(scale_diffs)
                        vecnorm.synchronize(mode="broadcast")

        with ScopedTimer("training.post_metrics", sync=False):
            action_std = self._get_actor_std(self.actor)
            if action_std is not None:
                for joint_name, std in zip(self.joint_names, action_std):
                    info[f"actor_std/{joint_name}"] = std
                info["actor_std/mean"] = action_std.mean()

            residual_alpha = self._get_actor_residual_alpha(self.actor)
            if residual_alpha is not None:
                info["actor/alpha"] = residual_alpha

        return info

    def _get_actor_std(self, actor_module):
        module = actor_module.module if isinstance(actor_module, DDP) else actor_module
        for _, param in module.named_parameters():
            if param.ndim == 1 and param.shape[0] == self.action_dim:
                return param.detach()
        return None

    def _get_actor_residual_alpha(self, actor_module):
        module = actor_module.module if isinstance(actor_module, DDP) else actor_module
        gate = getattr(module, "actor_residual_gate", None)
        if gate is None:
            return None
        return gate.alpha.detach().item()

    def _pace_roles(self, tensordict: TensorDict) -> torch.Tensor:
        return tensordict[self.cfg.pace_metadata_key][..., 0] > 0.5

    def _update_pace_consolidation_weight(
        self, tensordict: TensorDict
    ) -> dict[str, float]:
        valid = ~tensordict["is_init"].squeeze(-1)
        acquisition = self._pace_roles(tensordict)
        counts = torch.stack(
            [(valid & acquisition).sum(), (valid & ~acquisition).sum()]
        ).to(dtype=torch.float32)
        if aa.is_distributed():
            dist.all_reduce(counts, op=dist.ReduceOp.SUM)
        ratio = float((counts[0] / counts.sum().clamp_min(1.0)).item())
        beta = self.cfg.pace_ratio_ema_beta
        self.pace_acquisition_ratio_ema = (
            beta * self.pace_acquisition_ratio_ema + (1.0 - beta) * ratio
        )
        self.pace_consolidation_weight = min(
            1.0,
            self.cfg.pace_consolidation_base
            + self.cfg.pace_consolidation_gain
            * max(
                0.0,
                self.pace_acquisition_ratio_ema
                - self.cfg.pace_reference_acquisition_ratio,
            ),
        )
        return {
            "pace/acquisition_sample_ratio": ratio,
            "pace/acquisition_sample_ratio_ema": self.pace_acquisition_ratio_ema,
            "pace/consolidation_weight": self.pace_consolidation_weight,
        }

    @torch.no_grad()
    def _build_star_pool(
        self, tensordict: TensorDict
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]] | None:
        metadata = tensordict[self.cfg.pace_metadata_key]
        acquisition = metadata[..., 0] > 0.5
        difficulty = metadata[..., 1]
        bin_ids = metadata[..., 2].long()
        valid = ~tensordict["is_init"].squeeze(-1)
        high = valid & acquisition & (difficulty > 1.0)
        if not torch.any(high):
            return None

        num_envs, horizon = acquisition.shape
        fragment_local = torch.cumsum(
            tensordict["is_init"].squeeze(-1).long(), dim=1
        )
        fragment_ids = (
            torch.arange(num_envs, device=self.device).unsqueeze(1)
            * (horizon + 1)
            + fragment_local
        )
        fragment_span = num_envs * (horizon + 1) + 1
        pair_keys = bin_ids[high] * fragment_span + fragment_ids[high]
        unique_pairs, inverse = torch.unique(pair_keys, return_inverse=True)
        raw_advantage = tensordict["star_raw_advantage"].squeeze(-1)[high]
        score_sums = torch.zeros(
            len(unique_pairs), dtype=torch.float32, device=self.device
        )
        score_counts = torch.zeros_like(score_sums)
        score_sums.scatter_add_(0, inverse, raw_advantage.float())
        score_counts.scatter_add_(0, inverse, torch.ones_like(raw_advantage).float())
        pair_scores = score_sums / score_counts.clamp_min_(1.0)
        pair_bins = torch.div(unique_pairs, fragment_span, rounding_mode="floor")

        score_order = torch.argsort(pair_scores, descending=True, stable=True)
        bin_order = torch.argsort(pair_bins[score_order], stable=True)
        order = score_order[bin_order]
        sorted_bins = pair_bins[order]
        _, counts = torch.unique_consecutive(sorted_bins, return_counts=True)
        starts = counts.cumsum(0) - counts
        ranks = torch.arange(len(order), device=self.device) - torch.repeat_interleave(
            starts, counts
        )
        keep_counts = torch.ceil(
            counts.float() * self.cfg.star_topk_ratio
        ).long().clamp_min_(1)
        keep = ranks < torch.repeat_interleave(keep_counts, counts)
        selected_pairs = unique_pairs[order[keep]]
        selected_fragments = torch.unique(selected_pairs % fragment_span)

        flat_fragment_ids = fragment_ids.reshape(-1)
        flat_pair_keys = bin_ids.reshape(-1) * fragment_span + flat_fragment_ids
        # STAR ranks a fragment independently inside each difficulty bin.  A
        # fragment can cross bin boundaries, so retaining only its fragment id
        # would also admit transitions from bins that were not selected.
        pool_mask = torch.isin(flat_pair_keys, selected_pairs)
        pool_mask &= (valid & acquisition).reshape(-1)
        pool_indices = torch.nonzero(pool_mask, as_tuple=False).flatten()
        if not len(pool_indices):
            return None

        pool_pairs = flat_pair_keys[pool_indices]
        unique_pool_pairs, pair_inverse = torch.unique(
            pool_pairs, return_inverse=True
        )
        flat_difficulty = difficulty.reshape(-1).float()
        eta_sums = torch.zeros(
            len(unique_pool_pairs), dtype=torch.float32, device=self.device
        )
        eta_counts = torch.zeros_like(eta_sums)
        eta_sums.scatter_add_(0, pair_inverse, flat_difficulty[pool_indices])
        eta_counts.scatter_add_(
            0, pair_inverse, torch.ones_like(flat_difficulty[pool_indices])
        )
        eta = eta_sums / eta_counts.clamp_min_(1.0)
        pool_weights = eta[pair_inverse].clamp_min_(1e-6)
        pool_weights /= pool_weights.sum()
        metrics = {
            "star/high_transition_fraction": float(high.float().mean().item()),
            "star/selected_pairs": float(len(selected_pairs)),
            "star/selected_fragments": float(len(selected_fragments)),
            "star/pool_transition_fraction": float(pool_mask.float().mean().item()),
        }
        return pool_indices, pool_weights, metrics

    def _make_training_batches(
        self,
        tensordict: TensorDict,
        star_pool: tuple[torch.Tensor, torch.Tensor, dict[str, float]] | None,
    ):
        if not self.cfg.pace_enabled:
            yield from make_batch(tensordict, self.cfg.num_minibatches)
            return

        flat = tensordict.reshape(-1)
        acquisition = self._pace_roles(flat)
        valid = ~flat["is_init"].squeeze(-1)
        acquisition_indices = torch.nonzero(
            valid & acquisition, as_tuple=False
        ).flatten()
        consolidation_indices = torch.nonzero(
            valid & ~acquisition, as_tuple=False
        ).flatten()
        acquisition_per_batch = len(acquisition_indices) // self.cfg.num_minibatches
        consolidation_per_batch = (
            len(consolidation_indices) // self.cfg.num_minibatches
        )
        if acquisition_per_batch == 0 or consolidation_per_batch == 0:
            raise RuntimeError(
                "PACE requires at least one acquisition and consolidation "
                "sample in every mini-batch"
            )

        star_count = 0
        if (
            self.cfg.star_enabled
            and star_pool is not None
            and self.cfg.star_resample_ratio > 0.0
        ):
            star_count = min(
                acquisition_per_batch,
                max(1, int(acquisition_per_batch * self.cfg.star_resample_ratio)),
            )
        standard_acquisition_count = acquisition_per_batch - star_count
        acquisition_perm = acquisition_indices[
            torch.randperm(len(acquisition_indices), device=self.device)
        ]
        consolidation_perm = consolidation_indices[
            torch.randperm(len(consolidation_indices), device=self.device)
        ]
        sampled_pool = torch.empty(0, dtype=torch.long, device=self.device)
        if star_count:
            assert star_pool is not None
            pool_indices, pool_weights, _ = star_pool
            sampled_pool = pool_indices[
                torch.multinomial(
                    pool_weights,
                    self.cfg.num_minibatches * star_count,
                    replacement=True,
                )
            ]
        for batch_index in range(self.cfg.num_minibatches):
            acquisition_start = batch_index * standard_acquisition_count
            consolidation_start = batch_index * consolidation_per_batch
            star_start = batch_index * star_count
            indices = torch.cat(
                [
                    acquisition_perm[
                        acquisition_start : acquisition_start
                        + standard_acquisition_count
                    ],
                    consolidation_perm[
                        consolidation_start : consolidation_start
                        + consolidation_per_batch
                    ],
                    sampled_pool[star_start : star_start + star_count],
                ]
            )
            indices = indices[torch.randperm(len(indices), device=self.device)]
            yield flat[indices]

    def _global_mean_kl(self, kl: torch.Tensor) -> float:
        """Return the rank-synchronized KL for one PPO mini-batch."""
        mean_kl = kl.detach().float().to(self.device)
        if aa.is_distributed():
            dist.all_reduce(mean_kl, op=dist.ReduceOp.AVG)
        return float(mean_kl.item())

    def _adapt_policy_lr(self, mean_kl: float) -> None:
        """Adapt once per rollout from its maximum observed mini-batch KL."""
        if self.desired_kl is None:
            return
        if mean_kl > self.desired_kl * 2.0:
            self.lr_policy = max(
                self.cfg.adaptive_lr_min, self.lr_policy / 1.2
            )
        elif 0.0 < mean_kl < self.desired_kl / 2.0:
            self.lr_policy = min(
                self.cfg.adaptive_lr_max, self.lr_policy * 1.2
            )
        for param_group in self.opt_policy.param_groups:
            param_group["lr"] = self.lr_policy

    def _should_early_stop_kl(self, mean_kl: float) -> bool:
        multiplier = self.cfg.kl_early_stop_multiplier
        return (
            self.desired_kl is not None
            and multiplier is not None
            and mean_kl > self.desired_kl * multiplier
        )

    def _star_active(self) -> bool:
        return self.cfg.star_enabled and self.num_updates >= self.cfg.star_start_update

    def train_policy(self, tensordict: TensorDict):
        infos = []
        pace_info: dict[str, float] = {}
        star_pool = None
        with ScopedTimer("training.policy.compute_advantage", sync=False):
            self._compute_advantage(
                tensordict, self.critic, "adv", "ret", update_value_norm=True
            )
        if self.cfg.pace_enabled:
            pace_info = self._update_pace_consolidation_weight(tensordict)
        star_active = self._star_active()
        pace_info["star/active"] = float(star_active)
        pace_info["star/start_update"] = float(self.cfg.star_start_update)
        if star_active:
            star_pool = self._build_star_pool(tensordict)
            if star_pool is not None:
                pace_info.update(star_pool[2])
            else:
                pace_info.update(
                    {
                        "star/high_transition_fraction": 0.0,
                        "star/selected_fragments": 0.0,
                        "star/pool_transition_fraction": 0.0,
                    }
                )

        with ScopedTimer("training.policy.entropy_schedule", sync=False):
            current_iter = self._get_current_iter()
            if current_iter <= self.cfg.entropy_decay_start:
                self.entropy_coef = self.cfg.entropy_coef_start
            elif current_iter >= self.cfg.entropy_decay_end:
                self.entropy_coef = self.cfg.entropy_coef_end
            elif self.cfg.entropy_decay_end > self.cfg.entropy_decay_start:
                progress = float(
                    (current_iter - self.cfg.entropy_decay_start)
                    / (self.cfg.entropy_decay_end - self.cfg.entropy_decay_start)
                )
                self.entropy_coef = (
                    self.cfg.entropy_coef_start
                    + (self.cfg.entropy_coef_end - self.cfg.entropy_coef_start)
                    * progress
                )
            else:
                self.entropy_coef = self.cfg.entropy_coef_end

        kl_early_stopped = False
        ppo_epochs_executed = 0
        minibatches_executed = 0
        max_mean_kl = 0.0
        with ScopedTimer("training.policy.minibatch_loop", sync=False):
            for _ in range(self.cfg.ppo_epochs):
                ppo_epochs_executed += 1
                for minibatch in self._make_training_batches(tensordict, star_pool):
                    with ScopedTimer("training.policy.update_ppo", sync=False):
                        info = self.update_ppo(minibatch)
                    infos.append(info)
                    minibatches_executed += 1
                    mean_kl = self._global_mean_kl(info["actor/kl"])
                    max_mean_kl = max(max_mean_kl, mean_kl)
                    if self._should_early_stop_kl(mean_kl):
                        kl_early_stopped = True
                        break
                if kl_early_stopped:
                    break
        # Updating the rate once from the rollout maximum prevents low-KL
        # opening mini-batches from immediately undoing the reduction caused
        # by a later high-KL mini-batch in the same PPO iteration.
        self._adapt_policy_lr(max_mean_kl)

        with ScopedTimer("training.policy.aggregate_infos", sync=False):
            infos = pytree.tree_map(lambda *xs: sum(xs).item() / len(xs), *infos)
            infos["actor/kl_max"] = max_mean_kl
            infos["actor/lr"] = self.lr_policy
            infos["critic/lr"] = self.lr_critic
            infos["actor/entropy_coef"] = self.entropy_coef
            infos["actor/kl_early_stop"] = float(kl_early_stopped)
            infos["actor/ppo_epochs_executed"] = float(ppo_epochs_executed)
            infos["actor/minibatches_executed"] = float(minibatches_executed)
            infos.update(pace_info)

            ret = tensordict["ret"]
            ret_mean = ret.mean(dim=(0, 1))
            ret_std = ret.std(dim=(0, 1))
            for i, group_name in enumerate(self.reward_groups):
                infos[f"critic/{group_name}.ret_mean"] = ret_mean[i].item()
                infos[f"critic/{group_name}.ret_std"] = ret_std[i].item()
                infos[f"critic/{group_name}.neg_rew_ratio"] = (
                    (tensordict[REWARD_KEY][:, :, i] <= 0.0).float().mean().item()
                )
        return dict(sorted(infos.items()))

    @torch.no_grad()
    def _compute_advantage(
        self,
        tensordict: TensorDict,
        critic: Mod,
        adv_key: str = "adv",
        ret_key: str = "ret",
        update_value_norm: bool = True,
    ):
        keys = tensordict.keys(True, True)
        if not ("state_value" in keys and ("next", "state_value") in keys):
            with ScopedTimer(
                "training.policy.adv.critic_forward", sync=PROFILE_SYNC_TIMERS
            ):
                if critic is self.critic:
                    tensordict.set(
                        "state_value", self._critic_values_chunked(tensordict)
                    )
                    tensordict.set(
                        ("next", "state_value"),
                        self._critic_values_chunked(tensordict["next"]),
                    )
                else:
                    with tensordict.view(-1) as tensordict_flat:
                        critic(tensordict_flat)
                        critic(tensordict_flat["next"])

        values = tensordict["state_value"]
        next_values = tensordict["next", "state_value"]

        rewards = tensordict[REWARD_KEY]
        if self.cfg.clip_neg_reward:
            rewards = rewards.clamp_min(0.0)
        discount = tensordict["next", "discount"]
        terms = tensordict[TERM_KEY]
        dones = tensordict[DONE_KEY]
        values = self.value_norm.denormalize(values)
        next_values = self.value_norm.denormalize(next_values)

        with ScopedTimer("training.policy.adv.gae", sync=PROFILE_SYNC_TIMERS):
            adv, ret = self.gae(rewards, terms, dones, values, next_values, discount)

        def _global_mean_std(x, mask):
            if aa.is_distributed():
                local_count = mask.sum()
                local_sum = (x * mask.unsqueeze(-1)).sum(dim=(0, 1))
                local_sum_sq = (x * x * mask.unsqueeze(-1)).sum(dim=(0, 1))
                expand_count = local_count.float().expand_as(local_sum)

                stats = torch.stack([local_sum, local_sum_sq, expand_count])
                dist.all_reduce(stats, op=dist.ReduceOp.SUM)
                global_sum, global_sum_sq, global_count = stats
                global_count.clamp_min_(1)

                mean = global_sum / global_count
                var = (global_sum_sq / global_count) - (mean * mean)
                std = var.clamp_min(0.0).sqrt()
            else:
                local_count = mask.sum()
                local_sum = (x * mask.unsqueeze(-1)).sum(dim=(0, 1))
                local_sum_sq = (x * x * mask.unsqueeze(-1)).sum(dim=(0, 1))
                count = local_count.float().expand_as(local_sum).clamp_min_(1)

                mean = local_sum / count
                var = (local_sum_sq / count) - (mean * mean)
                std = var.clamp_min(0.0).sqrt()
            return mean, std

        mask = ~tensordict["is_init"].squeeze(-1)

        with ScopedTimer("training.policy.adv.normalize", sync=PROFILE_SYNC_TIMERS):
            if self._star_active():
                adv *= self.reward_scales
                raw_advantage = adv.sum(dim=2, keepdim=True)
                metadata = tensordict[self.cfg.pace_metadata_key]
                acquisition = metadata[..., 0] > 0.5
                high = mask & acquisition & (metadata[..., 1] > 1.0)
                remaining = mask & acquisition & ~high
                high_mean, high_std = _global_mean_std(raw_advantage, high)
                remaining_mean, remaining_std = _global_mean_std(
                    raw_advantage, remaining
                )
                high_normalized = (
                    raw_advantage - high_mean
                ) / (high_std + 1e-5)
                remaining_normalized = (
                    raw_advantage - remaining_mean
                ) / (remaining_std + 1e-5)
                adv_final = torch.where(
                    high.unsqueeze(-1), high_normalized, remaining_normalized
                )
                tensordict["star_raw_advantage"] = raw_advantage
            elif self.cfg.normalize_before_sum:
                mean, std = _global_mean_std(adv, mask)
                adv_norm = (adv - mean) / (std + 1e-5)
                adv_norm *= self.reward_scales
                adv_final = adv_norm.sum(dim=2, keepdim=True)
            else:
                adv *= self.reward_scales
                adv_sum = adv.sum(dim=2, keepdim=True)
                mean, std = _global_mean_std(adv_sum, mask)
                adv_final = (adv_sum - mean) / (std + 1e-5)

        with ScopedTimer("training.policy.adv.value_norm", sync=PROFILE_SYNC_TIMERS):
            if update_value_norm:
                self.value_norm.update(ret)
            ret = self.value_norm.normalize(ret)

        tensordict.set(adv_key, adv_final)
        tensordict.set(ret_key, ret)
        tensordict["adv_before_norm"] = adv
        return tensordict

    def _train_autocast(self):
        if self._train_amp_dtype is None:
            return nullcontext()
        return torch.autocast(
            device_type=torch.device(self.device).type,
            dtype=self._train_amp_dtype,
            enabled=torch.device(self.device).type == "cuda",
        )

    def _update_ppo(self, tensordict: TensorDict):
        if self.cfg.grad_accum_steps > 1:
            return self._update_ppo_grad_accum(
                tensordict,
                self.cfg.grad_accum_steps,
            )
        return self._update_ppo_full(tensordict)

    def _update_ppo_full(self, tensordict: TensorDict):
        dist_kwargs_old = tensordict.select(*self.dist_keys)

        [tensordict.pop(key) for key in self.dist_keys]
        action_old = tensordict.pop(ACTION_KEY)
        logp_old = tensordict.pop(f"{ACTION_KEY}_log_prob")
        with ScopedTimer("training.policy.ppo.actor_dist", sync=PROFILE_SYNC_TIMERS):
            with self._train_autocast():
                dist_now, loc_mirrored = self._actor_dist_and_mirror_loc(tensordict)

                with set_composite_lp_aggregate(True):
                    log_probs = dist_now.log_prob(action_old)
                entropy_values = dist_now.entropy()
            log_probs = log_probs.float()
            entropy_values = entropy_values.float()

        valid = ~tensordict["is_init"].squeeze(-1)
        if self.cfg.pace_enabled:
            acquisition = self._pace_roles(tensordict)
            acquisition_valid = valid & acquisition
            consolidation_valid = valid & ~acquisition
        else:
            acquisition_valid = valid
            consolidation_valid = torch.zeros_like(valid)
        policy_mask = acquisition_valid
        entropy = entropy_values[policy_mask].mean()

        with ScopedTimer("training.policy.ppo.policy_loss", sync=PROFILE_SYNC_TIMERS):
            adv = tensordict["adv"]
            log_ratio = (log_probs - logp_old).unsqueeze(-1)
            ratio = torch.exp(log_ratio)
            surr1 = adv * ratio
            surr2 = adv * ratio.clamp(1.0 - self.clip_param, 1.0 + self.clip_param)
            policy_loss = -(torch.min(surr1, surr2)[policy_mask]).mean()
            entropy_loss = -self.entropy_coef * entropy

            consolidation_loss = tensordict["loc"].sum() * 0.0
            if self.cfg.pace_enabled and torch.any(consolidation_valid):
                reference_td = tensordict.exclude(*self.dist_keys).clone(False)
                with torch.no_grad(), self._train_autocast():
                    self.pace_reference_actor(reference_td)
                action_error = (
                    tensordict["loc"].float() - reference_td["loc"].float()
                ).square().sum(dim=-1)
                consolidation_loss = action_error[consolidation_valid].mean()

        with ScopedTimer("training.policy.ppo.sym_loss", sync=PROFILE_SYNC_TIMERS):
            with self._train_autocast():
                sym_loss = self._lower_sym_loss(
                    tensordict["loc"], loc_mirrored, policy_mask
                )

        with ScopedTimer("training.policy.ppo.lora_distill", sync=PROFILE_SYNC_TIMERS):
            lora_distill_loss = self._lora_distill_loss(
                tensordict, tensordict["loc"], policy_mask
            )
            lora_distill_weight = self._lora_distill_weight()

        with ScopedTimer("training.policy.ppo.critic", sync=PROFILE_SYNC_TIMERS):
            b_returns = tensordict["ret"]
            with self._train_autocast():
                values = self.critic(tensordict)["state_value"]
            values = values.float()
            value_loss = F.mse_loss(b_returns, values, reduction="none")
            value_loss = value_loss[acquisition_valid].mean(dim=0)

        loss = (
            policy_loss
            + entropy_loss
            + value_loss.mean()
            + self.pace_consolidation_weight * consolidation_loss
            + self.cfg.sym_loss_coef * sym_loss
            + lora_distill_weight * lora_distill_loss
        )

        with ScopedTimer("training.policy.ppo.backward", sync=PROFILE_SYNC_TIMERS):
            self.opt_policy.zero_grad()
            self.opt_critic.zero_grad()
            loss.backward()
        if aa.is_distributed() and self.cfg.grad_sync_mode == "manual":
            with ScopedTimer("training.policy.ppo.grad_sync", sync=PROFILE_SYNC_TIMERS):
                self._all_reduce_grads(self.actor, self.critic)
        with ScopedTimer("training.policy.ppo.clip_grad", sync=PROFILE_SYNC_TIMERS):
            if self.cfg.separate_actor_encoder_grad_clip:
                actor_grad_norm = nn.utils.clip_grad_norm_(
                    self._actor_body_parameters, self.cfg.max_grad_norm
                )
                encoder_grad_norm = nn.utils.clip_grad_norm_(
                    self._actor_encoder_parameters, self.cfg.max_grad_norm
                )
            else:
                actor_grad_norm = nn.utils.clip_grad_norm_(
                    self.actor.parameters(), self.cfg.max_grad_norm
                )
                encoder_grad_norm = torch.zeros_like(actor_grad_norm)
            critic_grad_norm = nn.utils.clip_grad_norm_(
                self.critic.parameters(), self.cfg.max_grad_norm
            )
        with ScopedTimer(
            "training.policy.ppo.optimizer_step", sync=PROFILE_SYNC_TIMERS
        ):
            self.opt_policy.step()
            self.opt_critic.step()

        with ScopedTimer("training.policy.ppo.metrics", sync=PROFILE_SYNC_TIMERS):
            with torch.no_grad():
                explained_var = 1 - value_loss / b_returns[acquisition_valid].var(
                    dim=0, unbiased=False
                )
                clipfrac = (
                    ((ratio - 1.0).abs() > self.clip_param).float()[policy_mask]
                ).mean()
                dist_old = self.dist_cls(**dist_kwargs_old)
                kl = D.kl_divergence(dist_old, dist_now)[policy_mask].mean()

        info = {
            "actor/policy_loss": policy_loss.detach(),
            "actor/clamp_ratio": clipfrac.detach(),
            "actor/entropy": entropy.detach(),
            "actor/mean_std": tensordict["scale"].detach().mean(),
            "actor/kl": kl.detach(),
            "actor/sym_loss": sym_loss.detach(),
            "actor/sym_loss_weighted": (self.cfg.sym_loss_coef * sym_loss).detach(),
            "actor/lora_distill_loss": lora_distill_loss.detach(),
            "actor/lora_distill_weight": torch.as_tensor(
                lora_distill_weight, device=self.device
            ),
            "opt/grad_norm.actor": actor_grad_norm.detach(),
            "opt/grad_norm.encoder_priv": encoder_grad_norm.detach(),
            "opt/grad_norm.critic": critic_grad_norm.detach(),
        }
        if self.cfg.pace_enabled:
            info["pace/consolidation_loss"] = consolidation_loss.detach()

        for i, group_name in enumerate(self.reward_groups):
            info[f"critic/{group_name}.explained_var"] = explained_var[i]
            info[f"critic/{group_name}.value_loss"] = value_loss[i].detach()

        return info

    def _update_ppo_grad_accum(
        self,
        tensordict: TensorDict,
        grad_accum_steps: int,
    ):
        numel = tensordict.numel()
        microbatch_size = (numel + grad_accum_steps - 1) // grad_accum_steps
        valid_all = ~tensordict["is_init"].squeeze(-1)
        valid_count = valid_all.sum()
        sample_count = torch.as_tensor(numel, device=self.device, dtype=torch.float32)
        reward_dim = tensordict["ret"].shape[-1]

        policy_loss_sum = torch.zeros((), device=self.device)
        entropy_sum = torch.zeros((), device=self.device)
        value_loss_sum = torch.zeros(reward_dim, device=self.device)
        clip_sum = torch.zeros((), device=self.device)
        kl_sum = torch.zeros((), device=self.device)
        scale_sum = torch.zeros((), device=self.device)
        scale_count = torch.zeros((), device=self.device)
        sym_loss_sum = torch.zeros((), device=self.device)

        self.opt_policy.zero_grad()
        self.opt_critic.zero_grad()

        for start in range(0, numel, microbatch_size):
            end = min(start + microbatch_size, numel)
            synchronize = end == numel
            micro_td = tensordict[start:end]
            action_old = micro_td[ACTION_KEY]
            logp_old = micro_td[f"{ACTION_KEY}_log_prob"]
            valid = ~micro_td["is_init"].squeeze(-1)

            actor_td = micro_td.exclude(
                ACTION_KEY,
                f"{ACTION_KEY}_log_prob",
                *self.dist_keys,
            )
            dist_kwargs_old = micro_td.select(*self.dist_keys)

            with self._ddp_sync_context(self.actor, synchronize=synchronize):
                with ScopedTimer(
                    "training.policy.ppo.actor_dist", sync=PROFILE_SYNC_TIMERS
                ):
                    with self._train_autocast():
                        dist_now, loc_mirrored = self._actor_dist_and_mirror_loc(
                            actor_td
                        )

                        with set_composite_lp_aggregate(True):
                            log_probs = dist_now.log_prob(action_old)
                        entropy_values = dist_now.entropy()

                    log_probs = log_probs.float()
                    entropy_values = entropy_values.float()

                with ScopedTimer(
                    "training.policy.ppo.policy_loss", sync=PROFILE_SYNC_TIMERS
                ):
                    adv = micro_td["adv"]
                    log_ratio = (log_probs - logp_old).unsqueeze(-1)
                    ratio = torch.exp(log_ratio)
                    surr1 = adv * ratio
                    surr2 = adv * ratio.clamp(1.0 - self.clip_param, 1.0 + self.clip_param)
                    policy_loss_part = -torch.min(surr1, surr2)[valid].sum() / valid_count
                    entropy_loss_part = (
                        -self.entropy_coef * entropy_values.sum() / sample_count
                    )
                    actor_loss = policy_loss_part + entropy_loss_part

                with ScopedTimer(
                    "training.policy.ppo.sym_loss", sync=PROFILE_SYNC_TIMERS
                ):
                    with self._train_autocast():
                        sym_loss_part = self._lower_sym_loss(
                            actor_td["loc"], loc_mirrored, valid
                        )
                    valid_micro = valid.sum()
                    actor_loss = (
                        actor_loss
                        + self.cfg.sym_loss_coef
                        * sym_loss_part
                        * (valid_micro / valid_count)
                    )

                actor_loss.backward()

            with torch.no_grad():
                policy_loss_sum += (-torch.min(surr1, surr2)[valid]).sum().detach()
                entropy_sum += entropy_values.sum().detach()
                clip_sum += ((ratio - 1.0).abs() > self.clip_param).float().sum()
                dist_old = self.dist_cls(**dist_kwargs_old)
                kl_sum += D.kl_divergence(dist_old, dist_now).sum().detach()
                scale = actor_td["scale"].detach()
                scale_sum += scale.sum()
                scale_count += scale.numel()
                sym_loss_sum += (sym_loss_part.detach() * valid.sum())

            del (
                actor_loss,
                actor_td,
                dist_now,
                dist_old,
                dist_kwargs_old,
                entropy_loss_part,
                entropy_values,
                loc_mirrored,
                log_probs,
                log_ratio,
                policy_loss_part,
                ratio,
                surr1,
                surr2,
                scale,
                sym_loss_part,
                valid_micro,
            )

            critic_td = micro_td.exclude(
                ACTION_KEY,
                f"{ACTION_KEY}_log_prob",
                *self.dist_keys,
            )
            with self._ddp_sync_context(self.critic, synchronize=synchronize):
                with ScopedTimer("training.policy.ppo.critic", sync=PROFILE_SYNC_TIMERS):
                    b_returns = micro_td["ret"]
                    with self._train_autocast():
                        values = self.critic(critic_td)["state_value"]
                    values = values.float()
                    value_loss = F.mse_loss(b_returns, values, reduction="none")
                    value_loss_part = (
                        value_loss[valid].sum()
                        / valid_count
                        / value_loss.shape[-1]
                    )

                value_loss_part.backward()

            with torch.no_grad():
                value_loss_sum += value_loss[valid].sum(dim=0).detach()

            del (
                action_old,
                b_returns,
                critic_td,
                logp_old,
                micro_td,
                valid,
                value_loss,
                value_loss_part,
                values,
            )

        if aa.is_distributed() and self.cfg.grad_sync_mode == "manual":
            with ScopedTimer("training.policy.ppo.grad_sync", sync=PROFILE_SYNC_TIMERS):
                self._all_reduce_grads(self.actor, self.critic)
        with ScopedTimer("training.policy.ppo.clip_grad", sync=PROFILE_SYNC_TIMERS):
            if self.cfg.separate_actor_encoder_grad_clip:
                actor_grad_norm = nn.utils.clip_grad_norm_(
                    self._actor_body_parameters, self.cfg.max_grad_norm
                )
                encoder_grad_norm = nn.utils.clip_grad_norm_(
                    self._actor_encoder_parameters, self.cfg.max_grad_norm
                )
            else:
                actor_grad_norm = nn.utils.clip_grad_norm_(
                    self.actor.parameters(), self.cfg.max_grad_norm
                )
                encoder_grad_norm = torch.zeros_like(actor_grad_norm)
            critic_grad_norm = nn.utils.clip_grad_norm_(
                self.critic.parameters(), self.cfg.max_grad_norm
            )
        with ScopedTimer(
            "training.policy.ppo.optimizer_step", sync=PROFILE_SYNC_TIMERS
        ):
            self.opt_policy.step()
            self.opt_critic.step()

        value_loss = value_loss_sum / valid_count
        policy_loss = policy_loss_sum / valid_count
        entropy = entropy_sum / sample_count
        ratio_count = torch.as_tensor(numel, device=self.device, dtype=torch.float32)
        clipfrac = clip_sum / ratio_count
        kl = kl_sum / sample_count
        mean_std = scale_sum / scale_count.clamp_min(1)
        sym_loss = sym_loss_sum / valid_count

        with torch.no_grad():
            b_returns_all = tensordict["ret"]
            explained_var = 1 - value_loss / b_returns_all[valid_all].var(
                dim=0, unbiased=False
            )

        info = {
            "actor/policy_loss": policy_loss.detach(),
            "actor/clamp_ratio": clipfrac.detach(),
            "actor/entropy": entropy.detach(),
            "actor/mean_std": mean_std.detach(),
            "actor/kl": kl.detach(),
            "actor/sym_loss": sym_loss.detach(),
            "actor/sym_loss_weighted": (self.cfg.sym_loss_coef * sym_loss).detach(),
            "opt/grad_norm.actor": actor_grad_norm.detach(),
            "opt/grad_norm.encoder_priv": encoder_grad_norm.detach(),
            "opt/grad_norm.critic": critic_grad_norm.detach(),
        }

        for i, group_name in enumerate(self.reward_groups):
            info[f"critic/{group_name}.explained_var"] = explained_var[i]
            info[f"critic/{group_name}.value_loss"] = value_loss[i].detach()

        return info

    def state_dict(self):
        state_dict = OrderedDict()
        for name, module in self.named_children():
            if isinstance(module, DDP):
                module = module.module
            state_dict[name] = module.state_dict()
        state_dict["last_iter"] = self._get_current_iter()
        state_dict["optimizer_state"] = {
            "policy": self.opt_policy.state_dict(),
            "critic": self.opt_critic.state_dict(),
            "lr_policy": self.lr_policy,
            "lr_critic": self.lr_critic,
            "num_updates": self.num_updates,
        }
        if self.cfg.pace_enabled:
            pace_state = {
                "acquisition_ratio_ema": self.pace_acquisition_ratio_ema,
                "consolidation_weight": self.pace_consolidation_weight,
            }
            command = getattr(
                getattr(self.env, "base_env", None),
                "command_manager",
                None,
            )
            difficulty_scores = getattr(command, "_difficulty_scores", None)
            if difficulty_scores is not None:
                pace_state["difficulty_scores"] = difficulty_scores.detach().cpu()
            state_dict["pace_state"] = pace_state
        return state_dict

    def _load_vecnorms_by_key(
        self, module: nn.ModuleDict, state: Mapping
    ) -> tuple[list[str], list[str]]:
        grouped: dict[str, dict] = {}
        for key, value in state.items():
            prefix, sep, rest = key.partition(".")
            if not sep:
                continue
            grouped.setdefault(prefix, {})[rest] = value
        loaded: list[str] = []
        skipped: list[str] = []
        for name, child in module.items():
            child_state = grouped.get(name)
            if child_state is None:
                skipped.append(name)
                continue
            try:
                child.load_state_dict(child_state, strict=True)
                loaded.append(name)
            except Exception as exc:
                warnings.warn(f"Failed to load vecnorm {name}: {exc}")
                skipped.append(name)
        return loaded, skipped

    def load_state_dict(self, state_dict, strict=True):
        succeed_keys = []
        failed_keys = []
        for name, module in self.named_children():
            if name == "pace_reference_actor" and name not in state_dict:
                continue
            if name == "vecnorm":
                # Same VecNorm objects as vecnorms; avoid a second full load.
                continue
            _state_dict = state_dict.get(name, {})
            try:
                target = module.module if isinstance(module, DDP) else module
                if name == "actor" and self.cfg.lora_enabled:
                    _state_dict = OrderedDict(_state_dict)
                    current_actor_state = target.state_dict()
                    for key, value in current_actor_state.items():
                        if key.endswith(("lora_A", "lora_B")):
                            _state_dict.setdefault(key, value)
                if name == "vecnorms" and isinstance(target, nn.ModuleDict):
                    loaded, skipped = self._load_vecnorms_by_key(target, _state_dict)
                    if loaded:
                        succeed_keys.append(name)
                    if skipped:
                        warnings.warn(
                            "Skipped vecnorm groups with missing or mismatched "
                            f"shapes: {skipped}"
                        )
                    if not loaded:
                        failed_keys.append(name)
                    continue
                target.load_state_dict(_state_dict, strict=strict)
                succeed_keys.append(name)
            except Exception as exc:
                warnings.warn(f"Failed to load state dict for {name}: {str(exc)}")
                failed_keys.append(name)
        self._load_lora_teacher_actor()
        if self.cfg.pace_enabled and "pace_reference_actor" not in state_dict:
            self.pace_reference_actor.load_state_dict(
                self._unwrap_ddp(self.actor).state_dict()
            )
            print("Initialized PACE reference actor from the loaded base actor.")
        if self.cfg.pace_enabled and "actor" in failed_keys:
            raise RuntimeError(
                "PACE requires a Stage-I actor checkpoint; failed to load "
                f"modules: {failed_keys}"
            )
        pace_state = state_dict.get("pace_state", {})
        self.pace_acquisition_ratio_ema = float(
            pace_state.get(
                "acquisition_ratio_ema",
                self.cfg.pace_reference_acquisition_ratio,
            )
        )
        self.pace_consolidation_weight = float(
            pace_state.get(
                "consolidation_weight", self.cfg.pace_consolidation_base
            )
        )
        difficulty_scores = pace_state.get("difficulty_scores", None)
        if self.cfg.pace_enabled and difficulty_scores is not None:
            command = getattr(
                getattr(self.env, "base_env", None),
                "command_manager",
                None,
            )
            current_scores = getattr(command, "_difficulty_scores", None)
            if current_scores is None or current_scores.shape != difficulty_scores.shape:
                raise ValueError(
                    "Checkpoint PACE difficulty state does not match the task"
                )
            current_scores.copy_(difficulty_scores.to(current_scores))
        optimizer_state = state_dict.get("optimizer_state", None)
        if optimizer_state is not None:
            self.opt_policy.load_state_dict(optimizer_state["policy"])
            self.opt_critic.load_state_dict(optimizer_state["critic"])
            self.lr_policy = float(
                optimizer_state.get("lr_policy", self.lr_policy)
            )
            self.lr_critic = float(
                optimizer_state.get("lr_critic", self.lr_critic)
            )
            self.num_updates = int(
                optimizer_state.get("num_updates", self.num_updates)
            )
            for param_group in self.opt_policy.param_groups:
                param_group["lr"] = self.lr_policy
            for param_group in self.opt_critic.param_groups:
                param_group["lr"] = self.lr_critic
        print(f"Successfully loaded {succeed_keys}.")

        start_iter = state_dict.get("last_iter", 0)
        if hasattr(self.env, "set_progress"):
            self.env.set_progress(start_iter)

        return failed_keys
