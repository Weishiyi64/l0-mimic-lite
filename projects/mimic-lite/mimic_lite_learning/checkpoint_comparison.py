"""Read-only diagonal-Gaussian policy comparisons on shared observations."""
from __future__ import annotations

import copy
import itertools
import json
from pathlib import Path

import torch


def validate_lr_trial_pair(source, other, panel, other_panel):
    """Require the same evaluation problem, allowing only the LR-trial overlay."""
    from omegaconf import OmegaConf

    signature = lambda cases: sorted((row["filename"], row["frames"], row["sha256"]) for row in cases)
    if signature(panel) != signature(other_panel):
        raise ValueError("LR comparison requires identical motion files and frame counts")
    configs = [OmegaConf.to_container(cfg, resolve=True) for cfg in (source, other)]
    for cfg in configs:
        for key in ("exp_name", "wandb", "hydra"):
            cfg.pop(key, None)
        for motion in cfg["task"]["command"]["motion_cfgs"].values():
            motion.pop("path", None)  # Frozen copies are verified by their panel hashes.
        for key in ("policy_lr", "adaptive_lr_max"):
            cfg["algo"].pop(key, None)
        for key in ("eval_every_iters", "patience_evals"):
            cfg["training_control"].pop(key, None)
    if configs[0] != configs[1]:
        raise ValueError("LR comparison configs differ beyond LR, evaluation cadence, run labels and input paths")


def select_checkpoints(experiment: Path, before: int) -> dict[str, Path]:
    control = experiment / "train/training_control"
    status = json.loads((control / "status.json").read_text())
    if status.get("reason") not in ("plateau", "budget_exhausted", "validation_regression"):
        raise ValueError(f"Experiment has not completed: {experiment}")
    history = [json.loads(line) for line in (control / "history.jsonl").read_text().splitlines() if line.strip()]
    selected = [row for row in history if row["iteration"] <= before and row.get("improved")]
    if not selected:
        raise ValueError(f"No selected checkpoint at or before iteration {before}")
    early = max(selected, key=lambda row: row["iteration"])
    reported = Path(early["report"]["checkpoint"])
    paths = {
        "early_best": reported.with_name(f"checkpoint_best_{early['iteration']}.pt"),
        "final_best": Path(status["selected_checkpoint"]),
        "last": Path(status["last_checkpoint"]),
    }
    # Iteration zero is the exact actor used at the start of this experiment.
    baseline = next(row for row in history if row["iteration"] == 0)
    paths = {"base": Path(baseline["report"]["checkpoint"]), **paths}
    for label, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"{label}: {path}")
    return paths


def gaussian_kl_parts(loc_a, scale_a, loc_b, scale_b):
    """KL(A || B), per joint: nonnegative mean and variance contributions."""
    tensors = [x.double() for x in (loc_a, scale_a, loc_b, scale_b)]
    if any(not torch.isfinite(x).all() for x in tensors):
        raise FloatingPointError("Non-finite policy distribution")
    a, sa, b, sb = tensors
    if (sa <= 0).any() or (sb <= 0).any():
        raise ValueError("Policy standard deviations must be positive")
    mean = (a - b).square() / (2 * sb.square())
    variance = ((sb / sa).log() + sa.square() / (2 * sb.square()) - .5).clamp_min(0)
    return mean, variance


class PolicyProbe:
    """Reuse the canonical actor and normalization modules; never sample actions."""
    def __init__(self, policy, state):
        self.actor, self.norms, self.normalizer = copy.deepcopy(
            (policy.actor, policy.vecnorms, policy.vecnorm))
        self.actor.load_state_dict(state["policy"]["actor"], strict=True)
        self.norms.load_state_dict(state["policy"]["vecnorms"], strict=True)
        self.actor.eval()
        self.norms.eval()
        for module, saved in ((self.actor, state["policy"]["actor"]),
                              (self.norms, state["policy"]["vecnorms"])):
            for key, value in module.state_dict().items():
                if not torch.isfinite(value).all() or not torch.equal(value.cpu(), saved[key].cpu()):
                    raise ValueError(f"Comparison policy failed exact loading: {key}")

    def __call__(self, observations):
        # Each model normalizes its own copy, including history / previous action.
        from active_adaptation.learning.modules.vecnorm import VecNorm
        with VecNorm.freeze(), torch.inference_mode():
            td = self.normalizer(observations.clone())
            dist = self.actor.get_dist(td)
            return dist.mean, dist.stddev


class PolicyComparison:
    def __init__(self, probes, joint_names, action_scale):
        self.probes, self.joint_names = probes, list(joint_names)
        self.action_scale = action_scale.double()
        self.count = 0
        self.sums = {}

    def __call__(self, observations, active):
        if not active.any():
            return
        outputs = {name: probe(observations[active]) for name, probe in self.probes.items()}
        self.count += int(active.sum())
        for a, b in itertools.combinations(outputs, 2):
            ma, sa = outputs[a]
            mb, sb = outputs[b]
            forward = gaussian_kl_parts(ma, sa, mb, sb)
            reverse = gaussian_kl_parts(mb, sb, ma, sa)
            angle = (ma.double() - mb.double()) * self.action_scale
            values = {"forward_mean": forward[0], "forward_variance": forward[1],
                      "reverse_mean": reverse[0], "reverse_variance": reverse[1],
                      "target_abs_rad": angle.abs(), "target_squared_rad": angle.square()}
            row = self.sums.setdefault(f"{a}__{b}", {})
            for key, value in values.items():
                total = value.sum(dim=0)
                row[key] = row.get(key, torch.zeros_like(total)) + total

    def summary(self):
        if self.count == 0:
            raise ValueError("No common observations captured")
        result = {"observation_count": self.count, "joint_names": self.joint_names, "pairs": {}}
        for pair, row in self.sums.items():
            avg = {key: value / self.count for key, value in row.items()}
            values = {}
            for direction in ("forward", "reverse"):
                mean, variance = avg[f"{direction}_mean"], avg[f"{direction}_variance"]
                values[direction] = {"kl_sum_mean": float((mean + variance).sum()),
                                     "mean_term": float(mean.sum()), "variance_term": float(variance.sum()),
                                     "kl_per_joint": (mean + variance).tolist()}
            values["target_mae_rad"] = float(avg["target_abs_rad"].mean())
            values["target_mae_rad_per_joint"] = avg["target_abs_rad"].tolist()
            values["target_rms_rad_per_joint"] = avg["target_squared_rad"].sqrt().tolist()
            result["pairs"][pair] = values
        return result
