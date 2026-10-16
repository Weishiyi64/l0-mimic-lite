"""Isolated evaluation and compatible checkpoint publication for optional controls."""

from __future__ import annotations

from dataclasses import asdict
import json
import hashlib
import logging
import math
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
import time

import torch
import torch.distributed as dist
from omegaconf import OmegaConf

import active_adaptation as aa
from .training_control import (
    CURRICULUM_KEYS, ValidationDecisions, enabled, last_reward_change,
    motion_panel, panel_fingerprint, uses_random_upper, validate_options,
)


PROJECT_DIR = Path(__file__).resolve().parents[1]


def restore_environment(env, cfg, checkpoint: dict, checkpoint_path: str) -> None:
    if not enabled(cfg) or cfg.get("checkpoint_load_mode", "resume") != "resume":
        return
    state = checkpoint.get("training_control")
    if state is None:
        return
    env.set_progress(int(state["iteration"]))
    command = env.command_manager
    for key, value in state.get("curriculum", {}).items():
        if key not in CURRICULUM_KEYS or not hasattr(command, key):
            raise ValueError(f"Checkpoint curriculum field is incompatible: {key}")
        target = getattr(command, key)
        if isinstance(target, torch.Tensor):
            if target.shape != value.shape or not torch.isfinite(value).all():
                raise ValueError(f"Checkpoint curriculum tensor is incompatible: {key}")
            target.copy_(value.to(target))
        else:
            if not math.isfinite(value):
                raise ValueError(f"Invalid checkpoint curriculum field: {key}")
            setattr(command, key, value)
    env._training_control_resume = state
    env._training_control_checkpoint_path = checkpoint_path


def replace_link(link: Path, target: Path) -> None:
    temporary = link.with_name(link.name + ".tmp")
    if temporary.exists() or temporary.is_symlink():
        temporary.unlink()
    temporary.symlink_to(target.resolve())
    temporary.replace(link)


def finite_policy(policy, info=None) -> bool:
    for buffer in policy.buffers():
        if not torch.isfinite(buffer).all():
            return False
    for parameter in policy.parameters():
        if not torch.isfinite(parameter).all():
            return False
        if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
            return False
    for name in ("opt_policy", "opt_critic"):
        optimizer = getattr(policy, name, None)
        if optimizer is not None:
            for state in optimizer.state.values():
                for value in state.values():
                    if isinstance(value, torch.Tensor) and not torch.isfinite(value).all():
                        return False
    for key, value in (info or {}).items():
        core = key.startswith(("actor/", "opt/grad_norm")) or (
            key.startswith("critic/") and "loss" in key)
        if core and isinstance(value, (float, int, torch.Tensor)):
            if not torch.isfinite(torch.as_tensor(value)).all():
                return False
    return True


class TrainingControl:
    def __init__(self, cfg, env):
        self.cfg, self.env = cfg, env.base_env
        self.options = OmegaConf.to_container(cfg.training_control, resolve=True)
        validate_options(self.options)
        self.started_at = time.monotonic()
        if cfg.task.robot.name not in (
            "l0_v2",
            "l0_v5_wbc_pd",
            "l0_v5_zero_upper_pd",
        ):
            raise ValueError("Optional training control requires a supported L0 asset")
        if cfg.algo._target_ != "mimic_lite_learning.ppo.PPOPolicy":
            raise ValueError("Training control requires ordinary PPO; convert PPO-ROA before finetuning")
        stages = cfg.algo.get("stages", [""])
        if len(stages) != 1:
            raise ValueError("Training control requires a single-stage recipe")
        adaptive = cfg.algo.get("pace_enabled", False) or cfg.algo.get("star_enabled", False)
        if self.options["early_stop"] and adaptive and self.options["distribution_ready_iter"] is None:
            raise ValueError("Set training_control.distribution_ready_iter for early stopping with PACE/STAR")
        self.iteration = int(self.env.current_iter)
        self.start_iteration = self.iteration
        self.budget = cfg.get("total_iters")
        self.main = aa.is_main_process()
        self.directory = Path.cwd() / "training_control"
        self.stage_dir = Path.cwd()
        self.stop_reason = self.error = None
        self.decisions = None
        self.last_valid = None
        self.best_checkpoint = self.stage_dir / "checkpoint_best.pt"
        self.reward_ready = last_reward_change(cfg.task)
        if self.reward_ready:
            self.reward_ready += self.options["reward_settle_iters"]
        self.random_upper = (hasattr(self.env.command_manager, "position_scale") and
                             uses_random_upper(cfg.task.command))
        self.adaptive = adaptive
        def prepare_panel():
            self.cases = motion_panel(cfg.task.command.motion_cfgs, self.env.step_dt)
            plain_cfg = OmegaConf.to_container(cfg, resolve=True)
            self.fingerprint = panel_fingerprint(plain_cfg, self.cases)
            self.directory.mkdir(exist_ok=True)
            OmegaConf.save(cfg, self.directory / "evaluation_config.yaml")
            (self.directory / "panel.json").write_text(json.dumps([asdict(case) for case in self.cases], indent=2) + "\n")
            return {"reason": None}
        self._communicate(prepare_panel)

    def _communicate(self, work):
        packet = [None]
        if self.main:
            try:
                packet[0] = work()
            except Exception as error:
                self.error = str(error)
                reason = "nonfinite" if isinstance(error, FloatingPointError) else "evaluation_error"
                logging.exception("Optional training control failed; preserving saved finite checkpoints")
                packet[0] = {"reason": reason, "error": self.error, "metrics": {}}
        if dist.is_available() and dist.is_initialized():
            dist.broadcast_object_list(packet, src=0)
        self.stop_reason = packet[0].get("reason")
        self.error = packet[0].get("error")
        return packet[0].get("metrics", {})

    def _bad_on_any_rank(self, bad: bool) -> bool:
        value = torch.tensor(int(bad), device=self.env.device)
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(value, op=dist.ReduceOp.MAX)
        return bool(value.item())

    def check_actions(self, action) -> bool:
        bad = self._bad_on_any_rank(not bool(torch.isfinite(action).all()))
        if bad:
            self.stop_reason = "nonfinite"
            self.error = "Non-finite rollout action; current update was not optimized"
        return not bad

    def abort_training(self, error):
        # A distribution constructor or optimizer can raise before an action /
        # loss is returned to the finite guard. Preserve the saved state then.
        self.error = f"{type(error).__name__}: {error}"
        self.stop_reason = ("nonfinite" if re.search(r"\b(?:nan|inf|non[- ]finite)\b", str(error), re.I)
                            else "training_error")
        logging.exception("Training failed; preserving the last saved finite state")

    def checkpoint_state(self, role: str) -> dict:
        curriculum = {}
        for key in CURRICULUM_KEYS:
            if hasattr(self.env.command_manager, key):
                value = getattr(self.env.command_manager, key)
                curriculum[key] = value.detach().cpu().clone() if isinstance(value, torch.Tensor) else value
        best = self.best_checkpoint.resolve()
        return {"version": 1, "iteration": self.iteration, "role": role,
                "curriculum": curriculum, "fingerprint": getattr(self, "fingerprint", None),
                "decisions": self.decisions.state_dict() if self.decisions is not None else None,
                "best_checkpoint": str(best), "best_checkpoint_name": best.name,
                "best_checkpoint_sha256": hashlib.sha256(best.read_bytes()).hexdigest()
                                            if best.is_file() and role != "best" else None,
                "stop_reason": self.stop_reason}

    def _evaluate(self, checkpoint: Path, label: str) -> dict:
        torch.cuda.empty_cache()
        free_bytes, _ = torch.cuda.mem_get_info(self.env.device)
        free_mb = free_bytes // (1024 ** 2)
        minimum = self.options["eval_min_free_gpu_mb"]
        if free_mb < minimum:
            raise RuntimeError(f"Independent evaluation has {free_mb} MiB free; requires {minimum} MiB. "
                               "Reduce training/evaluation envs or release other GPU jobs")
        folder = self.directory / label
        folder.mkdir(exist_ok=False)
        environment = dict(os.environ, RANK="0", LOCAL_RANK="0", WORLD_SIZE="1",
                           HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                           MIMIC_LITE_LOCAL_ASSETS_ONLY="1")
        for name in ("MASTER_ADDR", "MASTER_PORT", "GROUP_RANK", "LOCAL_WORLD_SIZE"):
            environment.pop(name, None)
        command = [sys.executable, str(PROJECT_DIR / "scripts/eval_training_control.py"),
                   "--config", str(self.directory / "evaluation_config.yaml"),
                   "--panel", str(self.directory / "panel.json"),
                   "--checkpoint", str(checkpoint), "--output", str(folder / "report.json")]
        logging.info("Training control: evaluating %d motions at iteration %d", len(self.cases), self.iteration)
        with (folder / "evaluation.log").open("w") as log:
            result = subprocess.run(command, env=environment, stdout=log, stderr=subprocess.STDOUT,
                                    timeout=self.options["eval_timeout_s"])
        report_path = folder / "report.json"
        report = json.loads(report_path.read_text()) if report_path.exists() else {}
        if result.returncode or "error" in report:
            message = f"Selection evaluation failed: {report.get('error', 'see evaluation.log')} ({folder})"
            if report.get("error_kind") == "nonfinite":
                raise FloatingPointError(message)
            raise RuntimeError(message)
        return report

    def _eligible(self) -> bool:
        options = self.options
        random_ready = True
        if self.random_upper:
            if float(self.env.command_manager.position_scale) < .999:
                self.decisions.random_ready_since = None
                random_ready = False
            else:
                if self.decisions.random_ready_since is None:
                    self.decisions.random_ready_since = self.iteration
                random_ready = self.iteration - self.decisions.random_ready_since >= options["random_curriculum_settle_iters"]
        distribution_ready = options["distribution_ready_iter"]
        return (random_ready and self.iteration >= max(options["min_iters"], self.reward_ready) and
                (not self.adaptive or (distribution_ready is not None and self.iteration >= distribution_ready)))

    def _record(self, report, decision):
        with (self.directory / "history.jsonl").open("a") as stream:
            stream.write(json.dumps({**decision, "report": report}, allow_nan=False) + "\n")
        (self.directory / "status.json").write_text(json.dumps({**decision,
            "best_iteration": self.decisions.best_iteration, "best_score": self.decisions.best_score,
            "early_stop": self.options["early_stop"], "select_best": self.options["select_best"],
            "reward_ready_iteration": self.reward_ready,
            "earliest_static_iteration": max(self.reward_ready, self.options["min_iters"])},
            indent=2, allow_nan=False) + "\n")

    def initialize(self, policy, save):
        if self.stop_reason:
            return {}
        bad = self._bad_on_any_rank(not finite_policy(policy))
        def work():
            if (self.options["early_stop"] and self.budget is not None and
                    max(self.reward_ready, self.options["min_iters"]) > self.start_iteration + self.budget):
                logging.warning("Early-stop eligibility starts at iteration %d, beyond this run's budget end %d; "
                                "plateau/target stopping cannot occur. Selection and safety checks remain active.",
                                max(self.reward_ready, self.options["min_iters"]), self.start_iteration + self.budget)
            if bad:
                raise FloatingPointError("Initial policy contains NaN/Inf")
            resume = getattr(self.env, "_training_control_resume", None)
            checkpoint = Path(save(policy, f"checkpoint_{self.iteration}", upload_to_wandb=False))
            self.last_valid = checkpoint
            if resume and resume.get("fingerprint") == self.fingerprint and resume.get("decisions"):
                self.decisions = ValidationDecisions(self.options, resume["decisions"]["baseline"])
                self.decisions.load_state_dict(resume["decisions"])
                if self.decisions.best_report is not None:
                    source = (Path(self.env._training_control_checkpoint_path) if resume["role"] == "best"
                              else Path(resume["best_checkpoint"]))
                    if not source.is_file() and resume.get("best_checkpoint_name"):
                        source = Path(self.env._training_control_checkpoint_path).resolve().parent / resume["best_checkpoint_name"]
                    if not source.is_file():
                        raise FileNotFoundError(f"Resume requires its saved best checkpoint: {source}")
                    expected_hash = resume.get("best_checkpoint_sha256")
                    if resume["role"] != "best" and expected_hash and hashlib.sha256(source.read_bytes()).hexdigest() != expected_hash:
                        raise ValueError("Saved best checkpoint content does not match resume metadata")
                    best_state = torch.load(source, map_location="cpu", weights_only=False).get("training_control", {})
                    if best_state.get("iteration") != self.decisions.best_iteration:
                        raise ValueError("Saved best iteration does not match resume history (possibly an overwritten legacy best file)")
                    destination = checkpoint.parent / f"checkpoint_best_{self.decisions.best_iteration}.pt"
                    shutil.copy2(source, destination)
                    replace_link(self.best_checkpoint, destination)
                report = self._evaluate(checkpoint, "resume")
            else:
                report = self._evaluate(checkpoint, "baseline")
                self.decisions = ValidationDecisions(self.options, report)
            resumed = bool(resume and resume.get("fingerprint") == self.fingerprint and resume.get("decisions"))
            counters = {key: getattr(self.decisions, key) for key in
                        ("stagnant_evals", "target_evals", "bad_evals", "anchor_score")}
            decision = self.decisions.update(report, self.iteration, eligible=False)
            if resumed:
                # The initial resume check is not another optimizer/evaluation interval.
                for key, value in counters.items():
                    setattr(self.decisions, key, value)
                decision.update(stagnant_evals=self.decisions.stagnant_evals,
                                target_evals=self.decisions.target_evals)
            self._eligible()  # Observe the actual random curriculum without starting patience.
            if decision["improved"]:
                best = Path(save(policy, f"checkpoint_best_{self.iteration}", upload_to_wandb=False, update_latest=False))
                replace_link(self.best_checkpoint, best)
            self.last_valid = Path(save(policy, f"checkpoint_{self.iteration}", upload_to_wandb=False, update_latest=False))
            self.last_valid_iteration = self.iteration
            self._record(report, decision)
            return {"reason": None, "metrics": {}}
        return self._communicate(work)

    def after_update(self, policy, info, iteration: int, save, *, last_update=False) -> dict:
        self.iteration = iteration
        bad = self._bad_on_any_rank(not finite_policy(policy, info))
        if bad:
            self.stop_reason = "nonfinite"
            self.error = "Core loss, parameter, gradient, or optimizer state contains NaN/Inf"
            return {"early_stop/nonfinite": 1.0}
        seconds = self.options.get("max_train_seconds", 0)
        if seconds and self._bad_on_any_rank(time.monotonic() - self.started_at >= seconds):
            # Finish normally and publish the previously evaluated best. Do not
            # start another evaluation after the wall-time budget is exhausted.
            self.stop_reason = "time_budget"
            return {"early_stop/time_budget": 1.0}
        if self.main:
            self._eligible()  # Track stabilization on every update, not just eval intervals.
        if iteration % self.options["eval_every_iters"] and not last_update:
            return {}
        def work():
            start = time.perf_counter()
            candidate = Path(save(policy, f"checkpoint_{iteration}", upload_to_wandb=False, update_latest=False))
            self.last_valid = candidate
            report = self._evaluate(candidate, f"iteration_{iteration}")
            decision = self.decisions.update(report, iteration, self._eligible())
            if decision["improved"]:
                best = Path(save(policy, f"checkpoint_best_{iteration}", upload_to_wandb=False, update_latest=False))
                replace_link(self.best_checkpoint, best)
            # Refresh the evaluated snapshot with its own decisions/counters and
            # immutable best-file path, rather than the previous interval's state.
            self.last_valid = Path(save(policy, f"checkpoint_{iteration}", upload_to_wandb=False, update_latest=False))
            self.last_valid_iteration = iteration
            self._record(report, decision)
            return {"reason": decision["reason"], "metrics": {
                "selection/score": decision["score"], "selection/best_score": self.decisions.best_score,
                "selection/valid": float(decision["valid"]),
                "selection/endpoint_ok": float(decision["endpoint_ok"]),
                "selection/meaningful_improvement": float(decision["meaningful_improvement"]),
                "selection/score_regressed": float(decision["score_regressed"]),
                "selection/eval_seconds": time.perf_counter() - start,
                "early_stop/eligible": float(decision["eligible"]),
                "early_stop/abnormal_regressed": float(decision["abnormal_regressed"]),
                "early_stop/stagnant_evals": decision["stagnant_evals"],
                "early_stop/target_met": float(decision["target_met"])}}
        return self._communicate(work)

    def finalize(self, policy, save) -> str:
        if not self.main:
            return ""
        reason = self.stop_reason or "budget_exhausted"
        self.stop_reason = reason
        self.directory.mkdir(exist_ok=True)
        if reason not in ("nonfinite", "training_error"):
            self.last_valid = Path(save(policy, f"checkpoint_{self.iteration}"))
            self.last_valid_iteration = self.iteration
        if self.last_valid is None:
            raise FloatingPointError("No finite checkpoint exists for this run")
        last = self.stage_dir / "checkpoint_last.pt"
        replace_link(last, self.last_valid)
        selected = self.best_checkpoint if self.options["select_best"] and self.best_checkpoint.is_file() else last
        replace_link(self.stage_dir / "checkpoint_latest.pt", selected)
        replace_link(self.last_valid.parent / "checkpoint_latest.pt", selected)
        status_path = self.directory / "status.json"
        status = json.loads(status_path.read_text()) if status_path.exists() else {}
        status.update(reason=reason, actual_iteration=self.iteration, error=self.error,
                      max_train_seconds=self.options.get("max_train_seconds", 0),
                      elapsed_train_seconds=(time.monotonic() - self.started_at
                                             if hasattr(self, "started_at") else None),
                      early_stop=self.options["early_stop"], select_best=self.options["select_best"],
                      start_iteration=getattr(self, "start_iteration", 0),
                      actual_updates=self.iteration - getattr(self, "start_iteration", 0),
                      configured_budget=getattr(self, "budget", None),
                      last_iteration=getattr(self, "last_valid_iteration", None),
                      selected_checkpoint=str(selected.resolve()),
                      selected_kind="best" if selected == self.best_checkpoint else "last",
                      last_checkpoint=str(last.resolve()))
        status_path.write_text(json.dumps(status, indent=2, allow_nan=False) + "\n")
        if self.error:
            logging.error("Training control stopped: %s; %s", reason, self.error)
        return str(selected)
