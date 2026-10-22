"""Opt-in validation decisions and complete local motion panels.

No simulator is created here. Scores are dimensionless, smaller is better.
Completion/safety and endpoint guards are checked for EVERY motion, not just
the panel mean. This module is imported by training only when explicitly enabled.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
import hashlib
import json
import math
from pathlib import Path

import numpy as np


ERROR_KEYS = ("body_pos_mean_m", "joint_pos_mae_rad", "body_ori_mean_rad", "root_pos_mean_m")
ENDPOINT_KEYS = ("hand_pos_mean_m", "hand_ori_mean_rad", "head_ori_mean_rad")
CURRICULUM_KEYS = ("position_scale", "_curriculum_last_check_iter",
                   "_curriculum_consecutive_successes", "_curriculum_window")


def enabled(cfg) -> bool:
    options = cfg.get("training_control", {})
    return bool(options.get("early_stop", False) or options.get("select_best", False))


@dataclass(frozen=True)
class MotionCase:
    name: str
    dataset: str
    filename: str
    frames: int
    sha256: str


def motion_panel(motion_cfgs, step_dt: float) -> list[MotionCase]:
    """Expand all positively weighted datasets and selectors, with no ACT lookup."""
    from any4hdmi.dataset.loading import (
        resolve_input_paths, resolve_any4hdmi_dataset_context,
        resolve_motion_filenames, resolve_dataset_context,
    )

    base_dir = Path(__file__).resolve().parents[3]
    cases = {}
    for entry in motion_cfgs.values():
        if float(entry.get("weight", 1.0)) <= 0:
            continue
        paths = entry["path"]
        raw_paths = [paths] if isinstance(paths, str) else list(paths)
        if any(str(path).startswith("hf://") for path in raw_paths):
            raise ValueError("Training control requires local dataset paths")
        # Use the training loader's selectors, including relative list files,
        # subdirectories, and explicit NPZ paths. Never broaden the training set.
        inputs = resolve_input_paths(base_dir, raw_paths)
        dataset, manifest = resolve_any4hdmi_dataset_context(inputs)
        names_root = dataset if entry.get("filenames_path") else base_dir
        filenames = resolve_motion_filenames(names_root, filenames=entry.get("filenames"),
                                              filenames_path=entry.get("filenames_path"))
        context = resolve_dataset_context(inputs, motion_filenames=filenames)
        motion_dir = dataset / manifest.get("motions_subdir", "motions")
        for path in context.motion_paths:
            with np.load(path, allow_pickle=False) as motion:
                key = "qpos" if "qpos" in motion else "joint_pos"
                frames = len(motion[key])
                fps = float(np.asarray(motion.get("fps", 1.0 / manifest["timestep"])).reshape(-1)[0])
                if frames < 2 or not np.isclose(fps * step_dt, 1.0):
                    raise ValueError(f"Motion must have >=2 frames at the policy rate: {path}")
                if not np.isfinite(motion[key]).all():
                    raise ValueError(f"Non-finite motion: {path}")
            relative = path.relative_to(motion_dir).as_posix()
            name = f"{dataset.name}/{relative}"
            cases[str(path.resolve())] = MotionCase(name, str(dataset), relative,
                                                   frames, hashlib.sha256(path.read_bytes()).hexdigest())
    result = sorted(cases.values(), key=lambda case: (case.name, case.dataset))
    if not result:
        raise ValueError("Training control requires at least one configured training motion")
    if len({case.name for case in result}) != len(result):
        raise ValueError("Motion panel contains duplicate dataset/filename IDs; use distinct dataset names")
    return result


def last_reward_change(task) -> int:
    last = 0
    for schedule in task.get("reward_weight_schedule", []):
        group = task["reward"][schedule["group"]]
        term = group[schedule["term"]]
        if not group.get("_enabled_", True) or not term.get("enabled", True):
            continue
        points = sorted(schedule["points"], key=lambda point: point[0])
        for before, after in zip(points, points[1:]):
            if float(before[1]) != float(after[1]):
                last = max(last, int(after[0]))
    return last


def uses_random_upper(command) -> bool:
    probability = command.get("upper_motion_probability")
    if probability is not None:
        return float(probability) <= 0.998
    return not command.get("use_motion_upper_body", False)


def validate_options(options) -> None:
    seconds = options.get("max_train_seconds", 0)
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or seconds < 0:
        raise ValueError("max_train_seconds must be finite and nonnegative (0 disables it)")
    for key in ("early_stop", "select_best"):
        if not isinstance(options[key], bool):
            raise ValueError(f"training_control.{key} must be true or false")
    for key in ("stop_on_target", "stop_on_score_regression"):
        if not isinstance(options.get(key, True), bool):
            raise ValueError(f"training_control.{key} must be true or false")
    for key in ("eval_every_iters", "eval_num_envs", "eval_timeout_s", "patience_evals",
                "target_consecutive_evals", "eval_min_free_gpu_mb"):
        if isinstance(options[key], bool) or int(options[key]) != options[key] or options[key] <= 0:
            raise ValueError(f"training_control.{key} must be a positive integer")
    interval = options.get("eval_checkpoint_interval", options["eval_every_iters"])
    workers = options.get("eval_seed_workers", 1)
    for key, value in (("eval_checkpoint_interval", interval), ("eval_seed_workers", workers),
                       ("eval_worker_gpu_mb", options.get("eval_worker_gpu_mb", 1024))):
        if (isinstance(value, bool) or not isinstance(value, (int, float)) or
                not math.isfinite(value) or value <= 0 or int(value) != value):
            raise ValueError(f"training_control.{key} must be a positive integer")
    reserve = options.get("eval_gpu_reserve_mb", 512)
    if (isinstance(reserve, bool) or not isinstance(reserve, (int, float)) or
            not math.isfinite(reserve) or reserve < 0 or int(reserve) != reserve):
        raise ValueError("training_control.eval_gpu_reserve_mb must be a nonnegative integer")
    if options["eval_every_iters"] % interval:
        raise ValueError("eval_every_iters must be a multiple of eval_checkpoint_interval")
    for key in ("min_iters", "reward_settle_iters", "random_curriculum_settle_iters"):
        if isinstance(options[key], bool) or int(options[key]) != options[key] or options[key] < 0:
            raise ValueError(f"training_control.{key} must be a nonnegative integer")
    ready = options["distribution_ready_iter"]
    if ready is not None and (isinstance(ready, bool) or int(ready) != ready or ready < 0):
        raise ValueError("distribution_ready_iter must be null or a nonnegative integer")
    seeds = options["eval_seeds"]
    if not seeds or len(set(seeds)) != len(seeds) or any(isinstance(seed, bool) or int(seed) != seed or seed < 0 for seed in seeds):
        raise ValueError("eval_seeds must be distinct nonnegative integers")
    if not 0 <= options["min_rel_improvement"] < 1:
        raise ValueError("min_rel_improvement must lie in [0,1)")
    for key in ("completion_rate_min", "abnormal_termination_rate_max"):
        if not 0 <= options[key] <= 1:
            raise ValueError(f"{key} must lie in [0,1]")
    if (not math.isfinite(options["endpoint_regression_max"]) or
            not math.isfinite(options["normalization_floor"]) or
            options["endpoint_regression_max"] < 0 or options["normalization_floor"] <= 0):
        raise ValueError("Invalid endpoint regression or normalization floor")
    weights = options["score_weights"]
    if (set(weights) != set(ERROR_KEYS) or
            any(not math.isfinite(v) or v < 0 for v in weights.values()) or
            not math.isfinite(sum(weights.values())) or sum(weights.values()) <= 0):
        raise ValueError("score_weights must give nonnegative finite weights for all four physical errors")
    for thresholds in (options["thresholds"], *options.get("motion_thresholds", {}).values()):
        if any(key not in ERROR_KEYS or not math.isfinite(value) or value <= 0
               for key, value in thresholds.items()):
            raise ValueError("Physical thresholds must be positive finite values in the documented units")
    if set(options["thresholds"]) != set(ERROR_KEYS):
        raise ValueError("All four default physical thresholds are required")
    emergency = options["emergency"]
    if (not 0 <= emergency["abnormal_termination_rate"] <= 1 or
            not math.isfinite(emergency["relative_score_regression"]) or
            emergency["relative_score_regression"] < 0 or
            isinstance(emergency["consecutive_evals"], bool) or
            int(emergency["consecutive_evals"]) != emergency["consecutive_evals"] or
            emergency["consecutive_evals"] < 1):
        raise ValueError("Invalid emergency thresholds")


class ValidationDecisions:
    def __init__(self, options: dict, baseline: dict):
        validate_options(options)
        unknown = set(options.get("motion_thresholds", {})) - set(baseline["clips"])
        if unknown:
            raise ValueError(f"motion_thresholds contains unknown motion IDs: {sorted(unknown)}")
        self.options = options
        self.baseline = baseline
        self.best_report = None
        self.best_score = None
        self.anchor_score = None
        self.best_iteration = None
        self.stagnant_evals = 0
        self.target_evals = 0
        self.bad_evals = 0
        self.random_ready_since = None
        self.scores(baseline)  # Reject missing/invalid evidence before using normalization.

    def scores(self, report) -> dict[str, float]:
        if set(report["clips"]) != set(self.baseline["clips"]):
            raise ValueError("Validation must cover exactly the fixed training motion panel")
        weights = self.options["score_weights"]
        floor = self.options["normalization_floor"]
        scores = {}
        for name, row in report["clips"].items():
            reference = self.baseline["clips"][name]
            values = [row[key] for key in (*ERROR_KEYS, *ENDPOINT_KEYS,
                                         "completion_rate", "abnormal_termination_rate", "progress")]
            if any(not math.isfinite(value) or value < 0 for value in values):
                raise FloatingPointError(f"Invalid physical metrics for {name}")
            if any(row[key] > 1 for key in ("completion_rate", "abnormal_termination_rate", "progress")):
                raise ValueError(f"Invalid rate/progress for {name}")
            scores[name] = sum(weights[key] * row[key] / max(reference[key], floor)
                               for key in ERROR_KEYS) / sum(weights.values())
        return scores

    def update(self, report: dict, iteration: int, eligible: bool) -> dict:
        scores = self.scores(report)
        score = sum(scores.values()) / len(scores)
        options = self.options
        valid, target_met, endpoint_ok = True, True, True
        reference = self.best_report or self.baseline
        for name, row in report["clips"].items():
            safe = (row["completion_rate"] >= options["completion_rate_min"] and
                    row["abnormal_termination_rate"] <= options["abnormal_termination_rate_max"])
            valid &= safe
            thresholds = dict(options["thresholds"])
            thresholds.update(options.get("motion_thresholds", {}).get(name, {}))
            target_met &= safe and all(row[key] <= limit for key, limit in thresholds.items())
            endpoint_ok &= all(row[key] <= max(reference["clips"][name][key], options["normalization_floor"]) *
                               (1 + options["endpoint_regression_max"]) for key in ENDPOINT_KEYS)
        safe_panel = valid
        valid &= endpoint_ok
        target_met &= endpoint_ok
        emergency = options["emergency"]
        abnormal_regressed = any(row["abnormal_termination_rate"] > emergency["abnormal_termination_rate"]
                                 for row in report["clips"].values())
        score_regressed = False
        if self.best_report is not None:
            best_scores = self.scores(self.best_report)
            score_regressed = any(scores[name] > max(best_scores[name], options["normalization_floor"]) *
                                  (1 + emergency["relative_score_regression"]) for name in scores)
        bad = abnormal_regressed or score_regressed
        # Do not replace the safety reference with a candidate that hides a
        # severely regressed clip behind improvements on the other motions.
        valid &= not bad
        target_met &= not bad
        improved = valid and (self.best_score is None or score < self.best_score)
        # Plateau tracks its own historical progress, independently of whether
        # selection rejects endpoint or per-motion score tradeoffs. Incomplete
        # or unsafe episodes must still never count as tracking progress.
        meaningful = safe_panel and (
            self.anchor_score is None or score < self.anchor_score *
            (1 - options["min_rel_improvement"]))
        if improved:
            self.best_score, self.best_report, self.best_iteration = score, report, iteration
        if meaningful:
            self.anchor_score = score
        if not eligible:
            self.stagnant_evals = self.target_evals = 0
        else:
            self.stagnant_evals = 0 if meaningful else self.stagnant_evals + 1
            self.target_evals = self.target_evals + 1 if target_met else 0
        # Keep candidate guards even when score drawdowns are allowed to recover.
        # Abnormal terminations remain independent of maturity and this switch.
        stop_bad = abnormal_regressed or (options.get("stop_on_score_regression", True) and score_regressed)
        self.bad_evals = self.bad_evals + 1 if stop_bad else 0
        reason = None
        if options["early_stop"]:
            if self.bad_evals >= emergency["consecutive_evals"]:
                reason = "validation_regression"
            elif (options.get("stop_on_target", True) and eligible and
                  self.target_evals >= options["target_consecutive_evals"] and
                  self.stagnant_evals >= options["target_consecutive_evals"]):
                reason = "target_met"
            elif eligible and self.stagnant_evals >= options["patience_evals"]:
                reason = "plateau"
        return {"iteration": iteration, "score": score, "motion_scores": scores,
                "valid": bool(valid), "target_met": bool(target_met), "eligible": eligible,
                "endpoint_ok": bool(endpoint_ok), "meaningful_improvement": bool(meaningful),
                "score_regressed": bool(score_regressed), "abnormal_regressed": bool(abnormal_regressed),
                "improved": bool(improved), "reason": reason,
                "stagnant_evals": self.stagnant_evals, "target_evals": self.target_evals}

    def state_dict(self):
        return {key: getattr(self, key) for key in (
            "baseline", "best_report", "best_score", "anchor_score", "best_iteration",
            "stagnant_evals", "target_evals", "bad_evals", "random_ready_since")}

    def load_state_dict(self, state):
        for key in self.state_dict():
            setattr(self, key, state[key])


def panel_fingerprint(cfg: dict, cases: list[MotionCase]) -> str:
    task = dict(cfg["task"])
    task.pop("num_envs", None)
    project = Path(__file__).resolve().parents[1]
    sources = [Path(__file__), project / "mimic_lite_learning/selection_metrics.py",
               project / "scripts/eval_training_control.py", project / "scripts/eval_training_control_parallel.py",
               project / "mimic_lite_learning/ppo.py"]
    sources += sorted((project / "mimic_lite/assets").rglob("*.py"))
    sources += sorted((project / "mimic_lite/assets").rglob("*.xml"))
    for case in cases:
        manifest_path = Path(case.dataset) / "manifest.json"
        if manifest_path.is_file():
            sources.append(manifest_path)
            manifest = json.loads(manifest_path.read_text())
            if "mjcf" in manifest:
                sources.append((manifest_path.parent / manifest["mjcf"]).resolve())
    source_hashes = {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                     for path in sources if path.is_file()}
    payload = {"task": task, "algo": cfg["algo"], "options": cfg["training_control"],
               "source_hashes": source_hashes,
               "cases": [asdict(case) for case in cases]}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
