"""Model provenance shared by batch training, validation, and CPU reports.

No simulator or torch imports. Existing results without a matching manifest
are unverified, never silently treated as validation of the current model.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import os
import re
import shutil

import yaml

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[2]


def read_json(path):
    return json.loads(Path(path).read_text())


def read_yaml(path):
    result = yaml.safe_load(Path(path).read_text())
    if not isinstance(result, dict):
        raise ValueError(f"Not a configuration mapping: {path}")
    return result


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
    temporary.replace(path)


def file_identity(path):
    path = Path(path).expanduser().resolve(strict=True)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return {"path": str(path), "sha256": digest.hexdigest(), "size": path.stat().st_size}


def training_outcome(exp, tuned_pt=None):
    exp = Path(exp)
    models = {}
    for kind in ("latest", "best", "last"):
        path = exp / "train" / f"checkpoint_{kind}.pt"
        if path.is_file():
            models[kind] = file_identity(path)
    selected = file_identity(tuned_pt or exp / "train/checkpoint_latest.pt")
    status_path = exp / "train/training_control/status.json"
    status = read_json(status_path) if status_path.is_file() else {}
    cfg_path = exp / "train/cfg.yaml"
    cfg = read_yaml(cfg_path) if cfg_path.is_file() else {}
    control = cfg.get("training_control", {})
    if cfg and not (control.get("early_stop") or control.get("select_best")):
        status = {}  # A stale control folder is not evidence of an enabled run.
    observed = []
    metrics = exp / "train/metrics.jsonl"
    if not status and metrics.is_file():
        for line in metrics.open():
            try:
                row = json.loads(line)
                observed.append(int(row["iteration"]))
            except (ValueError, KeyError, TypeError):
                continue
    kind = next((key for key in ("best", "last") if models.get(key) == selected), "latest")
    if models.get("latest") != selected and kind == "latest":
        kind = "override"
    selected_iteration = status.get("best_iteration") if kind == "best" else status.get("last_iteration") if kind == "last" else None
    if selected_iteration is None:
        name = re.fullmatch(r"checkpoint_(?:best_)?(\d+)\.pt", Path(selected["path"]).name)
        if name:
            selected_iteration = int(name[1])
    previous = {}
    if not status and not observed:
        try:
            marker = read_json(exp / ".batch_train_success")
            if marker["outcome"]["selected"] == selected:
                previous = marker["outcome"]
        except (OSError, KeyError, ValueError, TypeError):
            pass
    return {"configured_budget": status.get("configured_budget", cfg.get("total_iters")),
            "actual_iteration": status.get("actual_iteration", max(observed) + 1 if observed else previous.get("actual_iteration")),
            "actual_updates": status.get("actual_updates", len(set(observed)) if observed else previous.get("actual_updates")),
            "reason": status.get("reason", "legacy_budget_completed"),
            "best_iteration": status.get("best_iteration"),
            "selected_kind": kind, "selected_iteration": selected_iteration, "selected": selected, "models": models,
            "control_status": status}


def validation_inputs(exp, *, tuned_pt=None, base_pt=None, seed=42, plots=True,
                      plot_window=11, plot_pdf=False):
    exp = Path(exp)
    prep = read_json(exp / "configs/preparation.json")
    cfg = read_yaml(exp / "configs/finetune.yaml")
    files = {"base_checkpoint": file_identity(base_pt or cfg["checkpoint_path"]),
             "tuned_checkpoint": file_identity(tuned_pt or exp / "train/checkpoint_latest.pt"),
             "motion": file_identity(prep["motion"])}
    for name in ("preparation.json", "finetune.yaml", "evaluation.yaml"):
        files[name] = {key: value for key, value in file_identity(exp / "configs" / name).items() if key != "path"}
    # Include the actual exporter, adapter, simulator, and robot implementations.
    code_paths = [SCRIPT_DIR / name for name in (
        "validate_pretrained_finetune.sh", "eval.py", "play.py", "experiment_state.py")]
    code_paths += list((SCRIPT_DIR / "deploy").glob("*.py"))
    code_paths += list((SCRIPT_DIR / "deploy").glob("*.sh"))
    code_paths += [REPO_ROOT / "active_adaptation/helpers.py"]
    code_paths += list((SCRIPT_DIR.parent / "mimic_lite/assets").rglob("*.py"))
    code_paths += list((SCRIPT_DIR.parent / "mimic_lite/assets").rglob("*.xml"))
    for path in sorted(set(code_paths)):
        if path.is_file():
            files[str(path.relative_to(REPO_ROOT))] = file_identity(path)
    if plots:
        for path in (exp / "train/cfg.yaml", exp / "train/training_control/status.json",
                     exp / "train/training_control/history.jsonl", SCRIPT_DIR / "plot_pretrained_finetune.py"):
            if path.is_file():
                files[str(path.resolve())] = file_identity(path)
        for path in sorted((exp / "train/tensorboard").rglob("events.out.tfevents*")):
            files[str(path.resolve())] = file_identity(path)
    return {"version": 1, "task": prep["task"], "seed": int(seed),
            "plots": bool(plots), "plot_window": int(plot_window), "plot_pdf": bool(plot_pdf),
            "files": files}


def validation_outputs(exp, plot_directory=None):
    exp = Path(exp)
    required = ["evaluation/base_summary.json", "evaluation/tuned_summary.json",
                "bundle/policy.onnx", "bundle/motion.onnx", "bundle/rl_config.yaml",
                "records/sim2sim.log"]
    for name in required:
        if not (exp / name).is_file() or (exp / name).stat().st_size == 0:
            raise ValueError(f"Required validation output missing: {exp / name}")
    for name in required[:2]:
        if not isinstance(read_json(exp / name), dict):
            raise ValueError(f"Invalid evaluation summary: {name}")
    log = (exp / "records/sim2sim.log").read_text()
    if not any(line.startswith("SIM2SIM_PASS") for line in log.splitlines()):
        raise ValueError("Missing SIM2SIM_PASS")
    for prefix in ("root_position_rmse_m=", "video="):
        if not any(line.startswith(prefix) for line in log.splitlines()):
            raise ValueError(f"Missing sim2sim evidence: {prefix}")
    videos = [path for path in (exp / "videos").glob("*_sim2sim_ghost.mp4") if path.stat().st_size]
    if not videos:
        raise ValueError("Missing sim2sim video")
    result = {name: file_identity(exp / name) for name in required} | {
        str(path.relative_to(exp)): file_identity(path) for path in videos}
    if plot_directory is not None:
        result["analysis_summary"] = file_identity(Path(plot_directory) / "analysis_summary.json")
    return result


def validation_matches(exp, source=None, **options):
    try:
        manifest = read_json(Path(exp) / "records/validation_manifest.json")
        return (manifest["status"] == "complete" and
                manifest["inputs"] == validation_inputs(source or exp, **options) and
                manifest["outputs"] == validation_outputs(exp, manifest.get("plot_directory")))
    except (OSError, KeyError, ValueError, TypeError):
        return False


def reset_validation_outputs(exp):
    """Remove only validation-owned outputs, preserving training and configs."""
    exp = Path(exp).resolve(strict=True)
    # These shared directories also contain training/user files. Never traverse
    # a symlink while deleting their individual validation outputs.
    for name in ("records", "videos", "onnx"):
        if (exp / name).is_symlink():
            raise ValueError(f"Cannot overwrite validation through a symlink: {exp / name}")
    names = [
        # Invalidate success/recovery evidence first, including on cleanup failure.
        "records/.validate_all_success", "records/.validate_all_recovery_path",
        "records/validation_manifest.json",
        "evaluation", "play_base", "play_tuned", "export", "bundle", "analysis",
        "onnx/policy.onnx", "onnx/policy.yaml", "onnx/reference_motion.onnx",
        "records/base_eval.log", "records/tuned_eval.log",
        "records/base_play.log", "records/tuned_play.log",
        "records/export.log", "records/sim2sim.log", "records/policy_source.txt",
        "videos/base_play.mp4", "videos/tuned_play.mp4", "videos/base_vs_tuned.mp4",
    ]
    paths = [exp / name for name in names]
    paths.extend(sorted((exp / "videos").glob("*_sim2sim_ghost.mp4")))
    for path in paths:
        if path.is_symlink() or not path.is_dir():
            path.unlink(missing_ok=True)
        else:
            shutil.rmtree(path)


def training_request(task, dataset_root, base_pt, seed, num_envs, total_iters, early_stop, select_best, control_config):
    action = re.fullmatch(r"tracking-act-(\d{4})(?:-[a-z]+)?-l0", task)
    if action is None:
        raise ValueError(f"Unsupported batch Task: {task}")
    dataset = Path(dataset_root) / f"ACT-{action[1]}"
    paths = [dataset / "manifest.json", *sorted(dataset.rglob("*.npz")),
             SCRIPT_DIR / "train_pretrained_finetune.sh", SCRIPT_DIR / "train.py",
             SCRIPT_DIR / "prepare_l0_motion_finetune.py", SCRIPT_DIR / "eval_training_control.py",
             SCRIPT_DIR / "experiment_state.py", REPO_ROOT / "active_adaptation/helpers.py",
             SCRIPT_DIR.parent / "cfg/train.yaml"]
    paths += sorted((SCRIPT_DIR.parent / "cfg/task").glob("*.yaml"))
    paths += sorted((SCRIPT_DIR.parent / "mimic_lite_learning").glob("training_control*.py"))
    paths += [SCRIPT_DIR.parent / "mimic_lite_learning/selection_metrics.py", SCRIPT_DIR.parent / "mimic_lite_learning/ppo.py"]
    paths += sorted((SCRIPT_DIR.parent / "mimic_lite/assets").rglob("*.py"))
    paths += sorted((SCRIPT_DIR.parent / "mimic_lite/assets").rglob("*.xml"))
    if control_config:
        paths.append(Path(control_config))
    return {"task": task, "seed": seed, "num_envs": num_envs, "total_iters": total_iters,
            "early_stop": early_stop, "select_best": select_best,
            "base_checkpoint": file_identity(base_pt),
            "inputs": [file_identity(path) for path in paths if path.is_file()]}


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("begin", "finish", "matches", "reset-validation", "outcome", "train-request", "train-marker", "train-matches", "relocate-links"))
    parser.add_argument("--exp", type=Path, required=True)
    parser.add_argument("--source", type=Path)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--tuned-pt", type=Path)
    selection.add_argument("--checkpoint", choices=("latest", "best", "last"))
    parser.add_argument("--base-pt", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--plot-window", type=int, default=11)
    parser.add_argument("--plot-pdf", action="store_true")
    parser.add_argument("--training-request", type=Path)
    parser.add_argument("--task")
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--num-envs", type=int, default=4096)
    parser.add_argument("--total-iters", type=int, default=1500)
    parser.add_argument("--early-stop", choices=("true", "false"), default="false")
    parser.add_argument("--select-best", choices=("true", "false"), default="false")
    parser.add_argument("--control-config", type=Path)
    args = parser.parse_args()
    if args.checkpoint is not None:
        source = args.source if args.action == "matches" and args.source else args.exp
        args.tuned_pt = source / "train" / f"checkpoint_{args.checkpoint}.pt"
    options = dict(tuned_pt=args.tuned_pt, base_pt=args.base_pt, seed=args.seed,
                   plots=not args.no_plots, plot_window=args.plot_window, plot_pdf=args.plot_pdf)
    manifest_path = args.exp / "records/validation_manifest.json"
    if args.action == "matches":
        return 0 if validation_matches(args.exp, args.source, **options) else 1
    if args.action == "reset-validation":
        reset_validation_outputs(args.exp)
    elif args.action == "relocate-links":
        for path in args.exp.rglob("*"):
            if path.is_symlink():
                target = Path(os.readlink(path))
                if target.is_absolute() and target.is_relative_to(args.source):
                    path.unlink()
                    path.symlink_to(args.exp / target.relative_to(args.source))
    elif args.action == "outcome":
        print(json.dumps(training_outcome(args.exp, args.tuned_pt)))
    elif args.action == "begin":
        atomic_json(manifest_path, {"status": "running", "inputs": validation_inputs(args.exp, **options),
                    "plot_directory": str(Path(os.environ.get("PLOT_OUTPUT") or args.exp / "analysis").resolve())
                                      if options["plots"] else None})
    elif args.action == "finish":
        manifest = read_json(manifest_path)
        if manifest["inputs"] != validation_inputs(args.exp, **options):
            raise ValueError("Validation inputs changed during the run; results cannot be reused")
        manifest.update(status="complete", outputs=validation_outputs(args.exp, manifest.get("plot_directory")),
                        training=training_outcome(args.exp, args.tuned_pt))
        atomic_json(manifest_path, manifest)
    elif args.action == "train-request":
        atomic_json(args.training_request, training_request(args.task, args.dataset_root, args.base_pt,
                    args.seed, args.num_envs, args.total_iters, args.early_stop == "true",
                    args.select_best == "true", args.control_config))
    elif args.action in ("train-marker", "train-matches"):
        marker = args.exp / ".batch_train_success"
        request = read_json(args.training_request)
        if args.action == "train-matches":
            try:
                saved = read_json(marker)
                return 0 if saved["request"] == request and saved["outcome"] == training_outcome(args.exp) else 1
            except (OSError, KeyError, ValueError, TypeError):
                return 1
        outcome = training_outcome(args.exp)
        if outcome["actual_updates"] is None and not request["early_stop"] and not request["select_best"]:
            outcome["actual_updates"] = request["total_iters"]
        atomic_json(marker, {"request": request, "outcome": outcome})
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(cli())
    except (OSError, KeyError, ValueError, TypeError, yaml.YAMLError) as error:
        print(f"Experiment provenance failed: {error}", file=__import__("sys").stderr)
        raise SystemExit(2)
