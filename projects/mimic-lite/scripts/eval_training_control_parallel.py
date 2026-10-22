#!/usr/bin/env python3
"""Blocking CPU collector for independent seed evaluators; never creates CUDA state."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from omegaconf import OmegaConf

# Import the lightweight module directly; the learning package imports CUDA policies.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mimic_lite_learning"))
from training_control import ERROR_KEYS, ENDPOINT_KEYS


def write_report(path: Path, report: dict) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def merge_seed_reports(checkpoint: Path, digest: str, panel: list, seeds: list, reports: dict) -> dict:
    """Preserve serial aggregation: mean errors, worst completion/termination rates."""
    if set(reports) != set(seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("Evaluation requires exactly one report per configured seed")
    names = {case["name"] for case in panel}
    if len(names) != len(panel) or not names:
        raise ValueError("Evaluation panel must contain distinct motions")
    checkpoint = checkpoint.resolve()
    for report in reports.values():
        if report.get("error"):
            error = FloatingPointError if report.get("error_kind") == "nonfinite" else RuntimeError
            raise error(report["error"])
        if (Path(report["checkpoint"]).resolve() != checkpoint or
                report.get("checkpoint_sha256") != digest or set(report["clips"]) != names):
            raise ValueError("Seed report checkpoint/hash or motion coverage does not match")
    result = {"checkpoint": str(checkpoint), "checkpoint_sha256": digest, "clips": {}}
    keys = (*ERROR_KEYS, *ENDPOINT_KEYS, "progress", "first_episode_steps_mean")
    rates = ("completion_rate", "abnormal_termination_rate", "progress")
    for case in panel:
        samples = []
        for seed in seeds:
            row = reports[seed]["clips"][case["name"]]
            if row.get("sha256") != case["sha256"] or row.get("frames") != case["frames"]:
                raise ValueError("Seed report motion identity does not match")
            if len(row["seeds"]) != 1 or row["seeds"][0]["seed"] != seed:
                raise ValueError("Seed report contains missing, duplicate, or incorrect seeds")
            sample = row["seeds"][0]
            for key in (*keys, *rates):
                value = sample[key]
                if not math.isfinite(value) or value < 0:
                    raise FloatingPointError(f"Invalid physical metric: {key}")
                if key in rates and value > 1:
                    raise ValueError(f"Invalid rate: {key}")
            samples.append(sample)
        row = {key: sum(sample[key] for sample in samples) / len(samples) for key in keys}
        row.update(completion_rate=min(sample["completion_rate"] for sample in samples),
                   abnormal_termination_rate=max(sample["abnormal_termination_rate"] for sample in samples),
                   seeds=samples, frames=case["frames"], sha256=case["sha256"])
        result["clips"][case["name"]] = row
    return result


def run_workers(config: Path, panel: Path, checkpoint: Path, output: Path,
                seeds: list, workers: int, timeout: float, *, worker_script=None) -> dict:
    """Run a bounded group and reap every child before returning or raising."""
    if workers < 1 or not seeds or len(set(seeds)) != len(seeds) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("Positive worker count/timeout and distinct seeds are required")
    worker_script = worker_script or Path(__file__).with_name("eval_training_control.py")
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    cases = json.loads(panel.read_text())
    pending, active, reports = list(seeds), {}, {}
    deadline = time.monotonic() + timeout
    environment = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                       HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", MIMIC_LITE_LOCAL_ASSETS_ONLY="1")
    try:
        while pending or active:
            if time.monotonic() >= deadline:
                raise TimeoutError("Parallel seed evaluation timed out")
            while pending and len(active) < workers:
                seed = pending.pop(0)
                path = output.parent / f"seed_{seed}.json"
                log = path.with_suffix(".log").open("w")
                try:
                    command = [sys.executable, str(worker_script), "--config", str(config),
                               "--panel", str(panel), "--checkpoint", str(checkpoint),
                               "--seed", str(seed), "--output", str(path)]
                    process = subprocess.Popen(command, env=environment, stdout=log, stderr=subprocess.STDOUT)
                except BaseException:
                    log.close()
                    raise
                active[seed] = (process, log, path)
            for seed, (process, log, path) in list(active.items()):
                code = process.poll()
                if code is None:
                    continue
                log.close()
                del active[seed]
                report = json.loads(path.read_text()) if path.is_file() else {}
                if code or report.get("error"):
                    error = FloatingPointError if report.get("error_kind") == "nonfinite" else RuntimeError
                    raise error(f"Seed {seed} evaluation failed ({code}): {report.get('error', path.with_suffix('.log'))}")
                reports[seed] = report
            if active:
                time.sleep(0.05)
        if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != digest:
            raise ValueError("Evaluation checkpoint changed while workers were running")
        return merge_seed_reports(checkpoint, digest, cases, seeds, reports)
    finally:
        for process, _, _ in active.values():
            if process.poll() is None:
                process.terminate()
        for process, log, _ in active.values():
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            finally:
                log.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "panel", "checkpoint", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--workers", type=int, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result = {"checkpoint": str(args.checkpoint.resolve()), "clips": {}}
    try:
        source = OmegaConf.load(args.config)
        seeds = list(source.training_control.eval_seeds)
        if args.workers < 1 or not seeds or len(set(seeds)) != len(seeds):
            raise ValueError("Positive worker count and distinct seeds are required")
        result = run_workers(args.config, args.panel, args.checkpoint, args.output, seeds,
                             min(args.workers, len(seeds)), source.training_control.eval_timeout_s)
    except Exception as error:
        result.update(error=str(error), error_kind="nonfinite" if isinstance(error, FloatingPointError)
                      else "evaluation_error")
        raise
    finally:
        write_report(args.output, result)


if __name__ == "__main__":
    main()
