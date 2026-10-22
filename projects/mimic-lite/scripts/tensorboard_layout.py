"""Canonical per-experiment TensorBoard storage and emotion-batch run links.

The CLI migrates legacy batch/tensorboard/group/motion directories into each
experiment's train/tensorboard, keeping relative links at the old locations.
It never edits frozen configs, checkpoints, event contents, or smoke logs.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import fcntl
import hashlib
import json
import os
from pathlib import Path


def batch_tensorboard_link(exp):
    exp = Path(exp)
    return exp.parents[1] / "tensorboard" / exp.parent.name / exp.name


def ensure_batch_tensorboard_link(exp):
    exp = Path(exp)
    target = exp / "train/tensorboard"
    link = batch_tensorboard_link(exp)
    if link.is_symlink() and link.resolve() == target.resolve():
        return target
    if link.exists() or link.is_symlink():
        raise FileExistsError(f"Existing TensorBoard run: {link}; migrate it before training")
    link.parent.mkdir(parents=True, exist_ok=True)
    # Do not create train/ before the trainer starts: its existence indicates
    # an interrupted training run to the batch dispatcher.
    link.symlink_to(os.path.relpath(target, link.parent), target_is_directory=True)
    return target


def migration_plan(root):
    moves = []
    for plan_path in sorted(Path(root).rglob("batch_plan.json")):
        batch = plan_path.parent
        plan = json.loads(plan_path.read_text())
        for row in plan.get("motions", []):
            key = Path(row["key"])
            if key.is_absolute() or len(key.parts) != 2 or ".." in key.parts:
                raise ValueError(f"Invalid motion key: {row['key']}")
            exp = batch / key
            source, target = batch_tensorboard_link(exp), exp / "train/tensorboard"
            if source.is_symlink():
                if source.resolve() != target.resolve():
                    raise ValueError(f"Unexpected TensorBoard link: {source}")
                continue
            if not source.exists():
                continue
            if not source.is_dir() or not (exp / "train").is_dir():
                raise ValueError(f"Missing training directory for {source}")
            if target.exists() or target.is_symlink():
                raise FileExistsError(f"Both TensorBoard locations exist; refusing to overwrite: {target}")
            moves.append((batch, exp, source, target))
    return moves


def directory_identity(directory):
    result = {}
    for path in sorted(directory.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"Unexpected link inside event directory: {path}")
        if path.is_file():
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            result[str(path.relative_to(directory))] = {"size": path.stat().st_size, "sha256": digest}
    return result


def migrate(root, report):
    # Check every destination before modifying any run; locks cover both batch
    # training and direct/batch validation while event directories move.
    with ExitStack() as stack:
        moves = migration_plan(root)
        locks = sorted({batch / ".batch.lock" for batch, *_ in moves} |
                       {exp / name for _, exp, *_ in moves for name in (".validate.lock", ".validate_all.lock")})
        for path in locks:
            stream = stack.enter_context(path.open("a"))
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        moves = migration_plan(root)
        records = [{"source": str(source), "target": str(target), "files": directory_identity(source)}
                   for _, _, source, target in moves]
        report = Path(report)
        report.parent.mkdir(parents=True, exist_ok=True)
        with report.open("x") as stream:
            json.dump({"status": "planned", "moves": records}, stream, indent=2)
        for (_, exp, source, target), record in zip(moves, records, strict=True):
            source.rename(target)
            ensure_batch_tensorboard_link(exp)
            if directory_identity(target) != record["files"]:
                raise RuntimeError(f"TensorBoard contents changed during migration: {target}")
            print(f"MOVED {source} -> {target}")
        report.write_text(json.dumps({"status": "complete", "moves": records}, indent=2) + "\n")
        return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiments-dir", type=Path, required=True)
    parser.add_argument("--apply", action="store_true", help="Move directories; default only previews")
    parser.add_argument("--report", type=Path, help="New JSON audit report, required with --apply")
    args = parser.parse_args()
    root = args.experiments_dir.expanduser().resolve(strict=True)
    if args.apply:
        if args.report is None:
            parser.error("--apply requires --report")
        records = migrate(root, args.report)
        print(f"MIGRATED {len(records)} runs; report: {args.report}")
    else:
        moves = migration_plan(root)
        for _, _, source, target in moves:
            print(f"MOVE {source} -> {target} (keep relative link at source)")
        print(f"DRY_RUN {len(moves)} runs; no files changed")


if __name__ == "__main__":
    main()
