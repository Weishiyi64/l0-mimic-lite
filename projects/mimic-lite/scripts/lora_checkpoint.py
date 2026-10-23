#!/usr/bin/env python3
"""Inspect, extract, and merge Mimic-Lite single-motion LoRA checkpoints."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_checkpoint(path: Path) -> dict[str, Any]:
    state = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(state, dict) or not isinstance(state.get("policy"), dict):
        raise ValueError(f"Not a Mimic-Lite policy checkpoint: {path}")
    if not isinstance(state["policy"].get("actor"), dict):
        raise ValueError(f"Checkpoint has no policy.actor state: {path}")
    return state


def linear_weight_keys(actor: dict[str, Any]) -> list[str]:
    return sorted(
        key
        for key, value in actor.items()
        if key.endswith(".weight")
        and isinstance(value, torch.Tensor)
        and value.ndim == 2
    )


def cmd_analyze(args: argparse.Namespace) -> None:
    base_path = args.base.resolve()
    teacher_path = args.teacher.resolve()
    base = load_checkpoint(base_path)["policy"]["actor"]
    teacher = load_checkpoint(teacher_path)["policy"]["actor"]
    keys = linear_weight_keys(base)
    if keys != linear_weight_keys(teacher):
        raise ValueError("Base and teacher actor Linear layers do not match")
    if len(keys) != args.expected_layers:
        raise ValueError(f"Expected {args.expected_layers} Linear layers, found {len(keys)}")

    report: dict[str, Any] = {
        "base": str(base_path),
        "base_sha256": sha256(base_path),
        "teacher": str(teacher_path),
        "teacher_sha256": sha256(teacher_path),
        "layers": {},
    }
    for key in keys:
        delta = teacher[key].float() - base[key].float()
        max_rank = min(max(args.ranks), min(delta.shape))
        # Full 1024x1024 SVD is unnecessarily expensive for a screening report.
        # Randomized low-rank SVD estimates the leading subspace; total energy
        # remains exact, so the retained-energy estimate is conservative enough
        # for choosing between ranks 8/16/32 before training.
        _, singular_values, _ = torch.svd_lowrank(
            delta, q=max_rank, niter=4
        )
        total_energy = delta.square().sum()
        rows: dict[str, Any] = {}
        for rank in args.ranks:
            kept = singular_values[:rank].square().sum()
            retained = (kept / total_energy).item() if total_energy > 0 else 1.0
            rows[str(rank)] = {
                "energy_retained": retained,
                "relative_frobenius_error": max(0.0, 1.0 - retained) ** 0.5,
            }
        report["layers"][key] = {
            "shape": list(delta.shape),
            "delta_frobenius_norm": torch.linalg.vector_norm(delta).item(),
            "svd_method": "torch.svd_lowrank(q=max_rank,niter=4)",
            "ranks": rows,
        }
    text = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)


def lora_prefixes(actor: dict[str, Any]) -> list[str]:
    prefixes = sorted(key[: -len(".lora_A")] for key in actor if key.endswith(".lora_A"))
    for prefix in prefixes:
        for suffix in ("weight", "lora_A", "lora_B"):
            if f"{prefix}.{suffix}" not in actor:
                raise ValueError(f"Incomplete LoRA layer {prefix!r}: missing {suffix}")
    return prefixes


def cfg_lora_value(checkpoint: dict[str, Any], name: str, fallback: Any) -> Any:
    cfg = checkpoint.get("cfg")
    if cfg is None:
        return fallback
    algo = cfg.get("algo", {})
    return algo.get(name, fallback)


def set_cfg_value(checkpoint: dict[str, Any], name: str, value: Any) -> None:
    cfg = checkpoint.get("cfg")
    if cfg is None:
        return
    from omegaconf import open_dict

    with open_dict(cfg):
        with open_dict(cfg.algo):
            cfg.algo[name] = value


def cmd_prepare_run(args: argparse.Namespace) -> None:
    from omegaconf import OmegaConf, open_dict

    base_path = args.base.resolve()
    teacher_path = args.teacher.resolve()
    teacher = load_checkpoint(teacher_path)
    if not base_path.is_file():
        raise FileNotFoundError(base_path)
    cfg = OmegaConf.create(OmegaConf.to_container(teacher["cfg"], resolve=False))
    output = args.output.resolve()
    config_dir = output / "configs"
    config_path = config_dir / "finetune.yaml"
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty run directory: {output}")
    config_dir.mkdir(parents=True, exist_ok=True)
    with open_dict(cfg):
        cfg.checkpoint_path = str(base_path)
        cfg.checkpoint_load_mode = "transfer"
        cfg.strict_checkpoint_loading = True
        cfg.total_iters = args.total_iters
        cfg.checkpoint_interval = args.checkpoint_interval
        cfg.upload_interval = args.checkpoint_interval
        cfg.exp_name = args.name or teacher_path.parent.parent.parent.name
        cfg.hydra = {
            "job": {"chdir": True},
            "run": {"dir": str(output / "train")},
        }
        with open_dict(cfg.algo):
            cfg.algo.policy_lr = args.policy_lr
            cfg.algo.adaptive_lr_max = args.policy_lr
            cfg.algo.lora_enabled = True
            cfg.algo.lora_rank = args.rank
            cfg.algo.lora_alpha = args.alpha
            cfg.algo.lora_dropout = 0.0
            cfg.algo.lora_expected_linear_layers = args.expected_layers
            cfg.algo.lora_train_bias = True
            cfg.algo.lora_train_layer_norm = True
            cfg.algo.lora_train_actor_std = True
            cfg.algo.lora_teacher_checkpoint = str(teacher_path)
            cfg.algo.lora_distill_coef = args.distill_coef
            cfg.algo.lora_distill_decay_iters = args.distill_decay_iters
        if "training_control" in cfg:
            cfg.training_control.eval_every_iters = args.eval_every
            cfg.training_control.eval_checkpoint_interval = args.eval_every
            cfg.training_control.patience_evals = 6
            cfg.training_control.target_consecutive_evals = 2
        cfg.wandb.name = cfg.exp_name
        cfg.wandb.tags = list(dict.fromkeys([*cfg.wandb.get("tags", []), "lora", "distill"]))
    OmegaConf.save(cfg, config_path)
    record = {
        "format": "mimic_lite_lora_run_v1",
        "base_checkpoint": str(base_path),
        "base_sha256": sha256(base_path),
        "teacher_checkpoint": str(teacher_path),
        "teacher_sha256": sha256(teacher_path),
        "config": str(config_path),
        "rank": args.rank,
        "alpha": args.alpha,
    }
    records = output / "records"
    records.mkdir(parents=True, exist_ok=True)
    (records / "lora_inputs.json").write_text(
        json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(record, indent=2, ensure_ascii=False))


def cmd_merge(args: argparse.Namespace) -> None:
    input_path = args.checkpoint.resolve()
    checkpoint = load_checkpoint(input_path)
    actor = checkpoint["policy"]["actor"]
    prefixes = lora_prefixes(actor)
    if len(prefixes) != args.expected_layers:
        raise ValueError(f"Expected {args.expected_layers} LoRA layers, found {len(prefixes)}")
    rank = int(cfg_lora_value(checkpoint, "lora_rank", actor[f"{prefixes[0]}.lora_A"].shape[0]))
    alpha = float(cfg_lora_value(checkpoint, "lora_alpha", rank))
    max_abs_error = 0.0
    generator = torch.Generator(device="cpu").manual_seed(20261023)
    for prefix in prefixes:
        a = actor.pop(f"{prefix}.lora_A")
        b = actor.pop(f"{prefix}.lora_B")
        weight = actor[f"{prefix}.weight"]
        bias = actor.get(f"{prefix}.bias")
        merged_weight = weight + (alpha / rank) * (b @ a)
        sample = torch.randn(
            args.verify_samples, weight.shape[1], generator=generator, dtype=weight.dtype
        )
        before = F.linear(sample, weight, bias) + (alpha / rank) * F.linear(
            F.linear(sample, a), b
        )
        after = F.linear(sample, merged_weight, bias)
        max_abs_error = max(max_abs_error, (before - after).abs().max().item())
        actor[f"{prefix}.weight"] = merged_weight
    checkpoint["policy"].pop("optimizer_state", None)
    set_cfg_value(checkpoint, "lora_enabled", False)
    set_cfg_value(checkpoint, "lora_distill_coef", 0.0)
    set_cfg_value(checkpoint, "lora_teacher_checkpoint", None)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, args.output)
    print(json.dumps({
        "input": str(input_path),
        "output": str(args.output.resolve()),
        "merged_layers": prefixes,
        "rank": rank,
        "alpha": alpha,
        "verification_samples_per_layer": args.verify_samples,
        "merge_max_abs_error": max_abs_error,
        "output_sha256": sha256(args.output),
    }, indent=2))


def cmd_extract(args: argparse.Namespace) -> None:
    checkpoint_path = args.checkpoint.resolve()
    base_path = args.base.resolve()
    checkpoint = load_checkpoint(checkpoint_path)
    base_checkpoint = load_checkpoint(base_path)
    actor = checkpoint["policy"]["actor"]
    base_actor = base_checkpoint["policy"]["actor"]
    prefixes = lora_prefixes(actor)
    if len(prefixes) != args.expected_layers:
        raise ValueError(f"Expected {args.expected_layers} LoRA layers, found {len(prefixes)}")
    base_weight_keys = {f"{prefix}.weight" for prefix in prefixes}
    dtype = torch.float16 if args.dtype == "float16" else torch.float32
    adapter = {
        "format": "mimic_lite_lora_adapter_v1",
        "base_checkpoint": str(base_path),
        "base_sha256": sha256(base_path),
        "source_checkpoint": str(checkpoint_path),
        "source_sha256": sha256(checkpoint_path),
        "rank": int(cfg_lora_value(checkpoint, "lora_rank", actor[f"{prefixes[0]}.lora_A"].shape[0])),
        "alpha": float(cfg_lora_value(checkpoint, "lora_alpha", 16.0)),
        "layers": prefixes,
        "actor": {},
        "actor_delta": {},
        "vecnorms": checkpoint["policy"].get("vecnorms", {}),
    }
    for key, value in actor.items():
        if not isinstance(value, torch.Tensor):
            continue
        if key.endswith(("lora_A", "lora_B")):
            adapter["actor"][key] = value.detach().cpu().to(dtype)
        elif key not in base_weight_keys and key in base_actor:
            adapter["actor_delta"][key] = (
                value.detach().cpu() - base_actor[key].detach().cpu()
            ).to(dtype)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(adapter, args.output)
    print(json.dumps({
        "output": str(args.output.resolve()),
        "size_bytes": args.output.stat().st_size,
        "layers": prefixes,
        "dtype": args.dtype,
        "output_sha256": sha256(args.output),
    }, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    analyze = sub.add_parser("analyze-svd", help="Measure teacher-base low-rank energy")
    analyze.add_argument("--base", type=Path, required=True)
    analyze.add_argument("--teacher", type=Path, required=True)
    analyze.add_argument("--ranks", type=int, nargs="+", default=[8, 16, 32])
    analyze.add_argument("--expected-layers", type=int, default=7)
    analyze.add_argument("--output", type=Path)
    analyze.set_defaults(func=cmd_analyze)

    prepare = sub.add_parser(
        "prepare-run", help="Create a LoRA run config from a successful teacher run"
    )
    prepare.add_argument("--base", type=Path, required=True)
    prepare.add_argument("--teacher", type=Path, required=True)
    prepare.add_argument("--output", type=Path, required=True)
    prepare.add_argument("--name")
    prepare.add_argument("--rank", type=int, default=16)
    prepare.add_argument("--alpha", type=float, default=16.0)
    prepare.add_argument("--policy-lr", type=float, default=1.0e-5)
    prepare.add_argument("--distill-coef", type=float, default=1.0)
    prepare.add_argument("--distill-decay-iters", type=int, default=1000)
    prepare.add_argument("--total-iters", type=int, default=2000)
    prepare.add_argument("--checkpoint-interval", type=int, default=100)
    prepare.add_argument("--eval-every", type=int, default=100)
    prepare.add_argument("--expected-layers", type=int, default=7)
    prepare.set_defaults(func=cmd_prepare_run)

    merge = sub.add_parser("merge", help="Merge LoRA deltas into an ordinary checkpoint")
    merge.add_argument("--checkpoint", type=Path, required=True)
    merge.add_argument("--output", type=Path, required=True)
    merge.add_argument("--expected-layers", type=int, default=7)
    merge.add_argument("--verify-samples", type=int, default=32)
    merge.set_defaults(func=cmd_merge)

    extract = sub.add_parser("extract", help="Save only per-motion adapter state")
    extract.add_argument("--checkpoint", type=Path, required=True)
    extract.add_argument("--base", type=Path, required=True)
    extract.add_argument("--output", type=Path, required=True)
    extract.add_argument("--dtype", choices=("float16", "float32"), default="float16")
    extract.add_argument("--expected-layers", type=int, default=7)
    extract.set_defaults(func=cmd_extract)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
