#!/usr/bin/env python3
"""Reconstruct L0 Mimic-Lite training configuration and plot TensorBoard scalars.

The `reward.<group>/<term>` scalar is ALREADY weighted by Reward.compute().
Do not multiply by the configured weight again. Disabled terms/groups still log;
they must NOT enter the reconstructed objective. Per-term EMA statistics are
not exact synchronous means when masks or scheduled weights differ.

Dependencies (provided by the project's local Conda installer):
  numpy, pandas, matplotlib, pyyaml, tensorboard

Run:
  python projects/mimic-lite/scripts/plot_pretrained_finetune.py --exp /abs/path/to/experiment
  python .../plot_pretrained_finetune.py --log-dir /abs/path/to/train/tensorboard \
      --config /abs/path/to/train/cfg.yaml --output /abs/path/to/analysis
"""
from __future__ import annotations

import argparse
import html
import json
import math
import re
import sys
import warnings
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from matplotlib.colors import TwoSlopeNorm
from matplotlib.ticker import MaxNLocator
from experiment_state import training_outcome

DEFAULT_SMOOTH_WINDOW = 11


@dataclass
class EventLog:
    scalars: dict[str, list[tuple[int, float, float]]]
    config_text: str | None
    event_files: list[Path]


def load_tensorboard_events(log_dir: Path) -> EventLog:
    """Load all scalar tags and the latest embedded config text from event files.

    Handles multiple event files, reconnect/resume repeated steps and modern
    scalar-summary tensors. In a duplicate (tag, step), newest wall_time wins.
    """
    try:
        from tensorboard.backend.event_processing import event_accumulator
        from tensorboard.util import tensor_util
    except ImportError as exc:
        raise RuntimeError(
            "tensorboard is not installed in the current Python environment; "
            "activate active_adaption (or pip install tensorboard)"
        ) from exc

    if not log_dir.is_dir():
        raise FileNotFoundError(f"TensorBoard directory does not exist: {log_dir}")
    event_files = sorted(log_dir.rglob("events.out.tfevents*"))
    if not event_files:
        raise FileNotFoundError(f"No events.out.tfevents* file found under {log_dir}")

    # An EventAccumulator(dir) loads all event files in that directory. For
    # nested runs, load each event-containing directory independently.
    dirs = sorted({path.parent for path in event_files})
    gathered: dict[str, dict[int, tuple[float, float]]] = defaultdict(dict)
    config_text: str | None = None
    last_config_walltime = -math.inf

    for directory in dirs:
        accumulator = event_accumulator.EventAccumulator(
            str(directory), size_guidance={
                event_accumulator.SCALARS: 0,
                event_accumulator.TENSORS: 0,
            },
        )
        accumulator.Reload()
        tags = accumulator.Tags()
        for tag in tags.get("scalars", []):
            for datum in accumulator.Scalars(tag):
                step = int(datum.step)
                walltime = float(datum.wall_time)
                value = float(datum.value)
                old = gathered[tag].get(step)
                if old is None or walltime >= old[0]:
                    gathered[tag][step] = (walltime, value)

        for tag in tags.get("tensors", []):
            for datum in accumulator.Tensors(tag):
                proto = datum.tensor_proto
                walltime = float(datum.wall_time)
                step = int(datum.step)
                if tag.startswith("config") or tag.endswith("text_summary"):
                    payload = None
                    if getattr(proto, "string_val", None):
                        payload = proto.string_val[0].decode("utf-8", errors="replace")
                    else:
                        try:
                            arr = np.asarray(tensor_util.make_ndarray(proto))
                            if arr.size and arr.dtype.kind in {"S", "U", "O"}:
                                first = arr.reshape(-1)[0]
                                payload = (first.decode("utf-8", "replace")
                                           if isinstance(first, bytes) else str(first))
                        except Exception:
                            pass
                    if payload and walltime >= last_config_walltime:
                        config_text, last_config_walltime = payload, walltime
                    continue
                # Some TB versions store scalar summaries as tensors.
                try:
                    arr = np.asarray(tensor_util.make_ndarray(proto))
                    if arr.size != 1 or arr.dtype.kind not in "biuf":
                        continue
                    value = float(arr.reshape(-1)[0])
                except Exception:
                    continue
                old = gathered[tag].get(step)
                if old is None or walltime >= old[0]:
                    gathered[tag][step] = (walltime, value)

    scalars = {
        tag: [(step, time, value) for step, (time, value) in sorted(values.items())]
        for tag, values in sorted(gathered.items())
    }
    if not scalars:
        raise ValueError(f"TensorBoard files under {log_dir} have no scalar series")
    return EventLog(scalars=scalars, config_text=config_text, event_files=event_files)


def parse_tensorboard_config(text: str | None) -> dict[str, Any] | None:
    """Decode SummaryWriter.add_text('config', '<pre>YAML</pre>')."""
    if not text:
        return None
    cleaned = html.unescape(text.strip())
    match = re.search(r"<pre(?:\s+[^>]*)?>(.*?)</pre>", cleaned,
                      flags=re.IGNORECASE | re.DOTALL)
    if match:
        cleaned = match.group(1).strip()
    cleaned = re.sub(r"^```(?:yaml|yml)?\s*\n", "", cleaned, flags=re.I)
    cleaned = re.sub(r"\n```\s*$", "", cleaned)
    try:
        cfg = yaml.safe_load(cleaned)
    except yaml.YAMLError:
        return None
    return cfg if isinstance(cfg, dict) and "task" in cfg else None


def read_training_config(
    exp: Path | None,
    log_dir: Path,
    embedded_text: str | None,
    explicit_path: Path | None = None,
) -> tuple[dict[str, Any] | None, str, list[str]]:
    """Favor actual run configuration, falling back to event text or prepared YAML."""
    notes: list[str] = []
    files: list[Path] = []
    if explicit_path:
        if not explicit_path.is_file():
            raise FileNotFoundError(f"Explicit config not found: {explicit_path}")
        files.append(explicit_path)
    else:
        if exp:
            files.extend([
                exp / "train/cfg.yaml",
                exp / "train/.hydra/config.yaml",
            ])
        # For explicit --log-dir, its parent is the run directory.
        files.extend([log_dir.parent / "cfg.yaml", log_dir.parent / ".hydra/config.yaml"])
    for path in dict.fromkeys(files):
        if not path.is_file():
            continue
        try:
            cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
            if isinstance(cfg, dict) and "task" in cfg:
                event_cfg = parse_tensorboard_config(embedded_text)
                if event_cfg is not None and event_cfg != cfg:
                    notes.append(
                        "Embedded TensorBoard config differs from run cfg.yaml; "
                        "run cfg.yaml is authoritative (possible resume/edits)."
                    )
                return cfg, f"run_yaml:{path}", notes
            notes.append(f"Config {path} is not a training configuration")
        except (UnicodeError, yaml.YAMLError, OSError) as exc:
            notes.append(f"Cannot parse {path}: {exc}")

    cfg = parse_tensorboard_config(embedded_text)
    if cfg is not None:
        return cfg, "tensorboard:config/text_summary", notes
    notes.append("No usable actual training cfg.yaml or TensorBoard config/text_summary")
    if exp and not explicit_path:
        prep = exp / "configs/finetune.yaml"
        if prep.exists():
            try:
                candidate = yaml.safe_load(prep.read_text(encoding="utf-8"))
                if isinstance(candidate, dict) and "task" in candidate:
                    notes.append(
                        "Using prepared finetune.yaml (FALLBACK only): CLI overrides "
                        "and run-time modifications may be missing."
                    )
                    return candidate, f"prepared_yaml_UNVERIFIED:{prep}", notes
            except (OSError, yaml.YAMLError) as exc:
                notes.append(f"Cannot parse prepared config: {exc}")
    return None, "UNAVAILABLE", notes


def flatten_config(obj: Any, prefix: str = "") -> list[tuple[str, Any]]:
    rows: list[tuple[str, Any]] = []
    if isinstance(obj, dict):
        for name, value in obj.items():
            key = f"{prefix}.{name}" if prefix else str(name)
            rows.extend(flatten_config(value, key))
    elif isinstance(obj, list) and obj and all(isinstance(x, dict) for x in obj):
        for i, value in enumerate(obj):
            rows.extend(flatten_config(value, f"{prefix}[{i}]"))
    else:
        rows.append((prefix, obj))
    return rows


def serialized(value: Any) -> str:
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False, default=str)
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def category_for(path: str) -> str:
    prefix_map = (
        ("task.reward_weight_schedule", "reward_schedule"),
        ("task.reward", "reward"),
        ("algo.", "algorithm"),
        ("task.command", "motion_command"),
        ("task.observation", "observation"),
        ("task.randomization", "randomization"),
        ("task.termination", "termination"),
        ("task.input", "action_control"),
        ("task.sim", "simulation"),
        ("task.robot", "robot"),
        ("task.", "environment"),
        ("tensorboard.", "logging"),
        ("wandb.", "logging"),
        ("hydra.", "logging"),
    )
    for prefix, category in prefix_map:
        if path.startswith(prefix):
            return category
    return "training"


def build_scalar_frame(scalars: dict[str, list[tuple[int, float, float]]]) -> pd.DataFrame:
    columns: dict[str, pd.Series] = {}
    for tag, points in scalars.items():
        # Protect against duplicated step if called directly with raw points.
        unique: dict[int, tuple[float, float]] = {}
        for step, walltime, value in points:
            if step not in unique or walltime >= unique[step][0]:
                unique[step] = (walltime, value)
        columns[tag] = pd.Series({step: val for step, (_, val) in unique.items()}, dtype="float64")
    if not columns:
        raise ValueError("No scalar records available")
    result = pd.DataFrame(columns).sort_index()
    result.index.name = "iteration"
    return result


def get_cfg(cfg: dict[str, Any] | None, path: str, default=None):
    current: Any = cfg
    for name in path.split("."):
        if not isinstance(current, dict) or name not in current:
            return default
        current = current[name]
    return current


def schedule_interpolate(step: int, points: list[list[float]]) -> float:
    series = sorted((int(x[0]), float(x[1])) for x in points)
    if not series:
        return float("nan")
    if step <= series[0][0]:
        return series[0][1]
    for (lo, wlo), (hi, whi) in zip(series[:-1], series[1:]):
        if step <= hi:
            return wlo + (whi - wlo) * (step - lo) / (hi - lo)
    return series[-1][1]


def reward_table(
    cfg: dict[str, Any] | None,
    scalar_df: pd.DataFrame,
    notes: list[str],
) -> pd.DataFrame:
    """Recover all configured terms, including disabled groups & diagnostics."""
    reward_cfg = get_cfg(cfg, "task.reward", {}) or {}
    schedule_cfg = get_cfg(cfg, "task.reward_weight_schedule", []) or []
    schedules: dict[tuple[str, str], list[list[float]]] = {}
    for item in schedule_cfg:
        if isinstance(item, dict) and all(k in item for k in ["group", "term", "points"]):
            schedules[(item["group"], item["term"])] = item["points"]
    rows: list[dict[str, Any]] = []
    found_tags: set[str] = set()
    if cfg is None:
        notes.append(
            "No configuration: cannot infer enabled/disabled groups or weights. "
            "Reward overview excludes a total rather than silently assuming enabled."
        )
    for group_name, group in reward_cfg.items():
        if str(group_name).startswith("_") or not isinstance(group, dict):
            continue
        group_on = bool(group.get("_enabled_", True))
        for term_name, term in group.items():
            if str(term_name).startswith("_") or not isinstance(term, dict):
                continue
            term_on = bool(term.get("enabled", True))
            weight = term.get("weight")
            tag = f"reward.{group_name}/{term_name}"
            found_tags.add(tag)
            schedule = schedules.get((group_name, term_name), [])
            log_weight_tag = f"reward_schedule/{group_name}/{term_name}_weight"
            log_weight_values = (
                scalar_df[log_weight_tag].dropna() if log_weight_tag in scalar_df else pd.Series(dtype=float)
            )
            initial = (float(log_weight_values.iloc[0]) if not log_weight_values.empty else
                       schedule_interpolate(int(scalar_df.index.min()), schedule) if schedule else
                       float(weight) if isinstance(weight, (int, float)) else float("nan"))
            final = (float(log_weight_values.iloc[-1]) if not log_weight_values.empty else
                     schedule_interpolate(int(scalar_df.index.max()), schedule) if schedule else
                     float(weight) if isinstance(weight, (int, float)) else float("nan"))
            may_contribute = (
                any(float(w) != 0 for _, w in schedule) if schedule else
                isinstance(weight, (int, float)) and float(weight) != 0
            )
            active = bool(group_on and term_on and may_contribute)
            values = scalar_df[tag].dropna() if tag in scalar_df else pd.Series(dtype=float)
            rows.append({
                "group": group_name,
                "term": term_name,
                "tag": tag,
                "target": str(term.get("_target_", term_name)),
                "group_enabled": group_on,
                "term_enabled": term_on,
                "in_objective": active,
                "config_weight": serialized(weight),
                "weight_first": initial,
                "weight_last": final,
                "weight_source": "tensorboard_schedule" if not log_weight_values.empty else
                                 "cfg_schedule_interpolated" if schedule else "cfg_static",
                "schedule_points": serialized(schedule),
                "sigma": serialized(term.get("sigma")),
                "other_settings": serialized({k: v for k, v in term.items()
                                              if k not in {"_target_", "weight", "enabled", "sigma"}}),
                "logged": not values.empty,
                "n_steps": len(values),
                "first_ema": float(values.iloc[0]) if len(values) else float("nan"),
                "last_ema": float(values.iloc[-1]) if len(values) else float("nan"),
                "reason_excluded": ("group disabled" if not group_on else
                                    "term disabled" if not term_on else
                                    "always zero weight" if not may_contribute else ""),
                "statistic": "already weighted EMA; multiply by weight again = ERROR",
            })
    for tag in scalar_df:
        if not tag.startswith("reward.") or tag.endswith("_var") or tag in found_tags:
            continue
        matched = re.fullmatch(r"reward\.([^/]+)/(.+)", tag)
        if matched is None:
            continue
        group_name, term_name = matched.groups()
        values = scalar_df[tag].dropna()
        notes.append(f"Scalar {tag} absent from config; excluded from reconstructed total")
        rows.append({
            "group": group_name, "term": term_name, "tag": tag,
            "target": "UNKNOWN", "group_enabled": "unknown",
            "term_enabled": "unknown", "in_objective": False,
            "config_weight": "unknown", "weight_first": np.nan, "weight_last": np.nan,
            "weight_source": "UNAVAILABLE", "schedule_points": "unknown",
            "sigma": "unknown", "other_settings": "unknown",
            "logged": len(values) > 0, "n_steps": len(values),
            "first_ema": float(values.iloc[0]) if len(values) else np.nan,
            "last_ema": float(values.iloc[-1]) if len(values) else np.nan,
            "reason_excluded": "not found in training config",
            "statistic": "already weighted EMA; enabled status unknown",
        })
    return pd.DataFrame(rows, columns=[
        "group", "term", "tag", "target", "group_enabled", "term_enabled",
        "in_objective", "config_weight", "weight_first", "weight_last",
        "weight_source", "schedule_points", "sigma", "other_settings",
        "logged", "n_steps", "first_ema", "last_ema", "reason_excluded", "statistic",
    ])


def build_reward_frame(
    scalar_df: pd.DataFrame,
    rewards: pd.DataFrame,
    cfg: dict[str, Any] | None,
    notes: list[str],
) -> pd.DataFrame:
    active = rewards[rewards["in_objective"] == True].copy()  # noqa: E712
    expected = active["tag"].tolist()
    observed = [tag for tag in expected if tag in scalar_df and scalar_df[tag].notna().any()]
    missing = sorted(set(expected) - set(observed))
    if missing:
        notes.append("Enabled reward scalar tags missing in TB: " + ", ".join(missing))
    result = pd.DataFrame(index=scalar_df.index)
    result.index.name = "iteration"
    for tag in observed:
        result[tag] = scalar_df[tag]
    for group in sorted(active["group"].unique()):
        required = active.loc[active["group"] == group, "tag"].tolist()
        if all(tag in scalar_df for tag in required) and required:
            result[f"group_ema/{group}"] = scalar_df[required].sum(axis=1, min_count=len(required))
        else:
            result[f"group_ema/{group}"] = np.nan
    if cfg is not None and expected and len(observed) == len(expected):
        result["total_effective_reward_ema_approx"] = scalar_df[expected].sum(
            axis=1, min_count=len(expected)
        )
        mult_dt = bool(get_cfg(cfg, "task.reward._mult_dt_", True))
        dt = get_cfg(cfg, "task.sim.step_dt", None)
        if mult_dt and isinstance(dt, (int, float)):
            result["ppo_reward_step_proxy_approx"] = result["total_effective_reward_ema_approx"] * float(dt)
    else:
        result["total_effective_reward_ema_approx"] = np.nan
        if cfg is not None:
            notes.append("Total EMA incomplete: not all enabled reward scalars were recorded")
    return result


def build_episode_frame(scalar_df: pd.DataFrame, cfg: dict | None, notes: list[str]) -> pd.DataFrame:
    """Aggregate observed finished-episode reward groups, never inventing steps."""
    result = pd.DataFrame(index=scalar_df.index)
    result.index.name = "iteration"
    reward_cfg = get_cfg(cfg, "task.reward", {}) or {}
    groups = [group for group, item in reward_cfg.items()
              if not str(group).startswith("_") and isinstance(item, dict)
              and bool(item.get("_enabled_", True))]
    tags = [f"train/stats/{group}/return" for group in groups]
    for tag in tags:
        if tag in scalar_df:
            result[tag] = scalar_df[tag]
    if cfg is not None and tags and all(tag in scalar_df for tag in tags):
        result["episode_total_return"] = scalar_df[tags].sum(axis=1, min_count=len(tags))
    else:
        result["episode_total_return"] = np.nan
        if cfg is not None:
            notes.append("Episode total return cannot be reconstructed: missing a group return series")
    for tag in ("train/stats/episode_len", "train/stats/success"):
        if tag in scalar_df:
            result[tag] = scalar_df[tag]
    if "train/stats/episode_len" in result:
        denominator = result["train/stats/episode_len"].replace(0, np.nan)
        result["episode_total_return_per_step_ratio_of_means"] = result["episode_total_return"] / denominator
    return result


def save_df(df: pd.DataFrame, path: Path, *, index: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        df.to_csv(path, index=index, encoding="utf-8-sig", na_rep="", float_format="%.10g")


def save_parameters(cfg: dict[str, Any] | None, source: str, output: Path) -> int:
    records = []
    if cfg is not None:
        for key, value in flatten_config(cfg):
            records.append({"category": category_for(key), "parameter": key,
                            "value": serialized(value), "source": source})
    save_df(pd.DataFrame(records, columns=["category", "parameter", "value", "source"]), output)
    return len(records)


def color_cycle(i: int):
    return plt.get_cmap("tab20")(i % 20)


def style_axes(ax, title: str, xlabel="PPO update", ylabel=""):
    ax.set_title(title, loc="left", fontsize=11.5, weight="semibold")
    ax.set_xlabel(xlabel, fontsize=9)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=9)
    ax.grid(True, alpha=0.2, linewidth=0.7)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    ax.tick_params(axis="both", labelsize=8)


def note_empty(ax, message="Not recorded"):
    ax.text(0.5, 0.5, message, ha="center", va="center",
            transform=ax.transAxes, alpha=0.75, fontsize=10)


def smooth(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window=window, min_periods=1).mean()


def plot_lines(ax, data: pd.DataFrame, tags: list[str], *, window: int,
               legend=True, final_in_label=True, linewidth=1.6, raw=False,
               labels: dict[str, str] | None = None):
    n = 0
    for i, tag in enumerate(tags):
        if tag not in data:
            continue
        values = data[tag].dropna()
        values = values[np.isfinite(values.to_numpy(dtype=float))]
        if values.empty:
            continue
        n += 1
        color = color_cycle(i)
        label = labels.get(tag, tag) if labels else tag
        if final_in_label:
            label += f"  [{values.iloc[-1]:.3g}]"
        if raw and window > 1:
            ax.plot(values.index, values, linewidth=0.75, alpha=0.16, color=color)
        ax.plot(values.index, smooth(values, window), label=label, color=color, linewidth=linewidth)
    if not n:
        note_empty(ax)
    elif legend:
        ax.legend(fontsize=7.3, loc="best", framealpha=0.82)
    return n


def footer(fig, message: str):
    fig.text(0.02, 0.012, message, fontsize=8, alpha=0.68)


def save_figure(fig, target: Path, dpi: int, pdf: bool):
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=dpi, facecolor="white", bbox_inches="tight", pad_inches=0.16)
    if pdf:
        fig.savefig(target.with_suffix(".pdf"), facecolor="white", bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)


def plot_reward_dashboard(scalar_df: pd.DataFrame, reward_df: pd.DataFrame,
                          episode_df: pd.DataFrame, rewards: pd.DataFrame,
                          cfg: dict | None, dest: Path,
                          window: int, dpi: int, pdf: bool):
    fig, axes = plt.subplots(2, 2, figsize=(19, 12))
    fig.suptitle("L0 Mimic Lite | Weighted reward & training return", fontsize=18, weight="bold", y=0.995)
    ax = axes[0, 0]
    names = [name for name in reward_df if name.startswith("group_ema/")]
    names += ["total_effective_reward_ema_approx"]
    plot_lines(ax, reward_df, names, window=window,
               labels={name: name.replace("group_ema/", "Group ").replace(
                   "total_effective_reward_ema_approx", "TOTAL (approx)") for name in names}, raw=True)
    style_axes(ax, "A  Effective step reward (weighted EMA estimate)", ylabel="Pre-dt reward / step")

    ax = axes[0, 1]
    active = rewards[(rewards.in_objective == True) & (rewards.logged == True)].copy()  # noqa: E712
    if len(active):
        active["magnitude"] = active["last_ema"].abs()
        active = active.sort_values("magnitude", ascending=True).tail(15)
        names = [f"{row.group}/{row.term}" for row in active.itertuples()]
        values = active["last_ema"].to_numpy(dtype=float)
        ax.barh(range(len(active)), values, color=["#33739a" if v >= 0 else "#c76b55" for v in values])
        ax.set_yticks(range(len(active)), names, fontsize=7.3)
        ax.axvline(0, color="black", lw=0.8, alpha=0.6)
        ax.set_xlabel("Final weighted EMA (NOT multiplied twice)", fontsize=9)
        ax.set_title("B  Final term contributions | top 15 by magnitude", loc="left", weight="semibold", fontsize=11.5)
        ax.grid(True, alpha=0.15, axis="x")
    else:
        note_empty(ax, "No verified active terms")

    ax = axes[1, 0]
    epi_tags = [k for k in episode_df if k.startswith("train/stats/") and k.endswith("/return")]
    epi_tags += ["episode_total_return"]
    plot_lines(ax, episode_df, epi_tags, window=1,
               labels={tag: tag.replace("train/stats/", "").replace("episode_total_return", "TOTAL")
                       for tag in epi_tags})
    style_axes(ax, "C  Episode return vs episode length | sparse", ylabel="Mean completed-episode return (no dt)")
    if "train/stats/episode_len" in scalar_df:
        twin = ax.twinx()
        t = scalar_df["train/stats/episode_len"].dropna()
        twin.plot(t.index, t.values, linestyle="--", color="black", label="episode_len", alpha=0.73)
        twin.set_ylabel("Episode length (steps)", fontsize=9)
        twin.legend(loc="lower right", fontsize=8)

    ax = axes[1, 1]
    weights = [k for k in scalar_df if k.startswith("reward_schedule/") and k.endswith("_weight")]
    if weights:
        plot_lines(ax, scalar_df, weights, window=1,
                   labels={k: k.removeprefix("reward_schedule/").removesuffix("_weight") for k in weights})
    elif cfg is not None:
        schedules = get_cfg(cfg, "task.reward_weight_schedule", []) or []
        if schedules:
            for i, row in enumerate(schedules):
                points = row.get("points", [])
                if points:
                    x = scalar_df.index.to_numpy(dtype=int)
                    y = [schedule_interpolate(int(v), points) for v in x]
                    ax.plot(x, y, label=f"{row['group']}/{row['term']} (from cfg)", color=color_cycle(i))
            ax.legend(fontsize=8)
        else:
            note_empty(ax, "No scheduled weights")
    else:
        note_empty(ax, "Weight schedules cannot be recovered")
    style_axes(ax, "D  Dynamic reward weights (display only; not reapplied)", ylabel="Weight")

    fig.tight_layout(rect=[0, 0.033, 1, 0.975], h_pad=2.7, w_pad=3.1)
    footer(fig, "TOTAL = sum of enabled weighted reward term EMAs (approximate, not an exact rollout reward). "
                "Disabled terms and groups excluded; episode returns have a different aggregation basis.")
    save_figure(fig, dest / "reward_dashboard.png", dpi, pdf)


def plot_reward_components(scalar_df: pd.DataFrame, rewards: pd.DataFrame, dest: Path,
                           window: int, dpi: int, pdf: bool):
    active = rewards[rewards.in_objective == True].copy()  # noqa: E712
    groups = sorted(active.group.unique())
    if not groups:
        return []
    fig, axes = plt.subplots(len(groups), 2, figsize=(23, max(8.2, len(groups)*6)),
                             squeeze=False, gridspec_kw={"width_ratios": [1.32, 1.0]})
    for group_i, group in enumerate(groups):
        group_rows = active[active.group == group].copy()
        tags = group_rows.tag.tolist()
        ax = axes[group_i, 0]
        plot_lines(ax, scalar_df, tags, window=window, legend=False, raw=True,
                   labels={tag: tag.removeprefix(f"reward.{group}/") for tag in tags})
        style_axes(ax, f"{group.upper()}: all enabled weighted reward components", ylabel="Weighted term EMA")
        labels = []
        meta = {row.tag: row for row in group_rows.itertuples(index=False)}
        for tag in tags:
            end = scalar_df[tag].dropna() if tag in scalar_df else pd.Series(dtype=float)
            name = tag.rsplit("/", 1)[-1]
            item = meta[tag]
            weight = (f"w={item.weight_first:.2g}→{item.weight_last:.2g}"
                      if np.isfinite(item.weight_first) and np.isfinite(item.weight_last)
                      and not np.isclose(item.weight_first, item.weight_last)
                      else f"w={item.weight_last:.2g}")
            label = (f"{name}  | {weight} | EMA={end.iloc[-1]:+.3g}" if len(end)
                     else f"{name} | {weight} | [missing]")
            labels.append(label)
        if tags:
            handles = [line for line in ax.lines if not line.get_label().startswith("_")]
            if handles:
                ax.legend(handles=handles, labels=labels[:len(handles)], loc="upper left",
                          bbox_to_anchor=(1.005, 1.01), fontsize=6.3,
                          frameon=False, ncol=1)

        heat = axes[group_i, 1]
        steps = scalar_df.index.to_numpy(dtype=int)
        if len(steps) > 300:
            selected = np.linspace(0, len(steps)-1, 300).astype(int)
            steps = steps[selected]
        else:
            selected = np.arange(len(steps))
        matrix = []
        valid_labels = []
        for tag in tags:
            if tag not in scalar_df:
                continue
            vals = scalar_df[tag].to_numpy(dtype=float)[selected]
            valid_labels.append(tag.rsplit("/", 1)[-1])
            finite = vals[np.isfinite(vals)]
            if not len(finite):
                matrix.append(np.full_like(vals, np.nan)); continue
            # Display signed change on a per-term scale, retaining absolute
            # values in adjacent curves and final-value annotations.
            baseline = finite[0]
            denom = max(np.max(np.abs(finite-baseline)), 1e-10)
            matrix.append((vals-baseline)/denom)
        if matrix:
            arr = np.asarray(matrix)
            im = heat.imshow(arr, aspect="auto", interpolation="nearest", origin="upper",
                             extent=[float(steps[0]), float(steps[-1]), len(arr)-0.5, -0.5],
                             cmap="RdBu", vmin=-1, vmax=1)
            heat.set_yticks(range(len(valid_labels)), valid_labels, fontsize=7.5)
            heat.set_xlabel("PPO update", fontsize=9)
            heat.set_title("Signed change from first record | row-wise normalized", loc="left", fontsize=11.3)
            heat.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
            fig.colorbar(im, ax=heat, shrink=0.65, pad=0.015, label="Relative change (-1 to +1)")
        else:
            note_empty(heat)
    fig.tight_layout(rect=[0, 0.028, 1, 0.98], h_pad=3.7, w_pad=3)
    footer(fig, "Every enabled nonzero-weight term is included (also terms with observed zero signal). "
                "Curve magnitude is the actual weighted EMA; heatmap is CHANGE normalized separately for each term.")
    target = dest / "reward_components.png"
    save_figure(fig, target, dpi, pdf)
    return [str(target)]


def plot_learning_diagnostics(scalar_df: pd.DataFrame, cfg: dict | None,
                              dest: Path, window: int, dpi: int, pdf: bool):
    fig, axes = plt.subplots(3, 3, figsize=(21, 14.6))
    fig.suptitle("L0 Mimic Lite | PPO learning, motion quality and runtime", fontsize=19,
                 weight="bold", y=0.994)

    ax = axes[0, 0]
    pos_tags = ["reward.tracking_metrics/root_pos", "reward.tracking_metrics/body_pos"]
    angle_tags = ["reward.tracking_metrics/joint_pos", "reward.tracking_metrics/root_ori",
                  "reward.tracking_metrics/body_ori"]
    p = plot_lines(ax, scalar_df, pos_tags, window=window, raw=True,
                   labels={t: t.rsplit("/", 1)[-1]+" (m)" for t in pos_tags})
    if any(tag in scalar_df for tag in angle_tags):
        twin = ax.twinx()
        plot_lines(twin, scalar_df, angle_tags, window=window,
                   labels={t: t.rsplit("/", 1)[-1]+" (rad)" for t in angle_tags})
        twin.set_ylabel("Angle error (rad)", fontsize=8)
    if not p and not any(tag in scalar_df for tag in angle_tags):
        note_empty(ax)
    style_axes(ax, "01  Reference tracking errors", ylabel="Position error (m)")

    ax = axes[0, 1]
    tags = ["reward.tracking_metrics/curriculum_position_scale",
            "command/position_scale", "curriculum/position_scale", "star/active"]
    plot_lines(ax, scalar_df, tags, window=window,
               labels={t: t.rsplit("/", 1)[-1] for t in tags})
    if "reward.tracking_metrics/curriculum_position_scale" in scalar_df:
        ax.axhline(1, linestyle="--", color="black", alpha=0.45)
    style_axes(ax, "02  Curriculum progress & algorithm activation", ylabel="Scale / flag")

    ax = axes[0, 2]
    main = "actor/kl"
    if main in scalar_df:
        plot_lines(ax, scalar_df, [main], window=window, labels={main: "KL"})
        desired = get_cfg(cfg, "algo.desired_kl")
        if isinstance(desired, (int, float)) and desired > 0:
            ax.axhline(desired, linestyle="--", color="red", alpha=0.55, label=f"desired={desired:g}")
            ax.legend(fontsize=8)
        if "actor/clamp_ratio" in scalar_df:
            twin = ax.twinx()
            values = scalar_df["actor/clamp_ratio"].dropna()
            twin.plot(values.index, smooth(values, window), color="tab:orange", alpha=0.75,
                      label=f"clip frac [{values.iloc[-1]:.3g}]")
            twin.set_ylabel("PPO clip fraction", fontsize=9)
            twin.legend(fontsize=8, loc="upper right")
    else:
        note_empty(ax)
    style_axes(ax, "03  KL divergence vs clip fraction", ylabel="KL divergence")

    ax = axes[1, 0]
    tags = ["actor/lr", "critic/lr"]
    n = plot_lines(ax, scalar_df, tags, window=window)
    if n:
        ax.set_yscale("log")
    style_axes(ax, "04  Optimizer learning rates", ylabel="LR (log scale)")

    ax = axes[1, 1]
    n = plot_lines(ax, scalar_df, ["actor/entropy"], window=window,
                   labels={"actor/entropy": "entropy"})
    if "actor/mean_std" in scalar_df:
        twin = ax.twinx()
        plot_lines(twin, scalar_df, ["actor/mean_std"], window=window,
                   labels={"actor/mean_std": "action std"})
        twin.set_ylabel("Mean action std", fontsize=9)
    if "actor/kl_early_stop" in scalar_df:
        early = scalar_df["actor/kl_early_stop"].dropna()
        triggered = early[early > 0.5]
        if not triggered.empty:
            ylim = ax.get_ylim()
            ax.scatter(triggered.index, [ylim[1]] * len(triggered),
                       marker="v", s=13, color="red", label="KL stopped")
            ax.legend(fontsize=7.5)
    if not n and "actor/mean_std" not in scalar_df:
        note_empty(ax)
    style_axes(ax, "05  Policy entropy & exploration std", ylabel="Entropy")

    ax = axes[1, 2]
    tags = [t for t in scalar_df if t.startswith("critic/") and t.endswith("explained_var")]
    plot_lines(ax, scalar_df, tags, window=window, labels={t: t.removeprefix("critic/") for t in tags})
    ax.axhline(1.0, linestyle="--", color="black", alpha=0.4)
    style_axes(ax, "06  Critic explained variance", ylabel="EV (target 1)")

    ax = axes[2, 0]
    plot_lines(ax, scalar_df, ["train/stats/episode_len"], window=1,
               labels={"train/stats/episode_len": "episode len (steps)"})
    shares = ["train/stats/success", "train/stats/termination/motion_timeout"]
    if any(tag in scalar_df for tag in shares):
        twin = ax.twinx()
        plot_lines(twin, scalar_df, shares, window=1,
                   labels={tag: tag.removeprefix("train/stats/") for tag in shares})
        twin.set_ylim(-0.05, 1.05)
        twin.set_ylabel("Share [0, 1]", fontsize=9)
    style_axes(ax, "07  Episode length vs completion rate", ylabel="Mean length (steps)")

    ax = axes[2, 1]
    tags = [k for k in scalar_df if k.startswith("train/stats/termination/") and
            k != "train/stats/termination/motion_timeout"]
    plot_lines(ax, scalar_df, tags, window=1,
               labels={t: t.removeprefix("train/stats/termination/") for t in tags})
    style_axes(ax, "08  Non-timeout termination causes", ylabel="Fraction of finished episodes")

    ax = axes[2, 2]
    tag = "performance/rollout_fps"
    if tag in scalar_df:
        plot_lines(ax, scalar_df, [tag], window=window,
                   labels={tag: "rollout frames / second"})
        if "performance/iter_time" in scalar_df:
            twin = ax.twinx()
            t = scalar_df["performance/iter_time"].dropna()
            twin.plot(t.index, smooth(t, window), linestyle="--", color="tab:orange", label="iteration time")
            twin.set_ylabel("Seconds/update", fontsize=9)
            twin.legend(fontsize=8, loc="lower right")
    else:
        note_empty(ax)
    style_axes(ax, "09  Environment throughput vs iteration time", ylabel="Frames / second")

    fig.tight_layout(rect=[0, 0.04, 1, 0.971], h_pad=2.4, w_pad=2.7)
    footer(fig, "Panel 01 uses separate position [m] and angle [rad] axes. "
                "Panel 07 shows episode length (left) and 0-1 survival/timeout share (right).")
    save_figure(fig, dest / "learning_diagnostics.png", dpi, pdf)


def plot_optimization_health(scalar_df: pd.DataFrame, cfg: dict | None,
                             dest: Path, window: int, dpi: int, pdf: bool):
    fig, axes = plt.subplots(2, 2, figsize=(19, 11.0))
    fig.suptitle("L0 Mimic Lite | PPO optimization health", fontsize=18, weight="bold", y=0.995)

    ax = axes[0, 0]
    tags = ["actor/policy_loss", "actor/sym_loss_weighted"]
    plot_lines(ax, scalar_df, tags, window=window, raw=True)
    ax.axhline(0, color="black", alpha=0.3, linewidth=0.8)
    style_axes(ax, "A  Actor optimization losses", ylabel="Loss (minibatch mean)")

    ax = axes[0, 1]
    tags = [k for k in scalar_df if k.startswith("critic/") and k.endswith(".value_loss")]
    n = plot_lines(ax, scalar_df, tags, window=window, raw=True,
                   labels={k: k.removeprefix("critic/") for k in tags})
    if n:
        ax.set_yscale("symlog", linthresh=1e-5)
    style_axes(ax, "B  Critic value MSE across reward groups", ylabel="Value loss (symlog)")

    ax = axes[1, 0]
    tags = [k for k in scalar_df if k.startswith("opt/grad_norm.")]
    plot_lines(ax, scalar_df, tags, window=window, raw=True,
               labels={k: k.removeprefix("opt/grad_norm.") for k in tags})
    limit = get_cfg(cfg, "algo.max_grad_norm", None)
    if isinstance(limit, (int, float)) and limit > 0:
        ax.axhline(float(limit), linestyle="--", color="black", alpha=0.65,
                   label=f"clip threshold={limit:g}")
        ax.legend(fontsize=7.5)
    style_axes(ax, "C  Pre-clipping gradient norms", ylabel="Gradient L2 norm")

    ax = axes[1, 1]
    tags = ["actor/minibatches_executed", "actor/ppo_epochs_executed"]
    plot_lines(ax, scalar_df, tags, window=window)
    expected = None
    epochs = get_cfg(cfg, "algo.ppo_epochs", None)
    minis = get_cfg(cfg, "algo.num_minibatches", None)
    if isinstance(epochs, int) and isinstance(minis, int):
        expected = epochs * minis
    if expected:
        ax.axhline(expected, color="black", linestyle="--", alpha=0.55,
                   label=f"expected minibatches={expected}")
        ax.legend(fontsize=8)
    if "star/active" in scalar_df:
        twin = ax.twinx()
        t = scalar_df["star/active"].dropna()
        twin.plot(t.index, t.values, color="tab:orange", linestyle=":", label="STAR active")
        twin.set_ylim(-0.05, 1.1)
        twin.set_ylabel("STAR active [0,1]", fontsize=9)
        twin.legend(loc="lower right", fontsize=8)
    style_axes(ax, "D  PPO update execution / algorithm switches")

    fig.tight_layout(rect=[0, 0.035, 1, 0.965], h_pad=2.7, w_pad=2.5)
    footer(fig, "Gradient norm metrics are typically PRE-clipping; the max_grad_norm line is "
                "a configured clipping threshold, not a target for the logged gradient norm.")
    save_figure(fig, dest / "optimization_health.png", dpi, pdf)


def plot_actor_exploration(scalar_df: pd.DataFrame, dest: Path,
                           window: int, dpi: int, pdf: bool) -> bool:
    tags = [k for k in scalar_df if k.startswith("actor_std/") and
            k not in {"actor_std/mean", "actor_std/mean_std"}]
    if not tags:
        return False
    tags = sorted(tags)
    fig, (ax, trends) = plt.subplots(1, 2, figsize=(20, max(7, len(tags)*0.42 + 1.5)),
                                     gridspec_kw={"width_ratios": [1.4, 1.0]})
    steps = scalar_df.index.to_numpy(dtype=float)
    arr = np.array([scalar_df[tag].to_numpy(dtype=float) for tag in tags])
    if arr.shape[1] > 350:
        ix = np.linspace(0, arr.shape[1]-1, 350).astype(int)
    else:
        ix = np.arange(arr.shape[1])
    img = ax.imshow(arr[:, ix], aspect="auto", cmap="viridis", origin="upper",
                    interpolation="nearest", extent=[steps[ix[0]], steps[ix[-1]],
                                                    len(tags)-0.5, -0.5])
    ax.set_yticks(range(len(tags)), [tag.removeprefix("actor_std/") for tag in tags], fontsize=8)
    ax.set_xlabel("PPO update")
    ax.set_title("Per-joint actor standard deviation", loc="left", fontsize=12)
    fig.colorbar(img, ax=ax, shrink=0.75, label="Std of policy action distribution")
    # Plot aggregate spread of joint std as a compact uncertainty summary.
    frame = pd.DataFrame(arr.T, columns=tags, index=scalar_df.index)
    mean = frame.mean(axis=1)
    lo = frame.min(axis=1)
    hi = frame.max(axis=1)
    trends.fill_between(frame.index.to_numpy(dtype=float), lo.to_numpy(), hi.to_numpy(),
                        alpha=0.19, label="min-max joint std")
    trends.plot(frame.index, smooth(mean, window), linewidth=2, label="mean joint std")
    if "actor/mean_std" in scalar_df:
        plot_lines(trends, scalar_df, ["actor/mean_std"], window=window, legend=False,
                   labels={"actor/mean_std": "minibatch action std"})
    style_axes(trends, "Exploration intensity & dispersion", ylabel="Policy distribution std")
    trends.legend(fontsize=9)
    fig.tight_layout(rect=[0, 0.035, 1, 1], w_pad=2.5)
    footer(fig, "Actor std is exploration dispersion, NOT joint tracking error.")
    save_figure(fig, dest / "actor_exploration.png", dpi, pdf)
    return True


def build_run_overview(cfg: dict[str, Any] | None, scalar_df: pd.DataFrame,
                       source: str) -> pd.DataFrame:
    paths = [
        "task.name", "task.robot.name", "backend", "device", "seed",
        "checkpoint_path", "checkpoint_load_mode", "total_iters", "total_frames",
        "task.num_envs", "algo._target_", "algo.train_every", "algo.ppo_epochs",
        "algo.num_minibatches", "algo.clip_param", "algo.gamma", "algo.lmbda",
        "algo.opt", "algo.lr", "algo.policy_lr", "algo.critic_lr",
        "algo.desired_kl", "algo.kl_early_stop_multiplier", "algo.max_grad_norm",
        "algo.entropy_coef_start", "algo.entropy_coef_end", "algo.pace_enabled",
        "algo.star_enabled", "algo.freeze_rollout_vecnorm", "task.sim.step_dt",
        "task.sim.isaac_physics_dt", "task.command._target_",
        "task.command.use_motion_upper_body", "task.command.upper_motion_probability",
        "task.command.start_from_zero", "task.command.rewind_prob",
        "tensorboard.enabled", "checkpoint_interval", "upload_interval",
    ]
    rows = []
    for path in paths:
        value = get_cfg(cfg, path)
        rows.append({"parameter": path,
                     "value": serialized(value) if value is not None else "UNKNOWN",
                     "source": source if value is not None else "NOT_RECORDED"})
    rows.append({"parameter": "observed_updates", "value": str(len(scalar_df)), "source": "tensorboard"})
    rows.append({"parameter": "last_update_step", "value": str(int(scalar_df.index.max())), "source": "tensorboard"})
    frames = scalar_df.get("env_frames")
    if frames is not None and not frames.dropna().empty:
        rows.append({"parameter": "last_observed_env_frames", "value": f"{frames.dropna().iloc[-1]:.0f}",
                     "source": "tensorboard"})
    return pd.DataFrame(rows)


def plot_training_selection(exp, output, cfg, outcome, dpi, pdf):
    if exp is None or (cfg is not None and not any(
            get_cfg(cfg, f"training_control.{key}", False) for key in ("early_stop", "select_best"))):
        return False
    path = exp / "train/training_control/history.jsonl"
    if not path.is_file():
        return False
    records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not records:
        return False
    decisions = pd.DataFrame([{key: value for key, value in row.items() if key != "report"}
                              for row in records]).set_index("iteration")
    save_df(decisions, output / "training_control_history.csv", index=True)
    clips = []
    for row in records:
        for name, metrics in row["report"]["clips"].items():
            clips.append({"iteration": row["iteration"], "motion": name,
                          **{key: value for key, value in metrics.items() if isinstance(value, (int, float))}})
    clip_frame = pd.DataFrame(clips)
    save_df(clip_frame, output / "selection_motion_metrics.csv")
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    plot_lines(axes[0, 0], decisions, ["score"], window=1)
    valid = decisions.loc[decisions["valid"], "score"]
    if len(valid):
        axes[0, 0].plot(valid.index, valid.cummin(), label="best valid score")
    selected_iter = outcome.get("selected_iteration")
    if selected_iter is not None:
        axes[0, 0].axvline(selected_iter, color="black", linestyle="--", label="selected model")
    axes[0, 0].legend()
    style_axes(axes[0, 0], "Independent validation score (lower is better)")
    for name, rows in clip_frame.groupby("motion"):
        axes[0, 1].plot(rows.iteration, rows.completion_rate, label=f"{name}: completion")
        axes[0, 1].plot(rows.iteration, rows.abnormal_termination_rate, linestyle="--", label=f"{name}: abnormal")
        axes[1, 1].plot(rows.iteration, rows.body_pos_mean_m, label=name)
    axes[0, 1].legend(fontsize=7)
    style_axes(axes[0, 1], "Every motion: worst-seed completion / abnormal", ylabel="Rate")
    plot_lines(axes[1, 0], decisions, ["eligible", "stagnant_evals", "target_evals"], window=1)
    style_axes(axes[1, 0], "Eligibility and patience (discrete evaluations)")
    axes[1, 1].legend(fontsize=7)
    style_axes(axes[1, 1], "Every motion: actual body-position error", ylabel="m")
    fig.suptitle(f"Training control | reason={outcome.get('reason')} | selected={outcome.get('selected_kind')}")
    fig.tight_layout()
    save_figure(fig, output / "training_selection.png", dpi, pdf)
    return True


def analyze(exp: Path | None, log_dir: Path, output: Path,
            events: EventLog, cfg: dict | None, source: str,
            *, window: int, dpi: int, pdf: bool, config_notes: list[str], tuned_pt=None):
    output.mkdir(parents=True, exist_ok=True)
    notes = list(config_notes)
    scalar_df = build_scalar_frame(events.scalars)
    # Count raw NaN/Inf before sanitizing: dropna() alone hides NaN evidence.
    nonfinite_by_tag = {
        tag: sum(not math.isfinite(float(value)) for _, _, value in records)
        for tag, records in events.scalars.items()
    }
    nonfinite_by_tag = {tag: count for tag, count in nonfinite_by_tag.items() if count}
    if nonfinite_by_tag:
        notes.append("Nonfinite TB values found (replaced with missing, NOT zero): "
                     + serialized(nonfinite_by_tag))
    scalar_df.replace([np.inf, -np.inf], np.nan, inplace=True)

    if cfg is None:
        notes.append("Only numeric traces available; weight settings, joint ordering, "
                     "optimizer config and group enabled flags are UNKNOWN")
    num_parameters = save_parameters(cfg, source, output / "training_parameters.csv")
    reward_terms = reward_table(cfg, scalar_df, notes)
    save_df(reward_terms, output / "reward_terms.csv")
    overview = build_run_overview(cfg, scalar_df, source)
    save_df(overview, output / "run_overview.csv")
    save_df(scalar_df, output / "training_scalars.csv", index=True)
    active_rewards = build_reward_frame(scalar_df, reward_terms, cfg, notes)
    save_df(active_rewards, output / "reward_components.csv", index=True)
    episode_df = build_episode_frame(scalar_df, cfg, notes)
    save_df(episode_df, output / "episode_rewards.csv", index=True)

    # Preserve the original schedule scalars plus the manifest of scheduled terms.
    schedule_df = scalar_df[[c for c in scalar_df if c.startswith("reward_schedule/")]]
    save_df(schedule_df, output / "reward_schedule.csv", index=True)
    plot_reward_dashboard(scalar_df, active_rewards, episode_df, reward_terms, cfg, output, window, dpi, pdf)
    plot_reward_components(scalar_df, reward_terms, output, window, dpi, pdf)
    plot_learning_diagnostics(scalar_df, cfg, output, window, dpi, pdf)
    plot_optimization_health(scalar_df, cfg, output, window, dpi, pdf)
    actor_plot = plot_actor_exploration(scalar_df, output, window, dpi, pdf)
    outcome = training_outcome(exp, tuned_pt) if exp and (tuned_pt or exp / "train/checkpoint_latest.pt").is_file() else {}
    selection_plot = plot_training_selection(exp, output, cfg, outcome, dpi, pdf)
    if outcome:
        (output / "model_selection.json").write_text(json.dumps(outcome, indent=2), encoding="utf-8")
        extra = pd.DataFrame([{"parameter": key, "value": serialized(value), "source": "checkpoint_links/control_status"}
                              for key, value in outcome.items() if key not in ("models", "control_status")])
        save_df(pd.concat([overview, extra], ignore_index=True), output / "run_overview.csv")

    tag_stats = []
    for tag, col in scalar_df.items():
        values = col.dropna()
        tag_stats.append({"tag": tag, "points": len(values),
                          "first_step": int(values.index[0]) if len(values) else "",
                          "last_step": int(values.index[-1]) if len(values) else "",
                          "first_value": float(values.iloc[0]) if len(values) else "",
                          "last_value": float(values.iloc[-1]) if len(values) else ""})
    save_df(pd.DataFrame(tag_stats), output / "scalar_coverage.csv")
    if cfg is not None:
        notes.extend([
            "Reward scalars are pre-weighted EMAs; scheduled weight transitions are "
            "already reflected in the log and should not be applied again.",
            "EMA sum approximates the enabled pre-dt per-step total, but may "
            "differ from true aggregate due to masks, different denominators "
            "and EMA lag across dynamic weights.",
            "train/stats/*/return represents completed-episode accumulations; "
            "cannot be compared directly to per-step EMAs.",
            "A run config reconstructs configured settings, not hardware "
            "driver/CPU utilization, actual parameter-update outcomes, checkpoint "
            "tensor values or unlogged online runtime changes.",
        ])

    finite_total = active_rewards["total_effective_reward_ema_approx"].dropna()
    info = {
        "experiment": str(exp) if exp else None,
        "tensorboard_directory": str(log_dir),
        "config_source": source,
        "config_reconstruction_level": "actual_run" if source.startswith("run_yaml:") or source.startswith("tensorboard:") else
                                        "prepared_only" if source.startswith("prepared_") else "none",
        "event_files": [{"path": str(f), "size_bytes": f.stat().st_size} for f in events.event_files],
        "num_scalar_series": len(scalar_df.columns),
        "num_scalar_steps_union": len(scalar_df),
        "first_step": int(scalar_df.index.min()),
        "last_step": int(scalar_df.index.max()),
        "num_parameters": num_parameters,
        "reward_term_count": len(reward_terms),
        "reward_effective_count": int(reward_terms.in_objective.sum()),
        "reward_effective_with_log": int(((reward_terms.in_objective == True) &
                                          (reward_terms.logged == True)).sum()),
        "total_ema_last": float(finite_total.iloc[-1]) if len(finite_total) else None,
        "total_ema_reconstruction_status": "available_approximate" if len(finite_total) else "unavailable",
        "actor_std_plot_created": actor_plot,
        "training_selection_plot_created": selection_plot,
        "training_outcome": outcome,
        "nonfinite_tag_counts": nonfinite_by_tag,
        "notices": list(dict.fromkeys(notes)),
    }
    (output / "analysis_summary.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    for warning in info["notices"]:
        print("[NOTE]", warning, file=sys.stderr)
    print("[DONE] TensorBoard analysis: ", output)
    print("  scalar series:", info["num_scalar_series"], "| update steps:", info["num_scalar_steps_union"])
    print("  configured reward terms:", info["reward_term_count"],
          "| enabled contributing:", info["reward_effective_count"])
    print("  config source:", source)
    print("  reconstructed total:", info["total_ema_reconstruction_status"])
    return info


def cli() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--exp", type=Path, help="Experiment root containing train/tensorboard")
    parser.add_argument("--log-dir", type=Path, help="TensorBoard event directory; overrides --exp")
    parser.add_argument("--config", type=Path, help="Actual train cfg.yaml; optional if stored in events")
    parser.add_argument("--tuned-pt", type=Path, help="Actual selected validation model; defaults to train/checkpoint_latest.pt")
    parser.add_argument("--output", type=Path, help="Output analysis directory (default EXP/analysis)")
    parser.add_argument("--smooth-window", type=int, default=DEFAULT_SMOOTH_WINDOW, help="Causal rolling-mean window")
    parser.add_argument("--dpi", type=int, default=160)
    parser.add_argument("--pdf", action="store_true", help="Also export vector PDF figures")
    parser.add_argument("--require-config", action="store_true", help="Fail if actual train cfg is unavailable")
    args = parser.parse_args()
    if not args.exp and not args.log_dir:
        parser.error("provide --exp or --log-dir")
    if args.smooth_window < 1 or not 60 <= args.dpi <= 600:
        parser.error("--smooth-window must be >= 1; --dpi must be in [60, 600]")
    exp = args.exp.expanduser().resolve() if args.exp else None
    log_dir = (args.log_dir.expanduser().resolve() if args.log_dir else exp / "train/tensorboard")
    output = (args.output.expanduser().resolve() if args.output else
              exp / "analysis" if exp else log_dir.parent / "analysis")
    print(f"[INFO] Reading TensorBoard: {log_dir}")
    events = load_tensorboard_events(log_dir)
    cfg, source, notes = read_training_config(exp, log_dir, events.config_text, args.config)
    if args.require_config and (cfg is None or source.startswith("prepared_")):
        raise RuntimeError("Actual training configuration not recoverable; --require-config specified")
    analyze(exp, log_dir, output, events, cfg, source, window=args.smooth_window,
            dpi=args.dpi, pdf=args.pdf, config_notes=notes,
            tuned_pt=args.tuned_pt.expanduser().resolve() if args.tuned_pt else None)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(cli())
    except (OSError, ValueError, RuntimeError, yaml.YAMLError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        raise SystemExit(2)
