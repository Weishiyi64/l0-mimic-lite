"""Opt-in host stage accounting and bounded CPU/CUDA traces.

Stage durations measure host elapsed time, including any CUDA waits. They are
not CPU instruction time or device execution time. No synchronization is added.
"""

from collections import defaultdict
from contextlib import contextmanager, nullcontext
import gzip
import json
import logging
import os
from pathlib import Path
import shutil
import statistics
import time

import torch

from .profiling import ScopedTimer


def distribution(values):
    values = sorted(values)
    if not values:
        return None
    index = .95 * (len(values) - 1)
    lo = int(index)
    p95 = values[lo] + (values[min(lo + 1, len(values) - 1)] - values[lo]) * (index - lo)
    return {"mean": statistics.mean(values), "median": statistics.median(values),
            "p95": p95, "min": values[0], "max": values[-1]}


class StageRecorder:
    """Account each invocation by its actual call path, including repeated scopes."""

    def __init__(self, trace=False, nvtx=False):
        self.trace, self.nvtx = trace, nvtx
        self.stack = []
        self.rows = defaultdict(lambda: {"calls": 0, "inclusive_s": 0., "exclusive_s": 0.})

    def enter(self, name, timestamp):
        path = tuple(frame[0] for frame in self.stack) + (name,)
        annotation = torch.profiler.record_function("phase::" + name) if self.trace else nullcontext()
        annotation.__enter__()
        if self.nvtx:
            torch.cuda.nvtx.range_push(name)
        self.stack.append([name, timestamp, 0., path, annotation])

    def exit(self, name, timestamp):
        frame = self.stack.pop()
        if frame[0] != name:
            raise RuntimeError(f"Unbalanced diagnostic scope: {name}, expected {frame[0]}")
        elapsed = timestamp - frame[1]
        row = self.rows[frame[3]]
        row["calls"] += 1
        row["inclusive_s"] += elapsed
        row["exclusive_s"] += elapsed - frame[2]
        if self.stack:
            self.stack[-1][2] += elapsed
        if self.nvtx:
            torch.cuda.nvtx.range_pop()
        frame[4].__exit__(None, None, None)

    def result(self):
        if self.stack:
            raise RuntimeError("Unclosed diagnostic scopes")
        return [{"path": list(path), **row} for path, row in self.rows.items()]


class IterationProfiler:
    def __init__(self, options=None, directory="profiling", *, device="cpu"):
        options = options or {}
        self.enabled = bool(options.get("enabled", False))
        self.records, self.traces = [], []
        self.index = 0
        self.profiler = None
        self.directory = Path(directory)
        if not self.enabled:
            return
        self.stages = bool(options.get("stages", True))
        self.nvtx = bool(options.get("nvtx", False))
        self.warmup = int(options.get("warmup_iters", 20))
        self.measure = int(options.get("measure_iters", 30))
        self.trace_iters = int(options.get("trace_iters", 0))
        self.windows = int(options.get("trace_windows", 2))
        self.gap = int(options.get("trace_gap_iters", 3))
        if min(self.warmup, self.trace_iters, self.windows, self.gap) < 0 or self.measure < 1:
            raise ValueError("Profiling needs nonnegative windows/warmup and positive measure_iters")
        if os.environ.get("AA_PROFILE_SYNC_TIMERS", "0").lower() in {"1", "true", "yes", "on"}:
            raise ValueError("Disable AA_PROFILE_SYNC_TIMERS for asynchronous profiling")
        self.cuda = torch.device(device).type == "cuda"
        if self.trace_iters and self.windows:
            if self.cuda and torch.profiler.ProfilerActivity.CUDA not in torch.profiler.supported_activities():
                raise RuntimeError("CUDA profiler activity is unavailable; cannot report GPU coverage")
        self.directory.mkdir(parents=True, exist_ok=False)
        self.options = {"enabled": True, "stages": self.stages, "nvtx": self.nvtx,
                        "warmup_iters": self.warmup, "measure_iters": self.measure,
                        "trace_iters": self.trace_iters, "trace_windows": self.windows,
                        "trace_gap_iters": self.gap}

    def _phase(self, index):
        if index < self.warmup:
            return "warmup", None, False
        if index < self.warmup + self.measure:
            return "measure", None, False
        offset = index - self.warmup - self.measure
        period = self.trace_iters + self.gap
        if self.trace_iters and self.windows and period:
            window, step = divmod(offset, period)
            if window < self.windows and step < self.trace_iters:
                return "trace", window, step + 1 == self.trace_iters
        return "outside", None, False

    def iteration(self, iteration):
        return self._iteration(iteration) if self.enabled else nullcontext()

    def mark_incomplete(self, reason):
        """Do not count a guard-triggered loop break as a completed update."""
        if self.enabled:
            self._iteration_error = reason

    @contextmanager
    def _iteration(self, iteration):
        phase, window, last = self._phase(self.index)
        self.index += 1
        if phase == "trace" and self.profiler is None:
            activities = [torch.profiler.ProfilerActivity.CPU]
            if self.cuda:
                activities.append(torch.profiler.ProfilerActivity.CUDA)
            self.profiler = torch.profiler.profile(activities=activities, record_shapes=False,
                                                  with_stack=False, profile_memory=False)
            self.profiler.start()
            logging.info("Profiling trace window %s started", window)
        record = StageRecorder(trace=phase == "trace", nvtx=self.nvtx)
        previous = ScopedTimer._observer
        if previous is not None:
            raise RuntimeError("A diagnostic observer is already installed")
        if (self.stages and phase == "measure") or phase == "trace":
            ScopedTimer._observer = record
        wall_start, cpu_start = time.perf_counter(), time.thread_time()
        self._iteration_error = None
        error = None
        try:
            with ScopedTimer("iteration"):
                yield
        except BaseException as exc:
            error = type(exc).__name__
            raise
        finally:
            wall_end, cpu_end = time.perf_counter(), time.thread_time()
            ScopedTimer._observer = previous
            stage_rows = record.result()
            error = error or self._iteration_error
            self.records.append({"iteration": iteration, "phase": phase, "trace_window": window,
                                 "wall_s": wall_end-wall_start, "main_thread_cpu_s": cpu_end-cpu_start,
                                 "error": error, "stages": stage_rows,
                                 "outside_scopes_s": wall_end-wall_start-sum(s["exclusive_s"] for s in stage_rows)})
            if last or error:
                self._stop_trace(window)

    def _stop_trace(self, window):
        if self.profiler is None:
            return
        profiler, self.profiler = self.profiler, None
        profiler.stop()
        path = self.directory / f"trace_{window}.json"
        profiler.export_chrome_trace(str(path))
        with path.open("rb") as source, gzip.open(str(path) + ".gz", "wb") as target:
            shutil.copyfileobj(source, target)
        path.unlink()
        # Decode/aggregate operators offline. key_averages() expands every CUDA
        # graph node into Python events and can dominate diagnostic shutdown.
        self.traces.append(str(path.name) + ".gz")

    def close(self):
        if not self.enabled:
            return
        self._stop_trace("partial")
        with (self.directory / "iterations.jsonl").open("w") as stream:
            for row in self.records:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
        rows = [r for r in self.records if r["phase"] == "measure" and not r["error"]]
        wall = sum(r["wall_s"] for r in rows)
        paths = {tuple(s["path"]) for r in rows for s in r["stages"]}
        stages = []
        for path in sorted(paths):
            samples = [next((s for s in r["stages"] if tuple(s["path"]) == path),
                            {"inclusive_s": 0., "exclusive_s": 0., "calls": 0}) for r in rows]
            exclusive = sum(s["exclusive_s"] for s in samples)
            stages.append({"path": list(path), "calls": sum(s["calls"] for s in samples),
                           "inclusive_s_per_iteration": distribution([s["inclusive_s"] for s in samples]),
                           "exclusive_s_per_iteration": distribution([s["exclusive_s"] for s in samples]),
                           "exclusive_wall_percent": 100*exclusive/wall if wall else None})
        if rows:
            remaining = [r["outside_scopes_s"] for r in rows]
            stages.append({"path": ["outside_scopes"], "calls": len(rows),
                           "inclusive_s_per_iteration": distribution(remaining),
                           "exclusive_s_per_iteration": distribution(remaining),
                           "exclusive_wall_percent": 100*sum(remaining)/wall if wall else None})
        trace_counts = {window: sum(r["phase"] == "trace" and r["trace_window"] == window and not r["error"]
                                    for r in self.records) for window in range(self.windows)}
        traces_complete = not self.trace_iters or (len(self.traces) == self.windows and
                            all(count == self.trace_iters for count in trace_counts.values()))
        summary = {"options": self.options, "measured_iterations": len(rows),
                   "complete": len(rows) == self.measure and traces_complete,
                   "wall_s": distribution([r["wall_s"] for r in rows]),
                   "main_thread_cpu_s": distribution([r["main_thread_cpu_s"] for r in rows]),
                   "stages": stages, "traces": self.traces,
                   "semantics": "Host elapsed scopes include CUDA waits. Exclusive scopes exclude children. "
                                "CPU/GPU overlap is separate; main-thread CPU can include driver spinning. "
                                "Warmup and trace windows are excluded from stage percentages. "
                                "Profiler start/stop/export and diagnostic file writes are outside iteration wall time."}
        (self.directory / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
