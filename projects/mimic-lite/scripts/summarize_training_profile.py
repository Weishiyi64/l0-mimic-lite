#!/usr/bin/env python3
"""Summarize opt-in train.py diagnostics without adding CPU and GPU durations.

Run with one or more <experiment>/profiling directories. --baseline compares
untraced full-iteration medians. Outputs summary.json remains untouched; this
script writes analysis.json with trace coverage, activity unions and hotspots.
"""

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path


def merge_intervals(intervals):
    merged = []
    for start, end in sorted(intervals):
        if end <= start:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged


def intersect(a, b):
    a, b = merge_intervals(a), merge_intervals(b)
    output = []
    i = j = 0
    while i < len(a) and j < len(b):
        start, end = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if end > start:
            output.append([start, end])
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return output


def duration(intervals):
    return sum(end-start for start, end in merge_intervals(intervals))


def cpu_operator_summary(events):
    """Exclusive elapsed operator scopes on one thread, including API waits."""
    totals = defaultdict(lambda: {"calls": 0, "self_host_ms": 0., "inclusive_host_ms": 0.})
    stack = []

    def finish():
        event, children = stack.pop()
        row = totals[event["name"]]
        row["calls"] += 1
        row["inclusive_host_ms"] += event["dur"]/1000
        row["self_host_ms"] += (event["dur"]-children)/1000
        if stack:
            stack[-1][1] += event["dur"]

    for event in sorted(events, key=lambda e: (e["ts"], -e["dur"])):
        while stack and stack[-1][0]["ts"]+stack[-1][0]["dur"] <= event["ts"]:
            finish()
        stack.append([event, 0.])
    while stack:
        finish()
    return sorted(({"name": name, **row} for name, row in totals.items()),
                  key=lambda e: -e["self_host_ms"])[:50]


def analyze_trace(trace):
    events = [e for e in trace.get("traceEvents", []) if e.get("ph") == "X" and e.get("dur", 0) > 0]
    roots = [e for e in events if e.get("name") == "phase::iteration"]
    if not roots:
        return {"error": "No phase::iteration ranges: trace is not attributable to complete updates"}
    main_tid = roots[0]["tid"]
    window = [(e["ts"], e["ts"]+e["dur"]) for e in roots]
    wall = duration(window)
    gpu = [e for e in events if e.get("cat") in {"kernel", "gpu_memcpy", "gpu_memset"}]
    apis = [e for e in events if e.get("tid") == main_tid and
            e.get("cat") in {"cuda_runtime", "cuda_driver"}]
    api_intervals = intersect([(e["ts"], e["ts"]+e["dur"]) for e in apis], window)
    gpu_intervals = intersect([(e["ts"], e["ts"]+e["dur"]) for e in gpu], window)
    sync = intersect([(e["ts"], e["ts"]+e["dur"]) for e in apis
                      if "synchronize" in e.get("name", "").lower()], window)
    launch = intersect([(e["ts"], e["ts"]+e["dur"]) for e in apis
                        if "launch" in e.get("name", "").lower()], window)
    scopes = sorted([e for e in events if e.get("tid") == main_tid and
                     e.get("name", "").startswith("phase::")], key=lambda e: (e["ts"], -e["dur"]))
    position, stack, correlation = 0, [], {}
    api_stages = defaultdict(lambda: {"calls": 0, "all": [], "sync": [], "launch": []})
    for api in sorted(apis, key=lambda e: e["ts"]):
        while position < len(scopes) and scopes[position]["ts"] <= api["ts"]:
            scope = scopes[position]
            while stack and stack[-1]["ts"]+stack[-1]["dur"] <= scope["ts"]:
                stack.pop()
            stack.append(scope)
            position += 1
        while stack and stack[-1]["ts"]+stack[-1]["dur"] <= api["ts"]:
            stack.pop()
        key = api.get("args", {}).get("correlation")
        path = tuple(e["name"].removeprefix("phase::") for e in stack)
        if key is not None:
            correlation[key] = path
        intervals = intersect([(api["ts"], api["ts"]+api["dur"])], window)
        if intervals:
            row = api_stages[path]
            row["calls"] += 1
            row["all"].extend(intervals)
            if "synchronize" in api.get("name", "").lower():
                row["sync"].extend(intervals)
            if "launch" in api.get("name", "").lower():
                row["launch"].extend(intervals)
    attributed = defaultdict(list)
    kernels = defaultdict(lambda: {"calls": 0, "accumulated_ms": 0.})
    for event in gpu:
        interval = (event["ts"], event["ts"]+event["dur"])
        path = correlation.get(event.get("args", {}).get("correlation"), ())
        attributed[path].extend(intersect([interval], window))
        item = kernels[event.get("name", "unknown")]
        item["calls"] += 1
        item["accumulated_ms"] += event["dur"]/1000
    known = [interval for path, intervals in attributed.items() if path for interval in intervals]
    return {"iterations": len(roots), "host_wall_ms": wall/1000,
            "main_thread_cuda_api_ms": duration(api_intervals)/1000,
            "main_thread_outside_cuda_api_ms": (wall-duration(api_intervals))/1000,
            "explicit_sync_api_ms": duration(sync)/1000, "launch_api_ms": duration(launch)/1000,
            "gpu_activity_events": len(gpu),
            "gpu_busy_ms": duration(gpu_intervals)/1000 if gpu else None,
            "gpu_busy_wall_percent": 100*duration(gpu_intervals)/wall if gpu else None,
            "gpu_outside_host_iteration_ms": (duration([(e["ts"], e["ts"]+e["dur"]) for e in gpu])-
                                             duration(gpu_intervals))/1000 if gpu else None,
            "gpu_active_during_cuda_api_ms": duration(intersect(gpu_intervals, api_intervals))/1000 if gpu else None,
            "gpu_graph_launch_calls": sum("graphlaunch" in e.get("name", "").lower() for e in apis),
            "gpu_attributed_busy_ms": duration(known)/1000 if gpu else None,
            "gpu_by_host_stage": [{"path": list(path), "busy_ms": duration(intervals)/1000}
                                  for path, intervals in sorted(attributed.items())],
            "main_thread_api_by_host_stage": [{"path": list(path), "calls": row["calls"],
                "api_ms": duration(row["all"])/1000, "sync_api_ms": duration(row["sync"])/1000,
                "launch_api_ms": duration(row["launch"])/1000} for path, row in sorted(api_stages.items())],
            "top_gpu_events": sorted(({"name": name, **item} for name, item in kernels.items()),
                                     key=lambda e: -e["accumulated_ms"])[:25],
            "top_main_thread_cpu_operators": cpu_operator_summary(
                [e for e in events if e.get("tid") == main_tid and e.get("cat") == "cpu_op"]),
            "coverage": "GPU events present; check simulation_step attribution for Warp/graph coverage" if gpu else
                        "GPU activities absent: device times unknown, not zero",
            "semantics": "Activity intervals are unions clipped to host iteration ranges. "
                         "API subsets and CPU/GPU overlap are not additive. GPU stage rows can overlap. "
                         "Host time outside CUDA APIs includes Python/native dispatch and OS waits. "
                         "Operator self-host times exclude nested CPU operators but include CUDA API waits. "
                         "Explicit synchronization API durations can wait for earlier stages' device work."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", nargs="+", type=Path)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    baseline = json.loads((args.baseline / "summary.json").read_text()) if args.baseline else None
    for folder in args.directories:
        summary = json.loads((folder / "summary.json").read_text())
        output = {"traces": {}, "baseline_median_wall_s": baseline["wall_s"]["median"] if baseline else None}
        if baseline and summary["wall_s"]:
            output["timing_overhead_percent"] = 100*(summary["wall_s"]["median"]/baseline["wall_s"]["median"]-1)
        for name in summary["traces"]:
            with gzip.open(folder / name, "rt") as stream:
                output["traces"][name] = analyze_trace(json.load(stream))
            operators = output["traces"][name].get("top_main_thread_cpu_operators", [])
            lines = ["Main-thread operator elapsed time, excluding child CPU operators; includes CUDA API waits.",
                     "self_host_ms  inclusive_host_ms  calls  operator"]
            lines.extend(f"{op['self_host_ms']:.4f}  {op['inclusive_host_ms']:.4f}  {op['calls']}  {op['name']}"
                         for op in operators)
            suffix = name.removeprefix("trace_").removesuffix(".json.gz")
            (folder / f"operators_{suffix}.txt").write_text("\n".join(lines)+"\n")
        records = [json.loads(line) for line in (folder / "iterations.jsonl").read_text().splitlines()]
        traced = [r["wall_s"] for r in records if r["phase"] == "trace" and not r["error"]]
        if traced and summary["wall_s"]:
            import statistics
            output["trace_overhead_percent"] = 100*(statistics.median(traced)/summary["wall_s"]["median"]-1)
        (folder / "analysis.json").write_text(json.dumps(output, indent=2, allow_nan=False)+"\n")
        print(folder, "measured", summary["measured_iterations"], "wall median", summary["wall_s"],
              "timing overhead %", output.get("timing_overhead_percent"),
              "trace overhead %", output.get("trace_overhead_percent"))
        for name, trace in output["traces"].items():
            print(name, {k: trace.get(k) for k in ("gpu_busy_wall_percent", "main_thread_cuda_api_ms",
                                                  "explicit_sync_api_ms", "gpu_graph_launch_calls", "coverage")})


if __name__ == "__main__":
    main()
