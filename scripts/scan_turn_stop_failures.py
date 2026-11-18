"""Memory-bounded phase scan for asymmetric L0 turn-stop failures."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing
import os
from pathlib import Path
import sys
import tempfile

# Keep every short-lived worker single-threaded. Process-level parallelism is
# bounded separately below.
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
  os.environ[variable] = "1"

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.diagnose_turn_stop import simulate


DEFAULT_RATES = (-.4, .4, -.6, .6, -.8, .8, -1., 1., -1.5, 1.5, -2., 2., -2.5, 2.5, -3.14, 3.14)
DEFAULT_DURATIONS = (.48, .8, 1., 1.5, 2., 2.5, 3., 4., 5.)


def _wrap_degrees(angle):
  return (angle + 180.0) % 360.0 - 180.0


def evaluate_case(job):
  """Run and reduce one case in the worker; never return rollout arrays."""
  policy, rate, turn_s = job
  summary, details = simulate(Path(policy), rate, turn_s, 0, False, 0.0, False)
  trace = details["trace"]
  qpos = details["qpos"]
  stop = 2.0 + turn_s
  settled = trace[:, 0] >= stop + 2.5
  if not settled.any():
    settled = trace[:, 0] >= stop + 2.0
  post = trace[:, 0] >= stop + 0.5

  foot_yaw = np.rad2deg(np.mean(trace[settled, 21:23], axis=0))
  hip_yaw = np.rad2deg(np.mean(qpos[settled][:, [9, 15]], axis=0))
  foot_diff = float(abs(_wrap_degrees(foot_yaw[0] - foot_yaw[1])))
  hip_diff = float(abs(hip_yaw[0] - hip_yaw[1]))
  com_y = float(np.mean(trace[settled, 16]))
  base_y = float(np.mean(trace[settled, 13]))
  post_foot_diff = abs(_wrap_degrees(np.rad2deg(trace[post, 21] - trace[post, 22])))

  return {
    **summary,
    "foot_yaw_deg": foot_yaw.tolist(),
    "foot_yaw_diff_deg": foot_diff,
    "post_peak_foot_yaw_diff_deg": float(np.max(post_foot_diff)),
    "hip_yaw_deg": hip_yaw.tolist(),
    "hip_yaw_diff_deg": hip_diff,
    "base_mid_y_m": base_y,
    "com_mid_y_m": com_y,
    "settled_contact_N": np.mean(trace[settled, 25:27], axis=0).tolist(),
    "asymmetric_stop": bool(min(abs(foot_yaw)) < 12.0 and max(abs(foot_yaw)) > 20.0),
    "off_center": bool(abs(com_y) > .025),
    "score": foot_diff + hip_diff + 400.0 * abs(com_y),
  }


def _atomic_write(path: Path, payload) -> None:
  path.parent.mkdir(parents=True, exist_ok=True)
  with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as stream:
    json.dump(payload, stream, indent=2)
    stream.write("\n")
    temporary = Path(stream.name)
  temporary.replace(path)


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--policy", type=Path, required=True)
  parser.add_argument("--output", type=Path, required=True)
  parser.add_argument("--max-workers", type=int, choices=(1, 2), default=1)
  parser.add_argument("--limit", type=int, help="Run only this many pending cases (safety test).")
  args = parser.parse_args()

  output = args.output.resolve()
  partial = output / "nominal_phase_scan.partial.json"
  final = output / "nominal_phase_scan.json"
  rows = json.loads(partial.read_text()) if partial.exists() else []
  completed = {(row["rate"], row["turn_s"]) for row in rows}
  jobs = [
    (str(args.policy.resolve()), rate, duration)
    for rate in DEFAULT_RATES
    for duration in DEFAULT_DURATIONS
    if (rate, duration) not in completed
  ]
  if args.limit is not None:
    jobs = jobs[:args.limit]

  # spawn avoids inheriting a large ONNX/MuJoCo address space. Recycling after
  # every task prevents native allocator/session growth across cases.
  context = multiprocessing.get_context("spawn")
  with ProcessPoolExecutor(
    max_workers=args.max_workers,
    mp_context=context,
    max_tasks_per_child=1,
  ) as pool:
    futures = {pool.submit(evaluate_case, job): job for job in jobs}
    for index, future in enumerate(as_completed(futures), 1):
      row = future.result()
      rows.append(row)
      _atomic_write(partial, rows)
      print(
        f"{index}/{len(jobs)} new; {len(rows)}/144 total: "
        f"yaw={row['rate']:g}, turn={row['turn_s']:g}, score={row['score']:.2f}",
        flush=True,
      )

  rows.sort(key=lambda row: row["score"], reverse=True)
  _atomic_write(final, rows)
  print(f"Saved {len(rows)} cases to {final}", flush=True)


if __name__ == "__main__":
  main()
