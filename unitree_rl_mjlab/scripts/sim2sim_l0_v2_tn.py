"""MuJoCo sim2sim evaluator for L0_V2 policies with TN-curve torque limits.

This entry point reuses ``sim2sim_l0_v2.py`` and changes only the default
actuator limiting mode. Use the base script when you want the legacy constant
per-joint torque limits.
"""

from __future__ import annotations

from pathlib import Path
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
  sys.path.insert(0, str(SCRIPT_DIR))

from sim2sim_l0_v2 import _parser as _base_parser
from sim2sim_l0_v2 import run


def _parser():
  parser = _base_parser()
  parser.set_defaults(tn_limits=True)
  return parser


def main() -> None:
  run(_parser().parse_args())


if __name__ == "__main__":
  main()
