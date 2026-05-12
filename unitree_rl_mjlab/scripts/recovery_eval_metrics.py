"""Helpers for L0_V2 recovery evaluation summaries."""

from __future__ import annotations

PASS_THRESHOLD_PCT = 50.0


def select_recovery_verdict(summary: dict[str, float]) -> str:
  """Select the recovery verdict from target-relative summary metrics."""
  root_near_target_pct = float(summary.get("root_near_target_5cm_success_pct", 0.0))
  upper_err_lt_5cm_pct = float(summary.get("upper_err_lt_5cm_success_pct", 0.0))
  body_err_lt_5cm_pct = float(summary.get("body_err_lt_5cm_success_pct", 0.0))

  if (
    root_near_target_pct >= PASS_THRESHOLD_PCT
    and upper_err_lt_5cm_pct >= PASS_THRESHOLD_PCT
  ):
    return "PASS_STANDING"
  if body_err_lt_5cm_pct >= PASS_THRESHOLD_PCT:
    return "PASS_TRACKING_RECOVERY"
  if root_near_target_pct >= PASS_THRESHOLD_PCT:
    return "PARTIAL_GETUP"
  return "NOT_YET"
