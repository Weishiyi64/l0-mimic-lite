"""Aggregate the 2x2x2 TN-curve comparison summaries into markdown tables."""
import json
from pathlib import Path

ROOT = Path("logs/l0_v2_tn_compare")
POLS = ["before", "after"]      # 59998 vs 69997
TNS = ["symmetric", "quadrant"]  # old vs new TN clip

def load(pol, tn, mode):
    p = ROOT / f"{pol}_{tn}_{mode}" / "summary.json"
    return json.load(open(p)) if p.exists() else None

def g(s, k):
    return s.get(k) if s else None

def fmt(v, nd=4):
    return "n/a" if v is None else f"{v:.{nd}f}"

def label(pol, tn):
    tag = {"before": "59998", "after": "69997"}[pol]
    return f"{pol}({tag}) / {tn}"

# ---- Tracking-quality + motor table ----
print("### Tracking mode (steady-state = last 50 steps)\n")
cols = [
    ("reward_last_50_mean", "reward↑"),
    ("body_pos_err_last_50_mean", "body_pos_err↓"),
    ("body_rot_err_last_50_mean", "body_rot_err↓"),
    ("joint_pos_err_last_50_mean", "jpos_err↓"),
    ("anchor_pos_err_last_50_mean", "anchor_pos↓"),
    ("done_pct_over_steps_envs", "done%↓"),
]
hdr = "| policy / TN | " + " | ".join(c[1] for c in cols) + " |"
print(hdr); print("|" + "---|" * (len(cols) + 1))
for pol in POLS:
    for tn in TNS:
        s = load(pol, tn, "tracking")
        row = [fmt(g(s, c[0])) for c in cols]
        print(f"| {label(pol, tn)} | " + " | ".join(row) + " |")

print("\n### Motor / TN-curve stress (tracking mode)\n")
mcols = [
    ("torque_max_limit_ratio", "τ_max/lim"),
    ("torque_over_limit_pct", "τ_over%"),
    ("torque_sat95_pct", "τ_sat95%"),
    ("overspeed_pct_all_samples", "ovspd%"),
    ("active_overspeed_pct_all_samples", "act_ovspd%"),
    ("passive_overspeed_pct_all_samples", "pass_ovspd%"),
    ("target_rate_over_limit_pct", "rate_over%"),
    ("mechanical_power_abs_max_limit_ratio", "P_max/lim"),
]
hdr = "| policy / TN | " + " | ".join(c[1] for c in mcols) + " |"
print(hdr); print("|" + "---|" * (len(mcols) + 1))
for pol in POLS:
    for tn in TNS:
        s = load(pol, tn, "tracking")
        row = [fmt(g(s, c[0]), 4) for c in mcols]
        print(f"| {label(pol, tn)} | " + " | ".join(row) + " |")

# ---- Recovery table ----
print("\n### Recovery mode (get-up)\n")
rcols = [
    ("reward_last_50_mean", "reward↑"),
    ("final_standing_success_pct", "stand_final%↑"),
    ("ever_standing_success_pct", "stand_ever%↑"),
    ("final_roll_success_pct", "roll_final%↑"),
    ("final_height_ratio_mean", "height_ratio↑"),
    ("done_pct_over_steps_envs", "done%"),
]
hdr = "| policy / TN | " + " | ".join(c[1] for c in rcols) + " |"
print(hdr); print("|" + "---|" * (len(rcols) + 1))
for pol in POLS:
    for tn in TNS:
        s = load(pol, tn, "recovery")
        row = [fmt(g(s, c[0])) for c in rcols]
        print(f"| {label(pol, tn)} | " + " | ".join(row) + " |")
