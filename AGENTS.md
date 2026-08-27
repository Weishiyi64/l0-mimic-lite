# Agent notes

This is an L0 motion-imitation fork. Train, play, and eval through `projects/mimic-lite/scripts/`. Usage is in `README.md`.

- Default task: `tracking-base-l0`, motion `l0/filtered_v1`, backend `mjlab`.
- Put experiment logs under `projects/mimic-lite/experiments/<date>_<name>/`. Do not use `projects/hdmi/`.
- Before launch, check GPU occupancy. Do not overlap running jobs.
- Local assets: set `HF_HUB_OFFLINE=1`, `HF_HUB_DISABLE_TELEMETRY=1`, and `MIMIC_LITE_LOCAL_ASSETS_ONLY=1`.
- Match existing Python/Hydra style. Prefer a small smoke (`num_envs=16`, `total_iters=2`, `wandb.mode=disabled`) over a full train when checking a change.
- Keep commits short and specific.

## Coding taste

- Use Linus-style good taste: prefer the simplest correct design with the fewest concepts, branches, and moving parts.
- Eliminate special cases through better data structures and control flow instead of piling on conditionals or abstractions.
- Add an abstraction only when it reduces total complexity; keep straightforward code straightforward.
