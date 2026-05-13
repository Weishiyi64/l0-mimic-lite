# Stage III as DAgger Distillation (replacing weight-slicing)

Date: 2026-05-13

## Motivation

Current stage III pipeline loads the 60k-iter stage II checkpoint and surgically deletes columns of `actor.mlp.0.weight` corresponding to `motion_anchor_pos_b` (3d) and `base_lin_vel` (3d) — the two observations that are not observable on the deployment robot. This is equivalent to feeding zeros to the stage II network for those features and then continuing PPO. The forced activation-distribution shift at iteration 0 of stage III burns useful policy structure before PPO can adapt.

We replace stage III with DAgger-style distillation: a fresh 114d student actor learns to imitate the deterministic mean action of the frozen 120d stage II teacher. No PPO afterwards. The student is the final deployment policy.

## Locked design decisions

| Decision | Choice |
| --- | --- |
| Role | Pure distillation, **replaces** stage III RL |
| Rollout policy | DAgger, β linearly anneals 1.0→0.0 over first 60% of training |
| Loss | MSE on teacher deterministic mean action |
| Budget | 10,000 iterations |
| Student init | Random (fresh) |
| Teacher checkpoint | Passed via `--teacher-checkpoint <path.pt>` CLI flag |

## Architecture

### Environment

New env-cfg function `l0_v2_flat_tracking_standing_env_cfg_stage_III_distill(play=False)`. Built from `make_tracking_standing_env_cfg_1307_stage_II` (same physics, rewards, terminations as stages II/III) but with two actor-side observation groups:

- `actor` — **114d**, identical to stage III's actor obs (drops `motion_anchor_pos_b` and `base_lin_vel`). This is the student's input. Stays 114d at both train and play time so student inference is uniform.
- `teacher_actor` — **120d**, identical to stage II's actor obs. Train-only; dropped from `play_env_cfg`.
- `critic` — unchanged (kept for compatibility with rsl_rl plumbing; not used by distillation).

### Runner: `MotionDistillRunner`

New file `src/tasks/tracking/rl/distill_runner.py`. Standalone class (does NOT subclass `MjlabOnPolicyRunner`; the PPO machinery is irrelevant). Public interface compatible with `train.py`:

```python
MotionDistillRunner(env, train_cfg, log_dir, device, *, teacher_checkpoint: str)
  .learn(num_learning_iterations, init_at_random_ep_len=True)
  .save(path)
  .load(path)  # student-only resume (no teacher slot)
  .get_inference_policy(device=None)
  .export_policy_to_onnx(path, filename)
  .export_motion_policy_to_onnx(path, filename)  # same shape as MotionTrackingOnPolicyRunner
  .add_git_repo_to_log(file)
```

Internal state:

- `self.teacher: nn.Module` — frozen MLP, `obs_normalizer` + `mlp`, 120d input. Reconstructed from teacher checkpoint's `actor_state_dict`. Set to `eval()`, `requires_grad_(False)`.
- `self.student: MLPModel` — rsl_rl `MLPModel` over the `actor` (114d) obs group, hidden dims taken from `train_cfg["actor"]`. Has its own `obs_normalizer` (updated on the fly).
- `self.optimizer` — Adam on student params, lr from `train_cfg["algorithm"]["learning_rate"]` (default fall-back 1e-3 if absent).
- `self.beta_anneal_iters = int(0.6 * num_learning_iterations)` — computed at `.learn(...)`.

### Training loop

For each iteration `it` of `num_learning_iterations`:

1. Compute β: `beta = max(0.0, 1.0 - it / max(beta_anneal_iters, 1))`.
2. Rollout for `cfg["num_steps_per_env"]` steps with `torch.inference_mode()`:
   - `obs_student = obs["actor"]` (114d)
   - `obs_teacher = obs["teacher_actor"]` (120d)
   - `teacher_action = teacher(obs_teacher)` (deterministic mean, detached)
   - `student_action = student(obs_student, stochastic_output=False).detach()`
   - Per-env Bernoulli mask `use_teacher ~ Bernoulli(beta)` shape `(num_envs,)`
   - `env_action = where(use_teacher[:, None], teacher_action, student_action)`
   - Step env. Append `(obs_student_cpu_or_device, teacher_action.detach())` to a rolling buffer.
   - Update student `obs_normalizer` running stats with the new `obs_student`.
3. Update phase: K = `cfg["algorithm"]["num_learning_epochs"]` (default 5) epochs over buffer with `cfg["algorithm"]["num_mini_batches"]` (default 4) minibatches:
   - For each minibatch `(obs_b, target_b)`:
     - `pred = student(obs_b)` (deterministic mean output)
     - `loss = mse(pred, target_b)`
     - backward, clip grad (max_grad_norm=1.0), optimizer step
4. Logging — print + tensorboard / wandb if available:
   - `loss/behavior` (mean MSE this iter)
   - `dagger/beta`
   - `dagger/teacher_drive_frac` (fraction of stepped actions that were teacher's this iter)
   - `action/student_norm`, `action/teacher_norm`
   - `episode/reward_mean`, `episode/length_mean` (from env extras, just for visibility — not used in loss)
5. Checkpoint every `cfg["save_interval"]` iters. Final checkpoint at end.

### Buffer

In-memory tensor buffer sized `(num_steps_per_env, num_envs, *)`. Cleared after each iteration. Same shape pattern rsl_rl's RolloutStorage uses, but trimmed to what BC needs (just `obs_student` and `target_action`).

### Checkpoint format

```python
{
  "student_state_dict": <student.state_dict()>,
  "optimizer_state_dict": <optimizer.state_dict()>,
  "iter": int,
  "infos": {"env_state": {"common_step_counter": int}},
  # teacher intentionally NOT saved — it's frozen and external.
}
```

`load(path)` restores student + optimizer + iter for mid-run resume. Teacher is always re-loaded from `--teacher-checkpoint` on startup; the runner refuses to start if not provided.

### Teacher reconstruction

Teacher checkpoint comes from stage II PPO and contains:
- `actor_state_dict` with keys `obs_normalizer._mean/_var/_std`, `mlp.0.weight/bias`, ..., `mlp.6.weight/bias`, `distribution.std_param`.

We do NOT need the distribution — teacher is used deterministically. Build a plain `MLPModel` with the same hidden dims and obs_normalization=True over the `teacher_actor` group, then `teacher.load_state_dict(teacher_actor_state_dict, strict=False)` (strict=False to tolerate the missing distribution scalar; the deterministic forward path doesn't use it).

### Slicing safety

In `make_env_cfg`, the `teacher_actor` group is constructed by **including** the same term cfgs as the original 120d actor (copied verbatim, same noise model). The `actor` group is constructed by **excluding** `motion_anchor_pos_b` and `base_lin_vel` by name. If a future change renames a term and we forget to update, the env-cfg builder will assert the two names exist in the source dict before excluding them, so the failure is immediate and obvious. No hardcoded indices.

## Task registration

In `src/tasks/tracking/config/l0_v2/__init__.py`, add:

```python
register_mjlab_task(
  task_id="L0_V2-Stage-III-Distill",
  env_cfg=l0_v2_flat_tracking_standing_env_cfg_stage_III_distill(),
  play_env_cfg=l0_v2_flat_tracking_standing_env_cfg_stage_III_distill(play=True),
  rl_cfg=l0_v2_tracking_ppo_runner_cfg(),  # reused; algorithm.learning_rate etc. consumed
  runner_cls=MotionDistillRunner,
)
```

The existing `L0_V2-Stage-III` and `L0_V2-Stage-III-NoAnchorPosLinVelActor` registrations stay untouched for now (rollback / A-B comparison). The weight-slicing code in `runner.py` lines 18–86 gets a `# TODO(distill): remove after distill validated` marker; we delete it in a follow-up once distillation is confirmed working.

## Train entry

`scripts/train.py` gets a new optional flag `--teacher-checkpoint` on `TrainConfig` (default `None`). The flag is passed to `runner_cls` via `runner_kwargs={"teacher_checkpoint": ...}` only when set. `MotionTrackingOnPolicyRunner` ignores it (we won't pass it for PPO tasks). `MotionDistillRunner` consumes it and raises if absent.

Override `num_steps_per_env` and `max_iterations` for distillation via CLI:
- `--agent.num-steps-per-env=24` (keep as-is)
- `--agent.max-iterations=10000`

## Three-stage script

`scripts/run_l0_v2_three_stages.sh` stage 3 line changes from:

```bash
run_stage "stage3" "L0_V2-Stage-III" --agent.resume=True || exit $?
```

to:

```bash
# Locate latest stage2 checkpoint as teacher
STAGE2_CKPT="$(find ${LOG_ROOT} -name 'model_*.pt' -newer "${PIPELINE_LOG_DIR}/stage2.log" | sort -V | tail -1)"
run_stage "stage3_distill" "L0_V2-Stage-III-Distill" \
  --teacher-checkpoint="${STAGE2_CKPT}" \
  --agent.max-iterations=10000 || exit $?
```

(Exact `STAGE2_CKPT` discovery logic refined during implementation to match the existing per-stage log dir convention.)

## Testing

Smoke test `tests/test_l0_v2_stage3_distill.py`:

1. Construct `l0_v2_flat_tracking_standing_env_cfg_stage_III_distill()`, assert `actor` group is 114d and `teacher_actor` group is 120d.
2. Construct `l0_v2_flat_tracking_standing_env_cfg_stage_III_distill(play=True)`, assert `teacher_actor` is absent.
3. Construct an `MotionDistillRunner` with a *synthetic* teacher checkpoint (random weights with the right shapes), step env for ≥2 iterations with `num_steps_per_env=4`, assert student loss is finite and finishes, and that checkpoint round-trip (`save` → new runner → `load`) preserves student weights bit-for-bit.

## Out of scope

- Removing the existing `migrate_actor_obs_state_dict` / `_migrate_loaded_actor_if_needed` code in `runner.py`. We keep it during the validation window; it's not on any code path that `L0_V2-Stage-III-Distill` triggers.
- Distillation + PPO hybrid. Confirmed out of scope by the user.
- Critic distillation. Student deploys policy only; no critic needed.
