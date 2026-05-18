# L0_V2 Realistic Recovery Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make L0_V2 wo-estimation training recover more slowly and smoothly while preserving hardware-aware limits.

**Architecture:** Tune only the task configuration and add a repository-local launcher script. Keep the existing reward functions, rate-limited action term, and task IDs so checkpoints and CLI usage remain compatible.

**Tech Stack:** Python 3.11, mjlab, RSL-RL, unittest, shell launcher.

---

### Task 1: Recovery Config Tests

**Files:**
- Modify: `unitree_rl_mjlab/test_l0_v2_wo_estimation_tasks.py`

- [ ] Add tests that load `L0_V2-Stage-I-wo_estimation`, `L0_V2-Stage-II-wo_estimation`, and `L0_V2-Stage-III-wo_estimation`.
- [ ] Assert Stage I uses a 5.0 second tolerant termination window, 14.0 second episode length, stronger recovery action-rate penalty, and less-relaxed recovery power penalty.
- [ ] Assert Stage II and Stage III use a 4.0 second tolerant termination window.
- [ ] Run `conda run -n unitree_rl_mjlab python -m unittest test_l0_v2_wo_estimation_tasks.py -v` and confirm the new tests fail before implementation.

### Task 2: Recovery Config Implementation

**Files:**
- Modify: `unitree_rl_mjlab/src/tasks/tracking/tracking_standing_env_cfg.py`

- [ ] Update Stage I recovery tolerance and smoothing-oriented reward weights.
- [ ] Update Stage II and Stage III tolerant termination windows.
- [ ] Run the focused unittest and confirm it passes.

### Task 3: Training Launcher

**Files:**
- Create: `unitree_rl_mjlab/scripts/train_l0_v2_wo_estimation_stages.sh`

- [ ] Add a shell script with Stage I, II, and III commands using `src/assets/motions/l0_v2/dance1_subject2_feet_ground_best_mjlab_footlock_smooth.npz`.
- [ ] Make the script executable.
- [ ] Run `bash -n scripts/train_l0_v2_wo_estimation_stages.sh`.

### Task 4: Verification And Launch

- [ ] Run focused unittest.
- [ ] Run `python scripts/list_envs.py --keyword L0_V2`.
- [ ] Start Stage I in the background with `nohup`, writing logs under `unitree_rl_mjlab/logs/manual_launch/`.
