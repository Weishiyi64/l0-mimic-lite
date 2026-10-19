"""First-episode physical metrics for optional model selection.

All errors are nonnegative physical distances/angles, not rewards or EMA.
The capture callback runs after command/sensor updates and before auto-reset,
so the failing terminal frame cannot be replaced by a fresh episode's state.
"""

from __future__ import annotations

import torch

from active_adaptation.utils.math import quat_angle_magnitude, quat_conjugate, quat_mul
from .training_control import ERROR_KEYS, ENDPOINT_KEYS


class FirstEpisodeMetrics:
    def __init__(self, num_envs: int, motion_lengths: torch.Tensor):
        self.lengths = motion_lengths.reshape(num_envs).float().clamp_min(1)
        self.active = torch.ones(num_envs, dtype=torch.bool, device=self.lengths.device)
        self.steps = torch.zeros_like(self.lengths)
        self.completed = torch.zeros_like(self.active)
        self.abnormal = torch.zeros_like(self.active)
        self.sums = {}
        self.termination_counts = {}

    def update(self, values: dict, done: torch.Tensor, causes: dict):
        active = self.active.clone()
        for key, value in values.items():
            value = value.reshape_as(self.steps)
            if not torch.isfinite(value[active]).all():
                raise FloatingPointError(f"Non-finite first-episode metric: {key}")
            self.sums.setdefault(key, torch.zeros_like(self.steps))
            self.sums[key].add_(torch.where(active, value, 0.0))
        self.steps.add_(active.float())
        newly_done = done.reshape_as(active).bool() & active
        timeout = causes.get("motion_timeout", torch.zeros_like(active)).reshape_as(active).bool()
        other = torch.zeros_like(active)
        for name, cause in causes.items():
            cause = cause.reshape_as(active).bool()
            self.termination_counts[name] = self.termination_counts.get(name, 0) + int((cause & newly_done).sum())
            if name != "motion_timeout":
                other |= cause
        normal = newly_done & timeout & ~other
        self.completed |= normal
        self.abnormal |= newly_done & ~normal
        self.active &= ~newly_done

    def summary(self) -> dict:
        missing = set((*ERROR_KEYS, *ENDPOINT_KEYS)) - set(self.sums)
        if missing or (self.steps <= 0).any():
            raise ValueError(f"Missing physical metric evidence: {sorted(missing)}")
        result = {key: float((value / self.steps.clamp_min(1)).mean())
                  for key, value in self.sums.items()}
        result.update(completion_rate=float(self.completed.float().mean()),
                      abnormal_termination_rate=float(self.abnormal.float().mean()),
                      unfinished_rate=float(self.active.float().mean()),
                      progress=float((self.steps / self.lengths).clamp(max=1).mean()),
                      first_episode_steps_mean=float(self.steps.mean()),
                      num_envs=len(self.steps),
                      termination_causes={name: count / len(self.steps)
                                          for name, count in self.termination_counts.items()})
        return result


class PhysicalMetricCapture:
    def __init__(self, env):
        from active_adaptation.envs.utils import find_bodies
        from mimic_lite.tasks.rewards.track import fk_l0_neck_roll_pose, l0_hand_endpoint_pos_exp

        self.head_pose = fk_l0_neck_roll_pose
        self.env = env
        self.command = env.command_manager
        command = self.command
        self.root_index = command.tracking_body_names.index(command.root_body_name)
        self.neck_indices = [command.tracking_joint_names.index(name) for name in
                             ("neck_yaw_joint", "neck_pitch_joint", "neck_roll_joint")]
        head_ids, _ = find_bodies(command.asset, ["neck_roll_link"])
        if len(head_ids) != 1:
            raise ValueError("Expected one L0 head body")
        self.head_index = head_ids[0]
        self.hands = l0_hand_endpoint_pos_exp(
            env, hand_body_names=["left_elbow_roll_link", "right_elbow_roll_link"],
            arm_joint_names=["left_shoulder_pitch_joint", "left_shoulder_roll_joint",
                             "left_elbow_roll_joint", "right_shoulder_pitch_joint",
                             "right_shoulder_roll_joint", "right_elbow_roll_joint"],
            sigma=1.0, weight=0.0, enabled=False)
        self.upper_body_kinematics = self.hands.upper_body_kinematics
        self.values = None

    def __call__(self):
        command = self.command
        target_pos, target_quat = self.hands._target_endpoint_pose()
        actual_pos, actual_quat = self.hands._robot_endpoint_pose()
        step = command.reward_current_step_index
        _, target_head = self.head_pose(
            command.ref_root_pos_future_w[:, step], command.ref_root_quat_future_w[:, step],
            command.ref_joint_pos[:, self.neck_indices], self.upper_body_kinematics)
        actual_head = command.asset.data.body_link_quat_w[:, self.head_index]
        self.values = {
            "body_pos_mean_m": command.body_pos_error_local.mean(dim=1).clone(),
            "joint_pos_mae_rad": command.joint_pos_error.mean(dim=1).clone(),
            "body_ori_mean_rad": command.body_ori_error_local.mean(dim=1).clone(),
            "root_pos_mean_m": command.body_pos_error[:, self.root_index].clone(),
            "hand_pos_mean_m": (target_pos - actual_pos).norm(dim=-1).mean(dim=1),
            "hand_ori_mean_rad": quat_angle_magnitude(quat_mul(quat_conjugate(target_quat), actual_quat)).mean(dim=1),
            "head_ori_mean_rad": quat_angle_magnitude(quat_mul(quat_conjugate(target_head), actual_head)),
        }
        contact = self.env.reward_groups.get("loco_metrics")
        contact = contact.funcs.get("feet_contact_count") if contact is not None else None
        if contact is not None and hasattr(contact, "current_contact"):
            self.values["feet_contact_count_mean"] = contact.current_contact.float().sum(dim=1).clone()


def evaluate_first_episodes(env, policy, horizon: int, observation_callback=None) -> dict:
    from torchrl.envs.utils import ExplorationType, set_exploration_type
    from active_adaptation.learning.modules.vecnorm import VecNorm

    base = env.base_env
    base.eval()
    timeout = base.termination_funcs.get("motion_timeout")
    if timeout is None or not timeout.enabled:
        raise ValueError("Strict completion requires an enabled motion_timeout termination")
    carry = env.reset()
    metrics = FirstEpisodeMetrics(env.num_envs, base.command_manager.motion_len.detach().clone())
    capture = PhysicalMetricCapture(base)
    base._update_callbacks.append(capture)
    rollout_policy = policy.get_rollout_policy("eval")
    try:
        with VecNorm.freeze(), torch.inference_mode(), set_exploration_type(ExplorationType.DETERMINISTIC):
            for _ in range(horizon):
                if observation_callback is not None:
                    observation_callback(carry, metrics.active)
                carry = rollout_policy(carry)
                if not torch.isfinite(carry["action"]).all():
                    raise FloatingPointError("Non-finite selection-evaluation action")
                td, carry = env.step_and_maybe_reset(carry)
                next_td = td["next"]
                causes = {name: next_td["stats", "termination", name]
                          for name in base.termination_funcs}
                metrics.update(capture.values, next_td["done"], causes)
                if not metrics.active.any():
                    break
    finally:
        base._update_callbacks.remove(capture)
    return metrics.summary()
