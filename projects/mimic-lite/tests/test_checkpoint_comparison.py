"""CPU regression: KL semantics, active episodes, checkpoint selection, LR scope."""
import json
from pathlib import Path
import sys
import subprocess
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from omegaconf import OmegaConf
from tensordict import TensorDict

from mimic_lite_learning.checkpoint_comparison import (
    PolicyComparison, gaussian_kl_parts, select_checkpoints, validate_lr_trial_pair,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import train_emotion_lr_trial as trial
from train_emotion_lr_trial import trial_config


class CheckpointComparisonTests(unittest.TestCase):
    def test_cross_run_comparison_checks_motion_hash_and_full_task_contract(self):
        source = OmegaConf.create({
            "backend": "mjlab", "exp_name": "old", "wandb": {"name": "old"},
            "task": {"command": {"motion_cfgs": {"emotion": {"path": "/old", "filenames": ["a.npz"]}}},
                     "action": {"scale": .2}, "observation": {"history": [0, 1]}},
            "algo": {"policy_lr": 1e-5, "adaptive_lr_max": 1e-5, "freeze_rollout_vecnorm": True},
            "training_control": {"eval_every_iters": 50, "patience_evals": 12}})
        other = OmegaConf.create(OmegaConf.to_container(source))
        other.task.command.motion_cfgs.emotion.path = "/new"
        other.algo.policy_lr = other.algo.adaptive_lr_max = 3e-5
        other.training_control.eval_every_iters, other.training_control.patience_evals = 100, 6
        panel = [{"filename": "a.npz", "frames": 100, "sha256": "same"}]
        validate_lr_trial_pair(source, other, panel, panel)
        self.assertEqual(source.task.command.motion_cfgs.emotion.path, "/old")
        with self.assertRaisesRegex(ValueError, "identical motion"):
            validate_lr_trial_pair(source, other, panel, [{**panel[0], "sha256": "changed"}])
        for path, value in (("task.action.scale", .3), ("task.observation.history", [0, 2]),
                            ("algo.freeze_rollout_vecnorm", False), ("backend", "other")):
            changed = OmegaConf.create(OmegaConf.to_container(other))
            OmegaConf.update(changed, path, value)
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "configs differ"):
                validate_lr_trial_pair(source, changed, panel, panel)

    def test_analytic_kl_matches_torch_in_both_directions(self):
        a, b = torch.tensor([[.2, -.7], [1., 2.]]), torch.tensor([[.1, .5], [-1., 3.]])
        sa, sb = torch.tensor([[.3, .5], [.7, .8]]), torch.tensor([[.8, .2], [.2, .9]])
        for m1, s1, m2, s2 in ((a, sa, b, sb), (b, sb, a, sa)):
            mean, variance = gaussian_kl_parts(m1, s1, m2, s2)
            expected = torch.distributions.kl_divergence(torch.distributions.Normal(m1.double(), s1.double()),
                                                        torch.distributions.Normal(m2.double(), s2.double()))
            torch.testing.assert_close(mean + variance, expected)

    def test_identical_policy_zero_and_noise_only_has_zero_mean_term(self):
        mean = torch.zeros(3, 21)
        std = torch.ones_like(mean)
        for x in gaussian_kl_parts(mean, std, mean, std):
            self.assertEqual(float(x.sum()), 0.)
        location, variance = gaussian_kl_parts(mean, std, mean, std / 2)
        self.assertEqual(float(location.sum()), 0.)
        self.assertGreater(float(variance.sum()), 0.)
        with self.assertRaises(ValueError):
            gaussian_kl_parts(mean, std, mean, std * 0)

    def test_common_inputs_exclude_finished_episodes_and_scale_to_radians(self):
        seen = []
        def probe(td):
            seen.append(td["policy"].clone())
            return td["policy"], torch.ones_like(td["policy"])
        def shifted(td):
            return td["policy"] + 1, torch.ones_like(td["policy"])
        comparison = PolicyComparison({"a": probe, "b": shifted}, ["j1", "j2"], torch.tensor([.1, .2]))
        td = TensorDict({"policy": torch.tensor([[1., 2.], [999., 999.], [3., 4.]])}, [3])
        comparison(td, torch.tensor([True, False, True]))
        result = comparison.summary()
        self.assertEqual(result["observation_count"], 2)
        self.assertEqual(seen[0].tolist(), [[1., 2.], [3., 4.]])
        pair = result["pairs"]["a__b"]
        self.assertAlmostEqual(pair["forward"]["kl_sum_mean"], 1.)
        self.assertAlmostEqual(pair["target_mae_rad"], .15)

    def test_early_best_uses_selected_history_not_lowest_rejected_score(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            control = root / "train/training_control"
            control.mkdir(parents=True)
            for name in ("checkpoint_0.pt", "checkpoint_best_750.pt", "checkpoint_best_3200.pt", "checkpoint_3800.pt"):
                (root / name).touch()
            status = {"reason": "plateau", "selected_checkpoint": str(root / "checkpoint_best_3200.pt"),
                      "last_checkpoint": str(root / "checkpoint_3800.pt")}
            (control / "status.json").write_text(json.dumps(status))
            rows = [{"iteration": i, "improved": good, "report": {"checkpoint": str(root / f"checkpoint_{i}.pt")}}
                    for i, good in ((0, True), (750, True), (2000, False), (3200, True))]
            (control / "history.jsonl").write_text("\n".join(map(json.dumps, rows)))
            paths = select_checkpoints(root, 2000)
            self.assertEqual(paths["early_best"].name, "checkpoint_best_750.pt")
            status["reason"] = None
            (control / "status.json").write_text(json.dumps(status))
            with self.assertRaisesRegex(ValueError, "not completed"):
                select_checkpoints(root, 2000)

    def test_lr_trial_preserves_task_budget_base_and_controls(self):
        source = OmegaConf.create({"checkpoint_load_mode": "transfer", "checkpoint_path": "/base.pt", "total_iters": 5000,
            "hydra": {"run": {"dir": "/old/train"}}, "exp_name": "motion", "wandb": {"name": "motion", "id": None},
            "task": {"test": 123}, "training_control": {"min_iters": 2000, "patience_evals": 12},
            "algo": {"policy_lr": 1e-5, "adaptive_lr_max": 1e-5, "adaptive_lr_min": 1e-6,
                     "desired_kl": .0015, "critic_lr": .0001}})
        changed = trial_config(source, Path("/new"))
        self.assertEqual(changed.algo.policy_lr, 3e-5)
        self.assertEqual(changed.algo.adaptive_lr_max, 3e-5)
        for key in ("task", "total_iters", "checkpoint_path", "checkpoint_load_mode"):
            self.assertEqual(changed[key], source[key])
        self.assertEqual(changed.training_control.min_iters, 2000)
        self.assertEqual(changed.training_control.eval_every_iters, 100)
        self.assertEqual(changed.training_control.patience_evals, 6)
        for key in ("adaptive_lr_min", "desired_kl", "critic_lr"):
            self.assertEqual(changed.algo[key], source.algo[key])
        self.assertEqual(source.algo.policy_lr, 1e-5)

    def test_queue_finishes_child_before_trial_and_resumes_dispatcher_even_on_failure(self):
        real_sleep = time.sleep
        for fail in (False, True):
            with self.subTest(fail=fail), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                exp = root / "group/motion"
                control = exp / "train/training_control"
                control.mkdir(parents=True)
                (control / "status.json").write_text('{"reason": null}')
                child = ("import time; from pathlib import Path; time.sleep(.4); "
                         "Path('training_control/status.json').write_text('{\"reason\": \"plateau\"}')")
                dispatcher = root / "train_emotion_batch.py"
                dispatcher.write_text("import subprocess, sys\nfrom pathlib import Path\n"
                    f"p = subprocess.Popen([sys.executable, '-c', {child!r}], cwd={str(exp / 'train')!r})\n"
                    f"Path({str(root / 'ready')!r}).touch()\np.wait()\n"
                    f"Path({str(root / 'resumed')!r}).touch()\n")
                process = subprocess.Popen([sys.executable, str(dispatcher), "--batch-root", str(root)])
                try:
                    for _ in range(100):
                        if (root / "ready").exists():
                            break
                        real_sleep(.02)
                    args = SimpleNamespace(batch_pid=process.pid, after_experiment=exp,
                                           experiment_root=root / "trial", gpu="0", eval_min_free_gpu_mb=4096)
                    def run_trial(*unused):
                        self.assertEqual(json.loads((control / "status.json").read_text())["reason"], "plateau")
                        self.assertFalse((root / "resumed").exists())
                        if fail:
                            raise RuntimeError("simulated trial failure")
                    with patch.object(trial, "check_gpu"), patch.object(trial, "train", side_effect=run_trial), \
                         patch.object(trial.time, "sleep", side_effect=lambda _: real_sleep(.02)):
                        if fail:
                            with self.assertRaisesRegex(RuntimeError, "simulated trial failure"):
                                trial.run_after_current(args, {})
                        else:
                            trial.run_after_current(args, {})
                    process.wait(timeout=5)
                    self.assertTrue((root / "resumed").is_file())
                    queued = json.loads((root / "trial/records/queue_status.json").read_text())
                    self.assertTrue(queued["dispatcher_resumed"])
                    self.assertEqual(queued["state"], "failed" if fail else "complete")
                finally:
                    if process.poll() is None:
                        process.kill()
                        process.wait()


if __name__ == "__main__":
    unittest.main()
