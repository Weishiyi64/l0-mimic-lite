"""CPU provenance, actual-model reporting, and batch-training simulations."""
from copy import deepcopy
import ast
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch
from types import SimpleNamespace

import torch
import yaml

PROJECT = Path(__file__).resolve().parents[1]
SCRIPTS = PROJECT / "scripts"
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(PROJECT))
import active_adaptation as aa
if not aa._BACKEND_SET:
    aa.set_backend("mjlab")
from active_adaptation.helpers import verify_policy_checkpoint
from mimic_lite_learning.training_control_runtime import TrainingControl
from test_training_control import options, report
from experiment_state import atomic_json, training_outcome


class CheckpointReviewTests(unittest.TestCase):
    def test_pretrained_critic_and_norms_are_verified_before_baseline(self):
        saved = {name: {"weight": torch.tensor([1.])} for name in ("actor", "critic", "vecnorms")}
        actual = deepcopy(saved)
        policy = SimpleNamespace(state_dict=lambda: actual)
        verify_policy_checkpoint(policy, {"policy": saved})
        actual["critic"]["weight"].fill_(2)
        with self.assertRaisesRegex(ValueError, "critic.weight"):
            verify_policy_checkpoint(policy, {"policy": saved})

    def control(self, root, iteration=0):
        control = TrainingControl.__new__(TrainingControl)
        control.main = True
        control.start_iteration = control.iteration = iteration
        control.budget = 2
        control.env = SimpleNamespace(device="cpu", command_manager=SimpleNamespace())
        control.options = options(select_best=True, eval_every_iters=1, min_iters=0)
        control.reward_ready = 0
        control.random_upper = control.adaptive = False
        control.fingerprint = "same-fixed-panel"
        control.stage_dir = root
        control.directory = root / "training_control"
        control.directory.mkdir(parents=True)
        control.best_checkpoint = root / "checkpoint_best.pt"
        control.last_valid = control.decisions = control.stop_reason = control.error = None
        control._evaluate = lambda checkpoint, label: report(1 - control.iteration * .1)
        def save(policy, name, **kwargs):
            path = root / "files" / (name + ".pt")
            path.parent.mkdir(exist_ok=True)
            role = "best" if name.startswith("checkpoint_best_") else "state"
            torch.save({"policy": policy.state_dict(), "training_control": control.checkpoint_state(role)}, path)
            return str(path)
        return control, save

    def test_old_snapshot_keeps_its_own_best_and_patience_on_resume(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            policy = torch.nn.Linear(1, 1)
            control, save = self.control(root / "first")
            control.initialize(policy, save)
            control.after_update(policy, {}, 1, save)
            snapshot = root / "first/files/checkpoint_1.pt"
            state = torch.load(snapshot, weights_only=False)["training_control"]
            self.assertEqual(state["decisions"]["best_iteration"], 1)
            earlier_best = Path(state["best_checkpoint"])
            control.after_update(policy, {}, 2, save)
            self.assertNotEqual(earlier_best, control.best_checkpoint.resolve())
            self.assertTrue(earlier_best.is_file())
            restored, restored_save = self.control(root / "second", iteration=1)
            restored.env._training_control_resume = state
            restored.env._training_control_checkpoint_path = str(snapshot)
            restored.initialize(policy, restored_save)
            self.assertIsNone(restored.error)
            self.assertEqual(restored.decisions.best_iteration, 1)
            self.assertEqual(restored.best_checkpoint.resolve().name, "checkpoint_best_1.pt")

    def test_1500_budget_does_not_bypass_original_reward_maturity(self):
        with tempfile.TemporaryDirectory() as temporary:
            control, _ = self.control(Path(temporary))
            from mimic_lite_learning.training_control import ValidationDecisions
            control.options = options(early_stop=True)
            control.decisions = ValidationDecisions(control.options, report())
            control.reward_ready = 3700
            for iteration in range(0, 1501, 100):
                control.iteration = iteration
                result = control.decisions.update(report(), iteration, control._eligible())
                self.assertFalse(result["eligible"])
                self.assertIsNone(result["reason"])
            control.iteration = 3700
            self.assertTrue(control._eligible())

    def test_exception_before_action_return_preserves_last_saved_checkpoint(self):
        tree = ast.parse((SCRIPTS / "train.py").read_text())
        main = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main")
        guarded_loop = next(node for node in main.body if isinstance(node, ast.Try) and
                            isinstance(node.body[0], ast.For))
        with tempfile.TemporaryDirectory() as temporary:
            control, save = self.control(Path(temporary))
            control.last_valid = Path(save(torch.nn.Linear(1, 1), "checkpoint_0"))
            control.last_valid_iteration = 0
            policy = Mock()
            policy.on_stage_start.side_effect = ValueError("distribution loc contains nan")
            with self.assertLogs(level="ERROR"):
                exec(compile(ast.Module(body=[guarded_loop], type_ignores=[]), "training-loop", "exec"),
                     {"stages": [""], "control": control, "policy": policy})
            self.assertEqual(control.stop_reason, "nonfinite")
            control.finalize(policy, Mock(side_effect=AssertionError("corrupt state must not be saved")))
            self.assertEqual((control.stage_dir / "checkpoint_last.pt").resolve(), control.last_valid)
        with self.assertRaises(ValueError):
            exec(compile(ast.Module(body=[guarded_loop], type_ignores=[]), "legacy-loop", "exec"),
                 {"stages": [""], "control": None, "policy": policy})

    def test_independent_eval_fails_before_launch_without_headroom(self):
        with tempfile.TemporaryDirectory() as temporary:
            control, _ = self.control(Path(temporary))
            with patch("torch.cuda.empty_cache"), patch("torch.cuda.mem_get_info", return_value=(1024**3, 16*1024**3)), \
                 patch("subprocess.run") as launch:
                # Use the actual evaluator method, not the fixture evaluator.
                with self.assertRaisesRegex(RuntimeError, "requires 4096"):
                    TrainingControl._evaluate(control, Path("model.pt"), "baseline")
                launch.assert_not_called()

    def test_eligibility_at_last_budget_update_can_trigger_configured_stop(self):
        with tempfile.TemporaryDirectory() as temporary:
            control, save = self.control(Path(temporary))
            control.options = options(early_stop=True, select_best=True, min_iters=2,
                                      eval_every_iters=1, patience_evals=1, target_consecutive_evals=1)
            control._evaluate = lambda checkpoint, label: report()
            policy = torch.nn.Linear(1, 1)
            control.initialize(policy, save)
            control.after_update(policy, {}, 1, save)
            self.assertIsNone(control.stop_reason)
            control.after_update(policy, {}, 2, save, last_update=True)
            self.assertEqual(control.stop_reason, "target_met")

    def test_same_configuration_different_motion_manifest_resets_fingerprint(self):
        from mimic_lite_learning.training_control import MotionCase, panel_fingerprint
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = root / "manifest.json"
            manifest.write_text('{"timestep":0.02}')
            case = MotionCase("clips/a.npz", str(root), "a.npz", 2, "fixed-motion-hash")
            cfg = {"task": {"num_envs": 16}, "algo": {}, "training_control": options()}
            before = panel_fingerprint(cfg, [case])
            manifest.write_text('{"timestep":0.01}')
            self.assertNotEqual(before, panel_fingerprint(cfg, [case]))


class BatchTrainingSimulationTests(unittest.TestCase):
    def test_passthrough_actual_stop_skip_and_changed_request(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "repo"
            scripts = root / "projects/mimic-lite/scripts"
            scripts.mkdir(parents=True)
            for name in ("train_all_pretrained_finetune.sh", "experiment_state.py"):
                (scripts / name).write_text((SCRIPTS / name).read_text())
            cfg = scripts.parent / "cfg/task"
            cfg.mkdir(parents=True)
            defaults = cfg.parent / "train.yaml"
            defaults.write_text("training_control: {eval_every_iters: 100}\n")
            tasks = ["tracking-act-0002-l0", "tracking-act-0003-l0", "tracking-act-0004-respect-l0",
                     "tracking-act-0004-standup-l0", "tracking-act-0010-l0", "tracking-act-0015-l0", "tracking-act-0023-l0"]
            for task in tasks:
                (cfg / (task + ".yaml")).write_text("name: demo\n")
                dataset = root / "dataset" / ("ACT-" + task.split("-")[2])
                dataset.mkdir(parents=True, exist_ok=True)
                (dataset / "manifest.json").write_text("{}")
                (dataset / "motion.npz").write_text("motion")
            base = root / "base.pt"
            base.write_text("pretrained")
            control_file = root / "control.yaml"
            control_file.write_text("training_control: {eval_num_envs: 2}\n")
            trainer = scripts / "train_pretrained_finetune.sh"
            trainer.write_text('''#!/usr/bin/env bash
set -euo pipefail
while (( $# )); do
 case "$1" in
 --exp) exp="$2";; --early-stop) early="$2";; --select-best) best="$2";;
 --control-config) control="$2";;
 esac
 shift 2
done
[[ "$early" == true && "$best" == true && -s "$control" ]]
mkdir -p "$exp/train/training_control" "$exp/records"
echo finite > "$exp/train/checkpoint_best_100.pt"
echo final > "$exp/train/checkpoint_200.pt"
ln -s checkpoint_best_100.pt "$exp/train/checkpoint_latest.pt"
ln -s checkpoint_best_100.pt "$exp/train/checkpoint_best.pt"
ln -s checkpoint_200.pt "$exp/train/checkpoint_last.pt"
echo 'training_control: {early_stop: true, select_best: true}' > "$exp/train/cfg.yaml"
echo '{"reason":"plateau","actual_iteration":200,"actual_updates":200,"configured_budget":1500,"best_iteration":100,"last_iteration":200}' > "$exp/train/training_control/status.json"
''')
            env = dict(os.environ, MIMIC_LITE_PYTHON=sys.executable)
            command = ["bash", str(scripts / "train_all_pretrained_finetune.sh"), "--dataset-root", str(root / "dataset"),
                       "--base-pt", str(base), "--batch-root", str(root / "batch"), "--early-stop", "true",
                       "--select-best", "true", "--control-config", str(control_file)]
            first = subprocess.run(command, capture_output=True, text=True, env=env, timeout=30)
            self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
            marker = json.loads((root / "batch" / tasks[0] / ".batch_train_success").read_text())
            self.assertEqual(marker["outcome"]["actual_updates"], 200)
            self.assertEqual(marker["outcome"]["selected_iteration"], 100)
            second = subprocess.run(command, capture_output=True, text=True, env=env, timeout=30)
            self.assertEqual(second.returncode, 0, second.stdout + second.stderr)
            self.assertIn("skipped=7", second.stdout)
            defaults.write_text("training_control: {eval_every_iters: 200}\n")
            source_changed = subprocess.run(command, capture_output=True, text=True, env=env, timeout=30)
            self.assertNotEqual(source_changed.returncode, 0)
            defaults.write_text("training_control: {eval_every_iters: 100}\n")
            changed = subprocess.run([*command, "--total-iters", "1600"], capture_output=True, text=True, env=env, timeout=30)
            self.assertNotEqual(changed.returncode, 0)
            self.assertIn("Incomplete experiment", changed.stderr)


class PlotWorkflowTests(unittest.TestCase):
    def test_real_tensorboard_report_includes_selected_model_and_control_history(self):
        import plot_pretrained_finetune as plot
        from torch.utils.tensorboard import SummaryWriter
        with tempfile.TemporaryDirectory() as temporary:
            exp = Path(temporary)
            train = exp / "train"
            train.mkdir()
            (train / "checkpoint_best_1.pt").write_text("best")
            (train / "checkpoint_2.pt").write_text("last")
            for kind, target in (("latest", "checkpoint_best_1.pt"), ("best", "checkpoint_best_1.pt"), ("last", "checkpoint_2.pt")):
                (train / ("checkpoint_" + kind + ".pt")).symlink_to(target)
            cfg = {"task": {"name": "L0", "sim": {"step_dt": .02}, "reward": {"loco": {"target": {"weight": 2., "enabled": True}}}},
                   "total_iters": 1500, "training_control": {"early_stop": True, "select_best": True}}
            (train / "cfg.yaml").write_text(yaml.safe_dump(cfg))
            atomic_json(train / "training_control/status.json", {"reason": "plateau", "actual_iteration": 2,
                "actual_updates": 2, "best_iteration": 1, "last_iteration": 2, "configured_budget": 1500})
            history = [{"iteration": i, "score": 1., "valid": True, "eligible": True,
                        "stagnant_evals": i, "target_evals": i, "report": report()} for i in (0, 1, 2)]
            (train / "training_control/history.jsonl").write_text("".join(json.dumps(row) + "\n" for row in history))
            writer = SummaryWriter(str(train / "tensorboard"))
            for i in range(2):
                writer.add_scalar("reward.loco/target", 4., i)
                writer.add_scalar("performance/iter_time", .1, i)
            writer.close()
            events = plot.load_tensorboard_events(train / "tensorboard")
            summary = plot.analyze(exp, train / "tensorboard", exp / "analysis", events, cfg, "run_yaml:fixture",
                                   window=1, dpi=60, pdf=False, config_notes=[])
            self.assertEqual(summary["total_ema_last"], 4.)  # No double-weighting.
            self.assertEqual(summary["training_outcome"]["selected_iteration"], 1)
            self.assertTrue(summary["training_selection_plot_created"])
            self.assertTrue((exp / "analysis/training_control_history.csv").is_file())
            override = training_outcome(exp, train / "checkpoint_last.pt")
            self.assertEqual(override["selected_kind"], "last")
            self.assertEqual(override["selected_iteration"], 2)


if __name__ == "__main__":
    unittest.main()
