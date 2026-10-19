"""CPU checks for complete group coverage, isolated inputs and independent runs."""
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from omegaconf import OmegaConf

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import train_emotion_batch as batch


class EmotionBatchTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="emotion batch ")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.env = patch.dict(os.environ)
        self.env.start()
        self.addCleanup(self.env.stop)

    def test_partition_includes_new_groups_once_and_lists_missing_bvh(self):
        groups = ["affectionate", "angry", "calm", "curious", "excited", "fearful", "sad", "satisfied", "new_group"]
        for group in groups:
            folder = self.root / group / "clip"
            folder.mkdir(parents=True)
            (folder / "clip.npz").touch()
            (folder / "clip.bvh").touch()
        (self.root / "curious/clip/missing.bvh").touch()
        (self.root / "conversion_retries").mkdir()
        (self.root / "conversion_retries/report.json").write_text("{}")
        chosen = []
        for recipe in ("l0_emotions_primary", "l0_emotions_remaining"):
            cfg = batch.compose_recipe(recipe, self.root / "output")
            selected, motions, missing = batch.inventory(self.root, cfg.batch)
            chosen.append({row["key"] for row in motions})
            self.assertEqual(len(motions), len(selected))
            self.assertEqual(len(missing), int(recipe.endswith("primary")))
        self.assertFalse(chosen[0] & chosen[1])
        self.assertEqual(len(chosen[0] | chosen[1]), len(groups))
        self.assertIn("new_group/clip", chosen[1])

    def test_new_emotion_gpu_groups_are_disjoint_and_complete(self):
        expected = {
            "L0_Approve_24", "L0_act_cute_new_2", "L0_angry_chayaotaitou",
            "L0_angry_new_1", "L0_excited_new_2", "L0_excited_new_3",
            "L0_peace_2", "L0_sad_new_1", "L0_sad_wanyao",
            "L0_strange_new_5_col07",
        }
        selected = []
        for recipe in ("l0_new_emotions_group_a", "l0_new_emotions_group_b"):
            cfg = batch.compose_recipe(recipe, self.root / "output")
            groups = set(cfg.batch.include_groups)
            self.assertEqual(len(groups), 5)
            self.assertEqual(list(cfg.batch.exclude_motions), [])
            selected.append(groups)
        self.assertFalse(selected[0] & selected[1])
        self.assertEqual(selected[0] | selected[1], expected)

    def test_new_emotion_four_gpu_groups_are_disjoint_complete_and_sized(self):
        expected = {
            "L0_Approve_24", "L0_act_cute_new_2", "L0_angry_chayaotaitou",
            "L0_angry_new_1", "L0_excited_new_2", "L0_excited_new_3",
            "L0_peace_2", "L0_sad_new_1", "L0_sad_wanyao",
            "L0_strange_new_5_col07",
        }
        expected_groups = {
            "l0_new_emotions_gpu4": {
                "L0_Approve_24", "L0_angry_chayaotaitou", "L0_excited_new_2",
            },
            "l0_new_emotions_gpu5": {
                "L0_angry_new_1", "L0_peace_2", "L0_strange_new_5_col07",
            },
            "l0_new_emotions_gpu6": {"L0_act_cute_new_2", "L0_sad_wanyao"},
            "l0_new_emotions_gpu7": {"L0_excited_new_3", "L0_sad_new_1"},
        }
        selected = []
        for recipe, expected_selection in expected_groups.items():
            cfg = batch.compose_recipe(recipe, self.root / "output")
            groups = set(cfg.batch.include_groups)
            self.assertEqual(groups, expected_selection)
            self.assertEqual(list(cfg.batch.exclude_motions), [])
            selected.append(groups)
        self.assertEqual(sum(map(len, selected)), 10)
        self.assertEqual(set().union(*selected), expected)

    def test_missing_required_group_and_duplicate_ids_are_errors(self):
        selection = OmegaConf.create({"include_groups": ["calm"], "exclude_groups": []})
        with self.assertRaisesRegex(ValueError, "Missing emotion groups"):
            batch.inventory(self.root, selection)
        for folder in ("calm/a", "calm/b"):
            path = self.root / folder
            path.mkdir(parents=True)
            (path / "duplicate.npz").touch()
        with self.assertRaisesRegex(ValueError, "Duplicate emotion motion ID"):
            batch.inventory(self.root, selection)

    def test_cache_build_is_cpu_bounded_by_default(self):
        os.environ.pop("ANY4HDMI_CACHE_BUILD_DEVICE", None)
        os.environ.pop("ANY4HDMI_CACHE_BUILD_BATCH_SIZE", None)
        batch.configure_cache_build()
        self.assertEqual(os.environ["ANY4HDMI_CACHE_BUILD_DEVICE"], "cpu")
        self.assertEqual(os.environ["ANY4HDMI_CACHE_BUILD_BATCH_SIZE"], "1024")

    def test_explicit_exclusion_handles_missing_and_present_npz_without_deleting_sources(self):
        selection = OmegaConf.create({"include_groups": None, "exclude_groups": [],
                                      "exclude_motions": ["curious/L0_strange_new_1"]})
        excluded = self.root / "curious/L0_strange_new_1"
        excluded.mkdir(parents=True)
        bvh = excluded / "L0_strange_new_1.bvh"
        bvh.write_text("preserve source")
        other = self.root / "calm"
        other.mkdir()
        (other / "L0_strange_new_1.npz").touch()
        (other / "still_missing.bvh").touch()
        for converted in (False, True):
            if converted:
                (excluded / "L0_strange_new_1.npz").touch()
            _, motions, missing = batch.inventory(self.root, selection)
            self.assertEqual([m["key"] for m in motions], ["calm/L0_strange_new_1"])
            self.assertEqual([Path(m["source"]).name for m in missing], ["still_missing.bvh"])
            self.assertEqual(bvh.read_text(), "preserve source")

    def test_exact_single_motion_selection_ignores_other_clips(self):
        for key in ("fearful/L0_AfraidToLeave", "fearful/L0_fear_7", "sad/L0_sad_1"):
            folder = self.root / key
            folder.mkdir(parents=True)
            (folder / f"{folder.name}.npz").touch()
        selection = OmegaConf.create({"include_groups": None, "exclude_groups": [],
                                      "exclude_motions": []})
        groups, motions, missing = batch.inventory(
            self.root, selection, "fearful/L0_AfraidToLeave"
        )
        self.assertEqual(groups, ["fearful"])
        self.assertEqual([row["key"] for row in motions], ["fearful/L0_AfraidToLeave"])
        self.assertEqual(missing, [])

    def test_recipes_exclude_only_the_four_requested_motions(self):
        expected = {"l0_emotions_primary": [f"curious/L0_strange_new_{i}" for i in (1, 2, 3)],
                    "l0_emotions_remaining": ["sad/L0_sad_10"]}
        for recipe, excluded in expected.items():
            cfg = batch.compose_recipe(recipe, self.root / "output")
            self.assertEqual(list(cfg.batch.exclude_motions), excluded)

    def test_recipes_preserve_controls_and_each_motion_restarts_same_base(self):
        checkpoint = self.root / "base.pt"
        configs = []
        for recipe in batch.RECIPES:
            template = batch.compose_recipe(recipe, self.root)
            for key in ("calm/clip_a", "sad/clip_b"):
                row = {"key": key, "task": "tracking-emotion-" + key.replace("/", "-")}
                motion = self.root / "inputs" / key / "clip.npz"
                cfg, evaluation = batch.motion_configs(template, row, motion, 1200, self.root / key, checkpoint)
                configs.append(cfg)
                self.assertEqual(cfg.checkpoint_path, str(checkpoint))
                self.assertEqual(cfg.checkpoint_load_mode, "transfer")
                self.assertEqual(list(cfg.task.command.motion_cfgs), ["emotion"])
                self.assertEqual(cfg.task.command.motion_cfgs.emotion.filenames, ["clip.npz"])
                self.assertTrue(cfg.task.command.use_motion_upper_body)
                self.assertEqual(cfg.task.command.upper_motion_probability, 1)
                self.assertEqual(cfg.task.command.rewind_prob, 0)
                self.assertEqual(cfg.task.robot.name, "l0_v5_wbc_pd")
                self.assertEqual(cfg.task.num_envs, 4096)
                self.assertFalse(cfg.algo.pace_enabled or cfg.algo.star_enabled)
                self.assertEqual(cfg.total_iters, 5000)
                self.assertEqual(cfg.algo.policy_lr, cfg.algo.adaptive_lr_max)
                self.assertEqual((cfg.algo.adaptive_lr_min, cfg.algo.adaptive_lr_max), (1e-6, 3e-5))
                self.assertEqual(cfg.algo.critic_lr, 1e-4)
                self.assertEqual(cfg.algo.desired_kl, .0015)
                self.assertFalse(cfg.training_control.stop_on_target or cfg.training_control.stop_on_score_regression)
                self.assertEqual(cfg.training_control.eval_num_envs, 16)
                self.assertEqual(cfg.training_control.min_iters, 2000)
                self.assertEqual(cfg.training_control.patience_evals, 12)
                self.assertEqual(cfg.task.reward_weight_schedule, [])
                for name in ("observation", "input", "robot", "randomization", "l0_action_scaling", "sim"):
                    self.assertEqual(cfg.task[name], template.task[name])
                self.assertEqual(evaluation.task.max_episode_length, 1250)
                self.assertEqual(evaluation.task.num_envs, 16)
                self.assertEqual(evaluation.checkpoint_load_mode, "eval")
                self.assertFalse(evaluation.training_control.early_stop or evaluation.training_control.select_best)
                self.assertEqual(
                    cfg.tensorboard.log_dir,
                    str(self.root / "tensorboard" / key),
                )
        self.assertEqual(configs[0].algo, configs[-1].algo)

    def motion(self, **extra):
        source = self.root / "source/clip.npz"
        source.parent.mkdir(exist_ok=True)
        qpos = np.zeros((5, 28))
        qpos[:, 3] = 1
        np.savez(source, qpos=qpos, fps=50., joint_names=batch.canonical_joint_names(), **extra)
        return {"source": str(source), "key": "calm/clip", "task": "tracking-emotion-calm-clip-l0"}

    def test_snapshot_survives_source_change_and_has_canonical_manifest(self):
        row = self.motion()
        destination, frames = batch.snapshot_motion(row, self.root / "output", batch.canonical_joint_names())
        original = destination.read_bytes()
        Path(row["source"]).write_bytes(b"user modified dataset")
        self.assertEqual(destination.read_bytes(), original)
        self.assertEqual(frames, 5)
        manifest = json.loads((destination.parent / "manifest.json").read_text())
        self.assertEqual(manifest["qpos_names"][7:], batch.canonical_joint_names())
        self.assertEqual(manifest["mjcf"], str(batch.MODEL))

    def test_snapshot_preserves_v5_model_qpos_order_for_named_fk(self):
        model_order = list(reversed(batch.canonical_joint_names()))
        row = self.motion()
        source = Path(row["source"])
        with np.load(source, allow_pickle=False) as data:
            qpos = data["qpos"].copy()
        np.savez(source, qpos=qpos, fps=50., joint_names=model_order)
        destination, _ = batch.snapshot_motion(
            row, self.root / "output", batch.canonical_joint_names()
        )
        manifest = json.loads((destination.parent / "manifest.json").read_text())
        self.assertEqual(manifest["qpos_names"][7:], model_order)

    def test_stale_conversion_is_rejected(self):
        row = self.motion(source_sha256="old")
        Path(row["source"]).with_suffix(".bvh").write_text("changed source")
        with self.assertRaisesRegex(ValueError, "does not match current BVH"):
            batch.snapshot_motion(row, self.root / "output", batch.canonical_joint_names())

    def test_missing_motion_blocks_before_any_gpu_work(self):
        with patch.object(batch, "check_gpu") as gpu, patch.object(batch, "run") as run:
            with self.assertRaisesRegex(ValueError, "Fix ALL inputs"):
                batch.train_prepared(SimpleNamespace(), {"missing": [{"source": "absent.npz"}]})
            gpu.assert_not_called()
            run.assert_not_called()

    def test_modified_prepared_configuration_is_rejected(self):
        base, config = self.root / "base.pt", self.root / "config.yaml"
        base.write_bytes(b"base")
        config.write_text("total_iters: 5000")
        plan = {"recipe": "test", "checkpoint": str(base), "checkpoint_sha256": batch.sha256(base),
                "files": {config.name: batch.sha256(config)}}
        batch.verify_plan(self.root, plan, "test")
        config.write_text("total_iters: 200")
        with self.assertRaisesRegex(ValueError, "Prepared input/config changed"):
            batch.verify_plan(self.root, plan, "test")

    def test_dispatch_skips_only_verified_completion_and_refuses_unfinalized_attempt(self):
        args = SimpleNamespace(batch_root=self.root, recipe="test", gpu="0")
        exp = self.root / "calm/clip"
        exp.mkdir(parents=True)
        plan = {"missing": [], "motions": [{"key": "calm/clip", "experiment": str(exp)}]}
        launches = []
        def run(command, log):
            launches.append(command)
            if "total_iters=2" not in command:
                (exp / "train").mkdir()
                (exp / "train/checkpoint_latest.pt").write_bytes(b"trained")
                (exp / "train/checkpoint_best.pt").write_bytes(b"best")
                batch.write_json(exp / "train/training_control/status.json",
                                 {"reason": "plateau", "actual_updates": 2550})
        with patch.object(batch, "verify_plan"), patch.object(batch, "record_source"), \
             patch.object(batch, "check_gpu") as gpu, patch.object(batch, "finite_checkpoint"), \
             patch.object(batch, "run", side_effect=run), \
             patch.object(batch, "export_one", return_value={"onnx": "clip.onnx"}) as export:
            batch.train_prepared(args, plan)
            batch.train_prepared(args, plan)
            self.assertEqual(len(launches), 2)
            self.assertIn(
                f"tensorboard.log_dir={exp / 'smoke/tensorboard'}",
                launches[0],
            )
            self.assertEqual(gpu.call_count, 2)
            export.assert_called_once_with(plan["motions"][0], "0", allow_active_gpu=False)
            incomplete = self.root / "sad/clip"
            (incomplete / "train").mkdir(parents=True)
            plan["motions"] = [{"key": "sad/clip", "experiment": str(incomplete)}]
            with self.assertRaisesRegex(FileNotFoundError, "no terminal status"):
                batch.train_prepared(args, plan)
            self.assertEqual(len(launches), 2)

    def test_no_best_retries_once_then_exports_the_retry(self):
        args = SimpleNamespace(batch_root=self.root, recipe="test", gpu="0",
                               max_training_attempts=2)
        exp = self.root / "fearful/clip"
        exp.mkdir(parents=True)
        row = {"key": "fearful/clip", "experiment": str(exp)}
        plan = {"missing": [], "motions": [row]}
        formal_runs = 0

        def run(command, log):
            nonlocal formal_runs
            if "total_iters=2" in command:
                (exp / "smoke").mkdir(exist_ok=True)
                (exp / "smoke/checkpoint_latest.pt").write_bytes(b"smoke")
                return
            formal_runs += 1
            (exp / "train").mkdir()
            (exp / "train/checkpoint_latest.pt").write_bytes(f"latest-{formal_runs}".encode())
            if formal_runs == 2:
                (exp / "train/checkpoint_best.pt").write_bytes(b"best-2")
            batch.write_json(exp / "train/training_control/status.json", {
                "reason": "validation_regression" if formal_runs == 1 else "plateau",
                "actual_updates": 2050 if formal_runs == 1 else 2550,
                "best_iteration": None if formal_runs == 1 else 2400,
            })

        with patch.object(batch, "verify_plan"), patch.object(batch, "record_source"), \
             patch.object(batch, "check_gpu"), patch.object(batch, "finite_checkpoint"), \
             patch.object(batch, "run", side_effect=run), \
             patch.object(batch, "export_one", return_value={"onnx": "clip.onnx"}) as export:
            batch.train_prepared(args, plan)

        self.assertEqual(formal_runs, 2)
        self.assertTrue((exp / "training_attempts/attempt_1/train/checkpoint_latest.pt").is_file())
        outcome = json.loads((exp / "records/training_outcome.json").read_text())
        self.assertTrue(outcome["success"])
        self.assertEqual([item["attempt"] for item in outcome["attempts"]], [1, 2])
        export.assert_called_once_with(row, "0", allow_active_gpu=False)

    def test_second_no_best_failure_is_recorded_and_next_motion_runs(self):
        args = SimpleNamespace(batch_root=self.root, recipe="test", gpu="0",
                               max_training_attempts=2)
        failed = self.root / "fearful/fails"
        succeeds = self.root / "sad/succeeds"
        failed.mkdir(parents=True)
        succeeds.mkdir(parents=True)
        rows = [{"key": "fearful/fails", "experiment": str(failed)},
                {"key": "sad/succeeds", "experiment": str(succeeds)}]
        plan = {"missing": [], "motions": rows}
        counts = {failed: 0, succeeds: 0}

        def run(command, log):
            exp = failed if str(failed) in str(log) else succeeds
            if "total_iters=2" in command:
                (exp / "smoke").mkdir(exist_ok=True)
                (exp / "smoke/checkpoint_latest.pt").write_bytes(b"smoke")
                return
            counts[exp] += 1
            (exp / "train").mkdir()
            (exp / "train/checkpoint_latest.pt").write_bytes(b"latest")
            if exp == succeeds:
                (exp / "train/checkpoint_best.pt").write_bytes(b"best")
            batch.write_json(exp / "train/training_control/status.json", {
                "reason": "validation_regression" if exp == failed else "plateau",
                "actual_updates": 2050,
                "best_iteration": None if exp == failed else 2000,
            })

        with patch.object(batch, "verify_plan"), patch.object(batch, "record_source"), \
             patch.object(batch, "check_gpu"), patch.object(batch, "finite_checkpoint"), \
             patch.object(batch, "run", side_effect=run), \
             patch.object(batch, "export_one", return_value={"onnx": "ok.onnx"}) as export:
            batch.train_prepared(args, plan)

        failed_outcome = json.loads((failed / "records/training_outcome.json").read_text())
        succeeded_outcome = json.loads((succeeds / "records/training_outcome.json").read_text())
        self.assertFalse(failed_outcome["success"])
        self.assertEqual(failed_outcome["reason"], "no_valid_best_checkpoint")
        self.assertEqual(len(failed_outcome["attempts"]), 2)
        self.assertTrue(succeeded_outcome["success"])
        self.assertEqual(counts, {failed: 2, succeeds: 1})
        export.assert_called_once_with(rows[1], "0", allow_active_gpu=False)

    def test_training_process_failure_retries_then_continues(self):
        args = SimpleNamespace(batch_root=self.root, recipe="test", gpu="0",
                               max_training_attempts=2)
        failed = self.root / "fearful/process_fails"
        succeeds = self.root / "sad/next_runs"
        failed.mkdir(parents=True)
        succeeds.mkdir(parents=True)
        rows = [{"key": "fearful/process_fails", "experiment": str(failed)},
                {"key": "sad/next_runs", "experiment": str(succeeds)}]
        counts = {failed: 0, succeeds: 0}

        def run(command, log):
            exp = failed if str(failed) in str(log) else succeeds
            if "total_iters=2" in command:
                (exp / "smoke").mkdir(exist_ok=True)
                (exp / "smoke/checkpoint_latest.pt").write_bytes(b"smoke")
                return
            counts[exp] += 1
            if exp == failed:
                raise RuntimeError("simulated training crash")
            (exp / "train").mkdir()
            (exp / "train/checkpoint_latest.pt").write_bytes(b"latest")
            (exp / "train/checkpoint_best.pt").write_bytes(b"best")
            batch.write_json(exp / "train/training_control/status.json", {
                "reason": "plateau", "actual_updates": 2550, "best_iteration": 2000,
            })

        with patch.object(batch, "verify_plan"), patch.object(batch, "record_source"), \
             patch.object(batch, "check_gpu"), patch.object(batch, "finite_checkpoint"), \
             patch.object(batch, "run", side_effect=run), \
             patch.object(batch, "export_one", return_value={"onnx": "ok.onnx"}) as export:
            batch.train_prepared(args, {"missing": [], "motions": rows})

        failed_outcome = json.loads((failed / "records/training_outcome.json").read_text())
        next_outcome = json.loads((succeeds / "records/training_outcome.json").read_text())
        self.assertFalse(failed_outcome["success"])
        self.assertEqual(failed_outcome["training_reason"], "training_process_error")
        self.assertIn("simulated training crash", failed_outcome["error"])
        self.assertEqual(counts, {failed: 2, succeeds: 1})
        self.assertTrue(next_outcome["success"])
        export.assert_called_once_with(rows[1], "0", allow_active_gpu=False)

    def test_smoke_failure_is_recorded_and_next_motion_runs(self):
        args = SimpleNamespace(batch_root=self.root, recipe="test", gpu="0",
                               max_training_attempts=2)
        failed = self.root / "angry/fails_smoke"
        succeeds = self.root / "sad/runs_next"
        failed.mkdir(parents=True)
        succeeds.mkdir(parents=True)
        rows = [{"key": "angry/fails_smoke", "experiment": str(failed)},
                {"key": "sad/runs_next", "experiment": str(succeeds)}]

        def run(command, log):
            exp = failed if str(failed) in str(log) else succeeds
            if "total_iters=2" in command:
                if exp == failed:
                    raise RuntimeError("simulated smoke crash")
                (exp / "smoke").mkdir(exist_ok=True)
                (exp / "smoke/checkpoint_latest.pt").write_bytes(b"smoke")
                return
            (exp / "train/training_control").mkdir(parents=True)
            (exp / "train/checkpoint_latest.pt").write_bytes(b"latest")
            (exp / "train/checkpoint_best.pt").write_bytes(b"best")
            batch.write_json(exp / "train/training_control/status.json", {
                "reason": "plateau", "actual_updates": 2050,
            })

        with patch.object(batch, "verify_plan"), patch.object(batch, "record_source"), \
             patch.object(batch, "check_gpu"), patch.object(batch, "finite_checkpoint"), \
             patch.object(batch, "run", side_effect=run), \
             patch.object(batch, "export_one", return_value={"onnx": "next.onnx"}):
            batch.train_prepared(args, {"missing": [], "motions": rows})

        failed_outcome = json.loads((failed / "records/training_outcome.json").read_text())
        next_outcome = json.loads((succeeds / "records/training_outcome.json").read_text())
        self.assertFalse(failed_outcome["success"])
        self.assertEqual(failed_outcome["reason"], "smoke_failed")
        self.assertIn("simulated smoke crash", failed_outcome["error"])
        self.assertTrue(next_outcome["success"])


if __name__ == "__main__":
    unittest.main()
