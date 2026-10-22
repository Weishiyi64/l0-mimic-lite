"""CPU checks for complete group coverage, isolated inputs and independent runs."""
from collections import Counter
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import mujoco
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

    def test_three_hosts_cover_only_pending_and_retrain_motions(self):
        # Independent acceptance list from the 2026-10-19 integration report.
        # Apply the two confirmed round-2 renames without assigning new motions.
        # Keep this CPU test usable without the ignored dataset/experiments trees.
        pending = {
            "affectionate": ["L0_act_cute_new_1", "L0_act_cute_new_2"],
            "angry": ["L0_SayNo_17", "L0_angry_9", "L0_angry_baoshouqiaojiao",
                      "L0_angry_chayaotaitou", "L0_angry_new_1", "L0_angry_new_2"],
            "calm": ["L0_peace_2"],
            "curious": ["L0_strange_1", "L0_strange_new_3_A", "L0_strange_new_4",
                        "L0_strange_new_5", "L0_strange_new_5_1"],
            "excited": ["L0_Approve_13", "L0_excited_8", "L0_excited_new_1",
                        "L0_excited_new_2", "L0_excited_new_3", "L0_excited_new_4", "L0_excited_new_5"],
            "fearful": ["L0_fear_new_1", "L0_fear_new_2"],
            "sad": ["L0_sad_10", "L0_sad_new_1"],
            "satisfied": ["L0_Approve_24", "L0_Approve_8"],
        }
        expected = {f"{group}/{name}" for group, names in pending.items() for name in names}
        # Completed, future and video-only names must never enter a fixed host batch.
        extras = {"affectionate/L0_Hugme", "angry/L0_NotLeave", "excited/L0_excited_1",
                  "curious/L0_strange_new_1_A", "fearful/L0_AfraidToLeave",
                  "sad/L0_sad_1", "satisfied/L0_satisfied_7",
                  "curious/L0_strange_new_5_col07", "curious/L0_strange_new_5_col08",
                  "fearful/L0_fear_7_A", "affectionate/L0_act_cute_new_3"}
        extras.update(f"calm/L0_peace_new_{i:02d}" for i in range(1, 9))
        for key in expected | extras:
            folder = self.root / key
            folder.mkdir(parents=True)
            (folder / f"{folder.name}.npz").touch()
        (self.root / "curious/future_clip.bvh").touch()
        (self.root / "angry/video_only.mp4").touch()
        assignments = []
        for host in (1, 2, 3):
            recipe = f"l0_emotions_primary_host{host}"
            self.assertIn(recipe, batch.RECIPES)
            cfg = batch.compose_recipe(recipe, self.root / "output")
            assigned = list(cfg.batch.include_motions)
            self.assertEqual(len(assigned), 9)
            self.assertEqual(len(set(assigned)), 9)
            self.assertEqual({key.split("/")[0] for key in assigned}, set(cfg.batch.include_groups))
            _, motions, missing = batch.inventory(self.root, cfg.batch)
            self.assertEqual({row["key"] for row in motions}, set(assigned))
            self.assertEqual(missing, [])
            for other in assignments:
                self.assertFalse(other & set(assigned))
            assignments.append(set(assigned))
        self.assertEqual(set.union(*assignments), expected)
        counts = [Counter(key.split("/")[0] for key in assigned) for assigned in assignments]
        for group in pending:
            self.assertLessEqual(max(c[group] for c in counts) - min(c[group] for c in counts), 1)
        self.assertIn("angry/L0_SayNo_17", assignments[1])
        self.assertIn("excited/L0_Approve_13", assignments[2])

    def test_assigned_motion_absent_or_unconverted_is_not_silently_skipped(self):
        (self.root / "curious").mkdir()
        (self.root / "curious/ready.npz").touch()
        selection = OmegaConf.create({"include_groups": ["curious"], "exclude_groups": [],
                                      "include_motions": ["curious/ready", "curious/missing"]})
        with self.assertRaisesRegex(ValueError, "Assigned motions absent.*curious/missing"):
            batch.inventory(self.root, selection)
        (self.root / "curious/missing.bvh").touch()
        _, motions, missing = batch.inventory(self.root, selection)
        self.assertEqual([row["key"] for row in motions], ["curious/ready"])
        self.assertEqual(len(missing), 1)
        with patch.object(batch, "check_gpu") as gpu, patch.object(batch, "run") as run:
            with self.assertRaisesRegex(ValueError, "Fix ALL inputs"):
                batch.train_prepared(SimpleNamespace(), {"missing": missing})
            gpu.assert_not_called()
            run.assert_not_called()

    def test_invalid_assignments_and_cross_host_single_motion_are_rejected(self):
        (self.root / "curious").mkdir()
        (self.root / "curious/clip.npz").touch()
        for keys, excluded, message in (
            ([], [], "non-empty"),
            (["curious/clip"] * 2, [], "duplicates"),
            (["curious/clip.npz"], [], "exact group/motion"),
            (["sad/clip"], [], "outside this recipe"),
            (["curious/clip"], ["curious/clip"], "also excluded"),
        ):
            with self.subTest(keys=keys, excluded=excluded):
                selection = OmegaConf.create({"include_groups": ["curious"], "exclude_groups": [],
                                              "include_motions": keys, "exclude_motions": excluded})
                with self.assertRaisesRegex(ValueError, message):
                    batch.inventory(self.root, selection)
        selection = OmegaConf.create({"include_groups": ["curious"], "exclude_groups": [],
                                      "include_motions": ["curious/clip"]})
        with self.assertRaisesRegex(ValueError, "outside this recipe"):
            batch.inventory(self.root, selection, "curious/other_host_clip")
        _, motions, _ = batch.inventory(self.root, selection, "curious/clip")
        self.assertEqual([row["key"] for row in motions], ["curious/clip"])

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
                self.assertEqual(cfg.training_control.min_iters, 2000)
                self.assertEqual(cfg.training_control.patience_evals, 6)
                self.assertEqual(cfg.training_control.target_consecutive_evals, 2)
                self.assertEqual(cfg.training_control.emergency.consecutive_evals, 2)
                self.assertEqual(cfg.training_control.reward_settle_iters, 200)
                self.assertEqual(cfg.training_control.random_curriculum_settle_iters, 200)
                self.assertEqual(cfg.training_control.eval_every_iters, 300)
                self.assertEqual(cfg.training_control.eval_checkpoint_interval, 100)
                self.assertEqual(cfg.training_control.eval_seed_workers, 3)
                self.assertEqual(cfg.training_control.eval_worker_gpu_mb, 1024)
                self.assertEqual(cfg.training_control.eval_gpu_reserve_mb, 512)
                self.assertEqual(cfg.training_control.eval_num_envs, 64)
                self.assertEqual(list(cfg.training_control.eval_seeds), [42, 123, 2026])
                self.assertEqual((cfg.checkpoint_interval, cfg.upload_interval), (100, 100))
                self.assertEqual(cfg.task.reward_weight_schedule, [])
                for name in ("observation", "input", "robot", "randomization", "l0_action_scaling", "sim"):
                    self.assertEqual(cfg.task[name], template.task[name])
                self.assertEqual(evaluation.task.max_episode_length, 1250)
                self.assertEqual(evaluation.checkpoint_load_mode, "eval")
                self.assertFalse(evaluation.training_control.early_stop or evaluation.training_control.select_best)
                self.assertEqual(
                    cfg.tensorboard.log_dir,
                    str(self.root / key / "train/tensorboard"),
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
        self.assertEqual(manifest["qpos_names"][7:], batch.model_joint_names(mujoco.MjModel.from_xml_path(str(batch.MODEL))))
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
        self.assertEqual(manifest["qpos_names"][7:],
                         batch.model_joint_names(mujoco.MjModel.from_xml_path(str(batch.MODEL))))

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
        with self.assertRaisesRegex(ValueError, "different recipe"):
            batch.verify_plan(self.root, plan, "other_host")
        config.write_text("total_iters: 200")
        with self.assertRaisesRegex(ValueError, "Prepared input/config changed"):
            batch.verify_plan(self.root, plan, "test")

    def test_dispatch_skips_only_verified_completion_and_refuses_incomplete(self):
        args = SimpleNamespace(batch_root=self.root, recipe="test", gpu="0", min_free_gpu_mb=12288)
        exp = self.root / "calm/clip"
        exp.mkdir(parents=True)
        plan = {"missing": [], "motions": [{"key": "calm/clip", "experiment": str(exp)}]}
        launches = []
        def run(command, log, *, env):
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "0")
            self.assertEqual(env["MIMIC_LITE_LOCAL_ASSETS_ONLY"], "1")
            launches.append(command)
            if "total_iters=2" not in command:
                (exp / "train").mkdir()
                (exp / "train/checkpoint_latest.pt").write_bytes(b"trained")
                batch.write_json(exp / "train/training_control/status.json",
                                 {"reason": "plateau", "actual_updates": 2550})
        with patch.object(batch, "verify_plan"), patch.object(batch, "record_source"), \
             patch.object(batch, "check_gpu") as gpu, patch.object(batch, "finite_checkpoint"), \
             patch.object(batch, "run", side_effect=run):
            batch.train_prepared(args, plan)
            batch.train_prepared(args, plan)
            self.assertEqual(len(launches), 2)
            self.assertIn(
                f"tensorboard.log_dir={exp / 'smoke/tensorboard'}",
                launches[0],
            )
            self.assertIn(f"tensorboard.log_dir={exp / 'train/tensorboard'}", launches[1])
            self.assertEqual((self.root / 'tensorboard/calm/clip').resolve(), exp / 'train/tensorboard')
            self.assertEqual(gpu.call_count, 2)
            incomplete = self.root / "sad/clip"
            (incomplete / "train").mkdir(parents=True)
            plan["motions"] = [{"key": "sad/clip", "experiment": str(incomplete)}]
            with self.assertRaisesRegex(FileExistsError, "Incomplete training"):
                batch.train_prepared(args, plan)
            self.assertEqual(len(launches), 2)

    def test_cloud_covers_hosts_two_three_and_twenty_updates_without_fear7(self):
        hosts = [set(batch.compose_recipe(f"l0_emotions_primary_host{i}", self.root).batch.include_motions)
                 for i in (1, 2, 3)]
        additions = {
            "affectionate/L0_act_cute_new_3", "affectionate/L0_act_cute_new_4",
            *(f"calm/L0_peace_new_{i:02d}_A" for i in range(1, 9)),
            "curious/L0_strange_new_1_A", "curious/L0_strange_new_6_A", "curious/L0_strange_new_8",
            "excited/L0_excited_new_6", "fearful/L0_fear_8_new_",
            "sad/L0_sad_new_2", "sad/L0_sad_new_3", "sad/L0_sad_new_4",
            "satisfied/L0_Approve_26", "satisfied/L0_satisfied_new_1",
        }
        cfg = batch.compose_recipe("l0_emotions_cloud", self.root)
        self.assertEqual(set(cfg.batch.include_motions), hosts[1] | hosts[2] | additions)
        self.assertEqual(len(cfg.batch.include_motions), 38)
        self.assertFalse(set(cfg.batch.include_motions) & hosts[0])
        self.assertEqual(set(cfg.batch.exclude_motions), {"fearful/L0_fear_7", "fearful/L0_fear_7_A"})

    def test_three_gpu_queue_runs_each_motion_once_with_isolated_workers(self):
        barrier = threading.Barrier(3, timeout=10)
        mutex = threading.Lock()
        active, seen, outcomes = set(), set(), []
        def execute(row, gpu):
            with mutex:
                self.assertNotIn(gpu, active)
                self.assertNotIn(row, seen)
                active.add(gpu)
                seen.add(row)
            barrier.wait()
            with mutex:
                active.remove(gpu)
            return {"motion": row, "gpu": gpu}
        batch.dispatch_motions(list(range(12)), ["0", "1", "2"], execute, outcomes.append)
        self.assertEqual(seen, set(range(12)))
        self.assertEqual(len(outcomes), 12)
        self.assertEqual({r["gpu"] for r in outcomes}, {"0", "1", "2"})

    def test_dispatch_failure_stops_new_assignments(self):
        seen = []
        def fail(row, gpu):
            seen.append(row)
            raise RuntimeError("smoke failed")
        with self.assertRaisesRegex(RuntimeError, "smoke failed"):
            batch.dispatch_motions(list(range(12)), ["0", "1", "2"], fail, lambda _: None)
        self.assertEqual(seen, [0])

    def test_duplicate_gpu_aliases_are_rejected(self):
        with patch.object(batch.subprocess, "check_output", return_value="GPU-abc\n"):
            with self.assertRaisesRegex(ValueError, "Duplicate physical GPU"):
                batch.resolve_gpus(["0", "GPU-abc"])

    def test_prepared_batch_rejects_runtime_model_change(self):
        with self.assertRaisesRegex(ValueError, "MJCF changed"):
            batch.verify_plan(self.root, {"recipe": "test", "model_sha256": "old"}, "test")



if __name__ == "__main__":
    unittest.main()
