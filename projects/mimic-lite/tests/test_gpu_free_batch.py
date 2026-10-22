"""CPU checks for the approved 32-motion, three-platform assignment."""
from collections import Counter
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import train_emotion_batch as batch


EXPECTED = (
    """affectionate/L0_act_cute_new_3
calm/L0_peace_new_02_A
calm/L0_peace_new_04_A
calm/L0_peace_new_05_A
curious/L0_strange_new_6_A
excited/L0_excited_8
excited/L0_excited_new_1
fearful/L0_fear_new_1
sad/L0_sad_new_2
sad/L0_sad_new_4
satisfied/L0_Approve_8""".splitlines(),
    """affectionate/L0_act_cute_new_4
calm/L0_peace_new_01_A
calm/L0_peace_new_03_A
calm/L0_peace_new_08_A
curious/L0_strange_new_1_A
curious/L0_strange_new_4
excited/L0_Approve_13
excited/L0_excited_new_4
fearful/L0_fear_8_new_
sad/L0_sad_new_3
satisfied/L0_Approve_26""".splitlines(),
    """angry/L0_angry_new_2
calm/L0_peace_new_06_A
calm/L0_peace_new_07_A
curious/L0_strange_1
curious/L0_strange_new_8
excited/L0_excited_new_5
excited/L0_excited_new_6
fearful/L0_fear_new_2
sad/L0_sad_10
satisfied/L0_satisfied_new_1""".splitlines(),
)


class GPUFreeBatchTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="gpu free batch ")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        environment = patch.dict(os.environ)
        environment.start()
        self.addCleanup(environment.stop)

    def recipe(self, platform):
        return batch.compose_recipe(f"l0_emotions_gpu_free_platform{platform}", self.root / "output")

    def test_assignment_covers_pending_cloud_without_host1_or_completed(self):
        completed = {
            "angry/L0_SayNo_17", "angry/L0_angry_baoshouqiaojiao",
            "curious/L0_strange_new_3_A", "curious/L0_strange_new_5_1",
            "affectionate/L0_act_cute_new_1", "angry/L0_angry_9",
        }
        cloud = batch.compose_recipe("l0_emotions_cloud", self.root / "output")
        host1 = batch.compose_recipe("l0_emotions_primary_host1", self.root / "output")
        assignments = [set(self.recipe(i).batch.include_motions) for i in (1, 2, 3)]
        self.assertEqual([len(a) for a in assignments], [11, 11, 10])
        self.assertEqual(set.union(*assignments), set(cloud.batch.include_motions) - completed)
        counts = Counter(key for assigned in assignments for key in assigned)
        self.assertEqual(set(counts.values()), {1})
        self.assertFalse(set(counts) & (set(host1.batch.include_motions) | completed))
        self.assertFalse(set(counts) & {"fearful/L0_fear_7", "fearful/L0_fear_7_A"})

    def test_full_and_partitioned_datasets_select_exact_approved_assignments(self):
        full = self.root / "full"
        extras = {"angry/L0_angry_9", "calm/L0_peace_2", "fearful/L0_fear_7_A"}
        for key in set.union(*map(set, EXPECTED)) | extras:
            folder = full / key
            folder.mkdir(parents=True)
            (folder / f"{folder.name}.npz").touch()
        for i, expected in enumerate(EXPECTED, 1):
            selection = self.recipe(i).batch
            self.assertEqual(list(selection.include_motions), expected)
            subset = self.root / f"platform_{i}"
            for key in expected:
                shutil.copytree(full / key, subset / key)
            for dataset in (full, subset):
                _, rows, missing = batch.inventory(dataset, selection)
                self.assertEqual([row["key"] for row in rows], expected)
                self.assertEqual(missing, [])
            wrong_key = next(key for key in EXPECTED[i % 3] if key.split("/")[0] in selection.include_groups)
            with self.assertRaisesRegex(ValueError, "outside this recipe"):
                batch.inventory(full, selection, wrong_key)

    def test_three_gpu_recipe_selects_exact_union_from_complete_dataset(self):
        cfg = batch.compose_recipe("l0_emotions_gpu_free_3gpu", self.root / "output")
        expected = set.union(*map(set, EXPECTED))
        self.assertEqual(len(cfg.batch.include_motions), 32)
        self.assertEqual(set(cfg.batch.include_motions), expected)
        for key in expected | {"calm/L0_peace_2", "angry/L0_angry_9", "fearful/L0_fear_7_A"}:
            folder = self.root / "dataset" / key
            folder.mkdir(parents=True)
            (folder / f"{folder.name}.npz").touch()
        _, rows, missing = batch.inventory(self.root / "dataset", cfg.batch)
        self.assertEqual({row["key"] for row in rows}, expected)
        self.assertEqual(missing, [])

    def shell_fixture(self):
        scripts = self.root / "projects/mimic-lite/scripts"
        scripts.mkdir(parents=True)
        for source in SCRIPTS.glob("batch_train_emotions_gpu_free*.sh"):
            shutil.copy2(source, scripts / source.name)
        interpreter = self.root / "capture_python"
        interpreter.write_text(
            f"#!{sys.executable}\n"
            "import json, os, sys\n"
            "print(json.dumps({'args': sys.argv[1:], 'cwd': os.getcwd(), "
            "'env': {k: os.environ.get(k) for k in "
            "('HF_HUB_OFFLINE', 'HF_HUB_DISABLE_TELEMETRY', 'MIMIC_LITE_LOCAL_ASSETS_ONLY', 'MUJOCO_GL')}}))\n"
        )
        interpreter.chmod(0o755)
        environment = dict(os.environ, MIMIC_LITE_PYTHON=str(interpreter),
                           HF_HUB_OFFLINE="0", MIMIC_LITE_LOCAL_ASSETS_ONLY="0")
        return scripts, environment

    def test_entries_select_split_or_repository_data_and_forward_options(self):
        scripts, environment = self.shell_fixture()
        for i in (1, 2, 3):
            entry = scripts / f"batch_train_emotions_gpu_free_platform{i}.sh"
            split = self.root / f"dataset/emotions_gpu_free_20261020/platform_{i}/dataset/emotions"
            for dataset in (self.root / "dataset/emotions", split):
                dataset.mkdir(parents=True, exist_ok=True)
                result = subprocess.run(["bash", entry, "--prepare-only", "--gpu", "GPU-test"],
                                        env=environment, capture_output=True, text=True, check=True)
                captured = json.loads(result.stdout)
                args = captured["args"]
                self.assertEqual(args[:3], ["projects/mimic-lite/scripts/train_emotion_batch.py",
                                           "--dataset-root", str(dataset)])
                self.assertEqual(args[3:], ["--prepare-only", "--gpu", "GPU-test",
                                           "--recipe", f"l0_emotions_gpu_free_platform{i}"])
                self.assertEqual(captured["cwd"], str(self.root))
                self.assertEqual(captured["env"], {
                    "HF_HUB_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
                    "MIMIC_LITE_LOCAL_ASSETS_ONLY": "1", "MUJOCO_GL": "egl",
                })
        result = subprocess.run(
            ["bash", entry, "--dataset-root", "/external data/emotions",
             "--run-prepared", "--batch-root", "/saved batch"],
            env=environment, capture_output=True, text=True, check=True,
        )
        args = json.loads(result.stdout)["args"]
        self.assertEqual(args[3:-2], ["--dataset-root", "/external data/emotions",
                                     "--run-prepared", "--batch-root", "/saved batch"])

    def test_platform_entries_reject_recipe_replacement_and_multiple_gpus(self):
        scripts, environment = self.shell_fixture()
        entry = scripts / "batch_train_emotions_gpu_free_platform1.sh"
        for arguments in (["--recipe", "l0_emotions_cloud"], ["--recipe=l0_emotions_cloud"],
                          ["--gpus", "0", "1"], ["--gpus=0"]):
            result = subprocess.run(["bash", entry, *arguments], env=environment,
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 2)
            self.assertEqual(result.stdout, "")
        result = subprocess.run(["bash", scripts / "batch_train_emotions_gpu_free.sh", "4"],
                                env=environment, capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)

    def test_three_gpu_entry_defaults_overrides_and_fixed_recipe(self):
        scripts, environment = self.shell_fixture()
        entry = scripts / "batch_train_emotions_gpu_free_3gpu.sh"
        split = self.root / "dataset/emotions_gpu_free_20261020/three_gpu/dataset/emotions"
        for dataset in (self.root / "dataset/emotions", split):
            dataset.mkdir(parents=True, exist_ok=True)
            result = subprocess.run(["bash", entry, "--prepare-only"], env=environment,
                                    capture_output=True, text=True, check=True)
            captured = json.loads(result.stdout)
            self.assertEqual(captured["args"], [
                "projects/mimic-lite/scripts/train_emotion_batch.py",
                "--dataset-root", str(dataset), "--gpus", "0", "1", "2", "--prepare-only",
                "--recipe", "l0_emotions_gpu_free_3gpu",
            ])
            self.assertEqual(captured["env"]["MIMIC_LITE_LOCAL_ASSETS_ONLY"], "1")
        result = subprocess.run(
            ["bash", entry, "--gpus", "GPU-a", "GPU-b", "GPU-c",
             "--dataset-root", "/custom emotions", "--run-prepared", "--batch-root", "/saved batch"],
            env=environment, capture_output=True, text=True, check=True,
        )
        arguments = json.loads(result.stdout)["args"]
        self.assertEqual(arguments[7:-2], [
            "--gpus", "GPU-a", "GPU-b", "GPU-c", "--dataset-root", "/custom emotions",
            "--run-prepared", "--batch-root", "/saved batch",
        ])
        for arguments in (["--recipe", "l0_emotions_cloud"], ["--recipe=l0_emotions_cloud"],
                          ["--gpu", "0"], ["--gpu=0"]):
            result = subprocess.run(["bash", entry, *arguments], env=environment,
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 2)
            self.assertEqual(result.stdout, "")

    def test_archive_provenance_works_without_git_and_records_local_edits(self):
        source = self.root / "source.py"
        source.write_text("original source\n")
        manifest = {
            "git_commit": "a" * 40, "git_status": " M source.py\n",
            "files": {"source.py": {"sha256": batch.sha256(source)}},
        }
        batch.write_json(self.root / "SOURCE_MANIFEST.json", manifest)
        with patch.object(batch, "ROOT", self.root), patch.object(batch.subprocess, "check_output") as git:
            batch.record_source(self.root / "records1")
            self.assertEqual(json.loads((self.root / "records1/source_archive.json").read_text())["changed_files"], {})
            source.write_text("server edit\n")
            batch.record_source(self.root / "records2")
            record = json.loads((self.root / "records2/source_archive.json").read_text())
            self.assertEqual(record["changed_files"], {"source.py": batch.sha256(source)})
            self.assertEqual((self.root / "records2/source_commit.txt").read_text().strip(), "a" * 40)
            source.unlink()
            batch.record_source(self.root / "records3")
            self.assertEqual(json.loads((self.root / "records3/source_archive.json").read_text())["changed_files"],
                             {"source.py": None})
            git.assert_not_called()

    def test_unidentified_source_archive_fails_before_launch(self):
        with patch.object(batch, "ROOT", self.root):
            with self.assertRaisesRegex(FileNotFoundError, "SOURCE_MANIFEST.json"):
                batch.record_source(self.root / "records")


if __name__ == "__main__":
    unittest.main()
