"""CPU checks for lossless event relocation and batch TensorBoard indexing."""
import fcntl
import json
from pathlib import Path
import sys
import tempfile
import unittest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
from tensorboard_layout import directory_identity, ensure_batch_tensorboard_link, migrate, migration_plan


class TensorboardLayoutTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="tensorboard layout ")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.batch = self.root / "batch"
        self.batch.mkdir()
        self.rows = []

    def legacy(self, key):
        exp = self.batch / key
        (exp / "train").mkdir(parents=True)
        (exp / "train/checkpoint_latest.pt").write_bytes(b"model")
        source = self.batch / "tensorboard" / key
        source.mkdir(parents=True)
        (source / "events.out.tfevents.example").write_bytes(b"event contents")
        self.rows.append({"key": key, "experiment": str(exp)})
        (self.batch / "batch_plan.json").write_text(json.dumps({"motions": self.rows}))
        return exp, source

    def test_lossless_migration_preserves_frozen_inputs_and_batch_view(self):
        exp, source = self.legacy("calm/clip")
        (source / "metadata").mkdir()
        (source / "metadata/info.txt").write_text("details")
        (exp / "smoke/tensorboard").mkdir(parents=True)
        (exp / "smoke/tensorboard/events.out.tfevents.smoke").write_bytes(b"smoke")
        before = directory_identity(source)
        plan_before = (self.batch / "batch_plan.json").read_bytes()
        records = migrate(self.root, self.root / "migration.json")
        self.assertEqual(len(records), 1)
        self.assertTrue(source.is_symlink())
        self.assertFalse(Path(source.readlink()).is_absolute())
        self.assertEqual(source.resolve(), exp / "train/tensorboard")
        self.assertEqual(directory_identity(exp / "train/tensorboard"), before)
        self.assertEqual((self.batch / "batch_plan.json").read_bytes(), plan_before)
        self.assertEqual((exp / "train/checkpoint_latest.pt").read_bytes(), b"model")
        self.assertEqual((exp / "smoke/tensorboard/events.out.tfevents.smoke").read_bytes(), b"smoke")
        self.assertEqual(json.loads((self.root / "migration.json").read_text())["status"], "complete")
        self.assertEqual(migration_plan(self.root), [])

    def test_preview_does_not_create_files_or_move_logs(self):
        _, source = self.legacy("calm/clip")
        before = directory_identity(self.root)
        self.assertEqual(len(migration_plan(self.root)), 1)
        self.assertEqual(directory_identity(self.root), before)
        self.assertFalse(source.is_symlink())

    def test_collision_is_detected_before_any_run_moves(self):
        _, first = self.legacy("calm/a")
        exp, second = self.legacy("calm/b")
        (exp / "train/tensorboard").mkdir()
        (exp / "train/tensorboard/events.out.tfevents.other").write_text("keep")
        with self.assertRaises(FileExistsError):
            migrate(self.root, self.root / "migration.json")
        self.assertFalse(first.is_symlink() or second.is_symlink())
        self.assertFalse((self.root / "migration.json").exists())

    def test_active_batch_or_validation_prevents_migration(self):
        exp, source = self.legacy("calm/clip")
        for path in (self.batch / ".batch.lock", exp / ".validate_all.lock", exp / ".validate.lock"):
            with self.subTest(path=path), path.open("a") as stream:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                with self.assertRaises(BlockingIOError):
                    migrate(self.root, self.root / "migration.json")
                self.assertFalse(source.is_symlink())

    def test_new_batch_index_does_not_prematurely_create_train_directory(self):
        exp = self.batch / "calm/clip"
        exp.mkdir(parents=True)
        target = ensure_batch_tensorboard_link(exp)
        self.assertEqual(target, exp / "train/tensorboard")
        self.assertFalse((exp / "train").exists())
        self.assertEqual(ensure_batch_tensorboard_link(exp), target)
        target.mkdir(parents=True)
        (target / "events.out.tfevents.example").write_bytes(b"events")
        self.assertEqual((self.batch / "tensorboard/calm/clip/events.out.tfevents.example").read_bytes(), b"events")

    def test_new_training_never_replaces_existing_event_directory(self):
        exp, source = self.legacy("calm/clip")
        with self.assertRaises(FileExistsError):
            ensure_batch_tensorboard_link(exp)
        self.assertEqual((source / "events.out.tfevents.example").read_bytes(), b"event contents")


if __name__ == "__main__":
    unittest.main()
