import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from ideogram46_trainer.cli import parser
from ideogram46_trainer.gui import project as pr
from ideogram46_trainer.retention import CheckpointRetention
from ideogram46_trainer.schedule import schedule


class RetentionTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run = Path(tmp.name) / "runs" / "test"

    def fixture(self, step, world=1):
        folder = self.run / "checkpoints" / f"step-{step:08d}"
        folder.mkdir(parents=True)
        (folder / "complete.json").write_text(json.dumps({"step": step}), encoding="utf-8")
        for rank in range(world):
            (folder / f"rank-{rank:02d}.pt").write_bytes(b"fixture")
        return folder

    def test_disabled_keeps_all(self):
        retention = CheckpointRetention(self.run, 0, 1)
        for step in range(1, 5):
            self.fixture(step)
            retention.after_save(step)
        self.assertEqual(len(list(self.run.glob("checkpoints/*/complete.json"))), 4)

    @patch("builtins.print")
    def test_only_current_completed_saves_are_rotated(self, log):
        prior = self.fixture(10)
        history = self.run / "metrics.jsonl"
        history.write_bytes(b"history")
        lora = self.run.parents[1] / "output/ideogram4.6/example/lora/example_epoch_0000000010.safetensors"
        lora.parent.mkdir(parents=True)
        lora.write_bytes(b"lora")
        retention = CheckpointRetention(self.run, 2, 8)
        folders = []
        for step in (20, 30, 40, 50):
            folders.append(self.fixture(step, 8))
            retention.after_save(step)
        self.assertEqual([f.exists() for f in folders], [False, False, True, True])
        self.assertTrue((prior / "rank-00.pt").exists())
        self.assertEqual(history.read_bytes(), b"history")
        self.assertEqual(lora.read_bytes(), b"lora")
        self.assertEqual(log.call_count, 2)

    @patch("builtins.print")
    def test_incomplete_or_changed_folders_are_preserved(self, log):
        retention = CheckpointRetention(self.run, 1, 2)
        first = self.fixture(1, 2)
        retention.after_save(1)
        self.fixture(2, 1)
        retention.after_save(2)
        self.assertTrue((first / "complete.json").exists())
        (first / "notes.txt").write_bytes(b"preserve")
        third = self.fixture(3, 2)
        retention.after_save(3)
        (third / "rank-00.pt").write_bytes(b"changed file")
        fourth = self.fixture(4, 2)
        retention.after_save(4)
        for folder in (first, third, fourth):
            self.assertTrue((folder / "complete.json").exists())
        self.assertEqual(log.call_count, 3)

    def test_checkpoint_schedule_is_independent_from_loras(self):
        plan = schedule(35, 4, 50, True, 5, True, lora_every=10, save_checkpoints=False)
        self.assertEqual(plan.checkpoints, 0)
        self.assertEqual(list(plan.lora_saves), [10, 20, 30, 40, 50])
        self.assertTrue(plan.lora_due(450, 1750))
        for command in (None, "pause", "stop", "save"):
            self.assertFalse(plan.due(450, 1750, command))
        plan = schedule(3, 4, 2, False, 5, True, save_checkpoints=False)
        self.assertFalse(plan.split)
        self.assertEqual(plan.total, 8)
        self.assertTrue(schedule(3, 4, 5, False, 5, False).due(1, 4, "pause"))

    def test_old_profiles_and_invalid_retention(self):
        path = self.run.parent.parent / "old.toml"
        path.write_text("stage_every_save = true\nsave = 4\n", encoding="utf-8")
        cfg = pr.read(path)
        self.assertFalse(cfg["prune_checkpoints"])
        self.assertTrue(cfg["stage_final"])
        self.assertFalse(cfg["save_epochs"])
        path.write_text("keep_checkpoints = 0\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            pr.read(path)

    def test_profile_cli_and_peak_disk_counts(self):
        models = self.run.parent.parent
        for weight in (pr.QWEN, pr.VAE):
            (models / weight).touch()
        cfg = dict(pr.defaults(), models=str(models), epochs=True, steps=50, data="datasets/example")
        def check(peak, candidates):
            run = pr.validate_settings(cfg, 35)
            self.assertEqual(pr.storage_counts(cfg, run), (peak, candidates))
            cmd = pr.train_command(cfg, [{"person": "example"}] * 35, "id", Path("control"))
            return parser().parse_args(cmd[4:])
        args = check(10, 0)
        self.assertFalse(args.no_checkpoints or args.stage_final or args.stage_every_save or args.keep_checkpoints)
        cfg.update(prune_checkpoints=True, stage_final=True)
        args = check(3, 1)
        self.assertEqual(args.keep_checkpoints, 2)
        self.assertTrue(args.stage_final)
        cfg.update(stage_every_save=True)
        self.assertTrue(check(3, 10).stage_every_save)
        cfg.update(save_checkpoints=False)
        args = check(0, 1)
        self.assertTrue(args.no_checkpoints and args.stage_final)
        self.assertFalse(args.stage_every_save or args.keep_checkpoints or args.save_every_epochs)
        cfg.update(stage_final=False)
        self.assertEqual(check(0, 0).lora_every_epochs, 10)
        cfg.update(steps=3)
        with self.assertRaises(ValueError):
            pr.validate_settings(cfg, 35)
