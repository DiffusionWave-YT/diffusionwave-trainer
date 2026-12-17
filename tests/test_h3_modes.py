from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image

from minimax_h3 import dataset as ds, project as pr
from minimax_h3.web import H3Trainer, source


class H3Modes(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        for key, folder in {"ROOT": "", "PROFILES": "profiles", "RUNS": "runs"}.items():
            self.enterContext(patch.object(pr, key, self.root / folder))
        self.folder = self.root / "dataset" / "test"
        self.folder.mkdir(parents=True)
        self.cfg = dict(pr.defaults(), data="dataset/test")
        (self.folder / "clip.mp4").touch()
        (self.folder / "clip.txt").write_text("Synthetic scene", encoding="utf-8")
        self.enterContext(patch.object(pr, "inventory", return_value={}))
        self.enterContext(patch.object(pr, "model_key", return_value="synthetic"))
        read = ds.media

        def headers(path, target=False, *, scan=None):
            if path.suffix == ".mp4":
                return "video", 124 / 24, (96, 64, 124)
            if path.suffix == ".wav":
                return "audio", 3., ()
            return read(path, target, scan=scan)

        self.enterContext(patch.object(ds, "media", side_effect=headers))

    def review(self, mode):
        return ds.review(dict(self.cfg, mode=mode))

    def test_exponential_lr_and_legacy_signature(self):
        old = self.cfg.copy()
        old.pop("lr_final")
        self.assertEqual(pr.config(old), self.cfg)
        self.assertEqual(pr.plan(old, 1, "test"), pr.plan(self.cfg, 1, "test"))
        c = pr.config(dict(self.cfg, lr_curve="exponential", lr=1e-4, lr_final=1e-6))
        _, signature = pr.plan(c, 1, "test")
        self.assertNotEqual(pr.plan(dict(c, lr_final=2e-6), 1, "test")[1], signature)
        self.assertEqual(pr.plan(dict(c, lr_end_percent=20), 1, "test")[1], signature)
        with self.assertRaises(ValueError):
            pr.config(dict(c, lr_final=0.))

    def test_modes_and_legacy_profiles(self):
        trainer = H3Trainer()
        self.assertEqual(trainer.api("init", {})["modes"], pr.MODES)
        self.assertEqual(pr.ANCHORS["i2va"], ("first",))
        keys = set()
        for mode in pr.MODES:
            cfg = dict(self.cfg, mode=mode)
            pr.save(pr.PROFILES / "h3.toml", cfg)
            self.assertEqual(trainer.api("open", {"name": "h3"}), cfg)
            variant = "transformer_ref" if mode == "ref2va" else "transformer"
            self.assertEqual(pr.components(cfg)[0], variant)
            if mode not in ("ref2va", "i2va"):
                report = self.review(mode)
                self.assertFalse(report.issues)
                self.assertFalse(report.items[0].first_image or report.items[0].refs)
                keys.add(report.key)
        self.assertEqual(len(keys), 4)
        with self.assertRaises(ValueError):
            pr.config(dict(self.cfg, mode="unknown"))

    def test_i2va_required_image_and_header_only(self):
        self.assertIn("clip.png", self.review("i2va").issues[0])
        path = self.folder / "clip.PNG"
        Image.new("RGB", (64, 96)).save(path)
        self.assertIn("96×64", self.review("i2va").issues[0])
        Image.new("RGBA", (96, 64)).save(path)
        self.assertIn("RGB", self.review("i2va").issues[0])
        Image.new("RGB", (96, 64)).save(path)
        with patch.object(Image.Image, "load", side_effect=AssertionError("pixel decode")):
            valid = self.review("i2va")
        self.assertFalse(valid.issues)
        self.assertEqual(valid.items[0].first_image, "dataset/test/clip.PNG")
        self.assertEqual(valid.items[0].refs, ())
        self.assertNotEqual(valid.key, self.review("first").key)
        Image.new("RGB", (96, 64), "white").save(path)
        self.assertNotEqual(valid.key, self.review("i2va").key)
        (self.folder / "clip.jpg").touch()
        self.assertIn("clip.jpg", self.review("i2va").issues[0])
        self.assertFalse(self.review("t2va").issues)

    def test_flat_ref2va_pairs_by_stem_and_keeps_reference_independent(self):
        image = self.folder / "clip.jpg"
        Image.new("RGB", (64, 96)).save(image)
        (self.folder / "clip_0002.mp4").touch()
        (self.folder / "clip_0002.TXT").write_text("Scene", encoding="utf-8")
        Image.new("RGB", (96, 64)).save(self.folder / "CLIP_0002.PNG")
        with patch.object(Image.Image, "load", side_effect=AssertionError("pixel decode")):
            report = self.review("ref2va")
        self.assertFalse(report.issues)
        self.assertEqual(len(report.items), 2)
        first, second = report.items
        self.assertEqual(first.refs, ("dataset/test/clip.jpg",))
        self.assertFalse(first.first_image)
        self.assertEqual(second.refs, ("dataset/test/CLIP_0002.PNG",))
        self.assertEqual(second.caption, "dataset/test/clip_0002.TXT")
        self.assertIn("96×64", self.review("i2va").issues[0])
        Image.new("RGB", (64, 96), "white").save(image)
        changed = self.review("ref2va")
        self.assertNotEqual(first.key, changed.items[0].key)
        self.assertEqual(second.key, changed.items[1].key)

    def test_ref2va_orphans_and_ambiguous_matches_block_review(self):
        for name in ("clip.jpg", "clip.png", "orphan.jpg", "another.txt"):
            (self.folder / name).touch()
        cfg = dict(self.cfg, mode="ref2va")
        trainer = H3Trainer()
        trainer.execute("review", cfg, {"dataset_only": True})
        self.assertEqual(trainer.result, "issues")
        self.assertIsNone(trainer.report_for(cfg))
        for name in ("clip.jpg", "clip.png", "orphan.jpg", "another.txt"):
            self.assertIn(name, str(trainer.report.issues))
        (self.folder / "clip.png").unlink()
        (self.folder / "clip.refs").mkdir()
        self.assertIn("clip.refs", str(self.review("ref2va").issues))

    def test_separate_ref2va_folders_keep_output_root(self):
        for name in ("video", "txt", "refs"):
            (self.folder / name).mkdir()
        for name, folder in (("clip.mp4", "video"), ("clip.txt", "txt")):
            (self.folder / name).rename(self.folder / folder / name)
        Image.new("RGB", (64, 64)).save(self.folder / "refs/clip.jpg")
        cfg = dict(self.cfg, mode="ref2va")
        report = ds.review(cfg)
        self.assertFalse(report.issues)
        self.assertEqual(pr.output(cfg).name, "test")
        self.assertEqual(pr.output(cfg).folder, self.root / "output/minimax_h3/test/lora")
        item, = report.items
        self.assertEqual(item.video, "dataset/test/video/clip.mp4")
        self.assertEqual(item.caption, "dataset/test/txt/clip.txt")
        self.assertEqual(item.refs, ("dataset/test/refs/clip.jpg",))
        (self.folder / "video/next.mp4").touch()
        result = ds.review(cfg)
        self.assertEqual(result.items, [item])
        self.assertIn("txt/next.txt", result.issues[0])
        self.assertIn("refs/next", result.issues[0])
        (self.folder / "mixed.mp4").touch()
        with self.assertRaisesRegex(ValueError, "Ref2VA"):
            ds.review(cfg)

    def test_reference_order_and_limits(self):
        folder = self.folder / "clip.refs"
        self.assertIn(folder.name, self.review("ref2va").issues[0])
        folder.mkdir()
        (folder / "03.wav").touch()
        self.assertIn("image or video", self.review("ref2va").issues[0])
        (folder / "02.mp4").touch()
        Image.new("RGB", (64, 64)).save(folder / "01.png")
        report = self.review("ref2va")
        self.assertFalse(report.issues)
        self.assertEqual([Path(p).name for p in report.items[0].refs], ["01.png", "02.mp4", "03.wav"])
        self.assertFalse(report.items[0].first_image)
        for i in (4, 5, 6):
            (folder / f"0{i}.wav").touch()
        self.assertIn("audio", self.review("ref2va").issues[0])

    def test_full_output_follows_duration_and_is_separate_from_lora(self):
        for epochs, unit in ((True, "epoch"), (False, "steps")):
            cfg = dict(self.cfg, stream=False, epochs=epochs, steps=7, lora_by_epoch=not epochs)
            run, _ = pr.plan(cfg, 15, "synthetic", full=True)
            path = pr.full_export(cfg, run)
            self.assertEqual(path, self.root / "output/minimax_h3/test/finetuning" / f"test_{unit}_0000000007.safetensors")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
            with self.assertRaisesRegex(ValueError, "Already exists"):
                pr.check_space(cfg, run, full=True)
            self.assertEqual(H3Trainer().api("files", dict(cfg=cfg)), [])

    def test_review_and_cache_are_scoped_to_mode(self):
        trainer = H3Trainer()
        trainer.report = self.review("t2va")
        trainer.reviewed = source(self.cfg)
        trainer.cache_key = trainer.report.key, self.cfg["cache"]
        self.assertTrue(trainer.summary(self.cfg, False)["cached"])
        for mode in ("first", "i2va", "ref2va"):
            changed = dict(self.cfg, mode=mode)
            info = trainer.summary(changed, False)
            self.assertEqual(info["count"], 0)
            self.assertFalse(info["cached"])
            with self.assertRaises(ValueError):
                trainer.api("settings", {"cfg": changed})
            self.assertNotEqual(pr.plan(changed, 1, "same")[1], pr.plan(self.cfg, 1, "same")[1])

    def test_bad_clip_blocks_the_whole_dataset(self):
        (self.folder / "missing.mp4").touch()
        controller = H3Trainer()
        controller.execute("review", self.cfg, {})
        self.assertEqual(controller.result, "issues")
        self.assertEqual(len(controller.report.items), 1)
        self.assertIn("missing.txt", controller.report.issues[0])
        self.assertFalse(controller.report_for(self.cfg))
        with self.assertRaises(ValueError):
            controller.api("settings", {"cfg": self.cfg})
