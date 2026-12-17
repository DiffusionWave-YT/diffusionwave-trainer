from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory
import tomllib
import unittest
from unittest.mock import patch

from ideogram46_trainer.gui import project as ide
from krea2 import project as krea
from minimax_h3 import project as h3
from trainer_app.presets import PRESETS, install_profiles
from trainer_app.server import Trainer


class Presets(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        folder = self.root / "presets"
        folder.mkdir()
        for name in PRESETS.values():
            source = Path(__file__).resolve().parents[1] / "presets" / name
            (folder / name).write_bytes(source.read_bytes())
        for project in (ide, krea, h3):
            self.enterContext(patch.object(project, "ROOT", self.root))
        for project, model in ((ide, "ideogram4.6"), (h3, "minimax_h3")):
            self.enterContext(patch.object(project, "PROFILES", self.root / "profiles" / model))

    def test_public_profiles_and_startup(self):
        install_profiles(self.root)
        router = Trainer()
        for model, name in PRESETS.items():
            with self.subTest(model=model):
                raw = tomllib.loads((self.root / "presets" / name).read_text(encoding="utf-8"))
                boot = router.api("init", dict(model=model))
                self.assertEqual(boot["cfg"], raw)
                self.assertEqual(boot["defaults"], raw)
                self.assertEqual(router.api("profiles", dict(model=model)), [name])
                self.assertEqual(router.api("open", dict(model=model, name=name)), raw)
                self.assertEqual(raw["model_id"], model)
                self.assertEqual(raw["name"], Path(name).stem)
                self.assertEqual((raw["data"], raw["include"], raw["resume"], raw.get("stage_source", "")),
                                 ("dataset", [], "", ""))
                for key in ("models", "cache", "data"):
                    self.assertFalse(PureWindowsPath(raw[key]).anchor)
                    self.assertNotIn("..", PureWindowsPath(raw[key]).parts)
                for key, value in raw.items():
                    if key.endswith(("_file", "_folder")):
                        self.assertEqual(PureWindowsPath(value).name, value)
                self.assertEqual((raw["rank"], raw["alpha"], raw["batch_size"], raw["accumulate"]), (32, 32., 1, 1))
                self.assertEqual((raw["optimizer"], raw["lr"], raw["lr_curve"], raw["warmup"]),
                                 ("adamw", .0001, "constant", 0))
                self.assertTrue(raw["epochs"] and raw["lora_by_epoch"] and raw["save_epochs"])
                self.assertEqual((raw["steps"], raw["lora_every"], raw["save"]), (60 if model == "ideogram4.6" else 20, 5, 10))
                if model == "ideogram4.6":
                    self.assertEqual((raw["adapter"], raw["adapter_file"]), (3, ide.AUX[3]))
                    self.assertEqual((raw["timestep_sampling"], raw["dw_shape"], raw["dw_center"]), ("dw_exp", "bell", .65))
                    self.assertEqual(ide.official_lora(raw)["rank"], 256)
                elif model == "krea2":
                    self.assertEqual((raw["dit_file"], raw["ram_blocks"]), (krea.SPECS[0].default, 8))
                else:
                    self.assertTrue(h3.native(raw))
                    self.assertEqual(h3.selected(raw), h3.NATIVE)
                    changed = dict(raw, include=["sample"], optimizer="adam", lr=.0003, lr_curve="cosine")
                    restored = router.api("refpreset", dict(model=model, cfg=changed))
                    self.assertEqual(restored, dict(raw, include=["sample"]))

    def test_install_preserves_user_files_and_reset_stays_clean(self):
        (self.root / "datasets").mkdir()
        install_profiles(self.root)
        router = Trainer()
        for model, name in PRESETS.items():
            boot = router.api("init", dict(model=model))
            self.assertEqual(boot["cfg"]["data"], "datasets")
            custom = dict(boot["cfg"], include=["sample"], rank=16)
            router.api("save", dict(model=model, name=name, cfg=custom, overwrite=True))
            install_profiles(self.root)
            self.assertEqual(router.api("open", dict(model=model, name=name)), custom)
            self.assertEqual(router.api("init", dict(model=model))["cfg"], boot["cfg"])

    def test_desktop_restores_base_settings(self):
        from importlib.util import find_spec
        if find_spec("PySide6") is None:
            self.skipTest("Optional Qt desktop is not installed")
        from PySide6.QtWidgets import QApplication
        from ideogram46_trainer.gui.window import Window
        app = QApplication.instance() or QApplication(["Trainer", "-platform", "offscreen"])
        with patch.object(ide, "LOCAL", self.root / "local"), patch.object(Window, "refresh_gpu"), \
                patch.object(Window, "confirm", return_value=True):
            window = Window()
            self.addCleanup(window.close)
            expected = ide.read(self.root / "presets" / PRESETS["ideogram4.6"])
            self.assertEqual(window.cfg, expected)
            window.cfg.update(steps=1, include=["sample"])
            window.reset_profile()
            app.processEvents()
            self.assertEqual(window.cfg, expected)
