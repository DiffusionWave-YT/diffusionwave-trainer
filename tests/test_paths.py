import json
from pathlib import Path
import shutil
import tempfile
import tomllib
import unittest
from unittest.mock import patch

from ideogram46_trainer.formats import AUX, DIT, MODELS, QWEN, VAE, model_directory, weight_path
from ideogram46_trainer.gui import project as pr


class PortablePathsTest(unittest.TestCase):
    def test_copy_to_another_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            original = Path(tmp) / "first"
            copy = Path(tmp) / "Entrenador portátil"
            weights = original / MODELS
            weights.mkdir(parents=True)
            for name in (DIT, QWEN, VAE, *AUX[1:]):
                (weights / name).touch()
            self.assertEqual(model_directory(original / "models"), weights)
            self.assertEqual(weight_path(original / "models" / DIT), weights / DIT)
            self.assertEqual(weight_path(original / "models" / AUX[2]), weights / AUX[2])
            self.assertEqual(weight_path(original / "models" / "unrelated.pt"), original / "models" / "unrelated.pt")
            sample = Path("dataset") / "person"
            checkpoint = Path("runs/old/checkpoints/step-00000001")
            (original / checkpoint).mkdir(parents=True)
            (original / checkpoint / "rank-00.pt").touch()
            (original / checkpoint / "complete.json").write_text(json.dumps(
                dict(step=1, position=1, signature=dict(mode="lora", accumulate=4))), encoding="utf-8")
            with patch.object(pr, "ROOT", original):
                cfg = pr.defaults()
                self.assertEqual(cfg["models"], "models/ideogram4.6")
                cfg.update(models=str(original / "models"), cache=str(original / "cache"),
                           resume=str(original / checkpoint), data=str(original / sample),
                           adapter=2, atol="0", rtol="0")
                pr.save(original / "p.toml", cfg)
                stored = tomllib.loads((original / "p.toml").read_text(encoding="utf-8"))
                self.assertEqual([stored[k] for k in pr.PATH_FIELDS],
                                 [MODELS.as_posix(), sample.as_posix(), "cache", checkpoint.as_posix(), ""])
                row = dict(target=str(original / sample / "target.png"),
                           refs=[str(original / sample / "ref.png")], text="test")
                cmd = pr.prepare_command(stored, [row])
                dataset = Path(cmd[cmd.index("--data") + 1])
                self.assertEqual(dataset, sample)
                self.assertFalse(Path(cmd[cmd.index("--models") + 1]).is_absolute())
                index = pr.index_path(stored, [row])
            shutil.copytree(original, copy)
            with patch.object(pr, "ROOT", copy), patch.object(pr, "RUNS", copy / "runs"):
                loaded = pr.read(copy / "p.toml")
                self.assertEqual(loaded, stored)
                self.assertEqual(cmd[cmd.index("--reviewed-index") + 1], index.name)
                self.assertEqual(pr.local_path(dataset), copy / sample)
                moved = dict(target=str(copy / sample / "target.png"),
                             refs=[str(copy / sample / "ref.png")], text="test")
                self.assertEqual(pr.index_path(loaded, [moved]).name, index.name)
                cmd = pr.train_command(loaded, [moved], "new", copy / "configs/control")
                for flag in ("--index", "--weights", "--adapter", "--resume", "--control", "--run"):
                    self.assertFalse(Path(cmd[cmd.index(flag) + 1]).is_absolute())
                self.assertEqual(cmd[cmd.index("--weights") + 1], (MODELS / DIT).as_posix())
                self.assertEqual(cmd[cmd.index("--adapter") + 1], (MODELS / AUX[2]).as_posix())
                verify = pr.verify_command(loaded, copy / "runs/old/staging/demo.safetensors")
                self.assertEqual(verify[verify.index("--base") + 1], (MODELS / DIT).as_posix())
                self.assertEqual(verify[verify.index("--candidate") + 1], "runs/old/staging/demo.safetensors")

    def test_legacy_profile_remaps_old_project_even_if_it_still_exists(self):
        with tempfile.TemporaryDirectory() as tmp:
            old = Path(tmp) / "old"
            (old / "models").mkdir(parents=True)
            path = Path(tmp) / "profile.toml"
            original = dict(models=str(old / "models"), data=str(old / "dataset/person"),
                            cache=str(old / "cache"), resume=str(old / "runs/example"))
            path.write_text(pr.tomli_w.dumps(original), encoding="utf-8")
            with patch.object(pr, "ROOT", Path(tmp) / "new"):
                nested = path.with_name("per-model.toml")
                nested.write_text(pr.tomli_w.dumps(dict(original, models=str(old / MODELS))), encoding="utf-8")
                loaded = pr.read(path)
                self.assertEqual(loaded, pr.read(nested))
                self.assertEqual([loaded[k] for k in pr.PATH_FIELDS],
                                 [MODELS.as_posix(), "dataset/person", "cache", "runs/example", ""])
                self.assertEqual(pr.path_setting("models", "custom/weights"), "custom/weights")
            self.assertEqual(tomllib.loads(path.read_text(encoding="utf-8")), original)
